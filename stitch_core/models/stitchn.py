import torch
import torch.nn as nn
import math
from torch_geometric.utils import softmax
from torch_geometric.utils import dropout_edge, to_dense_batch


class NeighborhoodAdaLNBlock(nn.Module):
    def __init__(self, hidden_dim, cond_dim, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)

        # 1. 主轨：负责处理 时间 t + 空间 s
        self.ada_mlp_ts = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, 3 * hidden_dim)
        )

        # 2. 辅轨：专门负责处理 微环境 c_vec
        self.ada_mlp_c = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, 3 * hidden_dim)
        )
        # Start with zero context injection; attention stays nonzero so this layer can learn.
        nn.init.zeros_(self.ada_mlp_c[-1].weight)
        nn.init.zeros_(self.ada_mlp_c[-1].bias)

        self.ff = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim)
        )


    def forward(self, x, style_ts, style_c=None):
        shifts_scales_ts = self.ada_mlp_ts(style_ts)

        if style_c is not None:
            shifts_scales_c = self.ada_mlp_c(style_c)
            # 在参数空间解耦相加，避免特征冲突
            shifts_scales = shifts_scales_ts + shifts_scales_c
        else:
            shifts_scales = shifts_scales_ts

        (shift_ff, scale_ff, gate_ff) = shifts_scales.chunk(3, dim=1)

        x_norm_ff = self.norm2(x) * (1 + scale_ff) + shift_ff
        h_ff = self.ff(x_norm_ff)
        x = x + gate_ff * h_ff

        return x


class TimeAwareNeighborhoodAttention(nn.Module):
    """
    搭载 Exact Top-K 精确截断与节点级门控的高阶注意力机制 (Anti-NaN 安全版)
    """

    def __init__(self, gene_dim, time_dim, out_dim, heads=4, head_dim=32, dropout=0.1, top_k=5):
        super().__init__()
        self.heads = heads
        self.head_dim = head_dim
        self.top_k = top_k
        inner_dim = heads * head_dim

        qk_in_dim = gene_dim + time_dim
        v_in_dim = gene_dim

        self.q_proj = nn.Linear(qk_in_dim, inner_dim, bias=False)
        self.k_proj = nn.Linear(qk_in_dim, inner_dim, bias=False)
        self.v_proj = nn.Linear(v_in_dim, inner_dim, bias=False)

        self.gate_proj = nn.Sequential(
            nn.Linear(qk_in_dim, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

        self.out_proj = nn.Sequential(
            nn.Linear(inner_dim, out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim)
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, t_emb_raw, edge_index):
        N = x.shape[0]

        # 强制排序，确保 to_dense_batch 能够完美无损地进行分组
        perm = edge_index[1].argsort()
        row = edge_index[0][perm]
        col = edge_index[1][perm]

        h_qk = torch.cat([x, t_emb_raw], dim=-1)
        node_gate = self.gate_proj(h_qk)

        q = self.q_proj(h_qk).view(N, self.heads, self.head_dim)
        k = self.k_proj(h_qk).view(N, self.heads, self.head_dim)
        v = self.v_proj(x).view(N, self.heads, self.head_dim)

        q_i = q[col]
        k_j = k[row]

        score = (q_i * k_j).sum(dim=-1) / math.sqrt(self.head_dim)

        # =========================================================
        # 【救命修复 1】：指定 fill_value=-1e9，确保空白填充绝对垫底，永远无法竞争过真实的负数得分！
        # =========================================================

        dense_score, node_mask = to_dense_batch(score, col, batch_size=N, fill_value=-1e9)

        current_k = min(self.top_k, dense_score.size(1))

        topk_vals, topk_indices = torch.topk(dense_score, k=current_k, dim=1)

        # =========================================================
        # 【救命修复 2】：使用 -1e9 而不是 -float('inf') 避免梯度反传时出现 0 * inf = NaN
        # =========================================================
        masked_dense_score = torch.full_like(dense_score, -1e9)
        masked_dense_score.scatter_(dim=1, index=topk_indices, src=topk_vals)

        score_topk = masked_dense_score[node_mask]

        # Softmax 会安全地把 -1e9 的权重计算为 0，且不会报 NaN
        alpha = softmax(score_topk, col, num_nodes=N)
        alpha = self.dropout(alpha)

        v_j = v[row] * alpha.unsqueeze(-1)
        out = torch.zeros_like(v)
        out.scatter_add_(0, col.unsqueeze(1).unsqueeze(2).expand_as(v_j), v_j)
        out = out.view(N, -1)

        c_vec_raw = self.out_proj(out)

        return c_vec_raw * node_gate


class StitchNGeneFlow(nn.Module):
    def __init__(self, gene_dim, spatial_dim=3, model_dim=256, num_blocks=4, dropout=0.1, top_k=5,
                 context_start_time=0.5, edge_dropout=0.2, context_dropout=0.1, **kwargs):
        super().__init__()
        if not all(0. <= value <= 1. for value in (context_start_time, edge_dropout, context_dropout)):
            raise ValueError("Context time and dropout probabilities must be in [0, 1].")
        self.context_start_time = context_start_time
        self.edge_dropout = edge_dropout
        self.context_dropout = context_dropout
        self.gene_embed = nn.Linear(gene_dim, model_dim)

        self.time_mlp = nn.Sequential(
            nn.Linear(64, model_dim),
            nn.SiLU(),
            nn.Linear(model_dim, model_dim)
        )
        self.spatial_mlp = nn.Sequential(
            nn.Linear(spatial_dim, model_dim),
            nn.SiLU(),
            nn.Linear(model_dim, model_dim)
        )

        self.context_attn = TimeAwareNeighborhoodAttention(
            gene_dim=gene_dim,
            time_dim=64,
            out_dim=model_dim,
            heads=4, # 果蝇数据使用4个头
            head_dim=32, # 果蝇数据使用32维
            dropout=dropout,
            top_k=top_k  # 稀疏过滤阈值
        )

        self.blocks = nn.ModuleList([
            NeighborhoodAdaLNBlock(hidden_dim=model_dim, cond_dim=model_dim, dropout=dropout)
            for _ in range(num_blocks)
        ])

        self.final_norm = nn.LayerNorm(model_dim)
        self.output_proj = nn.Linear(model_dim, gene_dim)

        nn.init.zeros_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    @classmethod
    def from_pointwise(cls, point, *, top_k=5, dropout=0.1, context_only=True):
        """Keep a fitted STITCH field intact and add zero initial context injection."""
        from .stitch import StitchGeneFlow
        if not isinstance(point, StitchGeneFlow):
            raise TypeError("from_pointwise requires a StitchGeneFlow velocity field.")
        parameter = point.gene_embed.weight
        result = cls(gene_dim=point.gene_embed.in_features,
                     spatial_dim=point.spatial_mlp[0].in_features,
                     model_dim=point.gene_embed.out_features, num_blocks=len(point.blocks),
                     dropout=dropout, top_k=top_k).to(device=parameter.device, dtype=parameter.dtype)
        weights = result.state_dict()
        for name, value in point.state_dict().items():
            weights[name.replace(".ada_mlp.", ".ada_mlp_ts.")] = value
        result.load_state_dict(weights)
        if context_only:
            for name, value in result.named_parameters():
                value.requires_grad_(name.startswith("context_attn.") or ".ada_mlp_c." in name)
        return result

    def timestep_embedding(self, timesteps, dim, max_period=10000):
        timesteps = timesteps.flatten()
        half = dim // 2
        freqs = torch.exp(-math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32,
                                                               device=timesteps.device) / half)
        args = timesteps[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2: embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, x, t, s, edge_index=None):
        h = self.gene_embed(x)

        t_emb_raw = self.timestep_embedding(t * 1000.0, 64)
        t_vec = self.time_mlp(t_emb_raw)
        s_vec = self.spatial_mlp(s)

        style_ts = t_vec + s_vec

        c_vec = None
        if edge_index is not None and edge_index.numel() > 0:

            # Late-Stage Graph Injection
            if t.min().item() < self.context_start_time:
                c_vec = None
            else:
                if self.training:
                    edge_index_dropped, _ = dropout_edge(edge_index, p=self.edge_dropout)
                else:
                    edge_index_dropped = edge_index

                # 提取去污染后的微环境向量
                c_vec = self.context_attn(x, t_emb_raw, edge_index_dropped)

                # Context dropout is a training-only setting.
                if self.training and torch.rand(1).item() < self.context_dropout:
                    c_vec = None

        for block in self.blocks:
            h = block(x=h, style_ts=style_ts, style_c=c_vec)

        return self.output_proj(self.final_norm(h))


class StitchNGeneFlowWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, t, x, **extras):
        s = extras.get('s')
        edge_index = extras.get('edge_index')

        if t.numel() == 1:
            t = t.view(1, 1).expand(x.shape[0], -1)
        elif t.shape[0] != x.shape[0]:
            t = t.view(-1, 1).expand(x.shape[0], -1)

        return self.model(x=x, t=t, s=s, edge_index=edge_index)
