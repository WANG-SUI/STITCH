# Original research-code role: point-wise STITCH gene flow.
# Paper-facing role in this package: STITCH.
import torch
import torch.nn as nn
import math


class PointwiseAdaLNBlock(nn.Module):
    """
    纯粹的点对点 AdaLN Block (去除了所有图注意力和空间相对位置计算)
    """

    def __init__(self, hidden_dim, cond_dim, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)

        self.ada_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, 3 * hidden_dim)
        )
        nn.init.zeros_(self.ada_mlp[-1].weight)
        nn.init.zeros_(self.ada_mlp[-1].bias)

        self.ff = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim)
        )

    def forward(self, x, style):
        shifts_scales = self.ada_mlp(style)
        (shift_ff, scale_ff, gate_ff) = shifts_scales.chunk(3, dim=1)

        x_norm_ff = self.norm2(x) * (1 + scale_ff) + shift_ff
        h_ff = self.ff(x_norm_ff)
        x = x + gate_ff * h_ff
        return x


class StitchGeneFlow(nn.Module):
    """
    点式 STITCH 速度场网络 (不依赖 edge_index)
    相当于你 原始研究代码 中的 MicroenvCondVelocityField
    """

    def __init__(self, gene_dim, spatial_dim=3, model_dim=256, num_blocks=4, dropout=0.1, **kwargs):
        super().__init__()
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

        self.blocks = nn.ModuleList([
            PointwiseAdaLNBlock(
                hidden_dim=model_dim,
                cond_dim=model_dim, dropout=dropout)
            for _ in range(num_blocks)
        ])

        self.final_norm = nn.LayerNorm(model_dim)
        self.output_proj = nn.Linear(model_dim, gene_dim)

        nn.init.zeros_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    def timestep_embedding(self, timesteps, dim, max_period=10000):
        timesteps = timesteps.flatten()
        half = dim // 2
        freqs = torch.exp(-math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32,
                                                               device=timesteps.device) / half)
        args = timesteps[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2: embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, x, t, s, **kwargs):
        """
        注意：这里的 **kwargs 是为了兼容 Trainer 传过来的 edge_index。
        如果传了 edge_index，STITCH 会忽略它，这就完美实现了你的消融实验！
        """
        h = self.gene_embed(x)
        t_emb_raw = self.timestep_embedding(t * 1000.0, 64)

        t_vec = self.time_mlp(t_emb_raw)
        s_vec = self.spatial_mlp(s)

        if self.training and torch.rand(1).item() < 0.0:  # dropout_prob = 0.0
            style_condition = t_vec
        else:
            style_condition = t_vec + s_vec

        for block in self.blocks:
            h = block(x=h, style=style_condition)

        return self.output_proj(self.final_norm(h))


class StitchGeneFlowWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, t, x, **extras):
        s = extras.get('s')
        if s is None:
            raise ValueError("StitchGeneFlowWrapper requires 's' in extras")

        if t.numel() == 1:
            t = t.view(1, 1).expand(x.shape[0], -1)
        elif t.shape[0] != x.shape[0]:
            t = t.view(-1, 1).expand(x.shape[0], -1)

        return self.model(x=x, t=t, s=s)
