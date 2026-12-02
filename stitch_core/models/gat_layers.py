import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import softmax


class CoordAwareGATConv(MessagePassing):
    """
    增强空间感知GAT - 使用PyTorch Geometric原生消息传递
    集成到 Flow Matching 速度场中
    """

    def __init__(self, in_channels, out_channels, heads=4, concat=False,
                 edge_dim=16, conv_spatial_input_dim=4, distance_decay_init=0.5, dropout=0.1):
        # flow='source_to_target' 是 PyG 默认方向 (j -> i)
        super().__init__(aggr='add', node_dim=0)

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.heads = heads
        self.concat = concat
        self.dropout = dropout
        self.edge_dim = edge_dim
        # 3D坐标: 3个方向 + 1个距离 = 4维
        self.conv_spatial_input_dim = conv_spatial_input_dim

        # 可学习的距离衰减参数
        self.distance_decay = nn.Parameter(torch.tensor(distance_decay_init))

        # 线性变换: 将输入特征映射到 heads * out_channels
        self.lin = nn.Linear(in_channels, heads * out_channels, bias=False)

        # 🔥 混合空间特征编码器
        # 输入: [dx, dy, dz, distance] (4维) 或仅 [distance] (1维)
        self.spatial_encoder = nn.Sequential(
            nn.Linear(self.conv_spatial_input_dim, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, edge_dim),
            nn.ReLU()
        )

        # 注意力机制参数: [Source_Feat, Target_Feat, Edge_Feat]
        att_dim = 2 * out_channels + edge_dim
        self.att = nn.Parameter(torch.Tensor(1, heads, att_dim))

        # 偏置
        if concat:
            self.bias = nn.Parameter(torch.Tensor(heads * out_channels))
        else:
            self.bias = nn.Parameter(torch.Tensor(out_channels))

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.lin.weight)
        nn.init.xavier_uniform_(self.att)
        nn.init.zeros_(self.bias)

    def forward(self, x, edge_index, spatial_coords):
        """
        x: [N, in_channels]
        edge_index: [2, E]
        spatial_coords: [N, 3]
        """
        H, C = self.heads, self.out_channels

        # 1. 节点特征变换 [N, H * C] -> [N, H, C]
        x_transformed = self.lin(x).view(-1, H, C)

        # 2. 预计算所有边的空间特征 (On-the-fly computation)
        # edge_index[0] 是 source (j), edge_index[1] 是 target (i)
        source_idx, target_idx = edge_index

        # 计算相对位置: Target - Source 或 Source - Target 均可，保持一致即可
        # 这里计算: x_j (source) -> x_i (target) 的相对向量
        coord_diff = spatial_coords[source_idx] - spatial_coords[target_idx]  # [E, 3]
        distances = torch.norm(coord_diff, dim=1, keepdim=True)  # [E, 1]

        # 数值稳定性
        eps_tensor = torch.tensor(1e-10, dtype=distances.dtype, device=distances.device)

        # 归一化距离和方向
        directions = coord_diff / (distances + eps_tensor)  # [E, 3]
        #inv_distances = torch.reciprocal(distances + eps_tensor)

        # Min-Max 归一化 inverse distances (为了网络数值稳定性)
        #inv_min = torch.min(inv_distances)
        #inv_max = torch.max(inv_distances)
        #inv_distances = (inv_distances - inv_min) / (inv_max - inv_min + eps_tensor)

        # 3. 编码空间特征
        if self.conv_spatial_input_dim == 1:
            spatial_input = distances
        else:
            # 拼接: [Direction(3), Distance(1)] -> 4 dims
            spatial_input = torch.cat([directions, distances], dim=1)

        # 确保输入维度匹配
        if spatial_input.shape[1] != self.conv_spatial_input_dim:
            # 如果维度不对（例如2D数据），做简单的适配
            pass

        spatial_features = self.spatial_encoder(spatial_input)  # [E, edge_dim]

        # 4. 开始消息传递
        # propagate 会自动调用 message -> aggregate -> update
        out = self.propagate(
            edge_index,
            x=x_transformed,  # 传递给 message 的 x
            spatial_features=spatial_features,
            distances=distances.squeeze(-1)
        )

        # 5. 输出处理
        if self.concat:
            out = out.view(-1, H * C)
        else:
            out = out.mean(dim=1)  # 对头取平均

        if self.bias is not None:
            out = out + self.bias

        return out

    def message(self, x_i, x_j, spatial_features, distances, index):
        """
        x_i: Target node features [E, H, C] (PyG 自动 gather)
        x_j: Source node features [E, H, C]
        spatial_features: Edge features [E, edge_dim]
        index: Target node indices (用于 softmax)
        """
        H = self.heads

        # 扩展空间特征以匹配多头: [E, edge_dim] -> [E, H, edge_dim]
        spatial_feat_expanded = spatial_features.unsqueeze(1).expand(-1, H, -1)

        # 拼接用于计算注意力的特征
        att_input = torch.cat([x_i, x_j, spatial_feat_expanded], dim=-1)  # [E, H, 2*C + edge_dim]

        # 计算注意力分数 (LeakyReLU)
        alpha = (att_input * self.att).sum(dim=-1)  # [E, H]
        alpha = F.leaky_relu(alpha, 0.2)

        # 🔥 应用可学习的距离衰减 (Softplus 保证 decay 参数为正)
        decay_val = F.softplus(self.distance_decay)
        distance_weights = torch.exp(-decay_val * distances.unsqueeze(-1))  # [E, 1]

        alpha = alpha * distance_weights

        # ✅ PyG 的 softmax: 在归约为同一个 target (index) 的边之间做 softmax
        alpha = softmax(alpha, index, dim=0)

        alpha = F.dropout(alpha, p=self.dropout, training=self.training)

        # 加权求和: source features * attention weights
        return x_j * alpha.unsqueeze(-1)


class SpatialAwareGATConv(MessagePassing):
    """
    增强空间感知GAT - 使用PyTorch Geometric原生消息传递
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        conv_spatial_input_dim,
        heads=1,
        concat=True,
        edge_dim=16,
        distance_decay_init=0.5,
        distance_decay_inter_init=0.5,
        dropout=0.1,
    ):
        super().__init__(aggr='add', node_dim=0)

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.heads = heads
        self.concat = concat
        self.dropout = dropout
        self.conv_spatial_input_dim = conv_spatial_input_dim  # 空间坐标维度

        # 可学习的距离衰减参数
        self.distance_decay_intra = nn.Parameter(torch.tensor(distance_decay_init))
        self.distance_decay_inter = nn.Parameter(torch.tensor(distance_decay_inter_init))

        # 特征变换
        self.lin = nn.Linear(in_channels, heads * out_channels, bias=False)

        # 🔥 混合空间特征编码器 - 输入4维 [dx, dy, dz, distance]
        self.spatial_encoder = nn.Sequential(
            nn.Linear(self.conv_spatial_input_dim, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 16),
            nn.ReLU()
        )

        # 注意力机制
        att_dim = 2 * out_channels + edge_dim
        self.att = nn.Parameter(torch.Tensor(1, heads, att_dim))

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.lin.weight)
        nn.init.xavier_uniform_(self.att)

    def forward(self, x, edge_index, spatial_coords, edge_type=None):
        H, C = self.heads, self.out_channels

        # 特征变换
        x = self.lin(x).view(-1, H, C)

        # 预计算所有边的空间特征
        row, col = edge_index
        coord_diff = spatial_coords[row] - spatial_coords[col] # [n_edges, 3]
        distances = torch.norm(coord_diff, dim=1, keepdim=True)

        eps_tensor = torch.tensor(1e-10, dtype=distances.dtype, device=distances.device)
        directions = coord_diff / (distances + eps_tensor) # [n_edges, 1]
        #inv_distances = torch.reciprocal(distances + eps_tensor)

        # Min-Max归一化到 [0, 1]
        #inv_min = torch.min(inv_distances)
        #inv_max = torch.max(inv_distances)
        #inv_distances = (inv_distances - inv_min) / (inv_max - inv_min + eps_tensor)

        if self.conv_spatial_input_dim == 1:
            spatial_features = self.spatial_encoder(distances)
        else:
            mix_spatial_input = torch.cat([coord_diff, distances], dim=1)  # [n_edges, 4]
            spatial_features = self.spatial_encoder(mix_spatial_input)  # [n_edges, edge_dim]

        # ✅ 使用PyTorch Geometric的消息传递机制
        out = self.propagate(
            edge_index,
            x=x,
            spatial_features=spatial_features,
            distances=distances.squeeze(-1).clone(),
            edge_type=edge_type,
        )

        # 输出处理
        if self.concat and self.heads > 1:
            out = out.view(-1, H * C)
        else:
            out = out.mean(dim=1)

        return out

    def message(self, x_i, x_j, spatial_features, distances, edge_type, index):
        """
        ✅ 使用标准的message方法 - 只包含自定义参数
        PyTorch Geometric会自动处理index参数
        """
        H = self.heads

        # 扩展空间特征以匹配多头
        spatial_feat_expanded = spatial_features.unsqueeze(1).expand(-1, H, -1)

        # 计算注意力
        att_input = torch.cat([x_i, x_j, spatial_feat_expanded], dim=-1)
        alpha = (att_input * self.att).sum(dim=-1)
        alpha = F.leaky_relu(alpha, 0.2)

        # 应用距离衰减
        if edge_type is not None:
            decay_intra = F.softplus(self.distance_decay_intra)
            decay_inter = F.softplus(self.distance_decay_inter)
            decay = torch.where(edge_type == 0, decay_intra, decay_inter).unsqueeze(-1)
        else:
            decay = F.softplus(self.distance_decay_intra).unsqueeze(-1)
        alpha = alpha - decay * distances.unsqueeze(-1)

        # ✅ 使用PyTorch Geometric的softmax - 会自动处理index
        alpha = softmax(alpha, index, dim=0)
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)

        return x_j * alpha.unsqueeze(-1)



