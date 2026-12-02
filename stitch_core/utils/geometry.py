import torch
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import StandardScaler


class PointCloudSampler:
    def __init__(self, device='cuda'):
        self.device = device

    def sample(self, pos_a, pos_b, target_n=None, method='consistency'):
        """
        输入:
            pos_a: np.array [N, 3] (Forward result)
            pos_b: np.array [M, 3] (Backward result)
            target_n: int (目标点数), 默认为 (N+M)/2
            method: 'random', 'fps', 'kmeans', 'consistency'
        """
        # 1. 合并数据
        pos_combined = np.vstack([pos_a, pos_b])

        # 确定目标数量
        if target_n is None:
            target_n = int((len(pos_a) + len(pos_b)) / 2)
        target_n = min(target_n, len(pos_combined))

        print(f"Sampling Method: [{method}] | Input: {len(pos_combined)} -> Output: {target_n}")

        if method == 'random':
            return self._sample_random(pos_combined, target_n)
        elif method == 'fps':
            return self._sample_fps(pos_combined, target_n)
        elif method == 'kmeans':
            return self._sample_kmeans(pos_combined, target_n)
        elif method == 'consistency':
            return self._sample_consistency(pos_combined, target_n)
        else:
            raise ValueError(f"Unknown sampling method: {method}")

    def _sample_random(self, coords, n):
        """ 策略1: 随机采样 (最快，保持原密度) """
        idx = np.random.choice(len(coords), n, replace=False)
        return coords[idx]

    def _sample_fps(self, coords, n):
        """
        策略2: 最远点采样 (FPS) - 几何覆盖率最好
        适合：保留稀疏结构、边缘结构。
        缺点：计算量大，可能会选中离群噪声。
        """
        # 转为 Tensor 使用 GPU 加速
        points = torch.from_numpy(coords).float().to(self.device).unsqueeze(0)  # [1, N, 3]

        # FPS 实现 (Iterative)
        B, N, C = points.shape
        centroids = torch.zeros(B, n, dtype=torch.long).to(self.device)
        distance = torch.ones(B, N).to(self.device) * 1e10
        farthest = torch.randint(0, N, (B,), dtype=torch.long).to(self.device)

        batch_indices = torch.arange(B, dtype=torch.long).to(self.device)

        # 简单的 FPS 循环
        # 如果点非常多(>10000)，这里会比较慢，可以考虑分块
        for i in range(n):
            centroids[:, i] = farthest
            centroid = points[batch_indices, farthest, :].view(B, 1, 3)
            dist = torch.sum((points - centroid) ** 2, -1)
            mask = dist < distance
            distance[mask] = dist[mask]
            farthest = torch.max(distance, -1)[1]

        idx = centroids.cpu().numpy().flatten()
        return coords[idx]

    def _sample_kmeans(self, coords, n):
        """
        策略3: K-Means 聚类中心 (表征能力最好)
        适合：去噪、平滑结构。它不会选具体的点，而是算出代表性的点。
        """
        # 使用 MiniBatchKMeans 速度很快
        kmeans = MiniBatchKMeans(
            n_clusters=n,
            batch_size=4096,
            n_init='auto',
            random_state=42
        )
        kmeans.fit(coords)
        # 返回聚类中心 (Centroids)
        return kmeans.cluster_centers_

    def _sample_consistency(self, coords, n, k=10):
        """
        策略4: 一致性密度加权 (推荐)
        逻辑：计算每个点的局部密度(距离最近的k个点的平均距离)。
        双向生成中，如果前向和后向都在某处生成了点，那里密度会高，可信度高。
        """
        points = torch.from_numpy(coords).float().to(self.device)

        # 计算局部密度 (KNN距离)
        # 为了省显存，只计算一部分或者分批，这里假设点数 < 20000 可直接算
        # 使用 cdist 的负值作为距离度量
        # 我们随机抽样 1000 个点作为 anchor 来估算密度，或者全量算
        if len(points) > 10000:
            # 降采样估算密度以防爆显存
            anchors = points[torch.randperm(len(points))[:2000]]
        else:
            anchors = points

        dist_mat = torch.cdist(points, anchors)  # [N, M]
        # 取最近的 k 个距离的平均值
        knn_dist, _ = torch.topk(dist_mat, k=k, dim=1, largest=False)
        avg_dist = knn_dist.mean(dim=1)  # [N]

        # 密度 = 1 / (平均距离 + epsilon)
        # 距离越小，密度越大，越可能是真实的结构（前向后向达成一致）
        density = 1.0 / (avg_dist + 1e-6)

        # 归一化为概率
        prob = density / density.sum()

        # 根据概率进行加权采样
        idx = torch.multinomial(prob, n, replacement=False)

        return coords[idx.cpu().numpy()]


class SpatialBalancedSampler:
    """
    实现 NicheFlow 中的空间分层采样策略。

    不压缩数据，而是利用 K-Means 将空间划分为 K 个区域。
    在训练采样时，优先保证区域的多样性，从而确保稀疏结构（如神经脊、细微组织）
    在 Mini-batch 中也能被充分采样到，避免被密集区域淹没。
    """

    def __init__(self, coords, n_regions=64, seed=42):
        """
        coords: np.array, shape [N, 3] (或 [N, 2])
        n_regions: int, 将空间划分成的区域数量 (K)
        """
        self.n_regions = n_regions
        np.random.seed(seed)

        # 1. 执行聚类划分区域
        print(f"Initializing Spatial Sampler: Partitioning space into {n_regions} regions...")
        self.kmeans = MiniBatchKMeans(
            n_clusters=n_regions,
            batch_size=4096,
            n_init='auto',
            random_state=seed
        )
        self.labels = self.kmeans.fit_predict(coords)

        # 2. 构建索引映射 {region_id: [cell_indices]}
        self.region_indices = {}
        for k in range(n_regions):
            idxs = np.where(self.labels == k)[0]
            if len(idxs) > 0:
                self.region_indices[k] = idxs

        self.valid_regions = list(self.region_indices.keys())
        print(f"Sampler initialized. {len(self.valid_regions)}/{n_regions} regions are valid.")

    def sample_indices(self, batch_size):
        """
        生成一个 Batch 的索引。
        逻辑：
        1. 随机选取 batch_size 个区域 ID (可重复，保证对稀疏区域的过采样)
        2. 从每个选中的区域中，随机选取 1 个细胞
        """
        chosen_indices = []

        # 步骤 1: 随机选区域
        chosen_regions = np.random.choice(self.valid_regions, size=batch_size, replace=True)

        # 步骤 2: 区域内选点
        for rid in chosen_regions:
            # 从该区域的细胞池中随机选一个
            cell_idx = np.random.choice(self.region_indices[rid])
            chosen_indices.append(cell_idx)

        return np.array(chosen_indices)


class ZScoreProcessor:
    """Coordinate z-score normalizer used by bidirectional structure flow."""

    def __init__(self):
        self.mean = None
        self.std = None

    def fit(self, coords):
        self.mean = np.mean(coords, axis=0)
        self.std = np.std(coords, axis=0) + 1e-8

    def transform(self, coords):
        return (coords - self.mean) / self.std

    def inverse_transform(self, norm_coords):
        return norm_coords * self.std + self.mean


class DataProcessor:
    def __init__(self):
        self.scaler = StandardScaler()

    def fit(self, coords):
        self.scaler.fit(coords)

    def transform(self, coords):
        return self.scaler.transform(coords)

    def inverse_transform(self, coords):
        return self.scaler.inverse_transform(coords)


def compute_chamfer_distance(x, y):
    """
    使用 PyTorch 原生 cdist 计算 Chamfer Distance。
    x: [N, 3] (Generated)
    y: [M, 3] (Ground Truth)
    """
    # 1. 增加 Batch 维度，因为 cdist 需要 [B, N, D]
    if x.dim() == 2:
        x = x.unsqueeze(0)  # [1, N, 3]
    if y.dim() == 2:
        y = y.unsqueeze(0)  # [1, M, 3]

    # 2. 计算距离矩阵
    # torch.cdist 直接计算欧氏距离 (L2 norm)，不是平方！
    # 结果 shape: [1, N, M]
    # 它会自动处理底层优化，比手写 x^2+y^2-2xy 更稳
    dist_matrix = torch.cdist(x, y, p=2)

    # 3. Chamfer Distance 计算
    # min_dist_x: 对于生成的每个点，找最近的真实点的距离
    # values 也就是距离，indices 是索引
    min_dist_x, _ = torch.min(dist_matrix, dim=2)  # [1, N]

    # min_dist_y: 对于真实的每个点，找最近的生成点的距离
    min_dist_y, _ = torch.min(dist_matrix, dim=1)  # [1, M]

    # 4. 取平均
    loss_x = torch.mean(min_dist_x)
    loss_y = torch.mean(min_dist_y)
    cd = loss_x + loss_y
    asd = cd / 2.0

    return loss_x.item(), loss_y.item(), cd.item(), asd.item()
