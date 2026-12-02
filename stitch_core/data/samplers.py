import torch
import numpy as np
import scipy.sparse as sp
import re
from scipy.spatial.ckdtree import cKDTree
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import IterableDataset

class PointSampler:
    """
    Point sampler for point-wise STITCH Gene Flow.
    不构建图，不查找邻居。
    """

    def __init__(self, adata, device,
                 gene_key='GAT_latent',
                 spatial_key='3d_align_spatial',
                 slice_key='slices'):

        self.device = device
        self.slice_key = slice_key

        print(f"[PointSampler] Initializing on {device}...")

        # 1. 加载数据
        if sp.issparse(adata.X) and gene_key is None:
            self.x = torch.tensor(adata.X.toarray(), dtype=torch.float32).to(device)
        else:
            feat = adata.obsm[gene_key] if gene_key else adata.X
            self.x = torch.tensor(feat, dtype=torch.float32).to(device)

        self.pos = torch.tensor(adata.obsm[spatial_key], dtype=torch.float32).to(device)

        # 2. 建立切片索引
        self.slice_indices_map = {}
        unique_slices = adata.obs[slice_key].unique()
        for s in unique_slices:
            indices = np.where(adata.obs[slice_key] == s)[0]
            if len(indices) > 0:
                self.slice_indices_map[s] = indices

        self.slice_names = list(self.slice_indices_map.keys())
        self.num_total = self.x.shape[0]
        print(f"[PointSampler] Ready. Total cells: {self.num_total}")

    def get_batch(self, batch_size=1000, mode='local'):
        """
        mode='local': 随机选一个切片，在该切片内采样
        mode='global': 在全量数据中随机采样
        """
        if mode == 'local':
            # 随机选切片
            s_name = np.random.choice(self.slice_names)
            candidates = self.slice_indices_map[s_name]

            # 在切片内采样
            if len(candidates) < batch_size:
                idx_np = np.random.choice(candidates, batch_size, replace=True)
            else:
                idx_np = np.random.choice(candidates, batch_size, replace=False)

        else:  # global
            idx_np = np.random.choice(self.num_total, batch_size, replace=False)
            s_name = "Global"

        idx = torch.tensor(idx_np, dtype=torch.long, device=self.device)

        return {
            'x': self.x[idx],  # [Batch, D]
            'pos': self.pos[idx],  # [Batch, 3]
            'slice_name': s_name
        }


class FixedLabelRatioPointSampler:
    """Point sampler that keeps a fixed fraction of selected labels in every batch."""

    def __init__(
        self,
        adata,
        device,
        gene_key="latent",
        spatial_key="spatial",
        slice_key="slices",
        label_key="label",
        label_regex=r"^0[14]",
        label_ratio=0.35,
    ):
        if not 0.0 <= label_ratio < 1.0:
            raise ValueError("label_ratio must be in [0, 1).")
        if label_key not in adata.obs:
            raise KeyError(f"Cannot find label column {label_key!r} in adata.obs")

        self.device = device
        self.slice_key = slice_key
        self.label_ratio = float(label_ratio)

        if sp.issparse(adata.X) and gene_key is None:
            feature_values = adata.X.toarray()
        else:
            feature_values = adata.obsm[gene_key] if gene_key else adata.X
            if sp.issparse(feature_values):
                feature_values = feature_values.toarray()
        self.x = torch.tensor(feature_values, dtype=torch.float32).to(device)
        self.pos = torch.tensor(adata.obsm[spatial_key], dtype=torch.float32).to(device)
        self.num_total = self.x.shape[0]

        labels = adata.obs[label_key].astype(str).values
        selected_mask = np.array([bool(re.match(label_regex, label)) for label in labels])
        main_mask = ~selected_mask
        self.selected_indices = np.where(selected_mask)[0]
        self.main_indices = np.where(main_mask)[0]
        if len(self.selected_indices) == 0:
            raise ValueError(f"No labels matched {label_key!r} with regex {label_regex!r}.")
        if len(self.main_indices) == 0:
            raise ValueError("All cells matched the selected-label rule; cannot build the main sample.")

        self.slice_indices_map = {}
        self.selected_slice_indices_map = {}
        self.main_slice_indices_map = {}
        slice_values = adata.obs[slice_key].astype(str).values
        for slice_name in adata.obs[slice_key].astype(str).unique():
            slice_idx = np.where(slice_values == slice_name)[0]
            if len(slice_idx) == 0:
                continue
            self.slice_indices_map[slice_name] = slice_idx
            selected_slice_idx = slice_idx[selected_mask[slice_idx]]
            main_slice_idx = slice_idx[main_mask[slice_idx]]
            if len(selected_slice_idx) > 0:
                self.selected_slice_indices_map[slice_name] = selected_slice_idx
            if len(main_slice_idx) > 0:
                self.main_slice_indices_map[slice_name] = main_slice_idx
        self.slice_names = list(self.main_slice_indices_map.keys())

    @staticmethod
    def _choice(candidates, size):
        if size <= 0:
            return np.empty(0, dtype=np.int64)
        return np.random.choice(candidates, size=size, replace=len(candidates) < size)

    def get_batch(self, batch_size=1000, mode="local"):
        selected_n = int(round(batch_size * self.label_ratio))
        main_n = batch_size - selected_n

        if mode == "local":
            slice_name = np.random.choice(self.slice_names)
            main_candidates = self.main_slice_indices_map[slice_name]
            selected_candidates = self.selected_slice_indices_map.get(slice_name, self.selected_indices)
        else:
            slice_name = "Global"
            main_candidates = self.main_indices
            selected_candidates = self.selected_indices

        main_idx = self._choice(main_candidates, main_n)
        selected_idx = self._choice(selected_candidates, selected_n)
        idx_np = np.concatenate([main_idx, selected_idx])
        np.random.shuffle(idx_np)
        idx = torch.tensor(idx_np, dtype=torch.long, device=self.device)

        return {"x": self.x[idx], "pos": self.pos[idx], "slice_name": slice_name}


class SpatialSubgraphSampler:
    """3D KNN subgraph sampler with local and global center-node modes."""

    def __init__(
        self,
        adata,
        device,
        gene_key=None,
        spatial_key="spatial",
        slice_key="slices",
        label_key=None,
        k_intra=5,
        k_inter=4,
    ):
        self.device = device
        self.k_intra = k_intra
        self.k_inter = k_inter
        self.slice_key = slice_key

        if spatial_key not in adata.obsm:
            raise ValueError(f"Spatial key {spatial_key!r} not found in adata.obsm")
        self.pos_np = adata.obsm[spatial_key][:, :3].astype(np.float32)

        if gene_key:
            feature_values = adata.obsm[gene_key] if gene_key in adata.obsm else adata.X
        else:
            feature_values = adata.X
        if sp.issparse(feature_values):
            feature_values = feature_values.toarray()
        self.x_tensor = torch.tensor(feature_values, dtype=torch.float32)
        self.pos_tensor = torch.tensor(self.pos_np, dtype=torch.float32)
        self.label_encoder = None
        self.label_tensor = None
        if label_key is not None:
            if label_key not in adata.obs:
                raise KeyError(f"Cannot find label column {label_key!r} in adata.obs")
            self.label_encoder = LabelEncoder()
            label_values = self.label_encoder.fit_transform(adata.obs[label_key].astype(str).values)
            self.label_tensor = torch.tensor(label_values, dtype=torch.long)

        def natural_keys(text):
            return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", str(text))]

        self.sorted_slices = sorted(adata.obs[slice_key].astype(str).unique().tolist(), key=natural_keys)
        self.slice_indices = {}
        self.slice_trees = {}
        self.node_to_slice_id = np.zeros(len(self.pos_np), dtype=int)

        slice_values = adata.obs[slice_key].astype(str).values
        for slice_id, slice_name in enumerate(self.sorted_slices):
            indices = np.where(slice_values == slice_name)[0]
            self.slice_indices[slice_name] = indices
            self.node_to_slice_id[indices] = slice_id
            self.slice_trees[slice_name] = cKDTree(self.pos_np[indices])

    def _sample_centers(self, batch_size, mode):
        if mode == "local":
            slice_id = np.random.randint(0, len(self.sorted_slices))
            slice_name = self.sorted_slices[slice_id]
            candidates = self.slice_indices[slice_name]
            replace = len(candidates) < batch_size
            center_indices = np.random.choice(candidates, batch_size, replace=replace)
            center_slice_ids = np.full(len(center_indices), slice_id)
        else:
            replace = len(self.pos_np) < batch_size
            center_indices = np.random.choice(len(self.pos_np), batch_size, replace=replace)
            center_slice_ids = self.node_to_slice_id[center_indices]
            slice_name = "Global"
        return center_indices, center_slice_ids, slice_name

    def get_batch(self, batch_size=1000, mode="local"):
        center_indices, center_slice_ids, slice_name = self._sample_centers(batch_size, mode)
        sources = []
        targets = []
        edge_types = []

        for slice_id in np.unique(center_slice_ids):
            current_slice = self.sorted_slices[slice_id]
            mask = center_slice_ids == slice_id
            current_centers = center_indices[mask]
            current_coords = self.pos_np[current_centers]

            _, local_indices = self.slice_trees[current_slice].query(
                current_coords,
                k=min(self.k_intra + 1, len(self.slice_indices[current_slice])),
                workers=1,
            )
            local_indices = np.atleast_2d(local_indices)
            global_indices = self.slice_indices[current_slice][local_indices]
            sources.append(global_indices.reshape(-1))
            targets.append(np.repeat(current_centers, global_indices.shape[1]))
            edge_types.append(np.zeros(global_indices.size, dtype=int))

            adjacent_slice_ids = []
            if slice_id > 0:
                adjacent_slice_ids.append(slice_id - 1)
            if slice_id < len(self.sorted_slices) - 1:
                adjacent_slice_ids.append(slice_id + 1)

            for adjacent_id in adjacent_slice_ids:
                adjacent_slice = self.sorted_slices[adjacent_id]
                _, adjacent_local = self.slice_trees[adjacent_slice].query(
                    current_coords,
                    k=min(self.k_inter, len(self.slice_indices[adjacent_slice])),
                    workers=1,
                )
                adjacent_local = np.atleast_2d(adjacent_local)
                adjacent_global = self.slice_indices[adjacent_slice][adjacent_local]
                sources.append(adjacent_global.reshape(-1))
                targets.append(np.repeat(current_centers, adjacent_global.shape[1]))
                edge_types.append(np.ones(adjacent_global.size, dtype=int))

        all_sources = np.concatenate(sources) if sources else np.array([], dtype=int)
        all_targets = np.concatenate(targets) if targets else np.array([], dtype=int)
        batch_nodes = np.unique(np.concatenate([center_indices, all_sources]))
        src_mapped = np.searchsorted(batch_nodes, all_sources)
        dst_mapped = np.searchsorted(batch_nodes, all_targets)

        edge_index = torch.tensor(np.vstack([src_mapped, dst_mapped]), dtype=torch.long, device=self.device)
        edge_type = torch.tensor(np.concatenate(edge_types), dtype=torch.long, device=self.device)
        is_center_mask = torch.tensor(np.isin(batch_nodes, center_indices), dtype=torch.bool, device=self.device)
        batch_nodes_tensor = torch.tensor(batch_nodes, dtype=torch.long)

        batch = {
            "x": self.x_tensor[batch_nodes_tensor].to(self.device),
            "pos": self.pos_tensor[batch_nodes_tensor].to(self.device),
            "edge_index": edge_index,
            "edge_type": edge_type,
            "is_center_mask": is_center_mask,
            "slice_name": slice_name,
            "mode": mode,
        }
        if self.label_tensor is not None:
            batch["label"] = self.label_tensor[batch_nodes_tensor].to(self.device)
        return batch


class GraphBatchStream(IterableDataset):
    """Wrap a sampler with ``get_batch(batch_size, mode)`` into an infinite dataset."""

    def __init__(self, sampler, batch_size=1000, global_prob=0.3):
        self.sampler = sampler
        self.batch_size = batch_size
        self.global_prob = global_prob

    def __iter__(self):
        while True:
            mode = "global" if np.random.rand() < self.global_prob else "local"
            batch = self.sampler.get_batch(batch_size=self.batch_size, mode=mode)
            if isinstance(batch, dict) and "mode" not in batch:
                batch["mode"] = mode
            yield batch


class SliceGraphSampler:
    """
    模块化采样器：负责管理数据索引、切片分组以及子图采样。
    """

    def __init__(self, adata, device,
                 gene_key='GAT_latent',
                 spatial_key='3d_align_spatial',
                 slice_key='slices',
                 adj_key='connectivities', query_slices=0):

        if query_slices < 0:
            raise ValueError("query_slices must be nonnegative.")
        self.device = device
        self.slice_key = slice_key

        print(f"[Sampler] 正在初始化数据到设备 {device}...")

        # 1. 预处理特征和坐标 (转为 Tensor)
        if sp.issparse(adata.X) and gene_key is None:
            self.x = torch.tensor(adata.X.toarray(), dtype=torch.float32).to(device)
        else:
            # 如果指定了 obsm key (如 'GAT_latent')
            feat = adata.obsm[gene_key] if gene_key else adata.X
            self.x = torch.tensor(feat, dtype=torch.float32).to(device)

        self.pos = torch.tensor(adata.obsm[spatial_key], dtype=torch.float32).to(device)

        # 2. 预处理邻接矩阵 (Edge Index)
        if adj_key in adata.obsp:
            adj = adata.obsp[adj_key].tocoo()
            self.edge_index = torch.tensor(np.vstack((adj.row, adj.col)), dtype=torch.long).to(device)
        else:
            raise ValueError(f"未在 adata.obsp 中找到 '{adj_key}'，无法构建邻居图。")

        # 3. 预构建切片索引映射 {slice_name: indices}
        # 这步在 CPU 上做，因为涉及字符串操作
        self.slice_indices_map = {}
        unique_slices = adata.obs[slice_key].unique()
        for s in unique_slices:
            indices = np.where(adata.obs[slice_key] == s)[0]
            if len(indices) > 0:
                self.slice_indices_map[s] = indices

        self.slice_names = list(self.slice_indices_map.keys())
        self.query_slices = query_slices
        if query_slices:
            self.query_slice_order = sorted(self.slice_names)
            slice_ids = {name: index for index, name in enumerate(self.query_slice_order)}
            self.query_slice_ids = torch.tensor(
                [slice_ids[name] for name in adata.obs[slice_key]], device=device)
        print(f"[Sampler] 初始化完成。包含 {len(self.slice_names)} 个切片，总细胞数 {self.x.shape[0]}。")

    def get_batch(self, batch_size=1000, num_hops=1):
        """
        核心采样函数：
        1. 随机选切片
        2. 随机选核心点
        3. 拉取 k-hop 邻居
        4. 返回子图数据和核心点掩码
        """
        # --- Step 1: 随机选切片 ---
        selected_slice = np.random.choice(self.slice_names)
        candidate_indices = self.slice_indices_map[selected_slice]

        # --- Step 2: 随机选核心点 (Center Nodes) ---
        # 如果切片点数少于 batch_size，允许重复采样或取全部
        if len(candidate_indices) < batch_size:
            center_node_idx_np = np.random.choice(candidate_indices, batch_size, replace=True)
        else:
            center_node_idx_np = np.random.choice(candidate_indices, batch_size, replace=False)

        center_node_idx = torch.tensor(center_node_idx_np, dtype=torch.long, device=self.device)

        # --- Step 3: 拉取邻居 (k-hop Subgraph) ---
        # subset: [核心点 + 邻居] 的全局索引
        # sub_edge_index: 子图的边 (已重映射)
        # mapping: 核心点在 subset 中的位置 (用于 Loss 计算)
        from torch_geometric.utils import k_hop_subgraph

        subset, sub_edge_index, mapping, _ = k_hop_subgraph(
            node_idx=center_node_idx,
            num_hops=num_hops,
            edge_index=self.edge_index,
            relabel_nodes=True,
            flow='source_to_target'  # 保持默认即可
        )

        # --- Step 4: 提取数据 ---
        batch_x = self.x[subset]  # [N_subset, Feat_Dim]
        batch_pos = self.pos[subset]  # [N_subset, 3]

        batch = {
            'x': batch_x,  # 用于输入的特征 (Target + Neighbors)
            'pos': batch_pos,  # 用于条件的坐标
            'edge_index': sub_edge_index,  # 子图结构
            'mapping': mapping,  # 核心点在 batch_x 中的索引 (用于计算 Loss)
            'slice_name': selected_slice  # (可选) 用于 Debug 或 logging
        }
        if self.query_slices:
            center = self.query_slice_order.index(selected_slice)
            start = min(max(center - self.query_slices // 2, 0),
                        max(len(self.query_slice_order) - self.query_slices, 0))
            ids = self.query_slice_ids[subset]
            batch['query_mask'] = (ids >= start) & (ids < start + self.query_slices)
        return batch



class NeighborhoodSampler:
    """
    双引擎采样器适配器 (Adapter)
    将 Local(切片图) 和 Global(PyG NeighborLoader) 包装成一个统一的接口。
    """

    def __init__(self, adata, device, gene_key, spatial_key, slice_key, global_batch_size=1000,
                 local_query_slices=0):
        self.device = device

        # 1. 初始化 Local 采样器 (你的原始逻辑)
        print(">>> [Sampler] 初始化 Local Slice Sampler...")
        self.local_sampler = SliceGraphSampler(
            adata, device=device, gene_key=gene_key,
            spatial_key=spatial_key, slice_key=slice_key, adj_key='connectivities',
            query_slices=local_query_slices
        )

        # 2. 初始化 Global 采样器 (PyG NeighborLoader)
        print(">>> [Sampler] 构建 PyG 全局图数据 (Global Sampling)...")
        from torch_geometric.loader import NeighborLoader
        from stitch_core.data.graph import anndata_to_pyg

        pyg_data = anndata_to_pyg(
            adata, gene_key=gene_key, spatial_key=spatial_key,
            slice_key=slice_key, adj_key='connectivities'
        )
        self.global_loader = NeighborLoader(
            pyg_data, num_neighbors=[15], batch_size=global_batch_size,
            shuffle=True, num_workers=0  # 注意: 如果在 Notebook 里经常死锁，设为 0
        )
        self.global_iter = iter(self.global_loader)
        print(">>> [Sampler] 双引擎初始化完成！")

    def get_local_batch(self, batch_size):
        """获取切片局部子图"""
        return self.local_sampler.get_batch(batch_size=batch_size)

    def get_global_batch(self):
        """获取全局打乱子图 (处理了迭代器耗尽的问题)"""
        try:
            batch = next(self.global_iter)
        except StopIteration:
            self.global_iter = iter(self.global_loader)
            batch = next(self.global_iter)
        return batch.to(self.device)


class Dict2Obj(dict):
    """
    轻量级的数据包装器：既可以像字典一样 batch['x'] 访问，
    也可以像 PyG Data 对象一样 batch.x 访问。
    解决 trainer 中 global/local 调用方式不一致的问题。
    """

    def __getattr__(self, name):
        if name in self:
            return self[name]
        raise AttributeError(f"No such attribute: {name}")


class Patch2DMixedSampler:
    """
    终极版 2D 局部-全局混合采样器
    - 完美区分 Center Nodes 与 Condition Nodes
    - 支持手动指定空间划分区域数 n_regions
    """

    def __init__(self, adata, device,
                 gene_key=None,
                 spatial_key='spatial',
                 patch_radius=50.0,
                 neighbor_radius=100.0,
                 global_batch_size=1000,
                 model_type='stitch',
                 local_strategy='stratified',
                 n_regions=30):  # <--- 新增参数：手动控制划分区域数

        self.device = device
        self.patch_radius = patch_radius
        self.neighbor_radius = neighbor_radius
        self.global_batch_size = global_batch_size
        self.model_type = model_type.lower()
        self.local_strategy = local_strategy.lower()
        self.n_regions = n_regions  # 记录区域数

        print(f"[Patch2DMixedSampler] Initializing on {device} for {self.model_type} model...")
        print(f"[Patch2DMixedSampler] Local Strategy: {self.local_strategy}")

        # 1. 空间坐标
        if spatial_key not in adata.obsm:
            raise ValueError(f"Spatial key '{spatial_key}' not found in adata.obsm!")
        self.pos_np = adata.obsm[spatial_key].astype(np.float32)
        self.pos_tensor = torch.tensor(self.pos_np, dtype=torch.float32).to(device)

        # 2. 特征
        if sp.issparse(adata.X) and gene_key is None:
            feat = adata.X.toarray()
        else:
            feat = adata.obsm[gene_key] if gene_key else adata.X
            if sp.issparse(feat): feat = feat.toarray()
        self.x_cpu = torch.tensor(np.array(feat, dtype=np.float32), dtype=torch.float32)

        # 3. 构建 KDTree
        self.tree = cKDTree(self.pos_np)
        self.N_total = len(self.pos_np)

        # =======================================================
        # 4. 空间分层逻辑 (Stratified Sampling Setup)
        # =======================================================
        if self.local_strategy == 'stratified':
            print(f"[Patch2DMixedSampler] Partitioning space strictly into {self.n_regions} regions...")

            kmeans = MiniBatchKMeans(n_clusters=self.n_regions, batch_size=4096, n_init='auto', random_state=42)
            self.labels = kmeans.fit_predict(self.pos_np)

            self.region_indices = {}
            for k in range(self.n_regions):
                idxs = np.where(self.labels == k)[0]
                if len(idxs) > 0:
                    self.region_indices[k] = idxs

            self.valid_regions = list(self.region_indices.keys())
            self.region_order = np.random.permutation(self.valid_regions)
            self.region_cursor = 0

        print(f"[Patch2DMixedSampler] Ready. Total cells: {self.N_total}")

    def _get_seed(self):
        """获取大圆的中心种子点"""
        if self.local_strategy == 'stratified':
            if self.region_cursor >= len(self.region_order):
                self.region_order = np.random.permutation(self.valid_regions)
                self.region_cursor = 0

            current_region = self.region_order[self.region_cursor]
            self.region_cursor += 1
            candidates = self.region_indices[current_region]
            return np.random.choice(candidates)
        else:
            return np.random.randint(0, self.N_total)

    def _gather_neighbors(self, center_pos_np):
        """批量收集邻居"""
        all_nbrs = []
        for pos in center_pos_np:
            all_nbrs.extend(self.tree.query_ball_point(pos, r=self.neighbor_radius))
        return torch.tensor(np.unique(all_nbrs), dtype=torch.long, device=self.device)

    def _pack_batch(self, center_indices, candidate_indices, slice_name):
        """打包成带 edge_index 的图结构，严丝合缝区分 Center 和 Condition"""
        center_indices = torch.unique(center_indices)
        candidate_indices = torch.unique(candidate_indices)

        # 区分出不在中心点里的邻居 -> 条件点
        is_center_mask = torch.isin(candidate_indices, center_indices)
        aux_indices = candidate_indices[~is_center_mask]

        # 拼接：前段是需要更新的 Center，后段是固定的 Condition
        final_global_indices = torch.cat([center_indices, aux_indices])
        num_centers = len(center_indices)

        batch_x = self.x_cpu[final_global_indices.cpu()].to(self.device)
        batch_pos = self.pos_tensor[final_global_indices]
        target_pos = batch_pos[:num_centers]

        from torch_cluster import radius

        row, col = radius(x=batch_pos, y=target_pos, r=self.neighbor_radius, max_num_neighbors=100)
        edge_index = torch.stack([col, row], dim=0)

        return Dict2Obj({
            'x': batch_x, 'pos': batch_pos, 'edge_index': edge_index,
            'mapping': torch.arange(num_centers, device=self.device),  # 指示 Center 的位置
            'num_centers': num_centers, 'slice_name': slice_name,
            'batch_size': num_centers
        })

    def _local_patch_strategy(self, batch_size):
        """局部斑块策略：大圆裁剪 + 内部受控随机采样"""
        seed_idx = self._get_seed()

        center_idx_list = self.tree.query_ball_point(self.pos_np[seed_idx], r=self.patch_radius)
        if len(center_idx_list) == 0:
            center_idx_list = [seed_idx]

        if len(center_idx_list) >= batch_size:
            idx_np = np.random.choice(center_idx_list, batch_size, replace=False)
        else:
            idx_np = np.random.choice(center_idx_list, batch_size, replace=True)

        if self.model_type == 'stitch':
            indices = torch.tensor(idx_np, dtype=torch.long, device=self.device)
            return Dict2Obj({
                'x': self.x_cpu[indices.cpu()].to(self.device),
                'pos': self.pos_tensor[indices],
                'slice_name': 'Local_Patch',
                'batch_size': batch_size
            })
        else:
            center_indices = torch.tensor(idx_np, dtype=torch.long, device=self.device)
            candidate_neighbors = self._gather_neighbors(self.pos_np[idx_np])
            return self._pack_batch(center_indices, candidate_neighbors, 'Local_Patch')

    def _global_strategy(self, batch_size):
        n_centers = min(batch_size, self.N_total)
        center_idx_np = np.random.choice(self.N_total, size=n_centers, replace=False)

        if self.model_type == 'stitch':
            indices = torch.tensor(center_idx_np, dtype=torch.long, device=self.device)
            return Dict2Obj({
                'x': self.x_cpu[indices.cpu()].to(self.device),
                'pos': self.pos_tensor[indices],
                'slice_name': 'Global',
                'batch_size': n_centers
            })
        else:
            center_indices = torch.tensor(center_idx_np, dtype=torch.long, device=self.device)
            candidate_neighbors = self._gather_neighbors(self.pos_np[center_idx_np])
            return self._pack_batch(center_indices, candidate_neighbors, 'Global')

    def get_batch(self, batch_size=1000, mode='local'):
        if mode.lower() == 'local':
            return self._local_patch_strategy(batch_size)
        else:
            return self._global_strategy(batch_size)

    def get_local_batch(self, batch_size=1000):
        return self._local_patch_strategy(batch_size)

    def get_global_batch(self):
        return self._global_strategy(self.global_batch_size)





class RealTimeHybridSampler:
    def __init__(self, adata, device,
                 gene_key='GAT_latent',
                 spatial_key='spatial',  # 注意：务必确认这里是 3d_align_spatial 还是 spatial
                 slice_key='slices',
                 radius=10.0):

        self.device = device
        self.radius = radius
        self.slice_key = slice_key

        print(f"[HybridSampler] Initializing on {device}...")

        # 1. 坐标 (GPU)
        if spatial_key in adata.obsm:
            self.pos_tensor = torch.tensor(adata.obsm[spatial_key], dtype=torch.float32).to(device)
            self.pos_np = adata.obsm[spatial_key]
        else:
            raise ValueError(f"Spatial key {spatial_key} not found!")

        # 2. 特征 (CPU)
        if sp.issparse(adata.X) and gene_key is None:
            feat = adata.X.toarray()
        else:
            feat = adata.obsm[gene_key] if gene_key else adata.X
            if sp.issparse(feat): feat = feat.toarray()
        self.x_cpu = torch.tensor(feat, dtype=torch.float32)

        # 3. 切片索引
        unique_slices = adata.obs[slice_key].unique()
        try:
            # 尝试自然排序
            sorted_slices = sorted(unique_slices, key=lambda x: int(str(x).split('.')[-1]) if '.' in str(x) else x)
        except:
            sorted_slices = sorted(list(unique_slices))

        self.sorted_slice_names = sorted_slices
        self.slice_indices = {}
        for name in sorted_slices:
            idx = np.where(adata.obs[slice_key] == name)[0]
            self.slice_indices[name] = torch.tensor(idx, dtype=torch.long).to(device)

        # 4. KDTree (CPU) - 用于全局采样
        print("[Sampler] Building global KDTree...")
        self.tree = cKDTree(self.pos_np)
        print("[Sampler] Ready.")

    def _pack_strict_batch(self, center_indices, candidate_indices, slice_name):
        """
        严格打包：[Centers (Variable), Aux (Condition)]
        """
        # 1. 确保互斥：Aux = Candidate - Centers
        # 使用 mask 剔除 center
        # 注意：这里我们假设 candidate_indices 已经包含了 center_indices (如果是局部采样)
        # 或者我们直接求差集

        # 将 tensor 转为 unique 以进行集合操作
        center_indices = torch.unique(center_indices)
        candidate_indices = torch.unique(candidate_indices)

        # 找出 Aux (在 Candidates 里但不是 Center 的点)
        is_center_mask = torch.isin(candidate_indices, center_indices)
        aux_indices = candidate_indices[~is_center_mask]

        # 1. 拼接全量点集 (Source / 发送者)
        # 结构: [Centers, Aux]
        final_global_indices = torch.cat([center_indices, aux_indices])
        num_centers = len(center_indices)

        # 拉取数据
        batch_x = self.x_cpu[final_global_indices.cpu()].to(self.device)  # Source Features
        batch_pos = self.pos_tensor[final_global_indices]  # Source Coords (x)

        # 2. 定义目标点集 (Target / 接收者)
        # 我们只想更新 Center，所以 Target 只是前 num_centers 个点
        target_pos = batch_pos[:num_centers]  # Target Coords (y)

        # 3. 构图 (关键修正)
        # radius(x, y, r) 的含义是：在 x (Source) 中寻找 y (Target) 的邻居
        # 返回值 row, col = [Target索引, Source索引] (注意顺序!)

        from torch_cluster import radius

        row, col = radius(x=batch_pos, y=target_pos, r=self.radius, max_num_neighbors=100)

        # 4. 构建 PyG 标准 edge_index [Source, Target]
        # PyG 默认 flow 是 source_to_target (j -> i)
        # 所以我们需要 stack([Source, Target]) = stack([col, row])

        edge_index = torch.stack([col, row], dim=0)

        return {
            'x': batch_x,
            'pos': batch_pos,
            'edge_index': edge_index,
            'mapping': torch.arange(num_centers, device=self.device),
            'num_centers': num_centers,
            'slice_name': slice_name
        }

    def get_batch(self, batch_size=1000, mode='local'):
        """
        统一接口，支持 local (切片) 和 global (全局) 模式
        """
        if mode == 'local':
            # --- Local Slice Logic ---
            sid = np.random.randint(0, len(self.sorted_slice_names))
            s_name = self.sorted_slice_names[sid]

            # Center: Current Slice
            idx_curr = self.slice_indices[s_name]
            if len(idx_curr) < batch_size:
                center_local = torch.randint(0, len(idx_curr), (batch_size,), device=self.device)
            else:
                center_local = torch.randperm(len(idx_curr), device=self.device)[:batch_size]
            center_indices = idx_curr[center_local]

            # Candidates: S-1, S, S+1
            candidate_list = [idx_curr]
            if sid > 0: candidate_list.append(self.slice_indices[self.sorted_slice_names[sid - 1]])
            if sid < len(self.sorted_slice_names) - 1: candidate_list.append(
                self.slice_indices[self.sorted_slice_names[sid + 1]])
            candidate_indices = torch.cat(candidate_list)

            return self._pack_strict_batch(center_indices, candidate_indices, s_name)

        else:
            # --- Global Logic ---
            N_total = len(self.pos_np)
            center_idx_np = np.random.choice(N_total, batch_size, replace=False)
            center_indices = torch.tensor(center_idx_np, dtype=torch.long, device=self.device)

            # KDTree Query Aux
            center_pos_np = self.pos_np[center_idx_np]
            neighbors_list = self.tree.query_ball_point(center_pos_np, r=self.radius)

            all_nbrs = []
            for nbrs in neighbors_list: all_nbrs.extend(nbrs)

            if len(all_nbrs) == 0:
                candidate_indices = torch.tensor([], dtype=torch.long, device=self.device)
            else:
                candidate_indices = torch.tensor(np.unique(all_nbrs), dtype=torch.long, device=self.device)

            return self._pack_strict_batch(center_indices, candidate_indices, "Global")
