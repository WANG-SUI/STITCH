import numpy as np
import torch
import scanpy as sc
import scipy.sparse as sp
import pandas as pd
import sklearn.neighbors


def build_spatial_graph(adata, rad_cutoff=None, k_cutoff=None,
                               max_neigh=50, model='KNN', symmetrize=True, verbose=True,spatial_key ='3d_align_spatial', slice_key='slices'):
    """
    简化的空间网络构建函数 - 只构建邻接关系，不存储距离
    """
    assert (model in ['Radius', 'KNN'])
    if verbose:
        print('------Calculating spatial graph (adjacency only)...')

    # 1. 提取空间坐标
    coor = pd.DataFrame(adata.obsm[spatial_key])
    coor.index = adata.obs.index
    if coor.shape[1] == 3:
        coor.columns = ['imagerow', 'imagecol', 'imagedepth']
    else:
        coor.columns = [f'dim_{i}' for i in range(coor.shape[1])]

    # 2. 构建邻近关系
    nbrs = sklearn.neighbors.NearestNeighbors(
        n_neighbors=max_neigh + 1, algorithm='ball_tree').fit(coor)
    distances, indices = nbrs.kneighbors(coor)

    # 3. 根据模式过滤
    if model == 'KNN':
        indices = indices[:, 1:k_cutoff + 1]
        distances = distances[:, 1:k_cutoff + 1]  # 只用于radius过滤，不存储
    else:  # Radius
        indices = indices[:, 1:]
        distances = distances[:, 1:]

    # 4. 构建边列表（只保存连接关系）
    n_cells = coor.shape[0]
    cell_names = coor.index.values

    edges = []
    for i in range(indices.shape[0]):
        for j in range(indices.shape[1]):
            neighbor_idx = indices[i, j]

            # Radius模式需要距离过滤
            if model == 'Radius':
                dist = distances[i, j]
                if dist >= rad_cutoff:
                    continue

            # ✅ 只保存连接关系，不保存距离
            edges.append([i, neighbor_idx])

    # 5. 创建简化的Spatial_Net
    Spatial_Net = pd.DataFrame(edges, columns=['Cell1', 'Cell2'])

    # 6. 映射回细胞名称
    Spatial_Net['Cell1'] = cell_names[Spatial_Net['Cell1']]
    Spatial_Net['Cell2'] = cell_names[Spatial_Net['Cell2']]

    # 7. 构建稀疏邻接矩阵（不需要距离矩阵）
    cell_id_map = {name: i for i, name in enumerate(cell_names)}
    row = [cell_id_map[cell] for cell in Spatial_Net['Cell1']]
    col = [cell_id_map[cell] for cell in Spatial_Net['Cell2']]

    # ✅ 只构建连接性矩阵
    conn = sp.coo_matrix((np.ones(len(row)), (row, col)), shape=(n_cells, n_cells))

    # 对称化处理
    if symmetrize:
        conn = conn.maximum(conn.T)

    # 添加自环
    conn = conn + sp.eye(n_cells)

    # 8. 保存结果（不保存distances）
    adata.uns['Spatial_Net'] = Spatial_Net
    adata.uns['adj'] = conn
    adata.obsp['connectivities'] = conn.tocsr()
    if verbose:
        print('The graph contains %d edges, %d cells.' % (Spatial_Net.shape[0], adata.n_obs))
        print('%.4f neighbors per cell on average.' % (Spatial_Net.shape[0] / adata.n_obs))
        if slice_key in adata.obs and Spatial_Net.shape[0] > 0:
            slice_labels = adata.obs[slice_key].astype(str)
            cell1_slices = slice_labels.reindex(Spatial_Net['Cell1']).to_numpy()
            cell2_slices = slice_labels.reindex(Spatial_Net['Cell2']).to_numpy()
            cross_slice_edges = int(np.sum(cell1_slices != cell2_slices))
            cross_slice_pct = 100.0 * cross_slice_edges / Spatial_Net.shape[0]
            print(
                'Cross-slice edges: %d / %d (%.2f%%).' % (
                    cross_slice_edges,
                    Spatial_Net.shape[0],
                    cross_slice_pct,
                )
            )
        elif slice_key not in adata.obs:
            print("Cross-slice edges: skipped because obs[%r] was not found." % slice_key)


def anndata_to_pyg(adata,
                   gene_key='GAT_latent',
                   spatial_key='3d_align_spatial',
                   slice_key='slices',
                   adj_key='connectivities'):

    from torch_geometric.data import Data
    from torch_geometric.utils import remove_self_loops

    print(f"1. 从 obsp['{adj_key}'] 提取图结构...")

    # 1. 提取特征和坐标
    features = adata.X if gene_key is None else adata.obsm[gene_key]
    if sp.issparse(features):
        features = features.toarray()
    x = torch.FloatTensor(features) if not isinstance(features, torch.Tensor) else features.cpu()
    pos = torch.FloatTensor(adata.obsm[spatial_key]) if not isinstance(adata.obsm[spatial_key], torch.Tensor) else \
        adata.obsm[spatial_key].cpu()

    # 切片信息
    slice_names = adata.obs[slice_key].values
    unique_slices = np.unique(slice_names)
    slice_map = {name: i for i, name in enumerate(unique_slices)}
    slice_ids = torch.LongTensor([slice_map[name] for name in slice_names])

    # 2. 直接从稀疏矩阵转换为 edge_index
    adj = adata.obsp[adj_key].tocoo()

    # 获取 row 和 col，并强制转换为 long (int64)
    row = torch.from_numpy(adj.row).to(torch.long)
    col = torch.from_numpy(adj.col).to(torch.long)

    # ==========================================
    # ✨ 核心修改：使用转好的 row 和 col，丢弃 numpy 操作
    # ==========================================
    edge_index = torch.stack([row, col], dim=0)

    edge_index, _ = remove_self_loops(edge_index)
    data = Data(
        x=x,
        pos=pos,
        edge_index=edge_index,
        slice_ids=slice_ids
    )
    return data


def get_neighboring_slice_names(target_slice_name, all_slice_names, window_size=2):
    """
    根据目标切片，自动获取前后 window_size 个切片作为参考
    """
    # 1. 找到目标切片的索引
    # 假设 slice_names 是按空间顺序排好的（这一点至关重要！）
    # 如果 adata.obs['slices'] 不是有序的，你需要先手动定义一个有序列表

    # 这里的 all_slice_names 必须是排好序的 List
    try:
        idx = all_slice_names.index(target_slice_name)
    except ValueError:
        print(f"Error: Target slice {target_slice_name} not found in list.")
        return []

    # 2. 计算窗口范围
    start_idx = max(0, idx - window_size)
    end_idx = min(len(all_slice_names), idx + window_size + 1)  # +1 因为 python切片含头不含尾

    # 3. 提取上下文切片名称 (排除自己)
    context_slices = []
    for i in range(start_idx, end_idx):
        s_name = all_slice_names[i]
        if s_name != target_slice_name:
            context_slices.append(s_name)

    return context_slices

def encode_reference_slice(adata_full, target_slice, autoencoder_model, device
                               , window_size=1, spatial_key = 'align_spatial', slices_key = 'slices',radius = 9.0):
    """
    通用函数：基于 SAGA 模型，结合目标切片及其前后邻居，动态提取目标切片的 Latent Ground Truth。
    适用于任何切片 (S12, S10, S15 等)。
    """
    print(f"\n[SAGA] 正在动态提取 Ground Truth: {target_slice} (Window={window_size})")

    # 1. 动态确定涉及的切片列表 (邻居 + 自己)
    all_slices = sorted(list(adata_full.obs[slices_key].unique()))

    # 获取邻居 (S_prev, S_next)
    neighbor_slices = get_neighboring_slice_names(target_slice, all_slices, window_size=window_size)

    # 组合并排序 (S_prev, S_target, S_next)
    # 必须排序，以保证空间连续性
    slices_to_merge = sorted(neighbor_slices + [target_slice])

    print(f"       涉及切片上下文: {slices_to_merge}")

    # 2. 提取并拼接数据
    x_list = []
    coords_list = []
    names_list = []
    target_indices_start = 0
    target_indices_end = 0
    current_idx = 0

    for s_name in slices_to_merge:
        sub_ad = adata_full[adata_full.obs[slices_key] == s_name]

        # 提取表达矩阵 (兼容稀疏和稠密)
        x_data = sub_ad.X.toarray() if sp.issparse(sub_ad.X) else sub_ad.X

        # 记录目标切片在拼接大矩阵中的索引范围
        n_obs = sub_ad.n_obs
        if s_name == target_slice:
            target_indices_start = current_idx
            target_indices_end = current_idx + n_obs

        x_list.append(x_data)
        coords_list.append(sub_ad.obsm[spatial_key])
        names_list.append(sub_ad.obs_names)
        current_idx += n_obs

    # 堆叠
    x_all = np.vstack(x_list)
    coords_all = np.vstack(coords_list)
    names_all = np.concatenate(names_list)

    # 3. 临时构建 AnnData 用于构图
    tmp_adata = sc.AnnData(X=x_all)
    tmp_adata.obsm[spatial_key] = coords_all
    tmp_adata.obs_names = names_all

    # 4. 构建空间图 (用于 GAT 卷积)
    # 注意：这里只构建连接性，不存大矩阵，速度快
    build_spatial_graph(tmp_adata, model='Radius', rad_cutoff = radius, max_neigh=50, verbose=False,spatial_key=spatial_key)

    # 5. SAGA 推理
    x_tensor = torch.tensor(tmp_adata.X, dtype=torch.float32).to(device)
    pos_tensor = torch.tensor(tmp_adata.obsm[spatial_key], dtype=torch.float32).to(device)

    adj = tmp_adata.obsp['connectivities'].tocoo()
    edge_index = torch.tensor(np.vstack([adj.row, adj.col]), dtype=torch.long).to(device)

    with torch.no_grad():
        # SAGA 编码器需要图结构来聚合上下文信息
        latent_all = autoencoder_model.encode(x_tensor, edge_index, pos_tensor)

    # 6. 精确切分出目标切片的 Latent
    latent_target = latent_all[target_indices_start:target_indices_end].cpu().numpy()

    print(f"       提取完成，Latent Shape: {latent_target.shape}")
    return latent_target
