import numpy as np
import scanpy as sc
import scipy.sparse as sp
from scipy.spatial.distance import cdist
from scipy.stats import pearsonr
from sklearn.metrics import r2_score
import ot
import matplotlib.pyplot as plt
import anndata as ad
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, accuracy_score, confusion_matrix,ConfusionMatrixDisplay
from sklearn.neighbors import NearestNeighbors,KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from collections import Counter
from sklearn.preprocessing import normalize
import pandas as pd

def evaluate_latent(
        pred_latent,  # 预测表达 (n_cells, n_genes)
        real_latent,
):
    results = {}
    gene_pearson = []

    # 1. MSE
    mse_global = np.mean((pred_latent - real_latent) ** 2)
    true_magnitude_global = np.mean(real_latent ** 2)
    rel_mse_global = mse_global / (true_magnitude_global + 1e-9)
    results['MSE'] = mse_global
    results['Rel MSE'] = rel_mse_global

    # 2. OT距离
    try:
        cost_matrix = cdist(pred_latent, real_latent)
        ot_dist = ot.emd2(ot.unif(len(pred_latent)), ot.unif(len(real_latent)), cost_matrix)
        results['OT EMD'] = ot_dist
    except Exception:
        results['OT EMD'] = np.nan

    # 3. Pearsonr
    for i in range(pred_latent.shape[1]):
        if np.std(real_latent[:, i]) > 0:
            corr = pearsonr(pred_latent[:, i], real_latent[:, i])[0]
        else:
            corr = np.nan
        gene_pearson.append(corr)
    results['Gene PCC'] = np.nanmean(gene_pearson)

    cell_pearson = []
    # 遍历每个细胞（行）
    for i in range(pred_latent.shape[0]):
        # 确保真实数据不是常数向量
        if np.std(real_latent[i, :]) > 0:
            corr = pearsonr(pred_latent[i, :], real_latent[i, :])[0]
        else:
            corr = np.nan
        cell_pearson.append(corr)

    results['Cell PCC'] = np.nanmean(cell_pearson)
    # ============================================
    r2_global = r2_score(real_latent.flatten(),pred_latent.flatten())
    results['r2_global'] = r2_global

    return results





def evaluate_prediction_general(
        pred_expression: np.ndarray,
        true_expression: np.ndarray,
):
    """
    通用的评估函数。
    不管你是 S12 还是 S10，都在外部提取好 numpy 数组传进来。
    """
    results = {}

    # 确保输入是 dense array
    if sp.issparse(true_expression): true_expression = true_expression.toarray()
    if sp.issparse(pred_expression): pred_expression = pred_expression.toarray()

    # MSE
    mse = np.mean((true_expression - pred_expression) ** 2)
    rel_mse = mse / (np.mean(true_expression ** 2) + 1e-9)
    results['MSE'] = mse
    results['Rel MSE'] = rel_mse

    # OT Distance (Optional, compute heavy)
    try:
        # 下采样计算 OT 以加快速度，或者只算子集
        if len(pred_expression) > 2000:
            idx = np.random.choice(len(pred_expression), 2000, replace=False)
            cost_matrix = cdist(pred_expression[idx], true_expression[idx])
            ot_dist = ot.emd2(ot.unif(2000), ot.unif(2000), cost_matrix)
        else:
            cost_matrix = cdist(pred_expression, true_expression)
            ot_dist = ot.emd2(ot.unif(len(pred_expression)), ot.unif(len(true_expression)), cost_matrix)
        results['OT EMD'] = ot_dist
    except Exception:
        results['OT EMD'] = np.nan

    # Gene Pearson (按列)
    gene_pearson = []
    for i in range(pred_expression.shape[1]):
        if np.std(true_expression[:, i]) > 1e-9:
            corr = pearsonr(pred_expression[:, i], true_expression[:, i])[0]
        else:
            corr = np.nan
        gene_pearson.append(corr)
    results['Gene PCC'] = np.nanmean(gene_pearson)

    # Cell Pearson (按行)
    cell_pearson = []
    for i in range(pred_expression.shape[0]):
        if np.std(true_expression[i, :]) > 1e-9:
            corr = pearsonr(pred_expression[i, :], true_expression[i, :])[0]
        else:
            corr = np.nan
        cell_pearson.append(corr)
    results['Cell PCC'] = np.nanmean(cell_pearson)


    return results


def calculate_moran_metrics(pred_data, true_data, coords, k=15):
    """
    核心计算函数：计算 Moran's I 一致性。
    Args:
        pred_data: 预测矩阵 [N_cells, N_features] (Latent 或 Gene)
        true_data: 真实矩阵 [N_cells, N_features]
        coords: 空间坐标 [N_cells, 3]
        k: KNN 邻居数
    Returns:
        pcc: Moran's I 的相关系数 (scalar)
        m_true: 真实数据的 Moran's I 列表 (list)
        m_pred: 预测数据的 Moran's I 列表 (list)
    """
    from libpysal.weights import KNN
    from esda.moran import Moran
    # 1. 格式统一化
    if sp.issparse(true_data): true_data = true_data.toarray()
    if sp.issparse(pred_data): pred_data = pred_data.toarray()

    moran_true = []
    moran_pred = []

    try:
        # 2. 构建权重 (只做一次，效率高)
        # 注意：这里我们使用 KNN，你也可以换成 DistanceBand 或 Kernel
        weights = KNN.from_array(coords, k=k)

        # 3. 遍历每一列
        for i in range(pred_data.shape[1]):
            # 方差过滤：忽略常数列，防止报错
            if np.var(true_data[:, i]) > 1e-6 and np.var(pred_data[:, i]) > 1e-6:
                try:
                    mt = Moran(true_data[:, i], weights).I
                    mp = Moran(pred_data[:, i], weights).I
                    moran_true.append(mt)
                    moran_pred.append(mp)
                except:
                    continue

        # 4. 计算 PCC
        if len(moran_true) < 2:
            return np.nan, [], []

        pcc, _ = pearsonr(moran_true, moran_pred)
        return pcc, moran_true, moran_pred

    except Exception as e:
        print(f"[Warning] Moran calculation failed: {e}")
        return np.nan, [], []




def perform_label_transfer_classic(train_adata, gen_adata, gt_labels, label_key="label"):
    """执行基于 PCA+UMAP 的 Label Transfer (Ingest)"""
    print("       [New Metric] Calculating Cell Type Consistency (Ingest)...")

    common = list(set(train_adata.var_names) & set(gen_adata.var_names))
    ref = train_adata[:, common].copy()
    query = gen_adata[:, common].copy()

    # 清理旧信息
    if 'X_umap' in ref.obsm: del ref.obsm['X_umap']
    if 'X_pca' in ref.obsm: del ref.obsm['X_pca']
    if 'umap' in ref.uns: del ref.uns['umap']

    if sp.issparse(ref.X): ref.X = ref.X.toarray()
    if sp.issparse(query.X): query.X = query.X.toarray()

    # 修复版标准流程：Reference 必须先有 UMAP
    sc.pp.pca(ref, n_comps=50)
    sc.pp.neighbors(ref, n_neighbors=10)
    sc.tl.umap(ref, min_dist=0.1)

    # Ingest 映射
    sc.tl.ingest(query, ref, obs=label_key)

    y_pred = query.obs[label_key].values
    acc = accuracy_score(gt_labels, y_pred)
    ari = adjusted_rand_score(gt_labels, y_pred)
    nmi = normalized_mutual_info_score(gt_labels, y_pred)

    print(f"       -> Accuracy: {acc:.4f} | ARI: {ari:.4f} | NMI: {nmi:.4f}")

    gen_adata.obs[f'pred_{label_key}'] = y_pred
    gen_adata.obsm['X_umap'] = query.obsm['X_umap']  # 保存映射后的坐标

    return {'Accuracy': acc, 'ARI': ari, 'NMI': nmi}

def smooth_expression(expr, coords, k=15, alpha=0.3):
    """
    expr: [N, G] 基因表达矩阵
    coords: [N, 3] 坐标
    alpha: 平滑强度 (0~1)，0.3 是经验值
    """
    # 1. 构建邻接矩阵 (归一化)
    knn = NearestNeighbors(n_neighbors=k).fit(coords)
    adj = knn.kneighbors_graph(coords, mode='connectivity')

    adj_norm = normalize(adj, norm='l1', axis=1)

    # 2. 平滑公式: X_new = (1-a)*X + a*(A@X)
    # 将当前值与邻居均值混合
    expr_smoothed = (1 - alpha) * expr + alpha * (adj_norm @ expr)
    return expr_smoothed


def evaluate_cell_type_fidelity_v2(
        adata_context,
        adata_generated,
        adata_truth,
        cell_type_col,
        save_prefix,
        spot_size=5,
        classifier_method='knn',
        latent_key='GAT_latent',
        enable_smoothing=True,  # 平滑开关
        smoothing_k=10,
        spatial_key='align_spatial'

):
    results = {}
    print(f">>> [Eval v3] Running Cell Type Classification using [{classifier_method.upper()}]...")

    # 1. 准备数据
    common_genes = adata_context.var_names.intersection(adata_generated.var_names)
    X_train = adata_context[:, common_genes].X
    y_train = adata_context.obs[cell_type_col].values
    X_gen = adata_generated[:, common_genes].X
    if hasattr(X_train, "toarray"): X_train = X_train.toarray()
    if hasattr(X_gen, "toarray"): X_gen = X_gen.toarray()

    # 2. 初始化分类器
    if classifier_method == 'knn':
        # [修改] 使用距离加权 + 余弦距离
        clf = KNeighborsClassifier(n_neighbors=15, weights='distance', metric='cosine', n_jobs=-1)
    elif classifier_method == 'rf':
        clf = RandomForestClassifier(n_estimators=100, max_depth=20, n_jobs=-1, class_weight='balanced')
    elif classifier_method == 'svm':
        linear_svc = LinearSVC(dual=False, class_weight='balanced')
        clf = CalibratedClassifierCV(linear_svc)
    else:
        raise ValueError(f"Unknown method: {classifier_method}")

    # 3. 训练与预测
    clf.fit(X_train, y_train)
    pred_labels = clf.predict(X_gen)

    # ================= [空间平滑逻辑] =================
    if enable_smoothing and spatial_key in adata_generated.obsm:
        print(f"    -> Applying Spatial Smoothing (k={smoothing_k})...")
        coords = adata_generated.obsm[spatial_key]
        nbrs = NearestNeighbors(n_neighbors=smoothing_k).fit(coords)
        indices = nbrs.kneighbors(coords, return_distance=False)

        refined_labels = []
        for i, nbr_idxs in enumerate(indices):
            neighbor_votes = [pred_labels[idx] for idx in nbr_idxs]
            vote = Counter(neighbor_votes).most_common(1)[0][0]
            refined_labels.append(vote)
        pred_labels = np.array(refined_labels)
    # ======================================================

    # [修复点]: 显式定义 pred_col 变量名
    pred_col = f'pred_{cell_type_col}_{classifier_method}'
    adata_generated.obs[pred_col] = pred_labels

    # 4. 计算指标
    if cell_type_col in adata_truth.obs.columns:
        true_labels = adata_truth.obs[cell_type_col].values
        acc = accuracy_score(true_labels, pred_labels)
        ari = adjusted_rand_score(true_labels, pred_labels)
        nmi = normalized_mutual_info_score(true_labels, pred_labels)
        results[f'{classifier_method.upper()}_Acc'] = acc
        results[f'{classifier_method.upper()}_ARI'] = ari
        results[f'{classifier_method.upper()}_NMI'] = nmi
        print(f"    -> {classifier_method.upper()} (Smooth={enable_smoothing}): Acc={acc:.4f}, ARI={ari:.4f}")

        # 5. 绘制混淆矩阵
        try:
            labels = sorted(list(set(true_labels) | set(pred_labels)))
            cm = confusion_matrix(true_labels, pred_labels, labels=labels, normalize='true')

            fig, ax = plt.subplots(figsize=(12, 12))
            disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
            disp.plot(cmap='Blues', ax=ax, xticks_rotation=90, values_format='.1f')
            plt.title(f'Confusion Matrix ({classifier_method.upper()})\nAcc: {acc:.3f}')
            plt.tight_layout()
            plt.savefig(f"{save_prefix}confusion_matrix_{classifier_method}_{cell_type_col}.png", dpi=300)
            plt.close()
        except Exception as e:
            print(f"Warning: Failed to plot confusion matrix: {e}")

    # ==========================================
    # 辅助：统一颜色板
    # ==========================================
    cats_true = adata_truth.obs[cell_type_col].unique() if cell_type_col in adata_truth.obs else []
    cats_pred = np.unique(pred_labels)
    all_cats = sorted(list(set(cats_true) | set(cats_pred)))

    if len(all_cats) <= 20:
        palette_source = sc.pl.palettes.vega_20_scanpy
    else:
        palette_source = sc.pl.palettes.godsnot_102

    color_map = {cat: palette_source[i % len(palette_source)] for i, cat in enumerate(all_cats)}

    # ==========================================
    # 2. 绘图: 比例散点图
    # ==========================================
    try:
        if cell_type_col in adata_truth.obs.columns:
            real_props = adata_truth.obs[cell_type_col].value_counts(normalize=True)
            x_label = 'Ground Truth Proportion'
        else:
            real_props = adata_context.obs[cell_type_col].value_counts(normalize=True)
            x_label = 'Context Proportion'

        gen_props = pd.Series(pred_labels).value_counts(normalize=True)
        df_props = pd.DataFrame({'Real': real_props, 'Generated': gen_props}).fillna(0)
        corr = df_props['Real'].corr(df_props['Generated'])
        results['CellType_Prop_Corr'] = corr

        plt.figure(figsize=(6, 6))
        plt.scatter(df_props['Real'], df_props['Generated'], c='blue', alpha=0.6, edgecolors='w', s=100)
        plt.plot([0, max(df_props.max()) * 1.1], [0, max(df_props.max()) * 1.1], 'r--', label='Perfect Match')
        plt.title(f'Cell Type Proportion (Corr={corr:.4f})')
        plt.xlabel(x_label)
        plt.ylabel('Generated Proportion')
        plt.tight_layout()
        plt.savefig(f"{save_prefix}cell_type_scatter_{classifier_method}_{cell_type_col}.png", dpi=300)
        plt.close()
    except Exception as e:
        print(f"Warning: Failed scatter plot: {e}")

    # ==========================================
    # 3. 绘图: 空间映射图
    # ==========================================
    try:
        # 【修复1】：提前将 spatial_key (如 3d_align_spatial) 复制给 Scanpy 需要的 'spatial'
        if spatial_key in adata_generated.obsm:
            adata_generated.obsm['spatial'] = adata_generated.obsm[spatial_key]
        if cell_type_col in adata_truth.obs.columns and spatial_key in adata_truth.obsm:
            adata_truth.obsm['spatial'] = adata_truth.obsm[spatial_key]

        if 'spatial' in adata_generated.obsm:
            fig, axs = plt.subplots(1, 2, figsize=(20, 12))

            # Ground Truth
            if cell_type_col in adata_truth.obs.columns:
                sc.pl.spatial(
                    adata_truth,
                    color=cell_type_col,
                    ax=axs[0],
                    show=False,
                    title='Ground Truth',
                    spot_size=spot_size,
                    palette=color_map
                )
            else:
                axs[0].text(0.5, 0.5, "No Ground Truth Labels", ha='center')

            # Generated
            sc.pl.spatial(
                adata_generated,
                color=pred_col,
                ax=axs[1],
                show=False,
                title=f'Generated ({classifier_method.upper()} Pred)',
                spot_size=spot_size,
                palette=color_map
            )

            plt.tight_layout()
            # 【修复2】：文件名加上 cell_type_col 变量，防止 CellType 和 Tissue 互相覆盖
            plt.savefig(f"{save_prefix}spatial_mapping_comparison_{classifier_method}_{cell_type_col}.png", dpi=300)
            plt.close()
    except Exception as e:
        print(f"Warning: Failed spatial plot: {e}")

    # ==========================================================
    # 4. 混合 UMAP 聚类图
    # ==========================================================
    def plot_joint_umap(use_latent, suffix_name):
        try:
            if cell_type_col not in adata_truth.obs.columns:
                return

            print(f"    -> Generating Joint UMAP ({suffix_name})...")

            if use_latent:
                if latent_key not in adata_truth.obsm or latent_key not in adata_generated.obsm:
                    print(f"Warning: {latent_key} not found, skipping latent UMAP.")
                    return
                X_real = adata_truth.obsm[latent_key]
                X_gen = adata_generated.obsm[latent_key]
            else:
                common_g = adata_truth.var_names.intersection(adata_generated.var_names)
                X_real = adata_truth[:, common_g].X
                X_gen = adata_generated[:, common_g].X
                if hasattr(X_real, "toarray"): X_real = X_real.toarray()
                if hasattr(X_gen, "toarray"): X_gen = X_gen.toarray()

            ad_real_temp = ad.AnnData(X=X_real)
            ad_real_temp.obs[cell_type_col] = adata_truth.obs[cell_type_col].values
            ad_real_temp.obs['Data Source'] = 'Real'
            ad_real_temp.obs['Plot_Cell_Type'] = ad_real_temp.obs[cell_type_col].astype(str)

            ad_gen_temp = ad.AnnData(X=X_gen)
            ad_gen_temp.obs['Data Source'] = 'Generated'

            # [修复点]: 在闭包函数中使用 pred_col
            if pred_col in adata_generated.obs:
                ad_gen_temp.obs['Plot_Cell_Type'] = adata_generated.obs[pred_col].astype(str)
            else:
                ad_gen_temp.obs['Plot_Cell_Type'] = 'Unknown'

            ad_concat = ad.concat([ad_real_temp, ad_gen_temp], axis=0)

            if use_latent:
                sc.pp.neighbors(ad_concat, n_neighbors=15, use_rep='X')
            else:
                sc.pp.pca(ad_concat, n_comps=min(30, ad_concat.n_vars - 1))
                sc.pp.neighbors(ad_concat, n_neighbors=15, n_pcs=30)

            sc.tl.umap(ad_concat, min_dist=0.1, spread=1.0)

            fig, axs = plt.subplots(1, 2, figsize=(18, 8))

            sc.pl.umap(
                ad_concat,
                color='Data Source',
                ax=axs[0], show=False, title=f'Source Mixing ({suffix_name})',
                palette={'Real': 'lightgray', 'Generated': 'red'}, alpha=0.7, legend_loc='right margin'
            )

            sc.pl.umap(
                ad_concat,
                color='Plot_Cell_Type',
                ax=axs[1], show=False, title=f'Cell Type Consistency ({suffix_name})',
                palette=color_map, legend_loc='right margin', frameon=False
            )

            plt.tight_layout()
            plt.savefig(f"{save_prefix}joint_umap_{suffix_name}_{cell_type_col}.png", dpi=300, bbox_inches='tight')
            plt.close()
            del ad_concat, ad_real_temp, ad_gen_temp

        except Exception as e:
            print(f"Warning: Failed UMAP plot ({suffix_name}): {e}")
            import traceback
            traceback.print_exc()

    # 执行绘图
    plot_joint_umap(use_latent=False, suffix_name="GeneSpace")
    if latent_key is not None:
        plot_joint_umap(use_latent=True, suffix_name="LatentSpace")

    return results
