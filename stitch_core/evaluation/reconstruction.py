"""Expression reconstruction metrics for explicitly selected evaluation slices."""
import numpy as np
import pandas as pd
import scipy.sparse as sp


def evaluate_slices(generated, truth, config):
    """Evaluate only explicitly configured real target slices, using expression-space truth.

    The default is coordinate 1-NN alignment followed by MSE, flattened R2,
    per-gene PCC and per-cell PCC. No spatial metric or SVG ranking is recomputed.
    An empty evaluation_slices mapping returns an empty table.
    """
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.metrics import mean_squared_error, r2_score
    from scipy.stats import pearsonr
    rows = []
    for time, name in config.task.evaluation_slices.items():
        real = truth[truth.obs[config.data.slice_key].astype(str) == name]
        if real.n_obs == 0:
            raise ValueError(f"Evaluation slice {name!r} is missing.")
        prediction = generated[time]
        if list(real.var_names) != list(prediction.var_names):
            raise ValueError("Evaluation requires the same ordered gene space.")
        regressor = KNeighborsRegressor(n_neighbors=config.evaluation.n_neighbors, weights=config.evaluation.weights)
        regressor.fit(prediction.obsm[config.data.spatial_key], prediction.X)
        predicted = regressor.predict(real.obsm[config.data.spatial_key])
        actual = real.X.toarray() if sp.issparse(real.X) else np.asarray(real.X)
        genes = [pearsonr(actual[:, i], predicted[:, i])[0]
                 for i in range(actual.shape[1]) if np.std(actual[:, i]) > 0 and np.std(predicted[:, i]) > 0]
        cells = [pearsonr(actual[i], predicted[i])[0]
                 for i in range(actual.shape[0]) if np.std(actual[i]) > 0 and np.std(predicted[i]) > 0]
        rows.append(dict(time=time, slice=name, Raw_MSE=mean_squared_error(actual, predicted),
                         Raw_R2=r2_score(actual.ravel(), predicted.ravel()),
                         Gene_PCC=float(np.mean(genes)) if genes else np.nan,
                         Cell_PCC=float(np.mean(cells)) if cells else np.nan))
    return pd.DataFrame(rows, columns=["time", "slice", "Raw_MSE", "Raw_R2", "Gene_PCC", "Cell_PCC"])


def _pearson_rows(pred, truth, axis: int):
    """Return all defined correlations, without subsampling or replacing NaNs."""
    import numpy as np
    a = np.asarray(pred, dtype=np.float64)
    b = np.asarray(truth, dtype=np.float64)
    a = a - a.mean(axis=axis, keepdims=True)
    b = b - b.mean(axis=axis, keepdims=True)
    denominator = np.linalg.norm(a, axis=axis) * np.linalg.norm(b, axis=axis)
    valid = denominator > 0
    return ((a * b).sum(axis=axis)[valid] / denominator[valid]).tolist()

def evaluate_gap(adata, generated, config, gap_size, mode="STITCH"):
    """Full-gene paper metrics from fixed predictions; no fitting or model selection.

    Test expression is used only for evaluation. Cell and gene PCC both use
    all input genes in their saved expression scale.
    """
    import numpy as np
    import pandas as pd
    import scipy.sparse as sp
    from scipy.spatial import cKDTree
    from sklearn.metrics import accuracy_score, adjusted_rand_score, normalized_mutual_info_score

    def dense(x):
        return x.toarray() if sp.issparse(x) else np.asarray(x)

    raw_metrics = evaluate_slices(generated, adata, config).set_index("slice")
    rows, pcc, summaries = [], [], []
    for time, name in config.task.evaluation_slices.items():
        real = adata[adata.obs[config.data.slice_key].astype(str) == name]
        prediction = generated[time]
        actual, expression = dense(real.X), dense(prediction.X)
        xyz = np.asarray(prediction.obsm[config.data.spatial_key])
        truth_xyz = np.asarray(real.obsm[config.data.spatial_key])
        distances, index = cKDTree(xyz).query(truth_xyz)
        reverse = cKDTree(truth_xyz).query(xyz)[0]
        aligned = expression[index]
        labels = prediction.obs[config.data.label_key].astype(str).to_numpy()[index]
        truth_labels = real.obs[config.data.label_key].astype(str).to_numpy()
        row = dict(Gap_Size=gap_size, Mode=mode, Slice=name,
                   Raw_MSE=raw_metrics.loc[name, "Raw_MSE"],
                   Raw_R2=raw_metrics.loc[name, "Raw_R2"],
                   RF_Acc=accuracy_score(truth_labels, labels),
                   RF_ARI=adjusted_rand_score(truth_labels, labels),
                   RF_NMI=normalized_mutual_info_score(truth_labels, labels),
                   Chamfer_Dist=(distances.mean() + reverse.mean()) / 2,
                   Hausdorff=max(distances.max(), reverse.max()),
                   Hausdorff_95=max(np.percentile(distances, 95), np.percentile(reverse, 95)),
                   Generated_cells=prediction.n_obs, Truth_cells=real.n_obs,
                   Input_genes=adata.n_vars, Coordinate_key=config.data.spatial_key)
        spaces = {"Gene Raw": (aligned, actual)}
        for space, (pred, target) in spaces.items():
            mse = float(np.mean((np.asarray(pred, dtype=float) - target) ** 2))
            if space != "Gene Raw":
                row["Latent_MSE" if space == "Latent" else "Decode_MSE"] = mse
            for metric, axis in (("Cell PCC", 1), ("Gene PCC", 0)):
                values = _pearson_rows(pred, target, axis)
                pcc.extend(dict(Gap_Size=gap_size, Mode=mode, Slice=name,
                                Space=space, Metric=metric, Value=v) for v in values)
                summaries.append(dict(Gap_Size=gap_size, Mode=mode, Slice=name,
                    Space=space, Metric=metric, Mean=np.mean(values),
                    Q25=np.quantile(values, .25), Median=np.median(values),
                    Q75=np.quantile(values, .75), Valid=len(values)))
                if space == "Gene Raw":
                    assert np.isclose(np.mean(values), raw_metrics.loc[name,
                        "Cell_PCC" if axis == 1 else "Gene_PCC"], rtol=2e-5, atol=2e-7)
        rows.append(row)
    return {"metrics": pd.DataFrame(rows), "pcc_values": pd.DataFrame(pcc),
            "pcc_summary": pd.DataFrame(summaries)}
