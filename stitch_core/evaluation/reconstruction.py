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
