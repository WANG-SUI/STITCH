"""Descriptive annotation comparison at generated coordinates."""
import pandas as pd
from stitch_core.plotting import plot_annotation_comparison


def compare_slice_annotations(generated, truth, config):
    """Compare fractions and plots; do not infer paired-cell accuracy from virtual cells."""
    tables = []
    folder = config.resolve(config.outputs.evaluation_dir) if config.outputs.evaluation_dir is not None else None
    if folder is not None:
        folder.mkdir(parents=True, exist_ok=True)
    for time, name in config.task.evaluation_slices.items():
        real = truth[truth.obs[config.data.slice_key].astype(str) == name]
        virtual = generated[time]
        for key in config.annotation.labels or (config.data.label_key,):
            table = pd.concat([
                real.obs[key].astype(str).value_counts(normalize=True).rename("real_true_fraction"),
                virtual.obs[key].astype(str).value_counts(normalize=True).rename("virtual_pred_fraction"),
            ], axis=1).fillna(0).sort_index()
            if folder is not None:
                stem = name if key == config.data.label_key else f"{name}_{key.replace('/', '_')}"
                table.to_csv(folder / f"{stem}_real_vs_virtual_annotation_distribution.csv")
                plot_annotation_comparison(real, virtual, config, key,
                    folder / f"{stem}_real_vs_virtual_annotation_side_by_side.png")
            table["slice"], table["label"] = name, key
            tables.append(table.rename_axis("annotation").reset_index())
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
