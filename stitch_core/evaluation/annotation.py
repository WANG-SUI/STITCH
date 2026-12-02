"""Annotation diagnostics at known real coordinates, separate from reconstruction."""
import json
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from stitch_core.plotting import plot_annotation_slices


def evaluate_at_real_coordinates(truth, gene_flow, autoencoder, annotator, config):
    """Generate features at held-out real positions and evaluate fitted label models.

    The classifier-on-real-expression baseline measures classifier quality. Neither
    stage measures geometric reconstruction: coordinates here come from the truth.
    """
    rows = []
    folder = config.resolve(config.outputs.evaluation_dir) if config.outputs.evaluation_dir is not None else None
    if folder is not None:
        folder.mkdir(parents=True, exist_ok=True)
    for name in config.evaluation.annotation_slices:
        real = truth[truth.obs[config.data.slice_key].astype(str) == name].copy()
        if not real.n_obs:
            rows.append(dict(slice=name, stage="generated_at_real_coordinates", status="missing"))
            continue
        features = gene_flow.infer(real.obsm[config.data.spatial_key])
        generated = autoencoder.decode(features) if gene_flow.feature_key is not None else features
        raw = real.X.toarray() if sp.issparse(real.X) else np.asarray(real.X)
        for key, classifier in annotator.classifiers.items():
            if config.annotation.representation != "expression":
                raise ValueError("Real-coordinate annotation diagnostics require expression-space classifiers.")
            actual = real.obs[key].astype(str).to_numpy()
            for stage, values in (("classifier_on_real_expression", raw),
                                  ("generated_at_real_coordinates", generated)):
                predicted = classifier.predict(values)
                labels = sorted(set(actual) | set(predicted))
                rows.append(dict(slice=name, label=key, stage=stage, status="ok", n_cells=real.n_obs,
                                 accuracy=accuracy_score(actual, predicted),
                                 macro_f1=f1_score(actual, predicted, average="macro", zero_division=0),
                                 weighted_f1=f1_score(actual, predicted, average="weighted", zero_division=0)))
                if folder is not None:
                    stem = name if key == config.data.label_key and stage == "generated_at_real_coordinates" else f"{name}_{key}_{stage}"
                    report = classification_report(actual, predicted, labels=labels, output_dict=True, zero_division=0)
                    (folder / f"{stem}_classification_report.json").write_text(json.dumps(report, indent=2))
                    pd.DataFrame(confusion_matrix(actual, predicted, labels=labels), index=labels, columns=labels).to_csv(
                        folder / f"{stem}_confusion_matrix.csv")
                    proportions = pd.DataFrame({"true": pd.Series(actual).value_counts(normalize=True),
                                                "predicted": pd.Series(predicted).value_counts(normalize=True)}).fillna(0)
                    proportions.to_csv(folder / f"{stem}_annotation_proportions.csv")
                if key == config.data.label_key and stage == "generated_at_real_coordinates" and folder is not None:
                    real.obs[f"pred_{key}"] = predicted
                    plot_annotation_slices(real, config, [name], folder / f"{name}_true_annotation.png", f"{name}: true")
                    plot_annotation_slices(real, config, [name], folder / f"{name}_pred_annotation.png",
                                           f"{name}: generated at real coordinates", label_key=f"pred_{key}")
    result = pd.DataFrame(rows)
    if folder is not None:
        result.to_csv(folder / "holdout_validation_summary.csv", index=False)
    return result
