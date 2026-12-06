"""Evaluation metrics and report helpers."""

from importlib import import_module

__all__ = [
    "evaluate_gap",
    "evaluate_at_real_coordinates",
    "compare_slice_annotations",
    "evaluate_slices",
    "evaluate_latent",
    "evaluate_prediction_general",
    "calculate_moran_metrics",
]

_LAZY_IMPORTS = {
    "evaluate_gap": (".reconstruction", "evaluate_gap"),
    "evaluate_at_real_coordinates": (".annotation", "evaluate_at_real_coordinates"),
    "compare_slice_annotations": (".comparison", "compare_slice_annotations"),
    "evaluate_slices": (".reconstruction", "evaluate_slices"),
    "evaluate_latent": (".metrics", "evaluate_latent"),
    "evaluate_prediction_general": (".metrics", "evaluate_prediction_general"),
    "calculate_moran_metrics": (".metrics", "calculate_moran_metrics"),
}


def __getattr__(name: str):
    if name not in _LAZY_IMPORTS:
        raise AttributeError(name)
    module_name, attr_name = _LAZY_IMPORTS[name]
    module = import_module(module_name, __name__)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value
