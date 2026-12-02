"""Small shared utilities."""

from importlib import import_module

__all__ = [
    "PointCloudSampler",
    "DataProcessor",
    "ZScoreProcessor",
    "compute_chamfer_distance",
    "SpatialBalancedSampler",
]

_LAZY_IMPORTS = {
    "PointCloudSampler": (".geometry", "PointCloudSampler"),
    "DataProcessor": (".geometry", "DataProcessor"),
    "ZScoreProcessor": (".geometry", "ZScoreProcessor"),
    "compute_chamfer_distance": (".geometry", "compute_chamfer_distance"),
    "SpatialBalancedSampler": (".geometry", "SpatialBalancedSampler"),
}


def __getattr__(name: str):
    if name not in _LAZY_IMPORTS:
        raise AttributeError(name)
    module_name, attr_name = _LAZY_IMPORTS[name]
    module = import_module(module_name, __name__)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value
