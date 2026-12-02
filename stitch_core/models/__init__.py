"""Neural networks for SAGA, STITCH, STITCH-n and structure fields."""
from importlib import import_module

__all__ = [
    "SAGA",
    "CoordAwareGATConv",
    "SpatialAwareGATConv",
    "SpatialStructureNetwork",
    "PlanarStructureNetwork",
    "StitchGeneFlow",
    "StitchGeneFlowWrapper",
    "StitchNGeneFlow",
    "StitchNGeneFlowWrapper",
]

_LAZY_IMPORTS = {
    "SAGA": (".saga", "SAGA"),
    "CoordAwareGATConv": (".gat_layers", "CoordAwareGATConv"),
    "SpatialAwareGATConv": (".gat_layers", "SpatialAwareGATConv"),
    "SpatialStructureNetwork": (".bidirectional_structure_flow", "SpatialStructureNetwork"),
    "PlanarStructureNetwork": (".bidirectional_structure_flow", "PlanarStructureNetwork"),
    "StitchGeneFlow": (".stitch", "StitchGeneFlow"),
    "StitchGeneFlowWrapper": (".stitch", "StitchGeneFlowWrapper"),
    "StitchNGeneFlow": (".stitchn", "StitchNGeneFlow"),
    "StitchNGeneFlowWrapper": (".stitchn", "StitchNGeneFlowWrapper"),
}


def __getattr__(name):
    if name not in _LAZY_IMPORTS:
        raise AttributeError(name)
    module_name, attribute = _LAZY_IMPORTS[name]
    value = getattr(import_module(module_name, __name__), attribute)
    globals()[name] = value
    return value
