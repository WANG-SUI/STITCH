"""Data loading, graph construction, and sampling utilities."""

from importlib import import_module

__all__ = [
    "save_repair_results",
    "select_repair_cells",
    "prepare_fields",
    "merge_completed_datasets",
    "preprocess_expression",
    "preprocess_datasets",
    "inspect_datasets",
    "target_cell_counts",
    "save_last_slice",
    "save_interval",
    "interval_configs",
    "read_coordinates",
    "prepare_subset",
    "Annotator",
    "annotate_slices",
    "read_data",
    "select_training_data",
    "select_boundaries",
    "select_references",
    "assemble_slices",
    "save_data",
    "save_coordinates",
    "save_results",
    "build_spatial_graph",
    "anndata_to_pyg",
    "get_neighboring_slice_names",
    "encode_reference_slice",
    "PointSampler",
    "FixedLabelRatioPointSampler",
    "SpatialSubgraphSampler",
    "GraphBatchStream",
    "NeighborhoodSampler",
]

_LAZY_IMPORTS = {
    "save_repair_results": (".io", "save_repair_results"),
    "select_repair_cells": (".io", "select_repair_cells"),
    "prepare_fields": (".io", "prepare_fields"),
    "merge_completed_datasets": (".preprocessing", "merge_completed_datasets"),
    "preprocess_expression": (".preprocessing", "preprocess_expression"),
    "preprocess_datasets": (".preprocessing", "preprocess_datasets"),
    "inspect_datasets": (".preprocessing", "inspect_datasets"),
    "target_cell_counts": (".io", "target_cell_counts"),
    "save_last_slice": (".io", "save_last_slice"),
    "save_interval": (".io", "save_interval"),
    "interval_configs": (".io", "interval_configs"),
    "read_coordinates": (".io", "read_coordinates"),
    "prepare_subset": (".io", "prepare_subset"),
    "Annotator": (".annotation", "Annotator"),
    "annotate_slices": (".annotation", "annotate_slices"),
    "read_data": (".io", "read_data"),
    "select_training_data": (".io", "select_training_data"),
    "select_boundaries": (".io", "select_boundaries"),
    "select_references": (".io", "select_references"),
    "assemble_slices": (".io", "assemble_slices"),
    "save_data": (".io", "save_data"),
    "save_coordinates": (".io", "save_coordinates"),
    "save_results": (".io", "save_results"),
    "build_spatial_graph": (".graph", "build_spatial_graph"),
    "anndata_to_pyg": (".graph", "anndata_to_pyg"),
    "get_neighboring_slice_names": (".graph", "get_neighboring_slice_names"),
    "encode_reference_slice": (".graph", "encode_reference_slice"),
    "PointSampler": (".samplers", "PointSampler"),
    "FixedLabelRatioPointSampler": (".samplers", "FixedLabelRatioPointSampler"),
    "SpatialSubgraphSampler": (".samplers", "SpatialSubgraphSampler"),
    "GraphBatchStream": (".samplers", "GraphBatchStream"),
    "NeighborhoodSampler": (".samplers", "NeighborhoodSampler"),
}



def __getattr__(name: str):
    if name not in _LAZY_IMPORTS:
        raise AttributeError(name)
    module_name, attr_name = _LAZY_IMPORTS[name]
    module = import_module(module_name, __name__)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value
