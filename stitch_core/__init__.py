"""STITCH: autoencoding, coordinate reconstruction and gene generation.

Import as ``import stitch_core as stitch``. Heavy components load on demand.
STITCH is the point-wise gene model; STITCH-n adds neighborhood conditioning.
"""
from importlib import import_module

__version__ = "0.0.2"

_PUBLIC_API = {
    "resolve_palette": (".plotting", "resolve_palette"),
    "compute_latent_umap": (".plotting", "compute_latent_umap"),
    "evaluate_gap": (".evaluation.reconstruction", "evaluate_gap"),
    "plot_gap_metrics": (".plotting", "plot_gap_metrics"),
    "plot_latent_umap": (".plotting", "plot_latent_umap"),
    "plot_atlas_sections": (".plotting", "plot_atlas_sections"),
    "plot_spatial_panels": (".plotting", "plot_spatial_panels"),
    "load_atlas_coordinates": (".plotting", "load_atlas_coordinates"),
    "plot_atlas_overview": (".plotting", "plot_atlas_overview"),
    "plot_digital_sections": (".plotting", "plot_digital_sections"),
    "save_repair_results": (".data.io", "save_repair_results"),
    "select_repair_cells": (".data.io", "select_repair_cells"),
    "DensityRepair": (".density_repair", "DensityRepair"),
    "plot_repair": (".plotting", "plot_repair"),
    "compare_slice_annotations": (".evaluation.comparison", "compare_slice_annotations"),
    "prepare_fields": (".data.io", "prepare_fields"),
    "merge_completed_datasets": (".data.preprocessing", "merge_completed_datasets"),
    "evaluate_at_real_coordinates": (".evaluation.annotation", "evaluate_at_real_coordinates"),
    "preprocess_expression": (".data.preprocessing", "preprocess_expression"),
    "preprocess_datasets": (".data.preprocessing", "preprocess_datasets"),
    "inspect_datasets": (".data.preprocessing", "inspect_datasets"),
    "target_cell_counts": (".data.io", "target_cell_counts"),
    "save_last_slice": (".data.io", "save_last_slice"),
    "save_interval": (".data.io", "save_interval"),
    "interval_configs": (".data.io", "interval_configs"),
    "read_coordinates": (".data.io", "read_coordinates"),
    "prepare_subset": (".data.io", "prepare_subset"),
    "Annotator": (".data.annotation", "Annotator"),
    "Autoencoder": (".autoencoder", "Autoencoder"),
    "StructureFlow": (".structure_flow", "StructureFlow"),
    "SliceMatching": (".structure_flow", "SliceMatching"),
    "GeneFlow": (".gene_flow", "GeneFlow"),
    "set_seed": (".utils.seed", "set_seed"),
    "read_data": (".data.io", "read_data"),
    "select_training_data": (".data.io", "select_training_data"),
    "select_boundaries": (".data.io", "select_boundaries"),
    "select_references": (".data.io", "select_references"),
    "assemble_slices": (".data.io", "assemble_slices"),
    "annotate_slices": (".data.annotation", "annotate_slices"),
    "save_data": (".data.io", "save_data"),
    "save_coordinates": (".data.io", "save_coordinates"),
    "save_results": (".data.io", "save_results"),
    "evaluate_slices": (".evaluation.reconstruction", "evaluate_slices"),
    "plot_slices": (".plotting", "plot_slices"),
}
__all__ = list(_PUBLIC_API)


def __getattr__(name):
    if name not in _PUBLIC_API:
        raise AttributeError(name)
    module_name, attr_name = _PUBLIC_API[name]
    value = getattr(import_module(module_name, __name__), attr_name)
    globals()[name] = value
    return value
