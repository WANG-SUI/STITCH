"""Optional raw-input preparation; model configurations use ExperimentConfig."""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class DatasetInput:
    name: str
    path: str | Path
    expression_state: str = "unknown"  # "raw", "normalized", "log1p", or "unknown"
    output_prefix: str | None = None
    notes: str = ""

    @property
    def prefix(self) -> str:
        return self.output_prefix or self.name


@dataclass
class PreprocessingConfig:
    normalization: bool = True
    log1p: bool = True
    # Priority genes are kept only if they pass the same expression and
    # ranking-candidate filters as the training genes. If no priority genes are
    # provided, preprocessing falls back to reliable top-ranked gene selection.
    gene_ranking_method: str = "hvg"  # "hvg" or "svg"
    priority_genes: list[str] = field(default_factory=list)
    priority_gene_file: str | None = None
    target_gene_count: int = 1000
    candidate_gene_count: int = 10000
    min_cells_per_timepoint: int = 10
    priority_policy: str = "keep_if_in_candidate_pool"
    svg_n_neighbors: int = 6
    svg_coord_type: str = "generic"
    svg_chunk_size: int = 512
    gene_selection_group_key: str | None = None
    gene_selection_groups: list[str] = field(default_factory=list)
    batch_key: str = "Batch"
    fallback_batch_from_uns: bool = True
    min_genes: int = 100
    min_cells: int = 3
    preprocess_batch_key: str = "_preprocess_batch"
    output_dir: Path = Path("outputs/preprocessed")
    combined_output_name: str = "adata_preprocessed_all.h5ad"
    combined_dataset_key: str = "_dataset"
    require_known_expression_state: bool = True
    require_consistent_expression_state: bool = True
    datasets: list[DatasetInput] = field(default_factory=list)
    run_qc: bool = False
    run_preprocessing: bool = False
    qc_dir: Path = Path("outputs/qc")
    sparse_slice_fraction_of_median: float = 0.35
    sparse_slice_min_cells: int | None = None
    large_z_gap_factor: float = 1.8
    drop_obsm: tuple[str, ...] = ()
    drop_layers: tuple[str, ...] = ("counts_X",)
