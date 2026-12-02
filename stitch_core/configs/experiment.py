"""Shared configuration sections for the reconstruction notebooks."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from stitch_core.configs.autoencoder import AutoencoderTrainingConfig
from .preprocessing import PreprocessingConfig
from .repair import DensityRepairConfig, RepairTask


@dataclass
class RuntimeConfig:
    work_root: Path = Path(".")
    device: str = "cuda"
    seed: int | None = None


@dataclass
class DataConfig:
    path: Path
    spatial_key: str
    slice_key: str
    label_key: str
    latent_key: str = "latent"
    source_path: Path | None = None
    selected_slices: tuple[str, ...] = ()
    dataset_name: str | None = None
    spatial_sources: tuple[str, ...] = ()
    derive_slices_from_z: bool = False


@dataclass
class SliceTask:
    source: str
    target: str
    times: tuple[float, ...]
    heldout: tuple[str, ...] = ()
    evaluation_slices: dict[float, str] = field(default_factory=dict)
    reference_slices: tuple[str, ...] = ()
    training_slices: tuple[str, ...] = ()
    virtual_count: int = 9
    interval_counts: dict[tuple[str, str], int] | None = None
    target_cell_counts: dict[float, int] | None = None
    count_from_slices: dict[float, str] = field(default_factory=dict)


@dataclass
class AutoencoderConfig:
    training: AutoencoderTrainingConfig
    graph_radius: float = 7.0
    max_neighbors: int = 50
    trainer: str = "full"  # "full" or "subgraph"
    batch_size: int = 5000
    global_sample_prob: float = 0.3
    k_intra: int = 5
    k_inter: int = 4
    num_workers: int = 0
    inference_batch_size: int = 4096


@dataclass
class StructureFlowConfig:
    dimensions: int = 2  # XY with interpolated z; use 3 for a full XYZ field.
    normalization: str = "zscore"  # "zscore" or sklearn "standard"
    coordinate_dtype: str | None = None
    matching: str = "xy_fgw"  # "xy_fgw" or "local_fgw"
    hidden_dim: int = 256
    num_layers: int = 4
    num_frequencies: int = 6
    n_landmarks: int = 15000
    geodesic_neighbors: int = 5
    use_annotations: bool = True
    class_key: str | None = None
    subclass_key: str | None = None
    filter_pairs: bool = True
    inference_batch_size: int = 4096
    method: str = "flow"  # "flow" or "fgw_linear"
    postprocess: str = "time_weighted"  # "time_weighted", "topology", or "none"
    coupling_method: str = "sample"  # "sample" or "argmax"
    fgw_alpha: float = 0.6
    epochs: int = 4000
    batch_size: int = 1024
    lr: float = 1e-3
    ode_steps: int = 50
    grid_distance_threshold_ratio: float = 0.65
    grid_min_neighbors: int = 3
    filter_outliers: bool = False
    outlier_stage: str = "after_merge"  # or "before_merge"
    outlier_k: int = 15
    outlier_z_threshold: float = 3.5
    noise_std: float = 0.0  # Conditional-path standard deviation in normalized coordinates.


@dataclass
class GeneFlowConfig:
    mode: str = "stitch"  # "stitch" or "stitch-n"
    representation: str = "latent"  # "latent" or directly modeled "expression"
    top_k: int = 5
    context_start_time: float = 0.5
    edge_dropout: float = 0.2
    context_dropout: float = 0.1
    graph_radius: float = 9.0
    max_neighbors: int = 50
    guidance_scale: float = 1.0
    epochs: int = 1000
    batch_size: int = 2000
    lr: float = 3e-4
    model_dim: int = 256
    num_blocks: int = 4
    dropout: float = 0.1
    weight_decay: float = 1e-5
    global_sample_prob: float = 0.1
    local_query_slices: int = 0  # 0: centers only; positive: mask a local observed-slice block.
    steps_per_epoch: int = 9
    updates_per_batch: int = 1
    num_samples: int = 3
    ode_steps: int = 100
    standardize_latent: bool = True
    standardization: str = "floor"  # "floor" or "add_epsilon"
    std_epsilon: float = 1e-8
    lr_schedule: str = "cosine"  # "cosine" or "constant"
    joint_inference: bool = False
    sampler: str = "point"  # "point" or "fixed_label_ratio" for STITCH.
    sampling_label_key: str | None = None
    sampling_label_regex: str = r"^0[14]"
    sampling_label_ratio: float | None = None
    sampling_reference_slices: tuple[str, ...] = ()


@dataclass
class EvaluationConfig:
    context_slices: tuple[str, ...] = ()
    n_neighbors: int = 1
    weights: str = "distance"
    annotation_slices: tuple[str, ...] = ()


@dataclass
class AnnotationConfig:
    labels: tuple[str, ...] = ()  # Empty uses data.label_key.
    representation: str = "latent"  # or "expression"
    enabled: bool = True
    n_estimators: int = 300
    class_weight: str | None = "balanced"
    max_depth: int | None = 15
    min_samples_leaf: int = 6
    max_features: str | float | int | None = "sqrt"
    n_jobs: int = -1
    classifier: str = "rf"  # Random-forest annotation.


@dataclass
class OutputConfig:
    gene_checkpoint: Path
    generated_dir: Path
    encoded_data: Path | None = None
    autoencoder_checkpoint: Path | None = None
    coordinate_dir: Path | None = None
    structure_checkpoint: Path = Path("structure_flow.pth")
    time_digits: int = 1
    slice_name_template: str = "S1.{index}"
    slice_index_scale: int = 10
    slice_names: dict[float, str] | None = None
    completed_data: Path | None = None
    coordinate_files: dict[float, Path] | None = None
    coordinate_template: str = "generated_coords_t_{label}.npy"
    supplement_coordinate_dir: Path | None = None
    chunk_dir: Path | None = None
    supplement_chunk_dir: Path | None = None
    evaluation_dir: Path | None = None
    figure_dir: Path | None = None
    combined_completed_data: Path | None = None
    combine_datasets: bool = False
    generated_data: Path | None = None

    def time_label(self, time: float) -> str:
        return f"{time:.{self.time_digits}f}"

    def slice_name(self, time: float) -> str:
        if self.slice_names is not None:
            return self.slice_names[time]
        return self.slice_name_template.format(index=int(round(time * self.slice_index_scale)))


@dataclass
class ExperimentConfig:
    """One template; each dataset supplies values for the same sections.

    Inputs may already be normalized and gene-selected. Loading does not
    transform expression. Each notebook exposes a preprocessing callable
    in its data-loading cell for alternative input preparation.
    """

    data: DataConfig
    task: SliceTask | RepairTask
    autoencoder: AutoencoderConfig | None
    outputs: OutputConfig
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    structure_flow: StructureFlowConfig | None = field(default_factory=StructureFlowConfig)
    gene_flow: GeneFlowConfig = field(default_factory=GeneFlowConfig)
    annotation: AnnotationConfig = field(default_factory=AnnotationConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    preprocessing: PreprocessingConfig | None = None
    repair: DensityRepairConfig | None = None

    def resolve(self, path: str | Path) -> Path:
        path = Path(path)
        return path if path.is_absolute() else self.runtime.work_root / path

    def coordinate_path(self, time: float) -> Path:
        if self.outputs.coordinate_files is not None and time in self.outputs.coordinate_files:
            return self.resolve(self.outputs.coordinate_files[time])
        return self.resolve(self.outputs.coordinate_dir) / self.outputs.coordinate_template.format(
            time=time, label=self.outputs.time_label(time))
