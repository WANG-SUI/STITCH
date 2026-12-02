"""Explicit image-repair settings used with the shared experiment template."""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class RepairTask:
    mask_key: str = "hole2"
    imputed_label: str = "Imputed"
    slice_name: str = "slice_0"


@dataclass
class XeniumInputConfig:
    cell_feature_matrix: Path = Path("cell_feature_matrix.h5")
    cells: Path = Path("cells.parquet")
    clusters: Path = Path("clusters.csv")
    top_svg_count: int = 50
    min_counts: int = 10
    min_cells: int = 10
    spatial_neighbors: int = 6


@dataclass
class DensityTrainingConfig:
    enabled: bool = False
    iterations: int = 50000
    lr: float = 1e-4
    weight_decay: float = 0.
    batch_size: int = 1
    microbatch: int = -1
    ema_rate: str = "0.9999"
    log_interval: int = 10
    save_interval: int = 10000
    resume_checkpoint: Path | None = None
    schedule_sampler: str = "uniform"
    min_size: int = 25
    max_size: int = 250
    scale_factor_init: float = .75
    use_crop: bool = True
    min_valid_ratio: float = .95
    patch_alignment: int = 32
    num_workers: int = 1


@dataclass
class DensityRepairConfig:
    inputs: XeniumInputConfig = field(default_factory=XeniumInputConfig)
    training: DensityTrainingConfig = field(default_factory=DensityTrainingConfig)
    run_preparation: bool = False
    model_path: Path = Path("sin_att_model/model004000.pt")
    training_dir: Path = Path("sin_att_model")
    image_dir: Path = Path("sindiff_train_data")
    train_image_name: str = "train_input.png"
    mask_image_name: str = "sindiffusion_mask.png"
    filled_image: Path = Path("sindiffusion_filled_result.png")
    restored_data: Path = Path("Xenium_Mouse_Brain_Restored_ex.h5ad")
    spatial_scaled_2d_key: str = "spatial_scaled_2d"
    spatial_3d_key: str = "3d_align_spatial"
    hole_bounds: tuple[float, float, float, float] = (3500., 3800., 800., 2020.)
    target_max_resolution: float = 256.
    image_size: int = 256
    num_channels: int = 64
    num_res_blocks: int = 1
    num_head_channels: int = 16
    channel_mult: str = "1,2,4"
    attention_resolutions: str = "64"
    diffusion_steps: int = 1000
    noise_schedule: str = "linear"
    coordinate_seed: int | None = None
    min_expected_count: float = .15
    boundary_retention: float = .6
    erosion_size: int = 3
    jitter_fraction: float = .05
