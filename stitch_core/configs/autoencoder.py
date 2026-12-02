"""Lightweight SAGA training configuration and ablation loss weights."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class AutoencoderLossWeights:
    mse: float = 1.0
    cosine: float = 0.0
    manifold: float = 0.0
    latent_l2: float = 0.0
    classification: float = 0.0


@dataclass
class AutoencoderTrainingConfig:
    input_dim: int
    hidden_dims: list[int]
    latent_dim: int
    conv_spatial_input_dim: int = 4
    distance_decay_inter_init: float = 0.5
    decoder_hidden_dims: list[int] | None = None
    num_heads: int = 4
    dropout: float = 0.1
    use_spatial_gat: bool = True
    lr: float = 8e-4
    weight_decay: float = 1e-5
    max_epochs: int = 1000
    loss_weights: AutoencoderLossWeights = field(default_factory=lambda: AutoencoderLossWeights(mse=1.0, cosine=0.1))
    num_classes: int | None = None
    label_key: str | None = None
    spatial_key: str = "3d_align_spatial"
    slice_key: str = "slices"
    latent_key: str = "GAT_latent"
    adj_key_candidates: tuple[str, ...] = ("spatial_connectivities", "connectivities")
