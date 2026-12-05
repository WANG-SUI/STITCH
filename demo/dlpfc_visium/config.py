"""DLPFC values for the shared reconstruction template. Edit CONFIG below."""

from pathlib import Path

from stitch_core.configs.experiment import (
    AnnotationConfig, StructureFlowConfig, DataConfig, ExperimentConfig,
    GeneFlowConfig, OutputConfig, AutoencoderConfig, RuntimeConfig, SliceTask,
)
from stitch_core.configs.autoencoder import AutoencoderLossWeights, AutoencoderTrainingConfig


WORK_ROOT = Path(__file__).resolve().parents[2]
RUN_ROOT = Path("output/demo_runs_20261203") / "dlpfc_classification05"

CONFIG = ExperimentConfig(
    runtime=RuntimeConfig(work_root=WORK_ROOT, device="cuda", seed=42),
    data=DataConfig(
        path=Path("data/dlpfc/DLPFC_4slices_Top1500_SVGs.h5ad"),
        spatial_key="3d_spatial_scaled", slice_key="slices_id",
        label_key="Cluster", latent_key="latent",
    ),
    task=SliceTask(
        source="slice1", target="slice2", heldout=(),
        times=tuple(round(index / 30, 3) for index in range(1, 30)),
    ),
    autoencoder=AutoencoderConfig(
        graph_radius=7.0,
        training=AutoencoderTrainingConfig(
            input_dim=1500, hidden_dims=[256, 256], decoder_hidden_dims=[256, 256],
            latent_dim=48, num_heads=4, conv_spatial_input_dim=4,
            dropout=0.1, lr=8e-4, weight_decay=1e-5, max_epochs=1000,
            label_key="Cluster",
            loss_weights=AutoencoderLossWeights(mse=1.0, cosine=0.05, classification=0.5),
        ),
    ),
    structure_flow=StructureFlowConfig(
        dimensions=2, matching="xy_fgw", num_frequencies=6,
        method="flow", postprocess="topology", coupling_method="sample",
        fgw_alpha=0.6, epochs=4000, batch_size=1024, lr=1e-3, ode_steps=50,
        grid_distance_threshold_ratio=0.65, grid_min_neighbors=3,
    ),
    gene_flow=GeneFlowConfig(
        epochs=1000, batch_size=4000, lr=5e-4, model_dim=256, num_blocks=4,
        global_sample_prob=0.1, steps_per_epoch=4, updates_per_batch=1,
        num_samples=3, ode_steps=100,
    ),
    annotation=AnnotationConfig(min_samples_leaf=4),
    outputs=OutputConfig(
        encoded_data=Path("DLPFC_DATA/DLPFC_saga_data.h5ad"),
        autoencoder_checkpoint=Path("DLPFC_trained_models/DLPFC_saga.pth"),
        gene_checkpoint=Path("DLPFC_trained_models/LOO_stitch_flow/gene_velocity_stitch.pth"),
        coordinate_dir=Path("virtual_coords"),
        generated_dir=Path("DLPFC_trained_models/LOO_stitch_flow"),
        structure_checkpoint=Path("DLPFC_trained_models/structure_flow.pth"),
        time_digits=3, slice_name_template="S1.{index:03d}", slice_index_scale=1000,
    ),
)

CONFIG.outputs.encoded_data = RUN_ROOT / "encoded.h5ad"
CONFIG.outputs.autoencoder_checkpoint = RUN_ROOT / "autoencoder.pth"
CONFIG.outputs.structure_checkpoint = RUN_ROOT / "structure_flow.pth"
CONFIG.outputs.gene_checkpoint = RUN_ROOT / "gene_flow.pth"
CONFIG.outputs.coordinate_dir = RUN_ROOT / "coordinates"
CONFIG.outputs.generated_dir = RUN_ROOT / "generated"
