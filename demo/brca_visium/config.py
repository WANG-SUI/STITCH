"""BRCA values for the shared reconstruction template. Edit CONFIG below."""

from pathlib import Path

from stitch_core.configs.experiment import (
    AnnotationConfig, StructureFlowConfig, DataConfig, ExperimentConfig,
    GeneFlowConfig, OutputConfig, AutoencoderConfig, RuntimeConfig, SliceTask,
)
from stitch_core.configs.autoencoder import AutoencoderLossWeights, AutoencoderTrainingConfig


CONFIG = ExperimentConfig(
    runtime=RuntimeConfig(work_root=Path("."), device="cuda", seed=None),
    data=DataConfig(
        path=Path("BRCA_data/BRCA_Top1500_SVGs.h5ad"),
        spatial_key="3d_spatial_scaled", slice_key="slices",
        label_key="Celltype", latent_key="latent",
    ),
    task=SliceTask(
        source="0.0", target="39.52", heldout=("19.76",),
        evaluation_slices={0.5: "19.76"},
        times=tuple(round(index * 0.1, 1) for index in range(1, 10)),
    ),
    autoencoder=AutoencoderConfig(
        graph_radius=7.0,
        training=AutoencoderTrainingConfig(
            input_dim=1500, hidden_dims=[256, 256], decoder_hidden_dims=[256, 256],
            latent_dim=48, num_heads=4, conv_spatial_input_dim=4,
            dropout=0.1, lr=8e-4, weight_decay=1e-5, max_epochs=1000,
            loss_weights=AutoencoderLossWeights(mse=1.0, cosine=0.1),
        ),
    ),
    structure_flow=StructureFlowConfig(
        dimensions=2, matching="xy_fgw", num_frequencies=6,
        method="flow", postprocess="time_weighted", coupling_method="sample",
        fgw_alpha=0.6, epochs=4000, batch_size=1024, lr=1e-3, ode_steps=50,
    ),
    gene_flow=GeneFlowConfig(
        epochs=1000, batch_size=2000, lr=3e-4, model_dim=256, num_blocks=4,
        global_sample_prob=0.1, steps_per_epoch=9, updates_per_batch=1,
        num_samples=3, ode_steps=100,
    ),
    annotation=AnnotationConfig(min_samples_leaf=6),
    outputs=OutputConfig(
        encoded_data=Path("BRCA_data/brca_saga_data.h5ad"),
        autoencoder_checkpoint=Path("BRCA_trained_models/BRCA_saga.pth"),
        gene_checkpoint=Path("BRCA_trained_models/LOO_stitch_flow/gene_velocity_stitch.pth"),
        coordinate_dir=Path("virtual_coords"),
        generated_dir=Path("BRCA_trained_models/LOO_stitch_flow"),
        structure_checkpoint=Path("BRCA_trained_models/structure_flow.pth"),
        time_digits=1, slice_name_template="S1.{index}", slice_index_scale=10,
    ),
)
