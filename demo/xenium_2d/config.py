"""Xenium 2D repair values for the shared experiment configuration."""
from pathlib import Path
from stitch_core.configs.experiment import (
    AnnotationConfig, DataConfig, ExperimentConfig, GeneFlowConfig, OutputConfig, RuntimeConfig,
)
from stitch_core.configs.repair import DensityRepairConfig, RepairTask


def make_config():
    return ExperimentConfig(
        runtime=RuntimeConfig(work_root=Path("."), device="cuda"),
        data=DataConfig(path=Path("Xenium_Mouse_Brain_Rasterized.h5ad"), spatial_key="spatial",
                        slice_key="slices", label_key="cell_type_GT", latent_key="GAT_latent"),
        task=RepairTask(),
        autoencoder=None,
        structure_flow=None,
        repair=DensityRepairConfig(),
        gene_flow=GeneFlowConfig(
            mode="stitch", representation="expression", standardize_latent=False,
            epochs=1000, batch_size=1200, steps_per_epoch=25, updates_per_batch=1,
            global_sample_prob=1., lr=1e-3, lr_schedule="cosine", weight_decay=1e-5,
            model_dim=256, num_blocks=4, dropout=.1, num_samples=3, ode_steps=100),
        annotation=AnnotationConfig(enabled=False),
        outputs=OutputConfig(
            gene_checkpoint=Path("2D_STITCH_Results/model_stitch_best.pth"),
            generated_dir=Path("2D_STITCH_Results"),
            generated_data=Path("2D_STITCH_Results/xenium_2d_stitch_generated.h5ad")),
    )


CONFIG = make_config()
