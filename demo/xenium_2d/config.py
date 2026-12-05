"""Xenium 2D repair values for the shared experiment configuration."""
from pathlib import Path
from stitch_core.configs.experiment import (
    AnnotationConfig, DataConfig, ExperimentConfig, GeneFlowConfig, OutputConfig, RuntimeConfig,
)
from stitch_core.configs.repair import DensityRepairConfig, RepairTask


WORK_ROOT = Path(__file__).resolve().parents[2]
RUN_ROOT = Path("output/demo_runs_20261202/xenium")

def make_config():
    config = ExperimentConfig(
        runtime=RuntimeConfig(work_root=WORK_ROOT, device="cuda", seed=42),
        data=DataConfig(path=RUN_ROOT / "rasterized.h5ad", source_path=Path("data/xenium/prepared.h5ad"), spatial_key="spatial",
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
        annotation=AnnotationConfig(enabled=True, representation="expression",
                                    n_estimators=100, max_depth=20, min_samples_leaf=1),
        outputs=OutputConfig(
            gene_checkpoint=Path("2D_STITCH_Results/model_stitch_best.pth"),
            generated_dir=Path("2D_STITCH_Results"),
            generated_data=Path("2D_STITCH_Results/xenium_2d_stitch_generated.h5ad")),
    )
    config.outputs.gene_checkpoint = RUN_ROOT / "gene_flow.pth"
    config.outputs.generated_dir = Path("output/demo_runs_20261203/xenium_rf100")
    config.outputs.generated_data = config.outputs.generated_dir / "generated.h5ad"
    config.outputs.completed_data = config.outputs.generated_dir / "completed.h5ad"
    config.repair.model_path = Path("checkpoints/xenium/density_model/repair_model.pth")
    config.repair.image_dir = RUN_ROOT / "density_inputs"
    config.repair.training_dir = RUN_ROOT / "density_training"
    config.repair.filled_image = RUN_ROOT / "filled_density.png"
    config.repair.restored_data = RUN_ROOT / "restored.h5ad"
    config.repair.coordinate_seed = 42
    return config


CONFIG = make_config()
