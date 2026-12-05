"""Mouse brain values for the common experiment template."""
from pathlib import Path
from stitch_core.configs.experiment import (
    AnnotationConfig, AutoencoderConfig, DataConfig, ExperimentConfig, GeneFlowConfig,
    OutputConfig, RuntimeConfig, SliceTask, StructureFlowConfig,
)
from stitch_core.configs.autoencoder import AutoencoderLossWeights, AutoencoderTrainingConfig

WORK_ROOT = Path(__file__).resolve().parents[2]
MINI_PRETRAINED = WORK_ROOT / "checkpoints/mouse_s36_5/tutorial_checkpoint"

WIDE_INTERVALS = {
    ("Zhuang-ABCA-2.023", "Zhuang-ABCA-2.025"): 19,
    ("Zhuang-ABCA-2.028", "Zhuang-ABCA-2.030"): 19,
    ("Zhuang-ABCA-2.037", "Zhuang-ABCA-2.039"): 19,
    ("Zhuang-ABCA-2.042", "Zhuang-ABCA-2.044"): 19,
}
MINI_SLICES = tuple(f"Zhuang-ABCA-2.{index:03d}" for index in (34, 35, 36, 37, 39))


def make_config(dataset="full", importance_sampling=False):
    """Choose full atlas or S36.5; importance sampling is an explicit full-atlas option."""
    if dataset not in ("full", "mini"):
        raise ValueError("dataset must be full or mini.")
    if dataset == "mini" and importance_sampling:
        raise ValueError("The mini experiment uses the ordinary point sampler.")
    full = dataset == "full"
    folder = "full_trained_models" if full else "output/mouse_s36_5/from_scratch/checkpoints"
    gene_path = (
        "full_trained_models/full_stitch_flow_fine_ratio/gene_velocity_stitch_full_fine_ratio.pth"
        if importance_sampling else
        ("full_trained_models/full_stitch_flow/gene_velocity_stitch_stitch.pth" if full else
         "output/mouse_s36_5/from_scratch/checkpoints/gene_velocity_stitch_mini.pth")
    )
    config = ExperimentConfig(
        runtime=RuntimeConfig(work_root=WORK_ROOT, device="cuda", seed=42),
        data=DataConfig(
            path=Path("data/mouse_full/Zhuang-ABCA-2-log2_54_annotated.h5ad" if full else "data/mouse_s36_5/mini_mouse_brain.h5ad"),
            source_path=None if full else Path("data/mouse_full/Zhuang-ABCA-2-log2_54_annotated.h5ad"),
            selected_slices=() if full else MINI_SLICES,
            spatial_key="spatial", slice_key="brain_section_label", label_key="class", latent_key="latent"),
        task=SliceTask(
            source="" if full else "Zhuang-ABCA-2.036",
            target="" if full else "Zhuang-ABCA-2.037",
            times=tuple(round(i * .1, 1) for i in range(1, 10)) if full else (.5,),
            heldout=() if full else ("Zhuang-ABCA-2.036.5",),
            interval_counts=dict(WIDE_INTERVALS) if full else None),
        autoencoder=AutoencoderConfig(
            trainer="subgraph", batch_size=5000, global_sample_prob=.2 if full else .5,
            k_intra=5, k_inter=4 if full else 6,
            training=AutoencoderTrainingConfig(
                input_dim=1122, hidden_dims=[256, 256, 256] if full else [256, 256],
                decoder_hidden_dims=[256, 256, 256] if full else [256, 256],
                latent_dim=64 if full else 48, num_heads=4,
                conv_spatial_input_dim=4, distance_decay_inter_init=0.,
                dropout=.1, lr=1e-3 if full else 8e-4, weight_decay=1e-5,
                max_epochs=500 if full else 1000,
                loss_weights=AutoencoderLossWeights(mse=1., cosine=.1, manifold=10.))),
        structure_flow=StructureFlowConfig(
            dimensions=3, matching="local_fgw", class_key="class", subclass_key="subclass",
            hidden_dim=256, num_layers=4, num_frequencies=6 if full else 5, n_landmarks=15000,
            coupling_method="sample", fgw_alpha=.6, geodesic_neighbors=12, epochs=1200 if full else 1000,
            batch_size=8000, lr=1e-3, ode_steps=50, postprocess="merge",
            filter_outliers=True, outlier_stage="before_merge", outlier_k=6 if full else 5, outlier_z_threshold=5. if full else 4.),
        gene_flow=GeneFlowConfig(
            epochs=1000, batch_size=5000, lr=1.5e-3 if importance_sampling else 1e-3,
            model_dim=256, num_blocks=5 if full else 4, dropout=.1, weight_decay=1e-4,
            global_sample_prob=.1, steps_per_epoch=210 if full else 30,
            num_samples=3, ode_steps=100, standardize_latent=True,
            sampler="fixed_label_ratio" if importance_sampling else "point",
            sampling_label_key="class", sampling_label_regex=r"^0[14]",
            sampling_label_ratio=None,
            sampling_reference_slices=MINI_SLICES if importance_sampling else ()),
        annotation=AnnotationConfig(labels=("class",), min_samples_leaf=6),
        outputs=OutputConfig(
            encoded_data=Path("full_raw_data/full_saga_data.h5ad" if full else "output/mouse_s36_5/from_scratch/mini_mouse_brain_saga.h5ad"),
            autoencoder_checkpoint=Path(folder)/("full_saga_model.pth" if full else "mini_saga_mouse_brain.pth"),
            gene_checkpoint=Path(gene_path),
            coordinate_dir=Path("All_Virtual_Slices_Output" if full else "output/mouse_s36_5/from_scratch/coordinates"),
            generated_dir=Path("full_virtural_data" if full else "output/mouse_s36_5/from_scratch/generated"),
            structure_checkpoint=Path(folder)/"structure_flow.pth",
            completed_data=None if full else Path("output/mouse_s36_5/from_scratch/adata_completed_STITCH_S36_5.h5ad"),
            slice_names=None if full else {.5: "Zhuang-ABCA-2.036.5"},
            supplement_coordinate_dir=Path("All_Virtual_Slices_Output_Supplement") if full else None,
            chunk_dir=Path("full_virtural_data/Stitch_Chunks") if full else None,
            supplement_chunk_dir=Path("full_virtural_data/supplement") if full else None),
    )
    if full:
        run = Path("output/demo_runs_20261202/mouse_full")
        config.outputs.encoded_data = run / "encoded.h5ad"
        config.outputs.autoencoder_checkpoint = run / "autoencoder.pth"
        config.outputs.gene_checkpoint = run / "gene_flow.pth"
        config.outputs.structure_checkpoint = run / "structure_flow.pth"
        config.outputs.coordinate_dir = run / "coordinates"
        config.outputs.supplement_coordinate_dir = run / "wide_coordinates"
        config.outputs.generated_dir = run / "generated"
        config.outputs.chunk_dir = run / "chunks"
        config.outputs.supplement_chunk_dir = run / "wide_chunks"
        if importance_sampling:
            config.gene_flow.sampling_label_ratio = 0.16503506024916603
    return config



CONFIG = make_config("full")
