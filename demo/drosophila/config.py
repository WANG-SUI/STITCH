"""Drosophila values for the shared template; slice names must match the input."""
from pathlib import Path
from stitch_core.configs.experiment import (
    AnnotationConfig, AutoencoderConfig, DataConfig, EvaluationConfig, ExperimentConfig,
    GeneFlowConfig, OutputConfig, RuntimeConfig, SliceTask, StructureFlowConfig,
)
from stitch_core.configs.autoencoder import AutoencoderLossWeights, AutoencoderTrainingConfig

ORDERED_SLICES = tuple(f"E8-10_b_S{index:02d}" for index in range(16, 7, -1))
GAPS = {
    1: (("E8-10_b_S12",), "E8-10_b_S13", "E8-10_b_S11"),
    2: (("E8-10_b_S11", "E8-10_b_S12"), "E8-10_b_S13", "E8-10_b_S10"),
    3: (("E8-10_b_S10", "E8-10_b_S11", "E8-10_b_S12"), "E8-10_b_S13", "E8-10_b_S09"),
    4: (("E8-10_b_S10", "E8-10_b_S11", "E8-10_b_S12", "E8-10_b_S13"), "E8-10_b_S14", "E8-10_b_S09"),
}

def make_config(gap_size=None, mode="stitch"):
    """Select S18 or a continuous gap for the basic tutorial."""
    if mode not in ("stitch", "stitch-n"):
        raise ValueError("mode must be stitch or stitch-n.")
    if gap_size is None and mode != "stitch":
        raise ValueError("The S18 example uses point-wise STITCH.")
    if gap_size is None:
        missing, source, target = ("E8-10_b_S18",), "E8-10_b_S17", "E8-10_b_S19"
        times = (.5,)
        encoded_path, autoencoder_path = "saga_checkpoints/saga_adata_S18.h5ad", "saga_checkpoints/saga_S18.pth"
        gene_path = "flow_checkpoints/stitch/flow_stitch_S18.pth"
        generated_dir = "s18_results/generated"
        completed_path = "s18_results/adata_completed_STITCH_S18.h5ad"
        names = {.5: "Virtual_S18_STITCH"}
        heldout = missing
    else:
        missing, source, target = GAPS[gap_size]
        first, last = ORDERED_SLICES.index(source), ORDERED_SLICES.index(target)
        times = tuple(abs(ORDERED_SLICES.index(name) - first) / abs(last - first) for name in missing)
        encoded_path = f"saga_datas/saga_adata_leave_{gap_size}.h5ad"
        autoencoder_path = f"saga_checkpoints/saga_leave_{gap_size}.pth"
        checkpoint_dir = "stitch" if mode == "stitch" else "stitch_n"
        gene_path = f"flow_checkpoints/{checkpoint_dir}/flow_{mode}_leave_{gap_size}.pth"
        generated_dir = f"virtual_generated_results_cross_val/{mode}/gap_{gap_size}"
        paper_name = "STITCH" if mode == "stitch" else "STITCH-n"
        completed_path = f"virtual_generated_results_cross_val/adata_completed_{paper_name}_leave_{gap_size}.h5ad"
        names = {time: f"Virtual_{name}" for time, name in zip(times, missing)}
        heldout = ("E8-10_b_S18", *missing)
    # Coordinate conventions have different neighborhood radii.
    graph_radius = 17. if gap_size is None else 9.
    config = ExperimentConfig(
        runtime=RuntimeConfig(work_root=Path(__file__).resolve().parents[2] if gap_size is None else Path("."),
                              device="cuda", seed=42 if gap_size is None else None),
        data=DataConfig(path=Path("data/fruit_s18/prepared.h5ad" if gap_size is None else "../DATA/E7-9h_cellbin_tdr_v2_moranI_1000.h5ad"),
                        spatial_key="align_spatial" if gap_size is None else "3d_align_spatial",
                        slice_key="slices", label_key="anno_cell_type", latent_key="GAT_latent"),
        task=SliceTask(source=source, target=target, times=times, heldout=heldout,
                       evaluation_slices=dict(zip(times, missing)),
                       reference_slices=(source, target) if mode == "stitch-n" else ()),
        autoencoder=AutoencoderConfig(
            graph_radius=graph_radius, training=AutoencoderTrainingConfig(
                input_dim=1000, hidden_dims=[128, 128, 128], latent_dim=32, num_heads=4,
                decoder_hidden_dims=[128, 128, 128] if gap_size is None else None,
                dropout=.1, lr=8e-4, weight_decay=1e-5, max_epochs=1000,
                loss_weights=AutoencoderLossWeights(mse=1., cosine=.1))),
        structure_flow=StructureFlowConfig(
            dimensions=3, matching="local_fgw", use_annotations=False, coupling_method="sample",
            num_frequencies=5, hidden_dim=256, num_layers=4,
            n_landmarks=15000, fgw_alpha=.6, geodesic_neighbors=5,
            epochs=1000, batch_size=1000, lr=1e-3, ode_steps=50,
            postprocess="merge", filter_outliers=True, outlier_stage="before_merge",
            outlier_k=5, outlier_z_threshold=5.),
        gene_flow=GeneFlowConfig(
            mode=mode, epochs=1000, batch_size=1000,
            lr=(1e-4 if mode == "stitch-n" else 2e-4),
            model_dim=256, num_blocks=4, dropout=.1, weight_decay=1e-5,
            global_sample_prob=.1 if mode == "stitch-n" else .3,
            steps_per_epoch=20, updates_per_batch=1, standardize_latent=False,
            graph_radius=graph_radius, num_samples=3, ode_steps=100, joint_inference=mode == "stitch-n"),
        annotation=AnnotationConfig(
            enabled=gap_size is None, labels=("anno_cell_type", "anno_tissue"),
            representation="latent" if gap_size is None else "expression",
            n_estimators=150 if gap_size is None else 300, min_samples_leaf=4),
        evaluation=EvaluationConfig(context_slices=tuple(name for name in ORDERED_SLICES if name not in missing)),
        outputs=OutputConfig(
            encoded_data=Path(encoded_path), autoencoder_checkpoint=Path(autoencoder_path),
            gene_checkpoint=Path(gene_path), generated_dir=Path(generated_dir),
            coordinate_dir=Path("results/Interpolation_Results_Bi" if gap_size is None else f"{generated_dir}/coordinates"),
            structure_checkpoint=Path(generated_dir)/"structure_flow.pth",
            completed_data=Path(completed_path), slice_names=names, time_digits=4,
            coordinate_files={.5: Path("generated_virtural_coords_S18.npy")} if gap_size is None else None),
    )
    if gap_size is None:
        run = Path("output/demo_runs_20261202/drosophila") / "s18"
        config.outputs.encoded_data = run / "encoded.h5ad"
        config.outputs.autoencoder_checkpoint = run / "autoencoder.pth"
        config.outputs.structure_checkpoint = run / "structure_flow.pth"
        config.outputs.gene_checkpoint = run / "gene_flow.pth"
        config.outputs.coordinate_dir = run / "coordinates"
        config.outputs.coordinate_files = None
        config.outputs.generated_dir = run / "generated"
        config.outputs.completed_data = run / "completed.h5ad"
    return config


CONFIG = make_config()

