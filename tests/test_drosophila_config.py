"""Drosophila tutorial protocols and held-out evaluation in aligned coordinates."""
from demo.drosophila.config import make_config, GAPS, ORDERED_SLICES


def test_continuous_gaps_use_the_aligned_protocol():
    for gap_size in range(1, 5):
        missing, source, target = GAPS[gap_size]
        for mode in ("stitch", "stitch-n"):
            config = make_config(gap_size, mode)
            assert set(config.task.heldout) == {"E8-10_b_S18", *missing}
            assert config.runtime.seed == 42
            assert config.data.spatial_key == config.autoencoder.training.spatial_key == "align_spatial"
            assert config.autoencoder.graph_radius == config.gene_flow.graph_radius == 17.
            assert str(config.data.path) == f"data/fruit_fig3_gap{gap_size}/prepared.h5ad"
            assert len(config.task.times) == gap_size
            for time, name in config.task.evaluation_slices.items():
                span = abs(ORDERED_SLICES.index(target) - ORDERED_SLICES.index(source))
                assert time == abs(ORDERED_SLICES.index(name) - ORDERED_SLICES.index(source)) / span
                assert config.outputs.slice_name(time) == "Virtual_" + name
            assert config.gene_flow.standardize_latent is False
            assert config.gene_flow.steps_per_epoch == 20
            assert config.gene_flow.joint_inference == (mode == "stitch-n")
            assert config.gene_flow.lr == (2e-4 if mode == "stitch" else 1e-4)
            assert config.structure_flow.coupling_method == "sample"
            assert config.structure_flow.noise_std == 0
            assert config.structure_flow.outlier_stage == "before_merge"
            assert config.annotation.enabled and config.annotation.representation == "latent"
            assert config.annotation.n_estimators == 150
            assert config.annotation.min_samples_leaf == 4
    s18 = make_config()
    assert s18.task.times == (.5,)
    assert s18.autoencoder.training.decoder_hidden_dims == [128, 128, 128]
    assert s18.gene_flow.lr == 2e-4
    assert s18.annotation.representation == "latent"
    assert str(s18.outputs.gene_checkpoint) == "output/demo_runs_20261202/drosophila/s18/gene_flow.pth"


def test_training_selection_excludes_holdouts_without_truncating_context():
    import anndata as ad
    import numpy as np
    import pandas as pd
    from stitch_core import select_training_data
    names = [f"E8-10_b_S{i:02d}" for i in range(6, 26)]
    data = ad.AnnData(np.ones((20, 2)), obs=pd.DataFrame({"slices": names}, index=names))
    for gap in range(1, 5):
        config = make_config(gap)
        selected = select_training_data(data, config)
        assert set(selected.obs_names) == set(names) - set(config.task.heldout)
        assert "E8-10_b_S06" in selected.obs_names
        assert "E8-10_b_S25" in selected.obs_names


def test_gap_metrics_include_genes_outside_a_small_perfect_subset():
    import anndata as ad
    import numpy as np
    import pandas as pd
    from stitch_core import evaluate_gap
    config = make_config(1)
    real = ad.AnnData(np.array([[1., 2., 3., 4.], [2., 3., 4., 1.]]),
        obs=pd.DataFrame({"slices": ["E8-10_b_S12"] * 2,
                          "anno_cell_type": ["a", "b"]}, index=["c1", "c2"]))
    real.obsm["align_spatial"] = np.array([[0., 0., 0.], [1., 0., 0.]])
    generated = real.copy()
    generated.X[:, 3] = generated.X[::-1, 3]
    result = evaluate_gap(real, {.5: generated}, config, 1)
    genes = result["pcc_values"].query("Metric == 'Gene PCC'")
    assert len(genes) == 4
    assert np.isclose(genes.Value.mean(), .5)
    assert result["metrics"].iloc[0].Input_genes == 4
    assert result["metrics"].iloc[0].Raw_MSE > 0
    assert result["metrics"].iloc[0].RF_Acc == 1.
