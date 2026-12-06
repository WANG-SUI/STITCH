<div align="center">

# 🧬 STITCH

### Spatial Transcriptomics Imputation via Flow Matching with Internal Learning

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![📄 Paper](https://img.shields.io/badge/Paper-bioRxiv-b31b1b.svg)](https://www.biorxiv.org/content/10.64898/2026.06.03.729557v2)
[![GitHub stars](https://img.shields.io/github/stars/WANG-SUI/STITCH?style=social)](https://github.com/WANG-SUI/STITCH/stargazers)

</div>

[✨ Highlights](#highlights) · [⚙️ Method](#how-stitch-works) · [📦 Installation](#installation) · [📓 Tutorials](#tutorials) · [🗂️ Data](#data-availability) · [Paper](https://www.biorxiv.org/content/10.64898/2026.06.03.729557v2)

**From sparse tissue sections to continuous spatial transcriptomic atlases.** STITCH learns spatial and transcriptomic patterns from the observed tissue itself to generate virtual sections and repair missing regions. Its decoupled architecture combines internal learning with flow matching, enabling reconstruction without external reference atlases or matched histological images.

<p align="center">
  <img src="https://raw.githubusercontent.com/WANG-SUI/STITCH/main/figure/Fig1.png" width="800" alt="STITCH framework: biological inputs, reconstruction workflow, and applications">
</p>

<a id="highlights"></a>

## ✨ Highlights

- 🚀 **Atlas-scale reconstruction on a single GPU.** In our MERFISH mouse-brain study, STITCH expanded 54 observed sections containing 1.06 million cells into a continuous atlas of **571 sections and 11.55 million cells in 5.09 hours** on a single commodity GPU.
- 🧠 **Anatomical continuity and transcriptomic fidelity.** STITCH preserved hippocampal organization in virtual mouse-brain sections, alleviating the duplicated hippocampal structures seen with comparison methods. In held-out S36 reconstruction, it achieved higher cell and gene expression correlations and more accurate cell-type annotations than SpatialZ and isoST.
- 🧩 **One framework for 3D reconstruction and 2D repair.** Generate intermediate tissue sections, explore digital sections through a reconstructed volume, and restore missing regions within individual slices.
- 🔬 **Across spatial transcriptomics platforms.** Demonstrated on Stereo-seq, MERFISH, Visium and Xenium, spanning single-cell and spot-level data from Drosophila, mouse brain, human breast cancer and human cortex.

<a id="how-stitch-works"></a>

## ⚙️ How STITCH works

STITCH separates spatial reconstruction from gene-expression generation:

1. **Encode expression.** A spatial-aware graph autoencoder (SAGA) compresses gene-expression profiles into a latent representation while incorporating local spatial context.
2. **Reconstruct tissue geometry.** For 3D reconstruction, StructureFlow combines fused Gromov-Wasserstein matching with a learned velocity field to generate virtual coordinates between observed sections. For 2D repair, an internal diffusion model restores the cell-density map, which is decoded into cell coordinates.
3. **Generate transcriptomes.** GeneFlow uses point-wise conditional flow matching to generate expression features at the reconstructed positions. Latent features are decoded back to gene expression; the Xenium workflow models expression directly. The point-wise formulation lets transcriptomic generation scale linearly with the number of generated cells.

See the [paper](https://www.biorxiv.org/content/10.64898/2026.06.03.729557v2) for the method and benchmark results, and the [tutorials](#tutorials) for the package workflow.

<a id="installation"></a>

## 📦 Installation

Install the packaged release from [GitHub Releases](https://github.com/WANG-SUI/STITCH/releases/tag/v0.0.1). Start with the [installation guide](docs/INSTALLATION.md) to set up Python 3.10, PyTorch and the matching graph extensions.

After downloading the wheel and installing those dependencies:

```bash
# 3D reconstruction
python -m pip install "./stitch_st-0.0.1-py3-none-any.whl[graph,eval]" "torch-geometric==2.8.0"

# Add 2D tissue repair
python -m pip install "./stitch_st-0.0.1-py3-none-any.whl[image]" "torch==2.5.1" "torchvision==0.20.1"
```

Check the installation:

```bash
python -m pip check
python -c "import stitch_core as stitch; print(stitch.__version__)"
```

Import with `import stitch_core as stitch`. Use the [v0.0.1 notebooks](https://github.com/WANG-SUI/STITCH/tree/v0.0.1/demo) with this release; notebooks remain separate from the installed package. See the guide for [Jupyter setup](docs/INSTALLATION.md#5-open-the-tutorials) and [editable source installation](docs/INSTALLATION.md#working-on-the-source).

<a id="tutorials"></a>

## 📓 Tutorials

Each notebook walks through data loading, model training, reconstruction and visualization. Edit its adjacent `config.py` for input paths, slices and parameters, then run the cells in order. Relative paths are resolved from `config.runtime.work_root`.

| Dataset | Task |
| --- | --- |
| MERFISH mouse brain | [S36.5 reconstruction](demo/mouse_brain_3d/mouse_brain_s36_5_reconstruction.ipynb) · [Whole-brain interpolation](demo/mouse_brain_3d/mouse_brain_full_interpolation.ipynb) |
| Stereo-seq Drosophila | [Continuous-gap reconstruction](demo/drosophila/drosophila_cross_validation.ipynb) · [S18 reconstruction](demo/drosophila/drosophila_s18_reconstruction.ipynb) |
| Visium breast cancer | [Held-out midpoint reconstruction](demo/brca_visium/brca_visium_stitch.ipynb) |
| Visium human DLPFC | [Virtual section generation](demo/dlpfc_visium/dlpfc_visium_stitch.ipynb) |
| Xenium mouse brain | [2D tissue repair](demo/xenium_2d/xenium_2d_repair.ipynb) |

The whole-brain, Xenium and S18 notebooks include saved execution outputs and figures: atlas overview and digital sections, 2D repair and cell-type annotations, and S18 UMAP and spatial annotations. The S36.5 notebook includes reconstruction and annotation plots with hippocampal views. The BRCA notebook includes saved outputs for one held-out midpoint section, with cell-type and DCN expression comparisons. The DLPFC notebook includes saved outputs for 29 virtual sections with a SAGA classification-loss weight of 0.5 and selected spatial annotation panels. The BRCA and DLPFC notebooks also provide cells for plotting their saved results.

To run the latest notebooks on `main`, use the [matching source installation](docs/INSTALLATION.md#working-on-the-source). The packaged v0.0.1 release pairs with the notebooks at its version tag.

### Plot your own data

The plotting API accepts AnnData objects and explicit parameters; a training configuration is optional. `plot_spatial_panels` draws categorical annotations, continuous observations, gene expression or uncolored coordinates. It returns a live Matplotlib figure and can draw into your own axes:

```python
import matplotlib.pyplot as plt
import stitch_core as stitch

# Resolve once on the full category universe; reuse for all panels and subsets.
colors = stitch.resolve_palette([observed, generated], "cell_type")
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
stitch.plot_spatial_panels(
    [observed, generated], ["Observed", "Generated"],
    color="cell_type", spatial_key="spatial", palette=colors,
    axes=axes, point_size=2, alpha=0.8,
)
fig.savefig("comparison.pdf", bbox_inches="tight")

# Shared expression scale across panels; layer/use_raw are optional.
fig = stitch.plot_spatial_panels(
    [observed, generated], gene="DCN", layer="counts",
    cmap="magma", vmin=0, vmax=10, ncols=2,
    save="expression.png", dpi=300,
)
```

Explicit `palette` takes priority over saved `adata.uns["cell_type_colors"]`. Otherwise, colors follow the categorical order or sorted labels. For string-valued subsets, reuse a palette resolved from the full data. Missing labels use `na_color`; incomplete explicit mappings raise an informative error. A `palette` may be a mapping, color sequence, Matplotlib colormap name, or the manuscript presets `"merfish_class"` and `"xenium"`. Point sizes are areas in pt². `layer` and `use_raw=True` are mutually exclusive; continuous panels share one `norm` or `vmin`/`vmax` range. Inputs and stored colors are not modified.

`plot_slices` adds boundary selection and an optional zoom to the same spatial renderer. Pass the existing `config`, or explicit `source`, `target`, and `slice_key`. `plot_repair` uses the same colors and point styling; without a config, pass `mask_key`, `density_image`, and an image `extent` or rasterization metadata. Both accept caller-owned `axes` and return a Figure. `save=` exports explicitly; older calls using `config.outputs.figure_dir` retain their save behavior.

Whole-atlas plots accept H5AD chunk paths or coordinate AnnData. Each chunk is read once without loading expression. Select your own cuts, colors and view:

```python
overview, sections = stitch.plot_atlas_sections(
    atlas, spatial_key="spatial", label_key="cell_type", palette=colors,
    planes=("sagittal", "coronal"), positions=(3.2, 8.4),
    thickness=0.05, point_size=1.5, elevation=20, azimuth=-60,
    random_state=42,
)
```

Sagittal cuts X and displays Z/Y; horizontal cuts Y and displays X/Z; coronal cuts Z and displays X/Y. Positions and thickness use the coordinate units. Overview sampling does not subsample digital sections. `return_data=True` also returns the overview points, full section points and color mapping for reuse. Empty sections are shown explicitly. `axes=(overview_axis, section_axes)` embeds these views in an existing figure; the overview axis must be three-dimensional.

`compute_latent_umap` computes an embedding on a copy, with explicit `random_state`, `neighbors`, `min_dist`, and `spread`. `plot_latent_umap` reuses an existing `X_umap` by default, computing only when missing or when `recompute=True`; it retains its `(figure, embedding_data)` return. To color any saved embedding directly, call `plot_spatial_panels(..., spatial_key="X_umap", color="cell_type")`.

<a id="data-availability"></a>

## 🗂️ Data availability

Input data and pretrained weights are not bundled. The 3D tutorials use prepared AnnData files containing expression features, spatial coordinates and slice labels; see each notebook and configuration for the required fields.

The datasets used in our paper are available from the following public resources:

- **Stereo-seq Drosophila:** [Spateo Repository](https://spateo-release.readthedocs.io/en/latest/) and [direct data link](https://www.dropbox.com/s/bvstb3en5kc6wui/E7-9h_cellbin_tdr_v2.h5ad?dl=1)
- **MERFISH Mouse Brain:** [Allen Brain Cell Atlas](https://alleninstitute.github.io/abc_atlas_access/descriptions/Zhuang-ABCA-2.html)
- **Visium BRCA and DLPFC:** [So3D Database](https://So3D.bio-database.com/download.jsp)
- **Xenium 2D Mouse Brain:** [10x Genomics Portal](https://www.10xgenomics.com/datasets/fresh-frozen-mouse-brain-for-xenium-explorer-demo-1-standard)

<a id="citation"></a>

## 📖 Citation

<details>
<summary>BibTeX</summary>

If you find STITCH useful for your research, please cite:

```bibtex
@article{Wang2026STITCH,
  title = {STITCH: Spatial Transcriptomics Imputation via Flow Matching with Internal Learning},
  author = {Wang, Sui and Wang, Xinyu and Peng, Qiangwei and Li, Tiejun},
  journal = {bioRxiv},
  year = {2026},
  doi = {10.64898/2026.06.03.729557},
  url = {https://www.biorxiv.org/content/10.64898/2026.06.03.729557v2}
}
```

</details>

<a id="license"></a>

## ⚖️ License

STITCH is available under the [MIT license](LICENSE). Bundled SinDiffusion code retains its [Apache-2.0 license](stitch_core/_vendor/sindiffusion/LICENSE) and [notices](stitch_core/_vendor/sindiffusion/NOTICE).
