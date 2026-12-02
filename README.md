<div align="center">

# STITCH

### Spatial Transcriptomics Imputation via Flow Matching with Internal Learning

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Paper](https://img.shields.io/badge/Paper-bioRxiv-b31b1b.svg)](https://www.biorxiv.org/content/early/2026/06/06/2026.06.03.729557)
[![GitHub stars](https://img.shields.io/github/stars/WANG-SUI/STITCH?style=social)](https://github.com/WANG-SUI/STITCH/stargazers)

</div>

[Installation](#installation) · [Tutorials](#tutorials) · [Data](#data-availability) · [Paper](https://www.biorxiv.org/content/early/2026/06/06/2026.06.03.729557)

STITCH reconstructs virtual spatial transcriptomics sections and repairs missing tissue regions using internal learning and flow matching. It models spatial coordinates and gene expression separately to support 3D atlas reconstruction and 2D tissue repair.

<p align="center">
  <img src="https://raw.githubusercontent.com/WANG-SUI/STITCH/main/figure/Fig1.png" width="800" alt="STITCH framework: biological inputs, reconstruction workflow, and applications">
</p>

## Installation

Clone the repository to access the software and notebooks:

```bash
git clone https://github.com/WANG-SUI/STITCH.git
cd STITCH
```

Install [PyTorch](https://pytorch.org/get-started/locally/) for your CPU or CUDA environment. For 3D reconstruction, install `torch-cluster`, `torch-scatter` and `torch-sparse` using [PyG wheels](https://data.pyg.org/whl/) that match your PyTorch and CUDA versions, then run:

```bash
python -m pip install -e ".[graph,eval,dev]"
```

For Xenium 2D repair, install the matching torchvision version and use:

```bash
python -m pip install -e ".[image,dev]"
```

Import the package with `import stitch_core as stitch`. The notebooks remain in `demo/` and are not installed with the package.

## Tutorials

Each notebook walks through data loading, model training, reconstruction and visualization. Edit its adjacent `config.py` for input paths, slices and parameters, then run the cells in order. Relative paths are resolved from `config.runtime.work_root`.

| Dataset | Task |
| --- | --- |
| MERFISH mouse brain | [S36.5 reconstruction](demo/mouse_brain_3d/mouse_brain_s36_5_reconstruction.ipynb) · [Whole-brain interpolation](demo/mouse_brain_3d/mouse_brain_full_interpolation.ipynb) |
| Stereo-seq Drosophila | [Continuous-gap reconstruction](demo/drosophila/drosophila_cross_validation.ipynb) · [S18 reconstruction](demo/drosophila/drosophila_s18_reconstruction.ipynb) |
| Visium breast cancer | [Virtual section generation](demo/brca_visium/brca_visium_stitch.ipynb) |
| Visium human DLPFC | [Virtual section generation](demo/dlpfc_visium/dlpfc_visium_stitch.ipynb) |
| Xenium mouse brain | [2D tissue repair](demo/xenium_2d/xenium_2d_repair.ipynb) |

The S36.5 notebook includes inline reconstruction and cell-type annotation plots, with enlarged hippocampal views.

## Data availability

Input data and pretrained weights are not bundled. The 3D tutorials use prepared AnnData files containing expression features, spatial coordinates and slice labels; see each notebook and configuration for the required fields.

The datasets used in our paper are available from the following public resources:

- **Stereo-seq Drosophila:** [Spateo Repository](https://spateo-release.readthedocs.io/en/latest/) and [direct data link](https://www.dropbox.com/s/bvstb3en5kc6wui/E7-9h_cellbin_tdr_v2.h5ad?dl=1)
- **MERFISH Mouse Brain:** [Allen Brain Cell Atlas](https://alleninstitute.github.io/abc_atlas_access/descriptions/Zhuang-ABCA-2.html)
- **Visium BRCA and DLPFC:** [So3D Database](https://So3D.bio-database.com/download.jsp)
- **Xenium 2D Mouse Brain:** [10x Genomics Portal](https://www.10xgenomics.com/datasets/fresh-frozen-mouse-brain-for-xenium-explorer-demo-1-standard)

## Citation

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
  url = {https://www.biorxiv.org/content/early/2026/06/06/2026.06.03.729557}
}
```

</details>

## License

STITCH is available under the [MIT license](LICENSE). Bundled SinDiffusion code retains its [Apache-2.0 license](stitch_core/_vendor/sindiffusion/LICENSE) and [notices](stitch_core/_vendor/sindiffusion/NOTICE).
