<div align="center">

# STITCH🧬 

### Spatial Transcriptomics Imputation via Flow Matching with Internal Learning

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Paper](https://img.shields.io/badge/Paper-bioRxiv-b31b1b.svg)](https://www.biorxiv.org/content/early/2026/06/06/2026.06.03.729557)
[![GitHub stars](https://img.shields.io/github/stars/WANG-SUI/STITCH?style=social)](https://github.com/WANG-SUI/STITCH/stargazers)

</div>

**Code is now publicly available.** The STITCH software package and tutorial notebooks are available in this repository under the MIT license.

[Source code](stitch_core/) · [Installation](#installation) · [Tutorials](#start-here) · [Executed S36.5 notebook](demo/mouse_brain_3d/mouse_brain_s36_5_reconstruction.ipynb)

---

<p align="center">
  <img src="figure/Fig1.png" width="900">
</p>

STITCH generates virtual spatial transcriptomics data in 2D and 3D using internal learning and conditional flow matching.

The 3D examples use SAGA to encode expression, StructureFlow to generate coordinates, and GeneFlow with SAGA decoding to generate expression. Visium learns structure in XY and interpolates z. Xenium repairs a density image with SinDiffusion, decodes virtual coordinates, and models expression directly.

## Start here

The `demo/` directory contains seven tutorials. Start with the completed S36.5 notebook to inspect the full workflow and its saved results.
Download or clone the repository to use them; pip installs only `stitch_core`.

| Dataset/task | Notebook | Validation status |
| --- | --- | --- |
| Mouse brain S36.5 | [Executed tutorial](demo/mouse_brain_3d/mouse_brain_s36_5_reconstruction.ipynb) | Full training and inference completed |
| Mouse brain full atlas | [Tutorial](demo/mouse_brain_3d/mouse_brain_full_interpolation.ipynb) | Draft; parameters pending |
| Drosophila continuous gaps | [Tutorial](demo/drosophila/drosophila_cross_validation.ipynb) | Draft; paths and execution pending |
| Drosophila S18 | [Tutorial](demo/drosophila/drosophila_s18_reconstruction.ipynb) | Draft; paths and execution pending |
| BRCA Visium | [Tutorial](demo/brca_visium/brca_visium_stitch.ipynb) | Draft; paths and execution pending |
| DLPFC Visium | [Tutorial](demo/dlpfc_visium/dlpfc_visium_stitch.ipynb) | Draft; paths and execution pending |
| Xenium 2D repair | [Tutorial](demo/xenium_2d/xenium_2d_repair.ipynb) | Draft; paths and execution pending |

The S36.5 tutorial trains all three modules for 1,000 epochs each on the five
observed sections S34, S35, S36, S37 and S39. Its saved outputs include a virtual
section with 28,079 cells, 1,122 genes and 20 predicted classes, plus inline
annotation comparisons and hippocampal views. The latent space has 48 dimensions.
The full run completed in about 65 minutes on an RTX 4090; runtime varies by system.
Validation was checked on December 2, 2026.

Install the package, open a tutorial from its own directory and edit the adjacent `config.py` for your
input files and compute device. Relative data and output paths use
`config.runtime.work_root`; set it to an absolute working directory when running
from Jupyter. Run the cells in order. Full-atlas training requires substantially
more compute and storage than the subset tutorial.

Input data and pretrained weights are not bundled in this repository. Download links are being prepared. The 3D tutorials
expect prepared AnnData files with the configured expression features, slice
labels and coordinate fields. The Xenium tutorial can prepare raw inputs or use
prepared data and can load a density checkpoint or explicitly train one.
These are usage tutorials; they are not a complete reproduction bundle for every
manuscript figure and supplementary experiment. The current software version is 0.0.1 (alpha); tutorial validation status is listed in the table above.

## User interfaces

Import stitch_core as stitch.

| Interface | Operations | Results |
| --- | --- | --- |
| stitch.Autoencoder | train, encode, decode, save, load | Encoded AnnData and decoded expression |
| stitch.StructureFlow | match, train, infer, save, load | Reusable matching and virtual coordinates |
| stitch.GeneFlow | train, infer, save, load | Modeled features or generated AnnData |
| stitch.DensityRepair | prepare, train, infer, decode, save, load | Density repair and QMC coordinate decoding |
| stitch.Annotator | train, infer | Random-forest annotation models reusable across slices |

Notebook stages call these interfaces and complete data-selection, assembly, evaluation, saving and plotting tasks. Optimizers, tensor preparation, integration loops and checkpoint reconstruction stay inside the package. Encoding preserves observed X; decoding is explicit.

Use `stitch.plot_slices` to display coordinate or annotation triplets. It accepts a
label-color dictionary or `palette="merfish_class"`, marker sizes and an optional
zoom region. The S36.5 notebook uses this interface for the section comparison
and hippocampal enlargement:

```python
figure = stitch.plot_slices(
    observed, generated, config, label_key="class",
    palette="merfish_class", point_size=1.5,
    zoom_bounds=(3.2, 5.6, 1.6, 3.1), zoom_point_size=2.25,
    show_axes=False, show_legend=True,
)
```

The function returns a Matplotlib figure. Leave `config.outputs.figure_dir=None`
to display it in the notebook without saving a separate image.

Autoencoder, StructureFlow and GeneFlow each display one epoch progress bar with loss and learning rate. Values update every epoch; display refreshes are limited to about five per second. Notebooks use Jupyter widgets when available; terminals use text progress bars.

SAGA is the network name in models/saga.py. Operations use Autoencoder. Gene modes are stitch and stitch-n; CFG refers to classifier-free guidance, and configuration variables are named config.

## Installation

Clone this repository first:

```bash
git clone https://github.com/WANG-SUI/STITCH.git
cd STITCH
```

The distribution is `stitch-st`; import it as `stitch_core`. The package metadata
currently declares Python 3.9 or later. Choose Python, PyTorch and extension
versions supported together by the relevant upstream projects.

Install PyTorch for your CPU or CUDA environment using the
[PyTorch installation instructions](https://pytorch.org/get-started/locally/).
For image repair, install the matching torchvision version as well.

For 3D tutorials, install `torch-cluster`, `torch-scatter` and `torch-sparse`
from the [PyG extension wheels](https://data.pyg.org/whl/) for that PyTorch and
CPU/CUDA combination, then install STITCH:

```bash
python -m pip install -e ".[graph,eval,dev]"
```

The `graph` extra declares these extensions and `torch-geometric`.
`torch-cluster` provides the radius queries used directly by STITCH;
`torch-sparse` supplies a backend for PyG neighbor sampling, with
`torch-scatter` supporting its sparse operations. The wheel index is selected
when installing the extensions; it is not encoded in the package dependencies.
See the [PyG installation guide](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html)
for selecting compatible binaries. STITCH still imports `torch_cluster` directly,
so retain that dependency even if a newer PyG release offers alternative operators.

For Xenium preparation and repair:

```bash
python -m pip install -e ".[image,dev]"
```

Additional dependency groups are:

| Extra | Purpose |
| --- | --- |
| `preprocess` | SVG selection with Squidpy |
| `graph` | SAGA, STITCH-n and spatial graph sampling |
| `eval` | Spatial autocorrelation metrics |
| `image` | Xenium preparation and density repair, including torchvision |
| `plot` | Additional plotting tools |
| `dev` | Notebooks, tests and package build tools |

If all required dependencies are already installed, use
`python -m pip install -e . --no-deps`.

The S36.5 run used Python 3.10, PyTorch 2.5.1+cu121, PyG 2.8.0 and
scikit-learn 1.7.2. This is one verified environment, not a test of all supported
Python and dependency versions. For the installed Squidpy 1.6.5 dependency chain,
setuptools 80.10.2 supplied the required `pkg_resources` module. SinDiffusion code and its license files are included
in the package.

## Repository layout

```text
stitch_core/
  autoencoder.py          SAGA training, encoding, decoding and checkpoints
  structure_flow.py       Matching, structure training and coordinate inference
  gene_flow.py            Gene training, inference and checkpoints
  density_repair.py       Density training, repair and coordinate decoding
  data/                   Six modules: IO, preprocessing/QC, density, graphs, samplers and annotation
  evaluation/             Metrics and annotation diagnostics
  plotting.py             Slice, repair and QC figures
  models/                 Network definitions
  configs/                Lightweight experiment and model configuration
  utils/                  Geometry, seeds and checkpoint IO
  _vendor/sindiffusion/    Diffusion implementation, license and notices
demo/                     Repository tutorials; excluded from installed distributions
```

Ordinary old mode/function/class aliases are removed. Only the checkpoint reader resolves historical serialized configuration and Matching types. Native files without experiment metadata need an explicit config; native structure files without boundaries also need matching.

S36.5 has completed the package training, generation, annotation and plotting
workflow. Other tutorials remain under development; their presence does not
indicate completed validation.

## License

STITCH uses the [project license](LICENSE). Bundled SinDiffusion retains its [Apache-2.0 license](stitch_core/_vendor/sindiffusion/LICENSE), [notices](stitch_core/_vendor/sindiffusion/NOTICE) and [upstream documentation](stitch_core/_vendor/sindiffusion/README.md).


## 📦 Data availability

The datasets used in our paper are available from the following public resources:

- **Stereo-seq Drosophila:** [Spateo Repository](https://spateo-release.readthedocs.io/en/latest/) and [direct data link](https://www.dropbox.com/s/bvstb3en5kc6wui/E7-9h_cellbin_tdr_v2.h5ad?dl=1)
- **MERFISH Mouse Brain:** [Allen Brain Cell Atlas](https://alleninstitute.github.io/abc_atlas_access/descriptions/Zhuang-ABCA-2.html)
- **Visium BRCA and DLPFC:** [So3D Database](https://So3D.bio-database.com/download.jsp)
- **Xenium 2D Mouse Brain:** [10x Genomics Portal](https://www.10xgenomics.com/datasets/fresh-frozen-mouse-brain-for-xenium-explorer-demo-1-standard)


## 📖 Citation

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
