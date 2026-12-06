# Installation

## Linux with an NVIDIA GPU

The commands below use Python 3.10, PyTorch 2.5.1 and its CUDA 12.1 runtime. An NVIDIA driver compatible with that runtime is required. For other platforms or CUDA versions, select the corresponding [PyTorch build](https://pytorch.org/get-started/previous-versions/) and [PyG extension wheels](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html).

### 1. Create an environment

```bash
python3.10 -m venv stitch-env
source stitch-env/bin/activate
python -m pip install --upgrade pip
```

### 2. Install PyTorch

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 \
  --index-url https://download.pytorch.org/whl/cu121
```

### 3. Install STITCH

Download `stitch_st-0.0.2-py3-none-any.whl` from [Release v0.0.2](https://github.com/WANG-SUI/STITCH/releases/tag/v0.0.2), then run the following commands from its download directory.

For **3D reconstruction**, install the compiled graph extensions before STITCH:

```bash
python -m pip install --only-binary=:all: torch-cluster torch-scatter torch-sparse \
  -f https://data.pyg.org/whl/torch-2.5.0+cu121.html
python -m pip install "./stitch_st-0.0.2-py3-none-any.whl[graph,eval]" \
  "torch-geometric==2.8.0"
```

The `torch-2.5.0` wheel index also covers PyTorch 2.5.1. `--only-binary` avoids compiling the extensions from source. If no matching wheel exists, choose a supported Python/PyTorch/CUDA combination.

For **2D tissue repair**, install the image dependencies. This can also be added to the same environment after the 3D installation:

```bash
python -m pip install "./stitch_st-0.0.2-py3-none-any.whl[image]" \
  "torch==2.5.1" "torchvision==0.20.1"
```

The `image` extra includes OpenCV, Squidpy and the diffusion model's dependencies. STITCH is distributed through GitHub Releases; these commands do not require a STITCH package on PyPI.

### 4. Check the installation

```bash
python -m pip check
python -c "import stitch_core as stitch; import torch; print('STITCH:', stitch.__version__); print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

For 3D reconstruction, also check the compiled extensions:

```bash
python -c "import torch_cluster, torch_scatter, torch_sparse; print('Graph extensions imported')"
```

### 5. Open the tutorials

```bash
python -m pip install jupyterlab ipykernel ipywidgets
python -m ipykernel install --sys-prefix --name stitch --display-name "Python (STITCH)"
git clone --branch v0.0.2 --depth 1 https://github.com/WANG-SUI/STITCH.git STITCH-v0.0.2
cd STITCH-v0.0.2
jupyter lab demo/
```

The `v0.0.2` tutorials match the installed release. Notebooks are kept in the repository and are excluded from the wheel and Python source distribution. Prepare the input data and edit the notebook's adjacent `config.py`, including `runtime.work_root`, before running it. Select the **Python (STITCH)** kernel.

## Working on the source

To work with the development version, use the notebooks and source from the same checkout. Install the matching PyTorch and graph extensions above, then run:

```bash
git clone https://github.com/WANG-SUI/STITCH.git
cd STITCH
python -m pip install -e ".[graph,eval]" "torch-geometric==2.8.0"
```

Add `image` for 2D repair. Install notebook tools separately as shown above. When using the development branch, use its accompanying notebooks and source together.

The continuous-gap Drosophila tutorial on `main` uses the matching source installation above, including `evaluate_gap` and `plot_gap_metrics`. Its prepared inputs use `obsm["align_spatial"]` with a graph radius of 17 in those coordinate units.

