"""Read, select, assemble and save spatial transcriptomics data."""
from pathlib import Path
from copy import deepcopy
import re
import numpy as np
import scanpy as sc
import anndata as ad


def read_data(config, preprocess=None):
    """Read the configured file, optionally applying an explicit preprocessing callable."""
    adata = prepare_fields(sc.read_h5ad(config.resolve(config.data.path)), config)
    return preprocess(adata) if preprocess is not None else adata


def prepare_fields(adata, config):
    """Expose the minimal common fields expected by the STITCH workflow."""

    import numpy as np

    if config.data.spatial_key not in adata.obsm:
        for source_key in config.data.spatial_sources:
            if source_key not in adata.obsm:
                continue
            coords = np.asarray(adata.obsm[source_key])
            if coords.ndim == 2 and coords.shape[1] >= 3:
                adata.obsm[config.data.spatial_key] = coords[:, :3]
                break

    if config.data.derive_slices_from_z and config.data.slice_key not in adata.obs and config.data.spatial_key in adata.obsm:
        z = np.round(np.asarray(adata.obsm[config.data.spatial_key])[:, 2].astype(float), 6)
        z_layers, inverse = np.unique(z, return_inverse=True)
        labels = np.array([f"Z{idx + 1:03d}" for idx in range(len(z_layers))], dtype=object)
        adata.obs[config.data.slice_key] = labels[inverse]

    return adata


def select_repair_cells(adata, config):
    if config.data.slice_key not in adata.obs:
        adata.obs[config.data.slice_key] = config.task.slice_name
        adata.obs[config.data.slice_key] = adata.obs[config.data.slice_key].astype("category")
    if config.data.label_key in adata.obs:
        adata.obs[config.data.label_key] = (
            adata.obs[config.data.label_key]
            .astype(str)
            .str.replace(r"\.0$", "", regex=True)
            .replace("nan", "Unknown")
            .astype("category")
        )
    is_imputed = adata.obs[config.data.label_key].astype(str) == config.task.imputed_label
    return adata[~is_imputed].copy(), adata[is_imputed].copy()


def select_training_data(adata, config):
    """Copy observed slices after excluding the explicitly configured holdouts."""
    labels = adata.obs[config.data.slice_key].astype(str)
    keep = ~labels.isin(config.task.heldout)
    if config.task.training_slices:
        keep &= labels.isin(config.task.training_slices)
    return adata[keep].copy()


def select_boundaries(adata, config):
    if not config.task.source or not config.task.target:
        raise ValueError("Set task.source and task.target to observed slice names after reviewing QC.")
    labels = adata.obs[config.data.slice_key].astype(str)
    return adata[labels == config.task.source].copy(), adata[labels == config.task.target].copy()


def select_references(adata, config):
    """Return explicitly configured observed reference slices in configured order."""
    labels = adata.obs[config.data.slice_key].astype(str)
    return [adata[labels == name].copy() for name in config.task.reference_slices]


def target_cell_counts(adata, config):
    """Resolve explicit counts, then configured real-slice counts, then boundary means.

    Using a real held-out slice's cell count is an explicit experimental choice.
    This function reads counts only and does not pass its expression to training.
    """
    left, right = select_boundaries(adata, config)
    counts = {}
    for time in config.task.times:
        if time in (config.task.target_cell_counts or {}):
            counts[time] = int(config.task.target_cell_counts[time])
            continue
        name = config.task.count_from_slices.get(time)
        count = int((adata.obs[config.data.slice_key].astype(str) == name).sum()) if name else 0
        counts[time] = count if count else int(round((left.n_obs + right.n_obs) / 2))
    return counts


def assemble_slices(reference, coordinates, expression, config, latent=None):
    """Build generated AnnData objects in the reference gene order."""
    if set(coordinates) != set(expression):
        raise ValueError("Coordinates and expression must contain the same virtual times.")
    generated = {}
    for time, coords in coordinates.items():
        output = ad.AnnData(X=expression[time], var=reference.var.copy())
        output.obs_names = [f"{config.outputs.slice_name(time)}_cell_{index}" for index in range(len(coords))]
        output.obsm[config.data.spatial_key] = coords
        if latent is not None:
            output.obsm[config.data.latent_key] = latent[time]
        output.obs[config.data.slice_key] = config.outputs.slice_name(time)
        output.obs["batch"] = "generated"
        generated[time] = output
    return generated


def save_data(adata, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(path)
    return path


def save_coordinates(coordinates, config):
    config.resolve(config.outputs.coordinate_dir).mkdir(parents=True, exist_ok=True)
    paths = {}
    for time, coords in coordinates.items():
        paths[time] = config.coordinate_path(time)
        paths[time].parent.mkdir(parents=True, exist_ok=True)
        np.save(paths[time], coords)
    return paths


def save_results(generated, observed, config):
    """Save generated slices and observed-boundary contexts using configured names."""
    folder = config.resolve(config.outputs.generated_dir)
    folder.mkdir(parents=True, exist_ok=True)
    source, target = select_boundaries(observed, config)
    source.obs["batch"] = target.obs["batch"] = "original"
    paths = {}
    for time, output in generated.items():
        context = ad.concat([source, output.copy(), target], join="outer")
        context.obs[config.data.slice_key] = context.obs[config.data.slice_key].astype(str)
        label = config.outputs.time_label(time)
        path = folder / f"ad_gen_{label}.h5ad"
        output.write_h5ad(path)
        context.write_h5ad(folder / f"plot_adata_{label}.h5ad")
        paths[time] = path
    if config.outputs.completed_data is not None:
        keys = (config.data.spatial_key, config.data.latent_key)
        clean = ad.AnnData(X=observed.X, obs=observed.obs.copy(), var=observed.var.copy(),
                          obsm={key: observed.obsm[key] for key in keys if key in observed.obsm})
        completed = ad.concat([clean, *generated.values()], join="outer")
        completed.obs_names_make_unique()
        save_data(completed, config.resolve(config.outputs.completed_data))
    return paths

def prepare_subset(config):
    """Explicitly copy configured source slices into the example input file."""
    adata = sc.read_h5ad(config.resolve(config.data.source_path))
    subset = adata[adata.obs[config.data.slice_key].astype(str).isin(config.data.selected_slices)].copy()
    return save_data(subset, config.resolve(config.data.path))


def read_coordinates(config):
    """Read the explicitly configured target times; missing files raise normally."""
    return {time: np.load(config.coordinate_path(time)) for time in config.task.times}


def save_repair_results(generated, observed, config):
    """Write the generated 2D cells, and an optional combined observed/repaired file."""
    path = config.resolve(config.outputs.generated_data)
    save_data(generated, path)
    if config.outputs.completed_data is not None:
        save_data(ad.concat([observed, generated], merge="same"),
                  config.resolve(config.outputs.completed_data))
    return path


def interval_configs(adata, config):
    """Create one shared-template configuration per adjacent observed interval."""
    names = sorted(adata.obs[config.data.slice_key].astype(str).unique(),
                   key=lambda name: [int(v) if v.isdigit() else v for v in re.split(r"(\d+)", name)])
    if len(names) < 2:
        raise ValueError("Atlas interpolation needs at least two observed slices.")
    intervals = []
    for index, (source, target) in enumerate(zip(names[:-1], names[1:])):
        interval = deepcopy(config)
        count = (config.task.interval_counts or {}).get((source, target), config.task.virtual_count)
        digits = 1 if count == 9 else 2 if count == 19 else 6
        times = tuple(round(i / (count + 1), digits) for i in range(1, count + 1))
        interval.task.source, interval.task.target, interval.task.times = source, target, times
        pair = f"{source}_to_{target}".replace(".", "_")
        coord_root = config.outputs.supplement_coordinate_dir if count > 9 else config.outputs.coordinate_dir
        interval.outputs.coordinate_dir = coord_root / f"virtual_slices_{pair}"
        interval.outputs.coordinate_template = "virt_coords_t{label}.npy"
        interval.outputs.time_digits = digits
        interval.outputs.coordinate_files = None
        interval.outputs.slice_names = {
            time: f"{source}_v{time:.1f}" if abs(round(time, 1) - time) < 1e-8 else f"{source}_v{time:.2f}"
            for time in times
        }
        interval.outputs.structure_checkpoint = interval.outputs.coordinate_dir / "structure_flow.pth"
        if count > 9:
            interval.outputs.completed_data = config.outputs.supplement_chunk_dir / f"Chunk_SUPPLEMENT_{source}_to_{target}.h5ad"
        else:
            interval.outputs.completed_data = config.outputs.chunk_dir / f"Chunk_{index:02d}_{source}_to_{target}.h5ad"
        intervals.append(interval)
    return intervals


def _observed_slice(observed, name, config, autoencoder):
    mask = observed.obs[config.data.slice_key].astype(str) == name
    source = observed[mask]
    keys = (config.data.spatial_key, config.data.latent_key)
    output = ad.AnnData(X=source.X, obs=source.obs.copy(), var=source.var.copy(),
                        obsm={key: source.obsm[key] for key in keys if key in source.obsm})
    if autoencoder is not None:
        output = autoencoder.decode(output)
    output.obs["batch"] = "original"
    return output


def save_interval(generated, observed, config, autoencoder=None):
    """Save the source real slice plus this interval's virtual slices only."""
    source = _observed_slice(observed, config.task.source, config, autoencoder)
    chunk = ad.concat([source, *generated.values()], join="outer")
    chunk.obs_names_make_unique()
    return save_data(chunk, config.resolve(config.outputs.completed_data))


def save_last_slice(observed, intervals, config, autoencoder=None):
    """Write the terminal real slice once, after all source-plus-virtual chunks."""
    name = intervals[-1].task.target
    last = _observed_slice(observed, name, config, autoencoder)
    path = config.outputs.chunk_dir / f"Chunk_{len(intervals):02d}_End_{name}.h5ad"
    return save_data(last, config.resolve(path))
