"""Prepare spatial density images and decode them into virtual cells."""
import math
import numpy as np


def round_up_to_multiple(value, multiple=8):
    return math.ceil(value / multiple) * multiple


def rasterize_rect(coords, rect_x_min, rect_y_min, pixel_size, img_w, img_h):
    xi = np.clip(((coords[:, 0] - rect_x_min) / pixel_size).astype(np.int64), 0, img_w - 1)
    yi = np.clip(((coords[:, 1] - rect_y_min) / pixel_size).astype(np.int64), 0, img_h - 1)
    image_counts = np.zeros((img_h, img_w), dtype=np.float32)
    np.add.at(image_counts, (yi, xi), 1.0)
    max_count = float(image_counts.max())
    if max_count > 0:
        image = (image_counts / max_count * 255).astype(np.uint8)
    else:
        image = image_counts.astype(np.uint8)
    return image, {"max_count": max_count}


def prepare_xenium_expression(config):
    """Prepare h5ad and SinDiffusion image/mask inputs from raw Xenium files."""

    import pandas as pd
    import scanpy as sc
    from .preprocessing import preprocess_expression

    adata = sc.read_10x_h5(config.resolve(config.repair.inputs.cell_feature_matrix))
    adata.var_names_make_unique()

    cells = pd.read_parquet(config.resolve(config.repair.inputs.cells))
    cells["cell_id"] = cells["cell_id"].astype(str)
    cells.set_index("cell_id", inplace=True)
    cells = cells.loc[adata.obs_names]
    adata.obsm[config.data.spatial_key] = cells[["x_centroid", "y_centroid"]].to_numpy()
    adata.obs = pd.concat([adata.obs, cells], axis=1)

    clusters = pd.read_csv(config.resolve(config.repair.inputs.clusters))
    barcode_col = "Barcode" if "Barcode" in clusters.columns else "barcode"
    cluster_col = "Cluster" if "Cluster" in clusters.columns else "cluster"
    clusters[barcode_col] = clusters[barcode_col].astype(str).str.replace(r"-1$", "", regex=True)
    clusters.set_index(barcode_col, inplace=True)
    adata.obs[config.data.label_key] = adata.obs_names.map(clusters[cluster_col]).astype("category")

    sc.pp.filter_cells(adata, min_counts=config.repair.inputs.min_counts)
    adata.layers["counts"] = adata.X.copy()

    coords = adata.obsm[config.data.spatial_key]
    hole_mask = (
        (coords[:, 0] > config.repair.hole_bounds[0])
        & (coords[:, 0] < config.repair.hole_bounds[1])
        & (coords[:, 1] > config.repair.hole_bounds[2])
        & (coords[:, 1] < config.repair.hole_bounds[3])
    )
    adata.obs[config.task.mask_key] = hole_mask

    adata, _ = preprocess_expression(
        adata, ~hole_mask, spatial_key=config.data.spatial_key,
        n_top_genes=config.repair.inputs.top_svg_count,
        min_cells=config.repair.inputs.min_cells,
        n_neighbors=config.repair.inputs.spatial_neighbors,
        normalize=True, log1p=True, scale=True,
    )

    return adata


def rasterize_density(adata, config):
    """Write image/mask inputs and physical pixel metadata from prepared cells."""
    from PIL import Image
    adata = adata.copy()
    coords = adata.obsm[config.data.spatial_key]
    hole_mask = adata.obs[config.task.mask_key].to_numpy(dtype=bool)
    x_min, x_max = coords[:, 0].min(), coords[:, 0].max()
    y_min, y_max = coords[:, 1].min(), coords[:, 1].max()
    physical_w = x_max - x_min
    physical_h = y_max - y_min
    pixel_size = max(physical_w, physical_h) / config.repair.target_max_resolution
    img_w = round_up_to_multiple(physical_w / pixel_size, multiple=8)
    img_h = round_up_to_multiple(physical_h / pixel_size, multiple=8)
    pad_w = (img_w * pixel_size - physical_w) / 2.0
    pad_h = (img_h * pixel_size - physical_h) / 2.0
    rect_x_min = x_min - pad_w
    rect_y_min = y_min - pad_h

    train_image, meta = rasterize_rect(coords[~hole_mask], rect_x_min, rect_y_min, pixel_size, img_w, img_h)
    full_image, _ = rasterize_rect(coords, rect_x_min, rect_y_min, pixel_size, img_w, img_h)
    mask_image = np.full((img_h, img_w), 255, dtype=np.uint8)
    # Mask every pixel intersecting the predefined rectangle, including empty
    # pixels. The mask must not reveal held-out cell occupancy.
    x0, x1, y0, y1 = config.repair.hole_bounds
    ix0, ix1 = np.clip([math.floor((x0 - rect_x_min) / pixel_size),
                        math.ceil((x1 - rect_x_min) / pixel_size)], 0, img_w)
    iy0, iy1 = np.clip([math.floor((y0 - rect_y_min) / pixel_size),
                        math.ceil((y1 - rect_y_min) / pixel_size)], 0, img_h)
    mask_image[iy0:iy1, ix0:ix1] = 0

    train_dir = config.resolve(config.repair.image_dir)
    train_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(train_image).convert("RGB").save(train_dir / config.repair.train_image_name)
    Image.fromarray(mask_image).convert("L").save(train_dir / config.repair.mask_image_name)
    Image.fromarray(full_image).convert("L").save(train_dir / "full_reference.png")

    adata.uns["rasterization_metadata"] = {
        "pixel_size": float(pixel_size),
        "x_min": float(rect_x_min),
        "y_min": float(rect_y_min),
        "w": int(img_w),
        "h": int(img_h),
        "max_count": float(meta["max_count"]),
    }
    output_path = config.resolve(config.data.path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(output_path)
    return adata


def decode_density(config, filled_image=None, adata=None, seed=None):
    """Convert a SinDiffusion-filled density image back to virtual-cell AnnData."""

    import cv2
    import pandas as pd
    import scanpy as sc
    import scipy.sparse as sp
    from PIL import Image
    from scipy.stats import qmc
    from sklearn.preprocessing import StandardScaler

    adata = sc.read_h5ad(config.resolve(config.data.path)) if adata is None else adata
    result_img = np.array(Image.open(config.resolve(config.repair.filled_image)).convert("L")) if filled_image is None else np.asarray(filled_image)
    mask_path = config.resolve(config.repair.image_dir) / config.repair.mask_image_name
    mask_img = np.array(Image.open(mask_path).convert("L"))
    meta = adata.uns["rasterization_metadata"]
    pixel_size = meta["pixel_size"]
    rect_x_min = meta["x_min"]
    rect_y_min = meta["y_min"]
    max_count = meta["max_count"]

    seed = config.repair.coordinate_seed if seed is None else seed
    rng = np.random if seed is None else np.random.RandomState(seed)
    in_hole = mask_img < 127
    valid_pixels = (result_img > 0) & in_hole
    y_pixels, x_pixels = np.where(valid_pixels)
    pixel_values = result_img[y_pixels, x_pixels]
    expected_counts = (pixel_values / 255.0) * max_count
    base_counts = np.floor(expected_counts).astype(int)
    fractions = expected_counts - base_counts
    cell_counts = base_counts + (rng.rand(len(expected_counts)) < fractions).astype(int)
    cell_counts[expected_counts < config.repair.min_expected_count] = 0
    single_mask = (expected_counts >= config.repair.min_expected_count) & (expected_counts < 1.0)
    cell_counts[single_mask] = 1
    cell_counts = np.clip(cell_counts, 0, int(max_count))

    mask_uint8 = valid_pixels.astype(np.uint8) * 255
    eroded_mask = cv2.erode(mask_uint8, np.ones((config.repair.erosion_size, config.repair.erosion_size), np.uint8), iterations=1)
    boundary_mask = (mask_uint8 - eroded_mask) > 0
    sampler = qmc.Halton(d=2, scramble=True, seed=seed)
    new_x = []
    new_y = []
    for y_pixel, x_pixel, count in zip(y_pixels, x_pixels, cell_counts):
        if count <= 0:
            continue
        if boundary_mask[y_pixel, x_pixel]:
            expected_boundary = count * config.repair.boundary_retention
            count = int(np.floor(expected_boundary)) + int(
                rng.rand() < (expected_boundary - np.floor(expected_boundary))
            )
            if count <= 0:
                continue
        center_x = x_pixel * pixel_size + rect_x_min + (pixel_size / 2.0)
        center_y = y_pixel * pixel_size + rect_y_min + (pixel_size / 2.0)
        qmc_points = sampler.random(n=count)
        for index in range(count):
            new_x.append(center_x + (qmc_points[index, 0] - 0.5) * pixel_size + rng.normal(0.0, pixel_size * config.repair.jitter_fraction))
            new_y.append(center_y + (qmc_points[index, 1] - 0.5) * pixel_size + rng.normal(0.0, pixel_size * config.repair.jitter_fraction))

    new_x = np.asarray(new_x)
    new_y = np.asarray(new_y)
    obs_new = pd.DataFrame(index=[f"virtual_cell_{index}" for index in range(len(new_x))])
    obs_new["is_hole"] = True
    obs_new[config.data.label_key] = config.task.imputed_label
    x_new = sp.csr_matrix((len(new_x), len(adata.var_names)), dtype=np.float32)
    adata_virtual = sc.AnnData(X=x_new, obs=obs_new, var=adata.var)
    adata_virtual.obsm[config.data.spatial_key] = np.column_stack((new_x, new_y))

    known = adata[~adata.obs[config.task.mask_key].values].copy()
    combined = sc.concat([known, adata_virtual], merge="same")
    combined.obs[config.data.label_key] = combined.obs[config.data.label_key].astype(str)
    combined.strings_to_categoricals()

    scaler = StandardScaler()
    scaled_2d = scaler.fit_transform(combined.obsm[config.data.spatial_key]).astype(np.float32)
    combined.obsm[config.repair.spatial_scaled_2d_key] = scaled_2d
    combined.obsm[config.repair.spatial_3d_key] = np.column_stack(
        [scaled_2d, np.zeros(scaled_2d.shape[0], dtype=np.float32)]
    )
    combined.obs[config.data.slice_key] = config.task.slice_name
    output_path = config.resolve(config.repair.restored_data)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    combined.write_h5ad(output_path)
    return combined
