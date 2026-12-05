"""Spatial reconstruction, density repair and dataset inspection figures."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

from stitch_core.data.io import select_boundaries

__all__ = ["plot_slices", "plot_repair"]


# Class-prefix palette used in the MERFISH manuscript figures.
_MERFISH_CLASS_COLORS = {
    1: "#4DB6AC", 2: "#26A69A", 3: "#AED581", 4: "#6200EA",
    5: "#FFCC80", 6: "#4CAF50", 8: "#1E90FF", 9: "#00BFFF",
    10: "#00BCD4", 11: "#0097A7", 12: "#FF69B4", 13: "#4169E1",
    14: "#FF1493", 15: "#DC143C", 16: "#C71585", 17: "#DAA520",
    18: "#FFD700", 19: "#8B4513", 20: "#CD853F", 21: "#A0522D",
    22: "#BC8F8F", 23: "#BA55D3", 24: "#DDA0DD", 25: "#FFFF00",
    26: "#9370DB", 27: "#6A5ACD", 28: "#6B8E23", 29: "#556B2F",
    30: "#FFCDD2", 31: "#F8BBD0", 32: "#FCE4EC", 33: "#FF8A80",
    34: "#FFF0F5",
}


def plot_slices(
    adata, generated, config, time=None, label_key=None, *, palette=None,
    point_size=3, zoom_bounds=None, zoom_point_size=None, titles=None,
    show_axes=True, show_legend=False, legend_columns=5, figsize=None,
):
    """Plot observed boundaries and a virtual slice; return the Matplotlib figure.

    ``palette`` accepts a label-to-color mapping or ``"merfish_class"`` for
    manuscript class-prefix colors. ``zoom_bounds=(xmin, xmax, ymin, ymax)``
    adds a second row and outlines that region on the whole-section views.
    Marker sizes are areas in points squared. Files are written only when
    ``config.outputs.figure_dir`` is set; otherwise the figure stays in memory.
    """
    import re
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    time = min(generated, key=lambda value: abs(value - .5)) if time is None else time
    source, target = select_boundaries(adata, config)
    items = [source, generated[time], target]
    names = titles if titles is not None else [
        config.task.source, config.outputs.slice_name(time), config.task.target]
    if len(names) != 3:
        raise ValueError("titles must contain the source, virtual and target titles.")
    if zoom_bounds is not None:
        xmin, xmax, ymin, ymax = zoom_bounds
        if not (xmin < xmax and ymin < ymax):
            raise ValueError("zoom_bounds must be (xmin, xmax, ymin, ymax) with increasing limits.")
    labels, colors_by_label = [], {}
    if label_key is not None:
        labels = sorted(set(adata.obs[label_key].astype(str)) |
                        set(generated[time].obs[label_key].astype(str)))
        if isinstance(palette, str):
            if palette != "merfish_class":
                raise ValueError("The supported named palette is 'merfish_class'.")
            for label in labels:
                prefix = re.match(r"^(\d+)", label)
                colors_by_label[label] = (_MERFISH_CLASS_COLORS.get(int(prefix.group(1)), "#333333")
                                          if prefix else "#333333")
            colors_by_label["Unknown"] = "#E0E0E0"
        elif palette is not None:
            colors_by_label = dict(palette)
        else:
            colors_by_label = dict(zip(labels, plt.cm.tab20.colors * (len(labels) // 20 + 1)))

    rows = 2 if zoom_bounds is not None else 1
    figure, axes = plt.subplots(
        rows, 3, figsize=figsize or ((18, 10) if rows == 2 else (12, 4)),
        squeeze=False, gridspec_kw={"height_ratios": [1.4, 1]} if rows == 2 else None)
    all_xy = np.vstack([item.obsm[config.data.spatial_key][:, :2] for item in items])
    lower, upper = all_xy.min(axis=0), all_xy.max(axis=0)
    padding = np.maximum((upper - lower) * .05, 1e-6)
    for column, (name, item) in enumerate(zip(names, items)):
        coords = item.obsm[config.data.spatial_key]
        colors = ([colors_by_label.get(value, "#333333") for value in item.obs[label_key].astype(str)]
                  if label_key is not None else None)
        axis = axes[0, column]
        axis.scatter(coords[:, 0], coords[:, 1], s=point_size, c=colors, edgecolors="none")
        axis.set(aspect="equal",
                 xlim=(lower[0]-padding[0], upper[0]+padding[0]),
                 ylim=(lower[1]-padding[1], upper[1]+padding[1]))
        axis.set_title(name, fontsize=18 if rows == 2 else None,
                       fontweight="bold" if rows == 2 else "normal")
        if show_axes:
            axis.set(xlabel="x", ylabel="y")
        else:
            axis.axis("off")
        if zoom_bounds is not None:
            axis.add_patch(Rectangle((xmin, ymin), xmax-xmin, ymax-ymin, linewidth=1.5,
                                     edgecolor="black", facecolor="none", linestyle="--"))
            zoom = axes[1, column]
            zoom.scatter(coords[:, 0], coords[:, 1], c=colors, edgecolors="none",
                         s=point_size if zoom_point_size is None else zoom_point_size)
            zoom.set(xlim=(xmin, xmax), ylim=(ymin, ymax), aspect="equal")
            if not show_axes:
                zoom.set(xticks=[], yticks=[])
            for spine in zoom.spines.values():
                spine.set(linewidth=1.5, linestyle="--", color="black")
    figure.tight_layout()
    if show_legend and label_key is not None:
        shown = sorted(set().union(*(set(item.obs[label_key].astype(str)) for item in items)))
        if isinstance(palette, str) and palette == "merfish_class":
            shown.sort(key=lambda label: (not bool(re.match(r"^0[14]", label)), label))
        handles = [Line2D([], [], color=colors_by_label.get(label, "#333333"), marker="o",
                          linestyle="None", markersize=6, label=label) for label in shown]
        figure.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .01),
                      ncol=legend_columns, frameon=False, fontsize=10)
        legend_rows = (len(shown) + legend_columns - 1) // legend_columns
        figure.subplots_adjust(bottom=(.26 * legend_rows + .25) / figure.get_figheight())
    if config.outputs.figure_dir is not None:
        folder = config.resolve(config.outputs.figure_dir)
        folder.mkdir(parents=True, exist_ok=True)
        figure.savefig(folder / ("annotation_triplet.png" if label_key else "slice_triplet.png"),
                       dpi=220, bbox_inches="tight")
    return figure


def plot_repair(adata, generated, config, *, label_key=None, palette="xenium",
                point_size=1, invert_y=True):
    """Render density repair, optionally with the full four-panel annotation view."""
    if label_key is not None:
        return _plot_annotated_repair(adata, generated, config, label_key, palette, point_size, invert_y)
    import numpy as np
    import matplotlib.pyplot as plt
    from PIL import Image
    known = adata[~adata.obs[config.task.mask_key].to_numpy(dtype=bool)]
    figure, axes = plt.subplots(1, 3, figsize=(12, 4))
    for axis, cells, title in ((axes[0], known, "Observed cells"), (axes[2], generated, "Virtual cells")):
        coords = cells.obsm[config.data.spatial_key]
        axis.scatter(coords[:, 0], coords[:, 1], s=3)
        axis.set(title=title, xlabel="x", ylabel="y", aspect="equal")
    image = np.array(Image.open(config.resolve(config.repair.filled_image)).convert("L"))
    meta = adata.uns["rasterization_metadata"]
    extent = (meta["x_min"], meta["x_min"] + meta["w"] * meta["pixel_size"],
              meta["y_min"], meta["y_min"] + meta["h"] * meta["pixel_size"])
    axes[1].imshow(image, origin="lower", extent=extent, cmap="gray")
    axes[1].set(title="Repaired density", xlabel="x", ylabel="y", aspect="equal")
    for axis in axes:
        axis.set_xlim(extent[:2])
        axis.set_ylim(extent[2:])
    figure.tight_layout()
    if config.outputs.figure_dir is not None:
        folder = config.resolve(config.outputs.figure_dir)
        folder.mkdir(parents=True, exist_ok=True)
        figure.savefig(folder / "density_repair.png", dpi=220)
    return figure


def _positive_min_gap(summary) -> float:
    import numpy as np

    z_values = summary["z_median"].to_numpy()
    gaps = np.diff(np.sort(z_values))
    gaps = gaps[gaps > 0]
    return float(gaps.min()) if len(gaps) else 1.0


def plot_z_axis_slice_spacing(
    summary,
    output_path: Path,
    title: str | None = None,
) -> Path:
    import matplotlib.pyplot as plt

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(max(10.0, 0.7 * len(summary)), 4.8))
    colors = ["#d62728" if is_sparse else "#1f77b4" for is_sparse in summary["is_sparse"]]
    z_values = summary["z_median"].tolist()

    ax.scatter(z_values, [0] * len(summary), s=70, c=colors, zorder=3)
    for _, row in summary.iterrows():
        z = row["z_median"]
        ax.vlines(z, -0.08, 0.08, color="#555555", linewidth=0.8, alpha=0.7)
        ax.text(z, 0.14, str(row["slice"]), rotation=65, ha="left", va="bottom", fontsize=8)
        ax.text(z, -0.15, f"n={int(row['n_cells'])}", rotation=65, ha="right", va="top", fontsize=8)
        if row["large_gap_prev"]:
            ax.scatter([z], [0.0], s=160, facecolors="none", edgecolors="#ff7f0e", linewidths=2.0, zorder=2)

    for left, right in zip(summary.iloc[:-1].itertuples(), summary.iloc[1:].itertuples()):
        z0, z1 = float(left.z_median), float(right.z_median)
        gap = z1 - z0
        color = "#ff7f0e" if bool(right.large_gap_prev) else "#999999"
        ax.hlines(0, z0, z1, color=color, linewidth=2.0, alpha=0.75)
        ax.text((z0 + z1) / 2, 0.035, f"{gap:.2f}", ha="center", va="bottom", fontsize=8, color=color)


    ax.set_title(title or "Z-axis slice spacing")
    ax.set_xlabel("Z coordinate median per slice")
    ax.set_yticks([])
    ax.set_ylim(-0.45, 0.55)
    for spine_name in ("left", "right", "top"):
        ax.spines[spine_name].set_visible(False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def plot_z_axis_cell_counts(
    summary,
    output_path: Path,
    title: str | None = None,
) -> Path:
    import matplotlib.pyplot as plt

    output_path.parent.mkdir(parents=True, exist_ok=True)
    bar_width = max(_positive_min_gap(summary) * 0.55, 0.1)
    colors = ["#d62728" if is_sparse else "#4c78a8" for is_sparse in summary["is_sparse"]]
    fig, ax = plt.subplots(figsize=(max(10.0, 0.7 * len(summary)), 5.2))
    ax.bar(summary["z_median"], summary["n_cells"], width=bar_width, color=colors, alpha=0.85)
    ax.plot(summary["z_median"], summary["n_cells"], color="#333333", linewidth=1.0, alpha=0.5)

    for _, row in summary.iterrows():
        ax.text(row["z_median"], row["n_cells"], str(int(row["n_cells"])), ha="center", va="bottom", fontsize=8, rotation=45)
        if row["is_sparse"]:
            ax.text(row["z_median"], row["n_cells"] * 0.5, str(row["slice"]), ha="center", va="center", fontsize=8, rotation=90, color="white")

    threshold = float(summary["sparse_threshold"].iloc[0])
    ax.axhline(threshold, color="#d62728", linestyle="--", linewidth=1.2, label=f"sparse threshold={threshold:.1f}")
    ax.set_title(title or "Cell count per slice along Z")
    ax.set_xlabel("Z coordinate median per slice")
    ax.set_ylabel("Cell count")
    ax.legend(loc="best", frameon=False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def plot_annotation_slices(
    adata,
    config,
    slice_names: Sequence[str],
    output_path: Path,
    title: str,
    label_key: str | None = None,
) -> Path:
    import matplotlib.pyplot as plt
    import pandas as pd

    label_key = label_key or config.data.label_key
    output_path.parent.mkdir(parents=True, exist_ok=True)
    labels = sorted(adata.obs[label_key].astype(str).unique().tolist()) if label_key in adata.obs else []
    palette = dict(zip(labels, plt.cm.tab20.colors * ((len(labels) // 20) + 1)))
    fig, axes = plt.subplots(1, len(slice_names), figsize=(5 * len(slice_names), 5), squeeze=False)
    slice_values = adata.obs[config.data.slice_key].astype(str)
    for ax, slice_name in zip(axes[0], slice_names):
        sub = adata[slice_values == slice_name]
        if sub.n_obs == 0:
            ax.set_title(f"{slice_name}\nmissing")
            ax.axis("off")
            continue
        coords = sub.obsm[config.data.spatial_key][:, :2]
        if label_key in sub.obs:
            colors = pd.Series(sub.obs[label_key].astype(str)).map(palette).tolist()
        else:
            colors = "tab:blue"
        ax.scatter(coords[:, 0], coords[:, 1], s=3, c=colors, linewidths=0, alpha=0.85)
        ax.set_title(slice_name)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def plot_annotation_comparison(real, virtual, config, label_key, output_path):
    """Plot observed and generated cells with one label palette and XY limits."""
    import numpy as np
    import matplotlib.pyplot as plt
    labels = sorted(set(real.obs[label_key].astype(str)) | set(virtual.obs[label_key].astype(str)))
    palette = dict(zip(labels, plt.cm.tab20.colors * (len(labels) // 20 + 1)))
    real_xy, virtual_xy = [item.obsm[config.data.spatial_key][:, :2] for item in (real, virtual)]
    all_xy = np.vstack([real_xy, virtual_xy])
    lower, upper = all_xy.min(axis=0), all_xy.max(axis=0)
    padding = np.maximum((upper - lower) * .03, 1e-6)
    figure, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)
    for axis, item, xy, title in zip(axes, (real, virtual), (real_xy, virtual_xy),
                                   ("Real: true annotation", "Virtual: predicted annotation")):
        colors = [palette[label] for label in item.obs[label_key].astype(str)]
        axis.scatter(xy[:, 0], xy[:, 1], s=4, c=colors, linewidths=0, alpha=.85)
        axis.set(title=f"{title}, n={item.n_obs}", xlabel="x", ylabel="y", aspect="equal",
                 xlim=(lower[0]-padding[0], upper[0]+padding[0]),
                 ylim=(lower[1]-padding[1], upper[1]+padding[1]))
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(figure)
    return output_path


def _panel_colors(labels, palette=None):
    import re
    import matplotlib.pyplot as plt
    labels = sorted(set(map(str, labels)))
    if palette == "xenium":
        from scanpy.plotting import palettes
        source = palettes.vega_20_scanpy if len(labels) <= 20 else palettes.godsnot_102
        return dict(zip(labels, source))
    if palette == "merfish_class":
        return {label: _MERFISH_CLASS_COLORS.get(int(re.match(r"^(\d+)", label).group(1)), "#333333")
                if re.match(r"^(\d+)", label) else "#333333" for label in labels}
    if isinstance(palette, dict):
        return {label: palette.get(label, "#333333") for label in labels}
    cmap = plt.get_cmap("tab20", max(len(labels), 1))
    return {label: cmap(i) for i, label in enumerate(labels)}


def plot_spatial_panels(items, titles, *, spatial_key="spatial", label_key=None,
                        gene=None, palette=None, point_size=3, figsize=None,
                        alpha=1., invert_y=False, legend_columns=5, cmap="viridis"):
    """Draw observed/generated AnnData on shared axes and color scales.

    ``palette`` maps annotation labels to colors; ``cmap`` sets the gene-expression colormap.
    """
    import numpy as np
    import scipy.sparse as sp
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    if len(items) != len(titles) or not items:
        raise ValueError("Provide one title per nonempty list of datasets.")
    if (gene is None) == (label_key is None):
        raise ValueError("Choose either gene or label_key.")
    xy = [np.asarray(a.obsm[spatial_key])[:, :2] for a in items]
    bounds = np.concatenate(xy)
    lo, hi = bounds.min(0), bounds.max(0)
    pad = np.maximum((hi-lo)*.03, 1e-6)
    figure, axes = plt.subplots(1, len(items), figsize=figsize or (4*len(items), 5), squeeze=False)
    if gene is not None:
        values = [a[:, [gene]].X for a in items]
        values = [(v.toarray() if sp.issparse(v) else np.asarray(v)).ravel() for v in values]
        vmin, vmax = min(v.min() for v in values), max(v.max() for v in values)
    else:
        colors = _panel_colors([v for a in items for v in a.obs[label_key].astype(str)], palette)
    for i, (a, coords, title) in enumerate(zip(items, xy, titles)):
        ax = axes[0, i]
        if gene is not None:
            points = ax.scatter(*coords.T, c=values[i], s=point_size, cmap=cmap, vmin=vmin, vmax=vmax, edgecolors="none")
        else:
            ax.scatter(*coords.T, c=[colors[v] for v in a.obs[label_key].astype(str)], s=point_size, alpha=alpha, edgecolors="none", rasterized=True)
        ax.set(title=title, aspect="equal", xlim=(lo[0]-pad[0],hi[0]+pad[0]), ylim=(lo[1]-pad[1],hi[1]+pad[1]))
        if invert_y:
            ax.invert_yaxis()
        ax.axis("off")
    if gene is not None:
        figure.colorbar(points, ax=list(axes[0]), label=gene, shrink=.7)
    else:
        handles = [Line2D([], [], marker="o", color=c, linestyle="", label=k) for k,c in colors.items()]
        figure.legend(handles=handles, loc="lower center", ncol=min(legend_columns, len(colors)), frameon=False, fontsize=8)
        figure.subplots_adjust(bottom=min(.45, .05+.045*((len(colors)+legend_columns-1)//legend_columns)))
    return figure


def _plot_annotated_repair(adata, generated, config, label_key, palette, point_size, invert_y):
    # plot_context_cells.py uses cleaned string categories: 1, 10, 11, ..., 2.
    import numpy as np
    import matplotlib.pyplot as plt
    from PIL import Image
    known = adata[~adata.obs[config.task.mask_key].to_numpy(dtype=bool)]
    def labels(item):
        return item.obs[label_key].astype(str).str.replace(r"\.0$", "", regex=True).replace("nan", "Unknown")
    colors = _panel_colors(labels(adata), palette)
    if not set(labels(generated)) <= colors.keys():
        raise ValueError("Generated labels are missing from the reference palette.")
    fig, axes = plt.subplots(1, 4, figsize=(16,6), sharex=True, sharey=True)
    for ax, item, title in [(axes[0],adata,"Raw data"),(axes[1],known,"Masked data")]:
        ax.scatter(*item.obsm[config.data.spatial_key][:,:2].T,c=[colors[x] for x in labels(item)],s=point_size,linewidths=0,rasterized=True)
        ax.set(title=title,aspect="equal")
    meta = adata.uns["rasterization_metadata"]
    extent = (meta["x_min"],meta["x_min"]+meta["w"]*meta["pixel_size"],meta["y_min"],meta["y_min"]+meta["h"]*meta["pixel_size"])
    axes[2].imshow(Image.open(config.resolve(config.repair.filled_image)).convert("L"),cmap="gray",origin="lower",extent=extent)
    axes[2].set(title="Repaired density",aspect="equal")
    for item in (known,generated):
        axes[3].scatter(*item.obsm[config.data.spatial_key][:,:2].T,c=[colors[x] for x in labels(item)],s=point_size,linewidths=0,rasterized=True)
    axes[3].set(title="STITCH",aspect="equal")
    coords = adata.obsm[config.data.spatial_key]
    for ax in axes:
        ax.set_xlim(coords[:,0].min(),coords[:,0].max())
        ax.set_ylim((coords[:,1].max(),coords[:,1].min()) if invert_y else (coords[:,1].min(),coords[:,1].max()))
        ax.axis("off")
    fig.tight_layout()
    return fig


def plot_latent_umap(adata, *, slice_key, latent_key, slice_names, titles=None,
                     neighbors=9, point_size=50, palette=None):
    """Embed selected slices and return the figure and AnnData with UMAP coordinates."""
    import scanpy as sc
    import matplotlib.pyplot as plt
    subset = adata[adata.obs[slice_key].astype(str).isin(slice_names)].copy()
    titles = slice_names if titles is None else titles
    sc.pp.neighbors(subset, n_neighbors=neighbors, use_rep=latent_key)
    sc.tl.umap(subset)
    subset.obs['Slice_Label'] = subset.obs[slice_key].astype(str).map(dict(zip(slice_names,titles))).astype('category')
    subset.obs['Slice_Label'] = subset.obs['Slice_Label'].cat.set_categories(titles,ordered=True)
    fig, ax = plt.subplots(figsize=(8,7))
    sc.pl.umap(subset,color='Slice_Label',ax=ax,show=False,title='',palette=palette or ['#1f77b4','#ff7f0e','#2ca02c'],size=point_size,frameon=False,legend_loc='right margin')
    return fig, subset


def plot_atlas_sections(chunk_paths, config, *, thickness=.03, max_points_per_chunk=40000):
    """Return the original atlas overview and three anatomical digital sections.

    Uses coordinate-only reads, anatomical colors, and the manuscript renderer
    from plot_3d_mouse.ipynb. No image files are written.
    """
    # Original plot_3d_mouse.ipynb: 3D atlas and digital-section rendering.
    # Only input paths, coordinate-only H5AD loading and inline output are adapted.
    import gc, re
    from types import SimpleNamespace
    import h5py
    from anndata.io import read_elem
    import numpy as np
    import matplotlib.pyplot as plt
    from tqdm.auto import tqdm
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from mpl_toolkits.mplot3d import proj3d

    spatial_key, label_col = config.data.spatial_key, config.data.label_key
    final_chunk_files = chunk_paths
    def _atlas_read_coordinates(file):
        with h5py.File(file,'r') as f:
            return SimpleNamespace(obs=read_elem(f['obs']), obsm={spatial_key:read_elem(f['obsm'][spatial_key])})
    def _atlas_build_global_label_color_map(chunk_files, color_col):
        all_labels = set()
        for file in tqdm(chunk_files, desc='Building global color map', leave=False):
            adata = _atlas_read_coordinates(file)
            if color_col in adata.obs:
                all_labels.update(adata.obs[color_col].astype(str).unique())
            del adata
            gc.collect()
        sorted_labels = sorted(list(all_labels))
        prefix_color_map = {1: '#4DB6AC', 2: '#26A69A', 3: '#AED581', 5: '#FFCC80', 6: '#4CAF50', 4: '#6200EA', 8: '#1E90FF', 9: '#00BFFF', 10: '#00BCD4', 11: '#0097A7', 13: '#4169E1', 12: '#FF69B4', 14: '#FF1493', 15: '#DC143C', 16: '#C71585', 17: '#DAA520', 18: '#FFD700', 25: '#FFFF00', 19: '#8B4513', 20: '#CD853F', 21: '#A0522D', 22: '#BC8F8F', 23: '#BA55D3', 24: '#DDA0DD', 26: '#9370DB', 27: '#6A5ACD', 28: '#6B8E23', 29: '#556B2F', 30: '#FFCDD2', 31: '#F8BBD0', 32: '#FCE4EC', 33: '#FF8A80', 34: '#FFF0F5'}
        label_color_map = {}
        fallback_colors = plt.get_cmap('tab20').colors
        for (idx, lbl) in enumerate(sorted_labels):
            match = re.match('^(\\d+)', lbl)
            if match:
                prefix_num = int(match.group(1))
                if prefix_num in prefix_color_map:
                    label_color_map[lbl] = prefix_color_map[prefix_num]
                else:
                    label_color_map[lbl] = '#333333'
            else:
                c = fallback_colors[idx % 20]
                label_color_map[lbl] = '#%02x%02x%02x' % (int(c[0] * 255), int(c[1] * 255), int(c[2] * 255))
        return label_color_map

    def _atlas_collect_3d_points_from_chunks(chunk_files, color_col, spatial_key, label_color_map, max_points_per_chunk=max_points_per_chunk, random_seed=0):
        rng = np.random.default_rng(random_seed)
        coords_all = []
        labels_all = []
        colors_all = []
        for file in tqdm(chunk_files, desc='Loading 3D chunks', leave=False):
            adata = _atlas_read_coordinates(file)
            if spatial_key not in adata.obsm:
                del adata
                gc.collect()
                continue
            if color_col not in adata.obs:
                del adata
                gc.collect()
                continue
            coords = np.asarray(adata.obsm[spatial_key][:, :3])
            labels = adata.obs[color_col].astype(str).to_numpy()
            n = coords.shape[0]
            if max_points_per_chunk is not None and n > max_points_per_chunk:
                idx = rng.choice(n, size=max_points_per_chunk, replace=False)
                coords = coords[idx]
                labels = labels[idx]
            colors = [label_color_map.get(lbl, '#333333') for lbl in labels]
            coords_all.append(coords)
            labels_all.append(labels)
            colors_all.extend(colors)
            del adata
            del coords
            del labels
            gc.collect()
        coords_all = np.vstack(coords_all)
        labels_all = np.concatenate(labels_all)
        colors_all = np.array(colors_all)
        return (coords_all, labels_all, colors_all)

    def _atlas_draw_box_frame(ax, x_min, x_max, y_min, y_max, z_min, z_max, color='#B8B8B8', lw=0.8, alpha=0.35):
        corners = np.array([[x_min, y_min, z_min], [x_max, y_min, z_min], [x_max, y_max, z_min], [x_min, y_max, z_min], [x_min, y_min, z_max], [x_max, y_min, z_max], [x_max, y_max, z_max], [x_min, y_max, z_max]])
        edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
        for (i, j) in edges:
            ax.plot([corners[i, 0], corners[j, 0]], [corners[i, 1], corners[j, 1]], [corners[i, 2], corners[j, 2]], color=color, linewidth=lw, alpha=alpha, solid_capstyle='round')

    def _atlas_draw_section_plane(ax, plane, position, x_min, x_max, y_min, y_max, z_min, z_max, color, alpha=0.1, lw=1.4):
        plane = plane.lower()
        if plane == 'sagittal':
            verts = [[(position, y_min, z_min), (position, y_max, z_min), (position, y_max, z_max), (position, y_min, z_max)]]
            frame = np.array(verts[0] + [verts[0][0]])
        elif plane == 'horizontal':
            verts = [[(x_min, position, z_min), (x_max, position, z_min), (x_max, position, z_max), (x_min, position, z_max)]]
            frame = np.array(verts[0] + [verts[0][0]])
        elif plane == 'coronal':
            verts = [[(x_min, y_min, position), (x_max, y_min, position), (x_max, y_max, position), (x_min, y_max, position)]]
            frame = np.array(verts[0] + [verts[0][0]])
        else:
            raise ValueError(f'Unknown plane: {plane}')
        poly = Poly3DCollection(verts, facecolors=color, edgecolors='none', alpha=alpha, zorder=3)
        ax.add_collection3d(poly)
        ax.plot(frame[:, 0], frame[:, 1], frame[:, 2], color=color, linewidth=lw, alpha=1.0, zorder=100, solid_capstyle='round', solid_joinstyle='round')

    def _atlas_annotate_section(ax, plane, position, label, color, x_min, x_max, y_min, y_max, z_min, z_max, xytext):
        plane = plane.lower()
        if plane == 'sagittal':
            target = np.array([position, y_max, 0.5 * (z_min + z_max)])
        elif plane == 'horizontal':
            target = np.array([x_max, position, 0.5 * (z_min + z_max)])
        elif plane == 'coronal':
            target = np.array([x_max, 0.5 * (y_min + y_max), position])
        else:
            raise ValueError(f'Unknown plane: {plane}')
        (x2, y2, _) = proj3d.proj_transform(target[0], target[1], target[2], ax.get_proj())
        ax.annotate(label, xy=(x2, y2), xycoords='data', xytext=xytext, textcoords='axes fraction', arrowprops=dict(arrowstyle='-|>', lw=1.5, color=color, shrinkA=0, shrinkB=4, mutation_scale=12), fontsize=11, fontweight='bold', ha='left', va='center', color=color, annotation_clip=False, zorder=10000)

    def _atlas_extract_section_points(chunk_files, plane, position, thickness_d, color_col, spatial_key):
        plane = plane.lower()
        if plane == 'sagittal':
            cut_axis = 0
            plot_x_axis = 2
            plot_y_axis = 1
        elif plane == 'horizontal':
            cut_axis = 1
            plot_x_axis = 0
            plot_y_axis = 2
        elif plane == 'coronal':
            cut_axis = 2
            plot_x_axis = 0
            plot_y_axis = 1
        else:
            raise ValueError(f'Unknown plane: {plane}')
        half_d = thickness_d / 2.0
        coords_list = []
        labels_list = []
        for file in tqdm(chunk_files, desc=f'Extracting {plane} section', leave=False):
            adata = _atlas_read_coordinates(file)
            if spatial_key not in adata.obsm:
                del adata
                gc.collect()
                continue
            if color_col not in adata.obs:
                del adata
                gc.collect()
                continue
            coords = np.asarray(adata.obsm[spatial_key][:, :3])
            labels = adata.obs[color_col].astype(str).to_numpy()
            axis_values = coords[:, cut_axis]
            mask = np.abs(axis_values - position) <= half_d
            if mask.sum() > 0:
                coords_list.append(coords[mask])
                labels_list.append(labels[mask])
            del adata
            del coords
            del labels
            del mask
            gc.collect()
        if len(coords_list) == 0:
            return (None, None, None, None)
        coords_section = np.vstack(coords_list)
        labels_section = np.concatenate(labels_list)
        plot_x = coords_section[:, plot_x_axis]
        plot_y = coords_section[:, plot_y_axis]
        return (plot_x, plot_y, labels_section, coords_section)

    def _atlas_reorder_points_by_cluster_size(plot_x, plot_y, labels, label_count_dict=None):
        labels = np.asarray(labels)
        if label_count_dict is None:
            (unique_labels, counts) = np.unique(labels, return_counts=True)
            label_count_dict = dict(zip(unique_labels, counts))
        counts_per_point = np.array([label_count_dict.get(lbl, 0) for lbl in labels])
        order = np.argsort(-counts_per_point, kind='stable')
        return (plot_x[order], plot_y[order], labels[order], order)

    def _atlas_build_global_cluster_count_dict(section_data_dict):
        all_labels = []
        for (_, data) in section_data_dict.items():
            all_labels.append(data['labels'])
        all_labels = np.concatenate(all_labels)
        (unique_labels, counts) = np.unique(all_labels, return_counts=True)
        label_count_dict = dict(zip(unique_labels, counts))
        return label_count_dict

    def _atlas_plot_combined_sections_1x3(section_data_dict, section_settings, label_color_map, save_prefix, label_count_dict=None, point_size=2.0, point_alpha=0.9):
        (fig, axes) = plt.subplots(1, 3, figsize=(15.6, 5.2), facecolor='white')
        for (ax, sec) in zip(axes, section_settings):
            key = sec['filename']
            if key not in section_data_dict:
                ax.axis('off')
                continue
            data = section_data_dict[key]
            plot_x = data['plot_x']
            plot_y = data['plot_y']
            labels = data['labels']
            (plot_x, plot_y, labels, order) = _atlas_reorder_points_by_cluster_size(plot_x=plot_x, plot_y=plot_y, labels=labels, label_count_dict=label_count_dict)
            colors = [label_color_map.get(lbl, '#333333') for lbl in labels]
            ax.scatter(plot_x, plot_y, c=colors, s=point_size, alpha=point_alpha, edgecolors='none', linewidths=0, rasterized=True)
            if sec['flip_x']:
                ax.invert_xaxis()
            if sec['flip_y']:
                ax.invert_yaxis()
            ax.set_aspect('equal', adjustable='box')
            ax.axis('off')
            ax.text(0.02, 0.98, sec['panel_label'], transform=ax.transAxes, ha='left', va='top', fontsize=18, fontweight='bold', color='black')
            ax.text(0.5, 1.10, sec['title'], transform=ax.transAxes, ha='center', va='bottom', fontsize=16, fontweight='regular', color='#111111')
            ax.text(0.5, 1.055, sec['subtitle'], transform=ax.transAxes, ha='center', va='top', fontsize=11, fontweight='regular', color='#555555')
        plt.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.86, wspace=0.04)
        return fig

    global_color_map = _atlas_build_global_label_color_map(final_chunk_files, label_col)
    (coords_3d, labels_3d, colors_3d) = _atlas_collect_3d_points_from_chunks(final_chunk_files, label_col, spatial_key, global_color_map, max_points_per_chunk=max_points_per_chunk, random_seed=0)
    print(f'Overview: {len(coords_3d):,} displayed cells from {len(final_chunk_files)} atlas chunks')
    coords_plot = coords_3d.copy()
    (x_min, x_max) = (coords_plot[:, 0].min(), coords_plot[:, 0].max())
    (y_min, y_max) = (coords_plot[:, 1].min(), coords_plot[:, 1].max())
    (z_min, z_max) = (coords_plot[:, 2].min(), coords_plot[:, 2].max())
    x_range = x_max - x_min
    y_range = y_max - y_min
    z_range = z_max - z_min
    pad_x = 0.04 * x_range
    pad_y = 0.04 * y_range
    pad_z = 0.04 * z_range
    x_min -= pad_x
    x_max += pad_x
    y_min -= pad_y
    y_max += pad_y
    z_min -= pad_z
    z_max += pad_z
    x_range = x_max - x_min
    y_range = y_max - y_min
    z_range = z_max - z_min
    print('x:', x_min, x_max)
    print('y:', y_min, y_max)
    print('z:', z_min, z_max)
    section_settings = [{'plane': 'sagittal', 'position': 3.18, 'label': 'Sagittal\nX = 3.18', 'color': '#0072B2', 'xytext': (1.03, 0.67)}, {'plane': 'horizontal', 'position': 4.7, 'label': 'Horizontal\nY = 4.70', 'color': '#D55E00', 'xytext': (1.03, 0.54)}, {'plane': 'coronal', 'position': 8.6, 'label': 'Coronal\nZ = 8.60', 'color': '#009E73', 'xytext': (1.03, 0.41)}]
    fig = plt.figure(figsize=(9.2, 7.6))
    fig.patch.set_facecolor('white')
    ax = fig.add_subplot(111, projection='3d')
    ax.set_facecolor('white')
    _atlas_draw_box_frame(ax, x_min, x_max, y_min, y_max, z_min, z_max, color='#B8B8B8', lw=0.8, alpha=0.35)
    for sec in section_settings:
        _atlas_draw_section_plane(ax, plane=sec['plane'], position=sec['position'], x_min=x_min, x_max=x_max, y_min=y_min, y_max=y_max, z_min=z_min, z_max=z_max, color=sec['color'], alpha=0.075, lw=1.4)
    ax.scatter(coords_plot[:, 0], coords_plot[:, 1], coords_plot[:, 2], c=colors_3d, s=1.2, alpha=0.55, edgecolors='none', linewidths=0, depthshade=False, rasterized=True, zorder=10)
    for sec in section_settings:
        _atlas_draw_section_plane(ax, plane=sec['plane'], position=sec['position'], x_min=x_min, x_max=x_max, y_min=y_min, y_max=y_max, z_min=z_min, z_max=z_max, color=sec['color'], alpha=0.0, lw=1.6)
    ax.view_init(elev=22, azim=-58)
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_zlim(z_min, z_max)
    ax.set_box_aspect((x_range, y_range, z_range * 1.1))
    fig.canvas.draw()
    for sec in section_settings:
        _atlas_annotate_section(ax, plane=sec['plane'], position=sec['position'], label=sec['label'], color=sec['color'], x_min=x_min, x_max=x_max, y_min=y_min, y_max=y_max, z_min=z_min, z_max=z_max, xytext=sec['xytext'])
    ax.set_axis_off()
    ax.grid(False)
    ax.xaxis.set_pane_color((1, 1, 1, 0))
    ax.yaxis.set_pane_color((1, 1, 1, 0))
    ax.zaxis.set_pane_color((1, 1, 1, 0))
    fig.suptitle('Mouse Brain 3D Reconstruction', y=1.02, fontsize=15)
    ax.text2D(0.035, 0.955, 'a', transform=ax.transAxes, ha='left', va='top', fontsize=18, fontweight='bold', color='black')
    plt.tight_layout()
    overview = fig
    REAL_THICKNESS = thickness
    section_settings_2d = [{'plane': 'sagittal', 'position': 3.18, 'title': 'Sagittal', 'subtitle': 'X = 3.18', 'filename': 'sagittal_X_3.18', 'flip_x': True, 'flip_y': False, 'panel_label': 'b'}, {'plane': 'horizontal', 'position': 4.7, 'title': 'Horizontal', 'subtitle': 'Y = 4.70', 'filename': 'horizontal_Y_4.70', 'flip_x': False, 'flip_y': True, 'panel_label': 'c'}, {'plane': 'coronal', 'position': 8.6, 'title': 'Coronal', 'subtitle': 'Z = 8.60', 'filename': 'coronal_Z_8.60', 'flip_x': False, 'flip_y': False, 'panel_label': 'd'}]
    section_data_dict = {}
    for sec in section_settings_2d:
        x,y,labels,coords = _atlas_extract_section_points(final_chunk_files,sec['plane'],sec['position'],REAL_THICKNESS,label_col,spatial_key)
        assert x is not None, sec
        section_data_dict[sec['filename']] = dict(plot_x=x,plot_y=y,labels=labels,coords=coords)
        print(f"{sec['title']} {sec['subtitle']}: {len(x):,} cells; thickness {REAL_THICKNESS} mm")
    counts = _atlas_build_global_cluster_count_dict(section_data_dict)
    sections = _atlas_plot_combined_sections_1x3(section_data_dict,section_settings_2d,global_color_map,None,label_count_dict=counts,point_size=2.0,point_alpha=.80)
    return overview, sections

