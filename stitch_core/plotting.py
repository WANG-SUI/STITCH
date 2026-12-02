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


def plot_repair(adata, generated, config):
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
