# Plot your own data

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
