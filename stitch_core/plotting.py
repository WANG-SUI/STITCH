"""Composable spatial plots for AnnData, with optional experiment adapters.

Plotting returns live Matplotlib figures and never changes input data. Pass
``axes`` to embed panels, and ``save`` to export explicitly. Legacy inspection
functions retain their Path return when an output_path is supplied.
"""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Sequence

_MERFISH_CLASS_COLORS = {
    1: '#4DB6AC', 2: '#26A69A', 3: '#AED581', 4: '#6200EA',
    5: '#FFCC80', 6: '#4CAF50', 8: '#1E90FF', 9: '#00BFFF',
    10: '#00BCD4', 11: '#0097A7', 12: '#FF69B4', 13: '#4169E1',
    14: '#FF1493', 15: '#DC143C', 16: '#C71585', 17: '#DAA520',
    18: '#FFD700', 19: '#8B4513', 20: '#CD853F', 21: '#A0522D',
    22: '#BC8F8F', 23: '#BA55D3', 24: '#DDA0DD', 25: '#FFFF00',
    26: '#9370DB', 27: '#6A5ACD', 28: '#6B8E23', 29: '#556B2F',
    30: '#FFCDD2', 31: '#F8BBD0', 32: '#FCE4EC', 33: '#FF8A80', 34: '#FFF0F5',
}


def _label_values(values, clean=False):
    import pandas as pd
    labels = pd.Series(values, copy=False).astype(object)
    labels = labels.where(pd.notna(labels), 'Unknown').astype(str)
    if clean:
        labels = labels.str.replace(r'\.0$', '', regex=True).replace('nan', 'Unknown')
    return labels.to_numpy()


def _panel_colors(labels, palette=None, *, na_color='#E0E0E0'):
    """Resolve a complete ordered category universe; shared by every renderer."""
    import re
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgba
    labels = list(dict.fromkeys(map(str, labels)))
    if isinstance(palette, Mapping):
        palette = {str(k): v for k, v in palette.items()}
        missing = set(labels) - set(palette) - {'Unknown'}
        if missing:
            raise ValueError(f'Palette has no colors for: {sorted(missing)}')
        colors = {k: palette.get(k, na_color) for k in labels}
    elif isinstance(palette, str) and palette == 'merfish_class':
        colors = {}
        for label in labels:
            prefix = re.match(r'^(\d+)', label)
            colors[label] = _MERFISH_CLASS_COLORS.get(int(prefix.group(1)), '#333333') if prefix else na_color
    else:
        if isinstance(palette, str) and palette == 'xenium':
            from scanpy.plotting import palettes
            source = palettes.vega_20_scanpy if len(labels) <= 20 else palettes.godsnot_102
        elif palette is None or isinstance(palette, str):
            cmap = plt.get_cmap(palette or 'tab20', max(len(labels), 1))
            source = [cmap(i) for i in range(len(labels))]
        else:
            source = list(palette)
        if len(source) < len(labels):
            raise ValueError(f'Palette needs at least {len(labels)} colors.')
        colors = dict(zip(labels, source))
    if 'Unknown' in colors and not (isinstance(palette, Mapping) and 'Unknown' in palette):
        colors['Unknown'] = na_color
    for color in colors.values():
        to_rgba(color)
    return colors


def resolve_palette(items, label_key, palette=None, *, category_order=None, na_color='#E0E0E0'):
    """Return a reusable label-to-color dict without modifying AnnData.

    Explicit palette wins over ``uns[f'{label_key}_colors']``. Otherwise use
    categorical order (including unused categories), or sorted string labels.
    For string-valued subsets, resolve once on the full data and reuse the dict.
    Conflicting saved colors require an explicit palette. Nulls are 'Unknown'.
    """
    import pandas as pd
    from matplotlib.colors import to_rgba
    items = [items] if hasattr(items, 'obs') else list(items)
    clean = isinstance(palette, str) and palette == 'xenium'
    observed, categories, saved = set(), [], {}
    for item in items:
        series = item.obs[label_key]
        observed.update(_label_values(series, clean))
        names = list(_label_values(series.cat.categories, clean)) if isinstance(series.dtype, pd.CategoricalDtype) else []
        categories.extend(names)
        stored = item.uns.get(f'{label_key}_colors')
        if palette is None and stored is not None:
            if isinstance(stored, Mapping):
                pairs = {str(k): v for k, v in stored.items()}.items()
            elif names and len(stored) == len(names):
                pairs = zip(names, stored)
            else:
                raise ValueError(f'{label_key}_colors must match the categorical order.')
            for label, color in pairs:
                if label in saved and to_rgba(saved[label]) != to_rgba(color):
                    raise ValueError(f'Conflicting saved colors for {label!r}; pass palette explicitly.')
                saved[label] = color
    if category_order is not None:
        order = list(dict.fromkeys(map(str, category_order)))
        if observed - set(order) - {'Unknown'}:
            raise ValueError('category_order must include all observed categories.')
        order += sorted(observed - set(order))
    elif categories and not clean:
        order = list(dict.fromkeys(categories))
        order += sorted(observed - set(order))
    else:
        order = sorted(observed)
    # Explicit mappings need cover only labels that actually occur.
    if isinstance(palette, Mapping):
        order = [x for x in order if x in observed or x in {str(k) for k in palette}]
    colors = _panel_colors(order, palette, na_color=na_color)
    colors.update(saved)
    return colors


def _axes_grid(count, axes=None, ncols=None, figsize=None):
    import numpy as np
    import matplotlib.pyplot as plt
    if count < 1:
        raise ValueError('Provide at least one panel.')
    if axes is not None:
        flat = np.asarray(axes, dtype=object).reshape(-1)
        if len(flat) != count or len({id(ax.figure) for ax in flat}) != 1:
            raise ValueError(f'axes must contain {count} axes from one figure.')
        return flat[0].figure, flat, False
    ncols = count if ncols is None else int(ncols)
    if ncols < 1:
        raise ValueError('ncols must be positive.')
    ncols = min(ncols, count)
    nrows = (count + ncols - 1) // ncols
    fig, grid = plt.subplots(nrows, ncols, figsize=figsize or (4*ncols, 5*nrows), squeeze=False)
    for ax in grid.flat[count:]:
        ax.axis('off')
    return fig, grid.ravel()[:count], True


def _coordinates(item, spatial_key, dimensions=(0, 1)):
    import numpy as np
    coords = np.asarray(item.obsm[spatial_key])
    if coords.ndim != 2 or len(set(dimensions)) != len(dimensions) or min(dimensions) < 0 or max(dimensions) >= coords.shape[1]:
        raise ValueError('dimensions must select distinct columns of the coordinate array.')
    coords = coords[:, dimensions]
    if not np.isfinite(coords).all():
        raise ValueError(f'{spatial_key} contains nonfinite coordinates.')
    return coords


def _bounds(coordinates, padding=.03):
    import numpy as np
    nonempty = [x for x in coordinates if len(x)]
    if not nonempty:
        return (0., 1.), (0., 1.)
    xy = np.concatenate(nonempty)
    lo, hi = xy.min(0), xy.max(0)
    pad = np.maximum((hi-lo)*padding, 1e-6)
    return (lo[0]-pad[0], hi[0]+pad[0]), (lo[1]-pad[1], hi[1]+pad[1])


def _spatial_colors(items, label_key, gene, color, palette, category_order,
                    layer, use_raw, vmin, vmax, norm, na_color):
    import numpy as np
    import pandas as pd
    from scipy.sparse import issparse
    from matplotlib.colors import Normalize
    if sum(x is not None for x in (color, label_key, gene)) > 1:
        raise ValueError('Choose only one of color, label_key or gene.')
    continuous_obs = None
    if color is not None:
        if color in items[0].obs:
            if pd.api.types.is_numeric_dtype(items[0].obs[color]):
                continuous_obs = color
            else:
                label_key = color
        else:
            gene = color
    if label_key is not None:
        colors = resolve_palette(items, label_key, palette, category_order=category_order, na_color=na_color)
        clean = isinstance(palette, str) and palette == 'xenium'
        labels = [_label_values(a.obs[label_key], clean) for a in items]
        shown = set().union(*(set(x) for x in labels))
        return [[colors[x] for x in names] for names in labels], {k:v for k,v in colors.items() if k in shown}, None, label_key
    if gene is None and continuous_obs is None:
        return [None] * len(items), {}, None, None
    if layer is not None and use_raw:
        raise ValueError('layer and use_raw cannot be used together.')
    values = []
    for a in items:
        if continuous_obs is not None:
            value = a.obs[continuous_obs].to_numpy(dtype=float, na_value=np.nan)
        else:
            source = a.raw if use_raw else a
            if source is None:
                raise ValueError('use_raw=True requires adata.raw.')
            value = source[:, [gene]].X if layer is None else a[:, [gene]].layers[layer]
            value = value.toarray() if issparse(value) else np.asarray(value)
        values.append(np.asarray(value).ravel())
    if norm is not None and (vmin is not None or vmax is not None):
        raise ValueError('Pass norm or vmin/vmax, not both.')
    if norm is None:
        finite = np.concatenate(values)
        finite = finite[np.isfinite(finite)]
        norm = Normalize(vmin if vmin is not None else (finite.min() if len(finite) else 0.),
                         vmax if vmax is not None else (finite.max() if len(finite) else 1.))
    return values, None, norm, gene or continuous_obs


def _scatter(ax, xy, colors, *, point_size=3, alpha=1., cmap='viridis', norm=None,
             rasterized=True, na_color='#E0E0E0', scatter_kwargs=None):
    import copy
    import matplotlib.pyplot as plt
    options = dict(s=point_size, alpha=alpha, edgecolors='none', rasterized=rasterized)
    options.update(scatter_kwargs or {})
    if norm is not None:
        cmap = copy.copy(plt.get_cmap(cmap))
        cmap.set_bad(na_color)
        options.update(cmap=cmap, norm=norm, plotnonfinite=True)
    return ax.scatter(*xy.T, c=colors, **options)


def _spatial_axis(ax, limits, *, show_axes=False, invert_x=False, invert_y=False, title=None):
    ax.set(aspect='equal', xlim=limits[0], ylim=limits[1])
    ax.xaxis.set_inverted(invert_x)
    ax.yaxis.set_inverted(invert_y)
    if title is not None:
        ax.set_title(title)
    if show_axes:
        ax.set_axis_on()
        ax.set(xlabel='x', ylabel='y')
    else:
        ax.set_axis_off()


def _legend(fig, colors, columns=5, loc='lower center', *, fontsize=8, adjust=False, bbox_to_anchor=None):
    from matplotlib.lines import Line2D
    if not colors:
        return
    if columns < 1:
        raise ValueError('legend_columns must be positive.')
    handles = [Line2D([], [], marker='o', color=c, linestyle='', label=k) for k,c in colors.items()]
    fig.legend(handles=handles, loc=loc, ncol=min(columns, len(colors)), frameon=False,
               fontsize=fontsize, bbox_to_anchor=bbox_to_anchor)
    if adjust and loc == 'lower center':
        fig.subplots_adjust(bottom=min(.45, .05+.045*((len(colors)+columns-1)//columns)))


def _save_figure(fig, save, dpi=220):
    if save is not None:
        path = Path(save)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=dpi, bbox_inches='tight')
    return fig


def plot_spatial_panels(items, titles=None, *, spatial_key='spatial', label_key=None,
                        gene=None, palette=None, point_size=3, figsize=None,
                        alpha=1., invert_y=False, legend_columns=5, cmap='viridis',
                        color=None, axes=None, ncols=None, dimensions=(0, 1),
                        show_axes=False, show_legend=True, legend_loc='lower center',
                        colorbar=True, category_order=None, na_color='#E0E0E0',
                        layer=None, use_raw=False, vmin=None, vmax=None, norm=None,
                        share_limits=True, xlim=None, ylim=None, invert_x=False,
                        rasterized=True, scatter_kwargs=None, save=None, dpi=220):
    """Draw one or more AnnData panels; return their live Matplotlib Figure.

    ``color`` selects an obs column (categorical or numeric) or a gene. The
    explicit ``label_key``/``gene`` arguments remain supported. With none,
    draw an uncolored point cloud. Expression defaults to .X; layer and
    use_raw are exclusive. All continuous panels share one normalization.
    ``axes`` may be one Axes or an array matching the number of items.
    Sizes are pt²; coordinate bounds use the input's units. Inputs, saved
    palettes, global plotting styles and random state are never modified.
    """
    items = [items] if hasattr(items, 'obs') else list(items)
    titles = [''] * len(items) if titles is None else list(titles)
    if not items or len(titles) != len(items):
        raise ValueError('Provide one title per dataset.')
    if len(dimensions) != 2:
        raise ValueError('Spatial panels require two dimensions.')
    xy = [_coordinates(a, spatial_key, dimensions) for a in items]
    values, colors, norm, color_label = _spatial_colors(items, label_key, gene, color, palette,
        category_order, layer, use_raw, vmin, vmax, norm, na_color)
    fig, flat, created = _axes_grid(len(items), axes, ncols, figsize)
    shared = _bounds(xy)
    for ax, coords, values_i, title in zip(flat, xy, values, titles):
        artist = _scatter(ax, coords, values_i, point_size=point_size, alpha=alpha, cmap=cmap,
                          norm=norm, rasterized=rasterized, na_color=na_color, scatter_kwargs=scatter_kwargs)
        limits = shared if share_limits else _bounds([coords])
        _spatial_axis(ax, (limits[0] if xlim is None else xlim, limits[1] if ylim is None else ylim), show_axes=show_axes,
                      invert_x=invert_x, invert_y=invert_y, title=title)
    if colors is None and colorbar:
        fig.colorbar(artist, ax=list(flat), label=color_label, shrink=.7)
    elif show_legend:
        _legend(fig, colors, legend_columns, legend_loc, adjust=created)
    return _save_figure(fig, save, dpi)


def plot_slices(adata, generated, config=None, time=None, label_key=None, *, palette=None,
                point_size=3, zoom_bounds=None, zoom_point_size=None, titles=None,
                show_axes=True, show_legend=False, legend_columns=5, figsize=None,
                source=None, target=None, slice_key=None, spatial_key=None, axes=None,
                alpha=1., invert_y=False, gene=None, layer=None, use_raw=False,
                cmap='viridis', vmin=None, vmax=None, norm=None, category_order=None,
                na_color='#E0E0E0', rasterized=True, legend_loc='lower center', save=None, dpi=220):
    """Plot two observed boundaries and a generated slice, optionally with a zoom.

    Supply config as before, or source/target/slice_key directly. ``generated``
    is a time-to-AnnData mapping. ``axes`` must contain 3 axes, or 6 with zoom.
    Explicit save overrides the legacy config.outputs.figure_dir destination.
    """
    import numpy as np
    from matplotlib.patches import Rectangle
    source = source if source is not None else (config.task.source if config else None)
    target = target if target is not None else (config.task.target if config else None)
    slice_key = slice_key or (config.data.slice_key if config else None)
    spatial_key = spatial_key or (config.data.spatial_key if config else 'spatial')
    if source is None or target is None or slice_key is None or not generated:
        raise ValueError('Provide source, target, slice_key and generated slices.')
    time = min(generated, key=lambda t: abs(t-.5)) if time is None else time
    values = adata.obs[slice_key].astype(str)
    items = [adata[values == str(source)], generated[time], adata[values == str(target)]]
    virtual_name = config.outputs.slice_name(time) if config else f't = {time:g}'
    titles = [source, virtual_name, target] if titles is None else list(titles)
    if len(titles) != 3:
        raise ValueError('titles must contain source, virtual and target titles.')
    if zoom_bounds is not None:
        xmin, xmax, ymin, ymax = zoom_bounds
        if not (xmin < xmax and ymin < ymax):
            raise ValueError('zoom_bounds must be increasing xmin, xmax, ymin, ymax.')
    rows = 2 if zoom_bounds is not None else 1
    created = axes is None
    if created:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(rows, 3, figsize=figsize or ((18,10) if rows == 2 else (12,4)),
            squeeze=False, gridspec_kw={'height_ratios':[1.4,1]} if rows == 2 else None)
    fig, flat, _ = _axes_grid(rows*3, axes)
    palette = resolve_palette([adata, generated[time]], label_key, palette,
        category_order=category_order, na_color=na_color) if label_key else palette
    limits = _bounds([_coordinates(a, spatial_key) for a in items], .05)
    kwargs = dict(spatial_key=spatial_key, label_key=label_key, gene=gene, palette=palette,
        alpha=alpha, show_legend=False, invert_y=invert_y, layer=layer, use_raw=use_raw,
        cmap=cmap, vmin=vmin, vmax=vmax, norm=norm, na_color=na_color, rasterized=rasterized)
    plot_spatial_panels(items, titles, axes=flat[:3], point_size=point_size,
        show_axes=show_axes, xlim=limits[0], ylim=limits[1], **kwargs)
    if rows == 2:
        plot_spatial_panels(items, axes=flat[3:], point_size=point_size if zoom_point_size is None else zoom_point_size,
            show_axes=True, colorbar=False, xlim=(xmin,xmax), ylim=(ymin,ymax), **kwargs)
        for ax, zoom in zip(flat[:3], flat[3:]):
            ax.set_title(ax.get_title(), fontsize=18, fontweight='bold')
            ax.add_patch(Rectangle((xmin,ymin), xmax-xmin,ymax-ymin, linewidth=1.5,
                                  edgecolor='black', facecolor='none', linestyle='--'))
            zoom.set(xlabel='', ylabel='')
            if not show_axes:
                zoom.set(xticks=[], yticks=[])
            for spine in zoom.spines.values():
                spine.set(linewidth=1.5, linestyle='--', color='black')
    if created:
        fig.tight_layout()
    if show_legend and label_key:
        shown = set().union(*(set(_label_values(a.obs[label_key])) for a in items))
        # Retain the manuscript's prominent IT/DG entries in the slice legend.
        import re
        ordered = sorted(shown, key=lambda x:(not bool(re.match(r'^0[14]',x)),x))
        _legend(fig, {x:palette[x] for x in ordered}, legend_columns, legend_loc, fontsize=10,
                bbox_to_anchor=(.5,.01) if legend_loc=='lower center' else None)
        if created and legend_loc == 'lower center':
            fig.subplots_adjust(bottom=(.26*((len(shown)+legend_columns-1)//legend_columns)+.25)/fig.get_figheight())
    if save is None and config and config.outputs.figure_dir is not None:
        save = config.resolve(config.outputs.figure_dir) / ('annotation_triplet.png' if label_key else 'slice_triplet.png')
    return _save_figure(fig, save, dpi)


def plot_repair(adata, generated, config=None, *, label_key=None, palette='xenium',
                point_size=1, invert_y=True, spatial_key=None, mask_key=None,
                density_image=None, extent=None, axes=None, figsize=None, titles=None,
                alpha=1., show_axes=None, show_legend=False, legend_columns=5,
                na_color='#E0E0E0', save=None, dpi=220):
    """Compose observed cells, repaired density and generated cells on shared axes.

    With labels, use the four-panel raw/masked/density/completed view; otherwise
    use the three-panel view. Without config provide mask_key and density_image
    (array or file), plus extent or adata.uns['rasterization_metadata'].
    """
    import numpy as np
    from PIL import Image
    spatial_key = spatial_key or (config.data.spatial_key if config else 'spatial')
    mask_key = mask_key or (config.task.mask_key if config else None)
    if mask_key is None:
        raise ValueError('Provide mask_key or config.')
    known = adata[~adata.obs[mask_key].to_numpy(dtype=bool)]
    if density_image is None:
        if config is None:
            raise ValueError('Provide density_image or config.')
        density_image = config.resolve(config.repair.filled_image)
    if isinstance(density_image, (str, Path)):
        with Image.open(density_image) as image:
            density_image = np.asarray(image.convert('L'))
    if extent is None:
        meta = adata.uns['rasterization_metadata']
        extent = (meta['x_min'],meta['x_min']+meta['w']*meta['pixel_size'],
                  meta['y_min'],meta['y_min']+meta['h']*meta['pixel_size'])
    annotated = label_key is not None
    count = 4 if annotated else 3
    fig, flat, created = _axes_grid(count, axes, figsize=figsize or ((16,6) if annotated else (12,4)))
    titles = titles or (['Raw data','Masked data','Repaired density','STITCH'] if annotated else
                        ['Observed cells','Repaired density','Virtual cells'])
    if len(titles) != count:
        raise ValueError('Provide one title per repair panel.')
    show_axes = not annotated if show_axes is None else show_axes
    colors = resolve_palette([adata, generated], label_key, palette, na_color=na_color) if annotated else None
    if annotated:
        # Preserve Xenium's cleaned numeric string labels without mutating inputs.
        items = []
        for item in (adata, known, generated):
            import anndata as ad
            view = ad.AnnData(obs=item.obs[[label_key]].copy(), obsm={spatial_key:item.obsm[spatial_key]})
            view.obs[label_key] = _label_values(item.obs[label_key], clean=palette == 'xenium' if isinstance(palette,str) else False)
            items.append(view)
        xy = _coordinates(adata, spatial_key)
        limits = ((xy[:,0].min(),xy[:,0].max()),(xy[:,1].min(),xy[:,1].max()))
        panels = [(flat[0],items[0]),(flat[1],items[1]),(flat[3],items[1]),(flat[3],items[2])]
        density_axis = flat[2]
    else:
        limits = (extent[:2], extent[2:])
        panels = [(flat[0], known),(flat[2], generated)]
        density_axis = flat[1]
    for ax, item in panels:
        plot_spatial_panels(item, spatial_key=spatial_key, label_key=label_key, palette=colors,
            axes=ax, point_size=point_size, alpha=alpha, invert_y=invert_y, show_axes=show_axes,
            show_legend=False, xlim=limits[0], ylim=limits[1], na_color=na_color)
    density_axis.imshow(density_image, origin='lower', extent=extent, cmap='gray')
    for ax, title in zip(flat, titles):
        _spatial_axis(ax, limits, invert_y=invert_y, show_axes=show_axes, title=title)
    if created:
        fig.tight_layout()
    if show_legend:
        _legend(fig, colors, legend_columns, adjust=created)
    if save is None and config and getattr(getattr(config, 'outputs', None), 'figure_dir', None) is not None:
        save = config.resolve(config.outputs.figure_dir) / 'density_repair.png'
    return _save_figure(fig, save, dpi)


def plot_annotation_slices(adata, config=None, slice_names=None, output_path=None, title='',
                           label_key=None, *, slice_key=None, spatial_key=None, **kwargs):
    """Slice-panel adapter; return Figure, or Path for a legacy output_path call."""
    import matplotlib.pyplot as plt
    slice_key = slice_key or (config.data.slice_key if config else None)
    label_key = label_key or (config.data.label_key if config else None)
    spatial_key = spatial_key or (config.data.spatial_key if config else 'spatial')
    if slice_key is None or slice_names is None:
        raise ValueError('Provide slice_key and slice_names.')
    items = [adata[adata.obs[slice_key].astype(str) == str(s)] for s in slice_names]
    if 'palette' not in kwargs:
        kwargs['palette'] = resolve_palette(adata, label_key) if label_key else None
    kwargs.setdefault('show_legend', False)
    kwargs.setdefault('alpha', .85)
    fig = plot_spatial_panels(items, list(map(str,slice_names)), spatial_key=spatial_key, label_key=label_key, **kwargs)
    fig.suptitle(title)
    if output_path is not None:
        _save_figure(fig, output_path)
        plt.close(fig)
        return Path(output_path)
    return fig


def plot_annotation_comparison(real, virtual, config=None, label_key=None, output_path=None, *, spatial_key=None, **kwargs):
    """Compare observed/generated annotations using the shared spatial renderer."""
    import matplotlib.pyplot as plt
    spatial_key = spatial_key or (config.data.spatial_key if config else 'spatial')
    label_key = label_key or (config.data.label_key if config else None)
    kwargs.setdefault('point_size', 4)
    kwargs.setdefault('alpha', .85)
    kwargs.setdefault('show_axes', True)
    kwargs.setdefault('show_legend', False)
    fig = plot_spatial_panels([real, virtual], [f'Real: true annotation, n={real.n_obs}',
        f'Virtual: predicted annotation, n={virtual.n_obs}'], spatial_key=spatial_key, label_key=label_key, **kwargs)
    if output_path is not None:
        _save_figure(fig, output_path)
        plt.close(fig)
        return Path(output_path)
    return fig


def compute_latent_umap(adata, *, latent_key='latent', neighbors=9, random_state=0,
                        min_dist=.5, spread=1., embedding_key='X_umap'):
    """Compute a UMAP on a copy; never alter the input AnnData or global seed."""
    import scanpy as sc
    result = adata.copy()
    sc.pp.neighbors(result, n_neighbors=neighbors, use_rep=latent_key, random_state=random_state)
    sc.tl.umap(result, min_dist=min_dist, spread=spread, random_state=random_state)
    if embedding_key != 'X_umap':
        result.obsm[embedding_key] = result.obsm['X_umap'].copy()
    return result


def plot_latent_umap(adata, *, slice_key, latent_key='latent', slice_names=None, titles=None,
                     neighbors=9, point_size=50, palette=None, embedding_key='X_umap',
                     recompute=False, random_state=0, min_dist=.5, spread=1., axes=None,
                     figsize=(8,7), alpha=1., save=None, dpi=220):
    """Return (Figure, AnnData), reusing a saved embedding unless recompute=True.

    If embedding_key is absent, compute on the selected slices for compatibility.
    For plotting arbitrary annotations on an embedding use plot_spatial_panels
    with spatial_key=embedding_key. Use compute_latent_umap for explicit compute.
    """
    import pandas as pd
    names = list(adata.obs[slice_key].astype(str).unique()) if slice_names is None else list(map(str,slice_names))
    titles = names if titles is None else list(titles)
    if len(titles) != len(names) or len(set(titles)) != len(titles):
        raise ValueError('Provide a distinct title for each selected slice.')
    subset = adata[adata.obs[slice_key].astype(str).isin(names)].copy()
    if subset.n_obs == 0:
        raise ValueError('No cells match slice_names.')
    if recompute or embedding_key not in subset.obsm:
        subset = compute_latent_umap(subset, latent_key=latent_key, neighbors=neighbors,
            random_state=random_state, min_dist=min_dist, spread=spread, embedding_key=embedding_key)
    subset.obs['Slice_Label'] = pd.Categorical(subset.obs[slice_key].astype(str).map(dict(zip(names,titles))),
                                              categories=titles, ordered=True)
    if palette is None:
        import matplotlib.pyplot as plt
        palette = list(plt.get_cmap('tab10').colors)
        if len(titles) > len(palette):
            palette = 'tab20'
    limits = _bounds([_coordinates(subset,embedding_key)],.05)
    fig = plot_spatial_panels(subset, spatial_key=embedding_key, label_key='Slice_Label',
        palette=palette, point_size=point_size, alpha=alpha, axes=axes, figsize=figsize,
        show_legend=False,xlim=limits[0],ylim=limits[1])
    colors = resolve_palette(subset, 'Slice_Label', palette)
    from matplotlib.lines import Line2D
    handles = [Line2D([],[],marker='o',linestyle='',color=colors[x],label=x) for x in titles]
    import numpy as np
    axis = fig.axes[0] if axes is None else np.asarray(axes,dtype=object).ravel()[0]
    axis.legend(handles=handles, loc='center left', bbox_to_anchor=(1, .5), frameon=False)
    return _save_figure(fig, save, dpi), subset


def _positive_min_gap(summary) -> float:
    import numpy as np

    z_values = summary["z_median"].to_numpy()
    gaps = np.diff(np.sort(z_values))
    gaps = gaps[gaps > 0]
    return float(gaps.min()) if len(gaps) else 1.0


def plot_z_axis_slice_spacing(
    summary,
    output_path: Path | None = None,
    title: str | None = None,
    *, axes=None, save=None, dpi=220,
):
    """Plot slice spacing; optional output_path preserves the legacy Path return."""
    import matplotlib.pyplot as plt

    fig, flat, created = _axes_grid(1, axes, figsize=(max(10.0, 0.7 * len(summary)), 4.8))
    ax = flat[0]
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
    if created:
        fig.tight_layout()
    _save_figure(fig, save if save is not None else output_path, dpi)
    if output_path is not None:
        plt.close(fig)
        return Path(output_path)
    return fig


def plot_z_axis_cell_counts(
    summary,
    output_path: Path | None = None,
    title: str | None = None,
    *, axes=None, save=None, dpi=220,
):
    """Plot cell counts; optional output_path preserves the legacy Path return."""
    import matplotlib.pyplot as plt

    bar_width = max(_positive_min_gap(summary) * 0.55, 0.1)
    colors = ["#d62728" if is_sparse else "#4c78a8" for is_sparse in summary["is_sparse"]]
    fig, flat, created = _axes_grid(1, axes, figsize=(max(10.0, 0.7 * len(summary)), 5.2))
    ax = flat[0]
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
    if created:
        fig.tight_layout()
    _save_figure(fig, save if save is not None else output_path, dpi)
    if output_path is not None:
        plt.close(fig)
        return Path(output_path)
    return fig


MODE_LABELS = {"STITCH": "STITCH", "STITCH-n": "STITCH-n"}
DEFAULT_PALETTE = {"STITCH": "#57719D", "STITCH-n": "#C68662"}

def _set_plot_theme():
    import seaborn as sns

    sns.set_theme(
        style="ticks",
        context="paper",
        font_scale=1.4,
        rc={
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 1.3,
        },
    )


def _mode_order(values):
    values = list(dict.fromkeys(values))
    preferred = [x for x in ['STITCH','STITCH-n','stitch','stitch-n'] if x in values]
    return preferred + [x for x in values if x not in preferred]


def _plot_classification_metric_panels(metrics, output_dir, palette=None, *, axes=None, y_limits=None, title=None):
    """Plot RF accuracy, ARI, and NMI across cross-validation gap sizes."""

    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns
    from matplotlib.ticker import FormatStrFormatter, MaxNLocator

    _set_plot_theme()
    palette = palette or DEFAULT_PALETTE
    df_plot = metrics.copy()
    if "Slice" in df_plot.columns:
        df_plot = df_plot[df_plot["Slice"].astype(str) != "All_Virtual_3D"]
    df_plot = df_plot.dropna(subset=["Gap_Size", "Mode", "RF_Acc", "RF_ARI", "RF_NMI"])
    df_plot["Gap_Size"] = df_plot["Gap_Size"].astype(int)

    panels = [
        ("RF_Acc", "Cell type accuracy", "classification_accuracy"),
        ("RF_ARI", "Cell type ARI", "classification_ari"),
        ("RF_NMI", "Cell type NMI", "classification_nmi"),
    ]
    mode_order = _mode_order(df_plot["Mode"])
    offsets = dict(zip(mode_order, np.linspace(-.045,.045,len(mode_order)) if len(mode_order)>1 else [0.]))
    saved = {}
    embedded = axes is not None

    for panel_index, (metric, ylabel, filename_prefix) in enumerate(panels):
        if embedded:
            ax = axes[panel_index]
            fig = ax.figure
        else:
            fig, ax = plt.subplots(figsize=(5.2, 4.5))
        summary = (
            df_plot.groupby(["Gap_Size", "Mode"])[metric]
            .agg(["mean", "std", "count"])
            .reset_index()
        )
        summary["se"] = (summary["std"] / np.sqrt(summary["count"])).fillna(0)

        for mode in mode_order:
            sub = summary[summary["Mode"] == mode].sort_values("Gap_Size")
            if sub.empty:
                continue
            ax.errorbar(
                sub["Gap_Size"].to_numpy(dtype=float) + offsets.get(mode, 0.0),
                sub["mean"].to_numpy(),
                yerr=sub["se"].to_numpy(),
                label=MODE_LABELS.get(mode, mode),
                color=palette[mode],
                marker="o",
                markersize=8.5,
                linewidth=2.6,
                elinewidth=1.5,
                capsize=4,
                capthick=1.4,
                linestyle="-",
            )

        ymin = summary["mean"].sub(summary["se"]).min()
        ymax = summary["mean"].add(summary["se"]).max()
        margin = 0.12 * (ymax - ymin + 1e-6)
        ax.set_ylim(ymin - margin, ymax + margin)
        if y_limits is not None:
            ax.set_ylim(y_limits[metric])
        if title is not None:
            ax.set_title(title, fontsize=16, pad=12)
        ax.set_ylabel(ylabel, fontsize=18)
        ax.set_xticks(sorted(df_plot['Gap_Size'].unique()))
        ax.tick_params(axis="both", labelsize=16, width=1.3, length=5)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        ax.grid(False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_linewidth(1.3)
        ax.spines["bottom"].set_linewidth(1.3)

    return saved


def _plot_raw_benchmark_summary(pcc_values, metrics, output_dir, palette=None, *, axes=None):
    """Figure 3's full-gene expression and geometry panels; methods may be added later."""
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns

    _set_plot_theme()
    palette = palette or DEFAULT_PALETTE
    order = list(dict.fromkeys(metrics["Mode"]))
    fig, flat, created = _axes_grid(6, axes, ncols=3, figsize=(13,7))
    axes = flat.reshape(2,3)
    for ax, metric in zip((axes[0, 1], axes[0, 2]), ("Gene PCC", "Cell PCC")):
        data = pcc_values[(pcc_values["Space"] == "Gene Raw") & (pcc_values["Metric"] == metric)]
        sns.boxplot(data=data, x="Gap_Size", y="Value", hue="Mode", hue_order=order,
                    palette=palette, showfliers=False, ax=ax)
        ax.set_ylabel(metric + " (all input genes)")
    for ax, column, label in [(axes[0, 0], "Raw_MSE", "MSE"),
                              (axes[1, 0], "Chamfer_Dist", "Chamfer distance"),
                              (axes[1, 1], "Hausdorff", "Hausdorff distance"),
                              (axes[1, 2], "Hausdorff_95", "HD95")]:
        sns.barplot(data=metrics, x="Gap_Size", y=column, hue="Mode", hue_order=order,
                    palette=palette, ax=ax)
        ax.set_ylabel(label)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    for ax in axes.flat:
        ax.set_xlabel("Gap size")
        if ax.get_legend() is not None:
            ax.get_legend().remove()
    fig.legend(handles, labels, loc="upper center", ncol=len(order), frameon=False)
    sns.despine()
    if created:
        fig.tight_layout(rect=[0, 0, 1, .95])
    return fig


def plot_gap_metrics(metrics, pcc_values, *, palette=None, axes=None, raw_axes=None,
                     save=None, dpi=220):
    """Return annotation-metric and expression/geometry figures for continuous gaps.

    Classification error bars are between-slice standard errors; PCC boxes use
    individual cell/gene correlations in the raw input expression space.
    """
    import matplotlib.pyplot as plt
    order = _mode_order(metrics['Mode'])
    if palette is None:
        palette = _panel_colors(order)
        palette.update({k:v for k,v in DEFAULT_PALETTE.items() if k in order})
    else:
        palette = _panel_colors(order, palette)
    with plt.rc_context():
        _set_plot_theme()
        fig, axes, created = _axes_grid(3, axes, figsize=(15,4.5))
        _plot_classification_metric_panels(metrics,None,palette,axes=axes)
        for ax in axes:
            ax.set_xlabel("Gap size")
        if created:
            fig.tight_layout(rect=(0, 0, 1, .90))
        _legend(fig, palette, columns=len(palette), loc="upper center", fontsize=12)
        raw = _plot_raw_benchmark_summary(pcc_values,metrics,None,palette,axes=raw_axes)
    if save is not None:
        if isinstance(save,(str,Path)) or len(save) != 2:
            raise ValueError('save must contain classification and expression/geometry paths.')
        for figure,path in zip((fig,raw),save):
            _save_figure(figure,path,dpi)
    return fig, raw


def _atlas_draw_box_frame(ax, x_min, x_max, y_min, y_max, z_min, z_max, color='#B8B8B8', lw=0.8, alpha=0.35):
    import numpy as np
    corners = np.array([[x_min, y_min, z_min], [x_max, y_min, z_min], [x_max, y_max, z_min], [x_min, y_max, z_min], [x_min, y_min, z_max], [x_max, y_min, z_max], [x_max, y_max, z_max], [x_min, y_max, z_max]])
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
    for (i, j) in edges:
        ax.plot([corners[i, 0], corners[j, 0]], [corners[i, 1], corners[j, 1]], [corners[i, 2], corners[j, 2]], color=color, linewidth=lw, alpha=alpha, solid_capstyle='round')


def _atlas_draw_section_plane(ax, plane, position, x_min, x_max, y_min, y_max, z_min, z_max, color, alpha=0.1, lw=1.4):
    import numpy as np
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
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
    import numpy as np
    from mpl_toolkits.mplot3d import proj3d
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


_ATLAS_PLANES = {'sagittal': (0, (2, 1)), 'horizontal': (1, (0, 2)), 'coronal': (2, (0, 1))}


def _atlas_chunks(data, spatial_key, label_key):
    """Yield coordinates/observations, opening each file only once and never X."""
    import anndata as ad
    import h5py
    from anndata.io import read_elem
    if hasattr(data, 'obs'):
        yield data
        return
    paths = [data] if isinstance(data, (str, Path)) else data
    for path in paths:
        with h5py.File(path, 'r') as handle:
            obs = read_elem(handle['obs'])
            coords = read_elem(handle['obsm'][spatial_key])
            color_key = f'{label_key}_colors'
            uns = {color_key:read_elem(handle['uns'][color_key])} if 'uns' in handle and color_key in handle['uns'] else {}
        if label_key not in obs:
            raise KeyError(f'{path}: missing annotation column {label_key!r}')
        yield ad.AnnData(obs=obs, obsm={spatial_key: coords}, uns=uns)


def load_atlas_coordinates(chunk_paths, config=None, *, spatial_key=None, label_key=None):
    """Load coordinate-only AnnData from saved chunks; preserve available obs columns.

    No expression matrices are loaded. This explicit loader is useful for repeated
    styling. For large atlases pass chunk paths directly to plot_atlas_sections
    instead, which samples the overview and retains only requested section points.
    """
    import anndata as ad
    spatial_key = spatial_key or (config.data.spatial_key if config else 'spatial')
    label_key = label_key or (config.data.label_key if config else 'class')
    chunks = list(_atlas_chunks(chunk_paths, spatial_key, label_key))
    if not chunks:
        raise ValueError('Provide at least one atlas chunk.')
    colors = resolve_palette(chunks,label_key)
    result = ad.concat(chunks, join='outer', index_unique='-')
    result.uns[f'{label_key}_colors'] = colors
    return result


def _section_specs(positions, planes, flip_x=None, flip_y=None):
    planes = [str(p).lower() for p in planes]
    if len(positions) != len(planes) or not planes:
        raise ValueError('Provide one position per anatomical plane.')
    flip_x = [p == 'sagittal' for p in planes] if flip_x is None else list(flip_x)
    flip_y = [p == 'horizontal' for p in planes] if flip_y is None else list(flip_y)
    if len(flip_x) != len(planes) or len(flip_y) != len(planes):
        raise ValueError('Provide one flip_x/flip_y flag per section.')
    specs = []
    for i, (plane, position) in enumerate(zip(planes, positions)):
        if plane not in _ATLAS_PLANES:
            raise ValueError(f'Unknown plane {plane!r}; choose from {list(_ATLAS_PLANES)}.')
        axis, dims = _ATLAS_PLANES[plane]
        specs.append(dict(plane=plane, position=float(position), axis=axis, dimensions=dims,
                          flip_x=flip_x[i], flip_y=flip_y[i]))
    return specs


def _prepare_atlas(data, spatial_key, label_key, specs, thickness, max_points, random_state):
    import anndata as ad
    import numpy as np
    import pandas as pd
    if thickness <= 0 or not np.isfinite(thickness):
        raise ValueError('thickness must be finite and positive.')
    if max_points is not None and (int(max_points) != max_points or max_points < 0):
        raise ValueError('max_points_per_chunk must be a nonnegative integer or None.')
    rng = np.random.default_rng(random_state)
    overview_coords, overview_labels, label_sources = [], [], []
    section_coords, section_labels = [[] for _ in specs], [[] for _ in specs]
    chunks = 0
    for item in _atlas_chunks(data, spatial_key, label_key):
        coords = _coordinates(item, spatial_key, (0,1,2))
        labels = _label_values(item.obs[label_key])
        # Keep only a tiny category universe and saved color metadata per chunk.
        categories = item.obs[label_key].drop_duplicates()
        label_sources.append(ad.AnnData(obs=categories.to_frame(), uns={
            k:v for k,v in item.uns.items() if k == f'{label_key}_colors'}))
        idx = rng.choice(len(coords), size=int(max_points), replace=False) if max_points is not None and len(coords) > max_points else slice(None)
        overview_coords.append(coords[idx]); overview_labels.append(labels[idx])
        for i, spec in enumerate(specs):
            mask = np.abs(coords[:,spec['axis']]-spec['position']) <= thickness/2
            section_coords[i].append(coords[mask]); section_labels[i].append(labels[mask])
        chunks += 1
    if not chunks:
        raise ValueError('Provide at least one atlas chunk.')
    def point_data(coords, labels):
        values = np.concatenate(labels)
        obs = pd.DataFrame({label_key: values}, index=[str(i) for i in range(len(values))])
        return ad.AnnData(obs=obs, obsm={spatial_key: np.concatenate(coords)})
    return point_data(overview_coords, overview_labels), [point_data(c,l) for c,l in zip(section_coords,section_labels)], label_sources


def _atlas_overview(overview, spatial_key, label_key, colors, specs, *, ax=None,
                     figsize=(9.2,7.6), point_size=1.2, alpha=.55, elevation=22,
                     azimuth=-58, title='Mouse Brain 3D Reconstruction', panel_label='a'):
    import numpy as np
    import matplotlib.pyplot as plt
    coords = _coordinates(overview, spatial_key, (0,1,2))
    if not len(coords):
        raise ValueError('The atlas overview has no points; increase max_points_per_chunk.')
    created = ax is None
    if created:
        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111, projection='3d')
    else:
        fig = ax.figure
        if not hasattr(ax, 'get_zlim'):
            raise ValueError('The overview axis must use projection="3d".')
    lo, hi = coords.min(0), coords.max(0)
    pad = np.maximum((hi-lo)*.04, 1e-6)
    lo, hi = lo-pad, hi+pad
    bounds = dict(x_min=lo[0],x_max=hi[0],y_min=lo[1],y_max=hi[1],z_min=lo[2],z_max=hi[2])
    _atlas_draw_box_frame(ax, **bounds)
    plane_colors = ['#0072B2','#D55E00','#009E73']
    visible_specs = [(i,s) for i,s in enumerate(specs) if lo[s['axis']] <= s['position'] <= hi[s['axis']]]
    for i, spec in visible_specs:
        _atlas_draw_section_plane(ax, spec['plane'],spec['position'],**bounds,color=plane_colors[i%3],alpha=.075,lw=1.4)
    ax.scatter(*coords.T, c=[colors[x] for x in _label_values(overview.obs[label_key])],
        s=point_size,alpha=alpha,edgecolors='none',linewidths=0,depthshade=False,rasterized=True,zorder=10)
    for i, spec in visible_specs:
        _atlas_draw_section_plane(ax,spec['plane'],spec['position'],**bounds,color=plane_colors[i%3],alpha=0.,lw=1.6)
    ax.view_init(elev=elevation,azim=azimuth)
    ax.set(xlim=(lo[0],hi[0]),ylim=(lo[1],hi[1]),zlim=(lo[2],hi[2]))
    ax.set_box_aspect((hi-lo)*[1,1,1.1])
    fig.canvas.draw()
    for i, spec in visible_specs:
        label = f"{spec['plane'].title()}\n{'XYZ'[spec['axis']]} = {spec['position']:.2f}"
        _atlas_annotate_section(ax,spec['plane'],spec['position'],label,plane_colors[i%3],**bounds,xytext=(1.03,.67-.13*i))
    ax.set_axis_off(); ax.grid(False)
    for axis in (ax.xaxis,ax.yaxis,ax.zaxis):
        axis.set_pane_color((1,1,1,0))
    if title:
        if created:
            fig.suptitle(title,y=1.02,fontsize=15)
        else:
            ax.set_title(title,fontsize=15,pad=16)
    if panel_label:
        ax.text2D(.035,.955,panel_label,transform=ax.transAxes,ha='left',va='top',fontsize=18,fontweight='bold')
    if created:
        fig.tight_layout()
    return fig


def _atlas_sections(sections, specs, spatial_key, label_key, colors, *, axes=None,
                    ncols=None, figsize=None, point_size=2., alpha=.8, titles=None,
                    panel_labels=None, show_axes=False):
    import numpy as np
    fig, flat, created = _axes_grid(len(sections),axes,ncols,figsize or (5.2*len(sections),5.2))
    all_labels = np.concatenate([_label_values(a.obs[label_key]) for a in sections])
    names, counts = np.unique(all_labels,return_counts=True)
    label_counts = dict(zip(names,counts))
    titles = [s['plane'].title() for s in specs] if titles is None else list(titles)
    if len(titles) != len(sections) or (panel_labels is not None and len(panel_labels) != len(sections)):
        raise ValueError('Provide one title/panel label per section.')
    for i, (ax,item,spec) in enumerate(zip(flat,sections,specs)):
        labels = _label_values(item.obs[label_key])
        order = np.argsort([-label_counts[x] for x in labels],kind='stable')
        limits = _bounds([_coordinates(item,spatial_key,spec['dimensions'])],.05)
        plot_spatial_panels(item[order], spatial_key=spatial_key,label_key=label_key,palette=colors,
            dimensions=spec['dimensions'],axes=ax,point_size=point_size,alpha=alpha,
            invert_x=spec['flip_x'],invert_y=spec['flip_y'],show_axes=show_axes,show_legend=False,
            xlim=limits[0],ylim=limits[1],scatter_kwargs={'linewidths':0})
        if not item.n_obs:
            ax.text(.5,.5,'No cells in section',transform=ax.transAxes,ha='center')
        if panel_labels:
            ax.text(.02,.98,panel_labels[i],transform=ax.transAxes,ha='left',va='top',fontsize=18,fontweight='bold')
        ax.text(.5,1.10,titles[i],transform=ax.transAxes,ha='center',va='bottom',fontsize=16)
        ax.text(.5,1.055,f"{'XYZ'[spec['axis']]} = {spec['position']:.2f}",transform=ax.transAxes,
                ha='center',va='top',fontsize=11,color='#555555')
    if created:
        fig.subplots_adjust(left=.02,right=.98,bottom=.02,top=.86,wspace=.04,hspace=.4)
    return fig


def plot_atlas_sections(chunk_paths, config=None, *, thickness=.03, max_points_per_chunk=40000,
                        positions=(3.18,4.70,8.60), planes=('sagittal','horizontal','coronal'),
                        spatial_key=None, label_key=None, palette='merfish_class',
                        point_size=2., alpha=.8, overview_point_size=1.2, overview_alpha=.55,
                        elevation=22, azimuth=-58, random_state=0, flip_x=None, flip_y=None,
                        axes=None, ncols=None, titles=None, overview_title='Mouse Brain 3D Reconstruction',
                        panel_labels=None, na_color='#E0E0E0', return_data=False, save=None, dpi=220):
    """Return (overview, sections) from chunk paths OR coordinate AnnData.

    Anatomical convention: sagittal cuts X and displays Z/Y; horizontal cuts Y
    and displays X/Z; coronal cuts Z and displays X/Y. positions and thickness
    use coordinate units. Each file is read once; expression is never loaded.
    random_state controls only overview sampling. Digital sections use all cells.
    axes=(three_dimensional_axis, section_axes) embeds the two views. save is a
    pair of output paths. return_data adds a dict of reusable coordinate AnnData.
    The historical mouse cuts/colors remain defaults; supply positions/palette
    for your own data. Empty cuts are displayed explicitly instead of failing.
    """
    spatial_key = spatial_key or (config.data.spatial_key if config else 'spatial')
    label_key = label_key or (config.data.label_key if config else 'class')
    specs = _section_specs(positions,planes,flip_x,flip_y)
    overview, sections, sources = _prepare_atlas(chunk_paths,spatial_key,label_key,specs,
                                                thickness,max_points_per_chunk,random_state)
    colors = resolve_palette(sources,label_key,palette,na_color=na_color)
    overview_ax, section_axes = (None,None) if axes is None else axes
    labels = list('abcdefghijklmnopqrstuvwxyz'[:len(specs)+1]) if panel_labels is None else panel_labels
    if len(labels) != len(specs)+1:
        raise ValueError('panel_labels must include the overview and every section.')
    first = _atlas_overview(overview,spatial_key,label_key,colors,specs,ax=overview_ax,
        point_size=overview_point_size,alpha=overview_alpha,elevation=elevation,azimuth=azimuth,
        title=overview_title,panel_label=labels[0])
    second = _atlas_sections(sections,specs,spatial_key,label_key,colors,axes=section_axes,ncols=ncols,
        point_size=point_size,alpha=alpha,titles=titles,panel_labels=labels[1:])
    if save is not None:
        if isinstance(save,(str,Path)) or len(save) != 2:
            raise ValueError('save must contain overview and section output paths.')
        for fig,path in zip((first,second),save):
            _save_figure(fig,path,dpi)
    result = (first,second)
    if return_data:
        result += ({'overview':overview,'sections':sections,'palette':colors},)
    return result


def plot_digital_sections(atlas, config=None, *, positions=(3.18,4.70,8.60), thickness=.05,
                          point_size=1., planes=('sagittal','horizontal','coronal'),
                          spatial_key=None, label_key=None, palette='merfish_class',
                          axes=None, ncols=None, alpha=1., flip_x=None, flip_y=None,
                          titles=None, show_axes=True, save=None, dpi=220):
    """Render anatomical cuts from paths or preloaded AnnData with shared colors."""
    spatial_key = spatial_key or (config.data.spatial_key if config else 'spatial')
    label_key = label_key or (config.data.label_key if config else 'class')
    specs = _section_specs(positions,planes,flip_x,flip_y)
    _,sections,sources = _prepare_atlas(atlas,spatial_key,label_key,specs,thickness,0,0)
    colors = resolve_palette(sources,label_key,palette)
    fig = _atlas_sections(sections,specs,spatial_key,label_key,colors,axes=axes,ncols=ncols,
        point_size=point_size,alpha=alpha,titles=titles,show_axes=show_axes)
    return _save_figure(fig,save,dpi)


def plot_atlas_overview(atlas, config=None, *, point_size=.2, max_points=300000,
                        elevation=15, azimuth=-65, spatial_key=None, label_key=None,
                        palette='merfish_class', batch_key='batch', observed_label='original',
                        random_state=42, axes=None, alpha=1., save=None, dpi=220):
    """Plot observed/completed coordinate data; use one view if batch_key is absent."""
    spatial_key = spatial_key or (config.data.spatial_key if config else 'spatial')
    label_key = label_key or (config.data.label_key if config else 'class')
    atlas = load_atlas_coordinates(atlas,config,spatial_key=spatial_key,label_key=label_key) if not hasattr(atlas,'obs') else atlas
    items = [atlas]
    titles = ['Completed atlas']
    if batch_key in atlas.obs:
        items.insert(0,atlas[atlas.obs[batch_key].astype(str) == observed_label])
        titles.insert(0,'Observed sections')
    colors = resolve_palette(atlas,label_key,palette)
    if axes is None:
        import matplotlib.pyplot as plt
        fig = plt.figure(figsize=(7*len(items),7))
        axes = [fig.add_subplot(1,len(items),i+1,projection='3d') for i in range(len(items))]
    fig,flat,_ = _axes_grid(len(items),axes)
    for item,ax,title in zip(items,flat,titles):
        sampled,_,_ = _prepare_atlas(item,spatial_key,label_key,[],1.,max_points,random_state)
        if sampled.n_obs:
            _atlas_overview(sampled,spatial_key,label_key,colors,[],ax=ax,point_size=point_size,
                alpha=alpha,elevation=elevation,azimuth=azimuth,title=title,panel_label=None)
        else:
            ax.set_title(f'{title}: no cells')
    return _save_figure(fig,save,dpi)


__all__ = [name for name in globals() if name.startswith("plot_")] + ["resolve_palette", "compute_latent_umap", "load_atlas_coordinates"]
