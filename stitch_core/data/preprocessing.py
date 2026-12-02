"""Shared batch preparation, preserving the existing filtering and gene ranking."""
from __future__ import annotations
from pathlib import Path
from typing import Sequence
from stitch_core.configs.experiment import ExperimentConfig
from stitch_core.configs.preprocessing import DatasetInput, PreprocessingConfig


def _load_dataset(config, dataset):
    import scanpy as sc
    import scipy.sparse as sp
    from .io import prepare_fields
    adata = prepare_fields(sc.read_h5ad(config.resolve(dataset.path)), config)
    if not sp.isspmatrix_csr(adata.X):
        adata.X = sp.csr_matrix(adata.X)
    return adata


def _validate_dataset(adata, config, dataset):
    missing = []
    if config.data.slice_key not in adata.obs:
        missing.append(f"obs[{config.data.slice_key!r}]")
    for key in config.annotation.labels or (config.data.label_key,):
        if key not in adata.obs:
            missing.append(f"obs[{key!r}]")
    if config.data.spatial_key not in adata.obsm:
        missing.append(f"obsm[{config.data.spatial_key!r}]")
    if missing:
        raise KeyError(f"{dataset.name}: missing required fields: {', '.join(missing)}")


def _strip_preprocess_metadata(adata, config):
    for key in config.preprocessing.drop_obsm:
        if key in adata.obsm:
            del adata.obsm[key]
    for key in config.preprocessing.drop_layers:
        if key in adata.layers:
            del adata.layers[key]
    adata.uns.clear()
    adata.obsp.clear()
    return adata


def _preprocessed_path(config, dataset):
    return config.resolve(config.preprocessing.output_dir) / dataset.prefix / "adata_preprocessed.h5ad"


def _filter_expression(adata, preprocess: PreprocessingConfig):
    """Filter cells/genes and optionally normalize/log-transform one AnnData."""

    import scanpy as sc

    adata = adata.copy()
    sc.pp.filter_cells(adata, min_genes=preprocess.min_genes)
    sc.pp.filter_genes(adata, min_cells=preprocess.min_cells)

    if preprocess.normalization:
        sc.pp.normalize_total(adata)

    if preprocess.log1p:
        sc.pp.log1p(adata)
    return adata


def _read_gene_file(config: ExperimentConfig, path: str | None) -> list[str]:
    if path is None:
        return []
    gene_path = config.resolve(path)
    genes = []
    for line in gene_path.read_text(encoding="utf-8").splitlines():
        value = line.strip()
        if not value or value.startswith("#"):
            continue
        genes.append(value.split()[0])
    return genes


def _read_priority_gene_file(config: ExperimentConfig) -> list[str]:
    return _read_gene_file(config, config.preprocessing.priority_gene_file)


def _deduplicate_keep_order(values: Sequence[str]) -> list[str]:
    seen = set()
    ordered = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        ordered.append(value)
    return ordered


def _requested_priority_genes(config: ExperimentConfig) -> list[str]:
    return _deduplicate_keep_order(
        [*config.preprocessing.priority_genes, *_read_priority_gene_file(config)]
    )


def _gene_expression_counts(adata) -> dict[str, int]:
    import numpy as np
    import scipy.sparse as sp

    if sp.issparse(adata.X):
        counts = np.asarray((adata.X > 0).sum(axis=0)).ravel()
    else:
        counts = np.asarray((adata.X > 0).sum(axis=0)).ravel()
    return dict(zip(adata.var_names.tolist(), counts.astype(int).tolist()))


def _genes_expressed_in_every_selection_unit(
    aligned: dict,
    min_cells: int,
    group_key: str | None = None,
    groups: Sequence[str] | None = None,
) -> list[str]:
    if min_cells < 0:
        raise ValueError("min_cells_per_timepoint must be >= 0.")

    if group_key:
        requested_groups = [str(group) for group in (groups or [])]
        if not requested_groups:
            raise ValueError(
                "gene_selection_group_key was set, but gene_selection_groups is empty."
            )

        common_genes = None
        for group in requested_groups:
            group_counts = {}
            found_group = False
            for adata in aligned.values():
                if group_key not in adata.obs:
                    raise KeyError(f"{group_key!r} was not found in adata.obs.")
                mask = adata.obs[group_key].astype(str).values == group
                if not mask.any():
                    continue
                found_group = True
                counts = _gene_expression_counts(adata[mask, :])
                for gene, count in counts.items():
                    group_counts[gene] = group_counts.get(gene, 0) + count
            if not found_group:
                raise ValueError(f"No cells found for gene_selection group {group!r}.")
            usable = {gene for gene, count in group_counts.items() if count >= min_cells}
            common_genes = usable if common_genes is None else common_genes & usable
        if not common_genes:
            raise ValueError(
                "No genes passed min_cells_per_timepoint across all selected groups. "
                "Lower preprocessing.min_cells_per_timepoint or inspect input sparsity."
            )
        first_order = next(iter(aligned.values())).var_names.tolist()
        return [gene for gene in first_order if gene in common_genes]

    common_genes = None
    for adata in aligned.values():
        counts = _gene_expression_counts(adata)
        usable = {gene for gene, count in counts.items() if count >= min_cells}
        common_genes = usable if common_genes is None else common_genes & usable
    if not common_genes:
        raise ValueError(
            "No genes passed min_cells_per_timepoint across all selected datasets. "
            "Lower preprocessing.min_cells_per_timepoint or inspect input sparsity."
        )
    first_order = next(iter(aligned.values())).var_names.tolist()
    return [gene for gene in first_order if gene in common_genes]


def _hvg_ranked_genes(adata) -> list[str]:
    import pandas as pd

    var = adata.var.copy()
    var["_gene"] = adata.var_names
    if "highly_variable_rank" in var:
        ranked = var.sort_values("highly_variable_rank", na_position="last")
    elif "dispersions_norm" in var:
        ranked = var.sort_values("dispersions_norm", ascending=False, na_position="last")
    elif "variances_norm" in var:
        ranked = var.sort_values("variances_norm", ascending=False, na_position="last")
    elif "highly_variable" in var:
        ranked = pd.concat([var[var["highly_variable"]], var[~var["highly_variable"]]])
    else:
        ranked = var
    return ranked["_gene"].tolist()


def _selection_unit_adatas(
    aligned: dict,
    group_key: str | None = None,
    groups: Sequence[str] | None = None,
) -> list:
    if not group_key:
        return [adata for adata in aligned.values() if adata.n_obs > 0]

    requested_groups = [str(group) for group in (groups or [])]
    if not requested_groups:
        raise ValueError("gene_selection_group_key was set, but gene_selection_groups is empty.")

    units = []
    for group in requested_groups:
        found_group = False
        for adata in aligned.values():
            if group_key not in adata.obs:
                raise KeyError(f"{group_key!r} was not found in adata.obs.")
            mask = adata.obs[group_key].astype(str).values == group
            if mask.any():
                found_group = True
                units.append(adata[mask, :].copy())
        if not found_group:
            raise ValueError(f"No cells found for gene_selection group {group!r}.")
    return units


def _slice_moran_scores(adata, *, spatial_key, n_neighbors=6, coord_type="generic"):
    """Squidpy Moran I on native XY, including all candidate genes."""
    import numpy as np
    import squidpy as sq
    import scipy.sparse as sp
    scores = np.full(adata.n_vars, np.nan)
    if adata.n_obs < 3 or not adata.n_vars:
        return scores
    unit = adata.copy()
    unit.obsm[spatial_key] = np.asarray(unit.obsm[spatial_key])[:, :2].copy()
    sq.gr.spatial_neighbors(unit, spatial_key=spatial_key, coord_type=coord_type,
                            n_neighs=min(n_neighbors, unit.n_obs - 1))
    sq.gr.spatial_autocorr(unit, mode="moran", genes=unit.var_names.tolist(),
                          transformation=True, n_perms=None, use_raw=False)
    scores[:] = unit.uns["moranI"]["I"].reindex(unit.var_names).to_numpy()
    x = unit.X
    mean = np.asarray(x.mean(axis=0)).ravel()
    second = np.asarray(x.multiply(x).mean(axis=0)).ravel() if sp.issparse(x) else np.mean(np.asarray(x) ** 2, axis=0)
    scores[np.isclose(second - mean ** 2, 0, atol=1e-14, rtol=0)] = np.nan
    scores[~np.isfinite(scores)] = np.nan
    return scores


def _svg_ranking(units, genes, *, spatial_key, n_neighbors=6, coord_type="generic"):
    import numpy as np
    import pandas as pd
    genes = list(genes)
    ranks, valid = [], []
    for unit in units:
        scores = _slice_moran_scores(unit[:, genes], spatial_key=spatial_key,
                                     n_neighbors=n_neighbors, coord_type=coord_type)
        finite = np.isfinite(scores)
        order = sorted(range(len(genes)), key=lambda i: (not finite[i], -scores[i] if finite[i] else 0, genes[i]))
        rank = np.full(len(genes), float(len(genes) + 1))
        for position, index in enumerate(order, 1):
            if finite[index]:
                rank[index] = position
        ranks.append(rank)
        valid.append(finite)
    if not ranks:
        raise ValueError("No observed spatial slices available for SVG ranking.")
    frame = pd.DataFrame({"gene": genes, "mean_rank": np.mean(ranks, axis=0),
                          "valid_slices": np.sum(valid, axis=0).astype(int)})
    return frame.sort_values(["mean_rank", "gene"], kind="stable").reset_index(drop=True)


def preprocess_expression(adata, observed_mask, *, spatial_key="spatial", slice_key=None,
                          n_top_genes=None, min_cells=3, n_neighbors=6,
                          coord_type="generic", expression_layer=None, normalize=False,
                          target_sum=1e4, log1p=False, scale=False):
    """Fit SVG selection/scaling on observations, retaining every input cell.

    TopN returns ranked candidates; None preserves all input genes and order.
    Normalize/log flags explicitly describe transformations of the supplied data.
    """
    import numpy as np
    import scanpy as sc
    from sklearn.preprocessing import StandardScaler
    observed = np.asarray(observed_mask, dtype=bool)
    if observed.shape != (adata.n_obs,) or not observed.any():
        raise ValueError("observed_mask must select at least one input cell.")
    if coord_type not in {"generic", "grid"} or n_neighbors < 1 or min_cells < 0:
        raise ValueError("Invalid SVG graph or candidate filtering settings.")
    if n_top_genes is not None and n_top_genes < 1:
        raise ValueError("n_top_genes must be positive or None.")
    result = adata.copy()
    if expression_layer is not None:
        result.X = result.layers[expression_layer].copy()
    counts = np.asarray((result.X[observed] > 0).sum(axis=0)).ravel()
    candidates = result.var_names[counts >= min_cells].tolist()
    if not candidates:
        raise ValueError("No genes pass observed-cell min_cells.")
    if normalize:
        sc.pp.normalize_total(result, target_sum=target_sum)
    if log1p:
        sc.pp.log1p(result)
    obs = result[observed]
    units = [obs] if slice_key is None else [obs[obs.obs[slice_key].astype(str) == label]
             for label in sorted(obs.obs[slice_key].astype(str).unique())]
    ranking = _svg_ranking(units, candidates, spatial_key=spatial_key,
                            n_neighbors=n_neighbors, coord_type=coord_type)
    if n_top_genes is not None:
        if n_top_genes > len(ranking):
            raise ValueError(f"Requested {n_top_genes} genes but only {len(ranking)} observed candidates pass.")
        result = result[:, ranking.gene.iloc[:n_top_genes].tolist()].copy()
    if scale:
        import scipy.sparse as sp
        x = result.X.toarray() if sp.issparse(result.X) else np.asarray(result.X)
        scaler = StandardScaler().fit(x[observed])
        result.X = scaler.transform(x).astype(np.float32)
        result.var["expression_mean"] = scaler.mean_
        result.var["expression_scale"] = scaler.scale_
    result.uns["svg_preprocessing"] = {
        "protocol": "observed_only_squidpy_moran_equal_slice_mean_rank_v1",
        "observed_cells": int(observed.sum()), "candidate_genes": len(candidates),
        "spatial_key": spatial_key, "slice_key": slice_key or "",
        "n_neighbors": n_neighbors, "coord_type": coord_type, "dimensions": "native_xy",
        "transformation": True, "min_cells": min_cells,
        "normalize": normalize, "target_sum": target_sum, "log1p": log1p,
        "scale": scale, "output_order": "input" if n_top_genes is None else "svg_rank",
        "ranking": ranking.copy(),
    }
    return result, ranking


def _moran_like_svg_scores(adata, config):
    return _slice_moran_scores(adata, spatial_key=config.data.spatial_key,
                              n_neighbors=config.preprocessing.svg_n_neighbors,
                              coord_type=config.preprocessing.svg_coord_type)


def _svg_ranked_genes(config, aligned, usable_genes, *, return_ranking=False):
    units = []
    for adata in _selection_unit_adatas(aligned,
            group_key=config.preprocessing.gene_selection_group_key,
            groups=config.preprocessing.gene_selection_groups):
        labels = adata.obs[config.data.slice_key].astype(str)
        units.extend(adata[labels == label] for label in sorted(labels.unique()))
    ranking = _svg_ranking(units, usable_genes, spatial_key=config.data.spatial_key,
                           n_neighbors=config.preprocessing.svg_n_neighbors,
                           coord_type=config.preprocessing.svg_coord_type)
    return ranking if return_ranking else ranking.gene.tolist()


def _rank_genes_for_preprocessing(
    config: ExperimentConfig,
    combined_usable,
    aligned: dict,
    usable_genes: Sequence[str],
) -> tuple[list[str], str]:
    import scanpy as sc

    method = config.preprocessing.gene_ranking_method.lower()
    if method == "hvg":
        sc.pp.highly_variable_genes(
            combined_usable,
            n_top_genes=min(config.preprocessing.candidate_gene_count, len(usable_genes)),
            batch_key=config.preprocessing.preprocess_batch_key,
            subset=False,
        )
        return _hvg_ranked_genes(combined_usable), method
    if method == "svg":
        return _svg_ranked_genes(config, aligned, usable_genes), method
    raise ValueError("gene_ranking_method must be 'hvg' or 'svg'.")


def dataset_batch_label(adata, config: ExperimentConfig, dataset: DatasetInput) -> str:
    """Resolve a dataset-level batch label from uns, falling back to the dataset name."""

    if config.preprocessing.fallback_batch_from_uns and "batch" in adata.uns:
        value = adata.uns["batch"]
        if isinstance(value, (list, tuple)) and len(value) == 1:
            value = value[0]
        return str(value)
    return dataset.name


def prepare_joint_preprocess_view(config: ExperimentConfig, filtered: dict, dataset_order: Sequence[DatasetInput]):
    """Align all datasets to common var.index and concatenate only for gene selection."""

    import scanpy as sc

    common_genes = None
    for adata in filtered.values():
        genes = list(adata.var_names)
        common_genes = genes if common_genes is None else [gene for gene in common_genes if gene in set(genes)]
    if not common_genes:
        raise ValueError("No common genes were found across filtered datasets.")

    aligned = {}
    for dataset in dataset_order:
        adata = filtered[dataset.name][:, common_genes].copy()
        if config.preprocessing.batch_key in adata.obs:
            adata.obs[config.preprocessing.preprocess_batch_key] = adata.obs[config.preprocessing.batch_key].astype(str).values
        else:
            adata.obs[config.preprocessing.preprocess_batch_key] = dataset_batch_label(adata, config, dataset)
        aligned[dataset.name] = adata

    combined = sc.concat(
        aligned,
        join="outer",
        label="_dataset",
        index_unique="-",
    )
    return combined, common_genes, aligned


def common_var_index(adatas: dict) -> list[str]:
    """Return the ordered var.index intersection, preserving the first dataset order."""

    common = None
    for adata in adatas.values():
        genes = list(adata.var_names)
        common = genes if common is None else [gene for gene in common if gene in set(genes)]
    if not common:
        raise ValueError("No common genes were found across input datasets.")
    return common


def validate_expression_states(config: ExperimentConfig, datasets: Sequence[DatasetInput]) -> str:
    allowed = {"raw", "normalized", "log1p", "unknown"}
    states = {dataset.name: dataset.expression_state.lower() for dataset in datasets}
    invalid = {name: state for name, state in states.items() if state not in allowed}
    if invalid:
        raise ValueError(f"Invalid expression_state values: {invalid}")

    unique_states = set(states.values())
    if config.preprocessing.require_known_expression_state and "unknown" in unique_states:
        raise ValueError(
            "All DatasetInput.expression_state values must be known before preprocessing. "
            "Use 'raw', 'normalized', or 'log1p'."
        )
    if config.preprocessing.require_consistent_expression_state and len(unique_states) > 1:
        raise ValueError(
            "Mixed expression states are not allowed for joint preprocessing: "
            + ", ".join(f"{name}={state}" for name, state in states.items())
        )

    state = next(iter(unique_states))
    if state == "log1p" and config.preprocessing.log1p:
        raise ValueError("Input datasets are already log1p; set preprocessing.log1p=False.")
    if state in {"normalized", "log1p"} and config.preprocessing.normalization:
        raise ValueError(
            f"Input datasets are marked as {state}; set preprocessing.normalization=False "
            "unless you intentionally provide raw counts."
        )
    return state


def select_common_genes_for_preprocessing(
    config: ExperimentConfig,
    combined,
    common_genes: Sequence[str],
    aligned: dict | None = None,
):
    """Select a shared ordered gene set with priority genes plus ranked genes."""

    if aligned is None:
        raise ValueError("Gene selection requires aligned datasets.")
    if config.preprocessing.priority_policy != "keep_if_in_candidate_pool":
        raise ValueError(
            "Only priority_policy='keep_if_in_candidate_pool' is currently supported."
        )
    if config.preprocessing.target_gene_count <= 0:
        raise ValueError("target_gene_count must be > 0.")
    if config.preprocessing.candidate_gene_count <= 0:
        raise ValueError("candidate_gene_count must be > 0.")

    if config.preprocessing.gene_ranking_method.lower() == "svg":
        observed = {}
        for name, adata in aligned.items():
            labels = adata.obs[config.data.slice_key].astype(str)
            keep = ~labels.isin([str(value) for value in config.task.heldout])
            if config.task.training_slices:
                keep &= labels.isin([str(value) for value in config.task.training_slices])
            if keep.any():
                observed[name] = adata[keep].copy()
        if not observed:
            raise ValueError("No observed training cells available for SVG selection.")
        usable = _genes_expressed_in_every_selection_unit(
            observed, min_cells=max(config.preprocessing.min_cells, config.preprocessing.min_cells_per_timepoint),
            group_key=config.preprocessing.gene_selection_group_key,
            groups=config.preprocessing.gene_selection_groups)
        ranking = _svg_ranked_genes(config, observed, usable, return_ranking=True)
        ranked = ranking.gene.tolist()
        combined.uns["svg_preprocessing"] = {
            "protocol": "observed_only_squidpy_moran_equal_slice_mean_rank_v1",
            "observed_cells": sum(adata.n_obs for adata in observed.values()),
            "candidate_genes": len(usable), "ranking": ranking.copy(),
            "n_neighbors": config.preprocessing.svg_n_neighbors,
            "coord_type": config.preprocessing.svg_coord_type,
            "spatial_key": config.data.spatial_key, "slice_key": config.data.slice_key,
            "dimensions": "native_xy", "transformation": True, "output_order": "svg_rank",
        }
        count = config.preprocessing.target_gene_count
        if count > len(ranked):
            raise ValueError(f"Requested {count} genes but only {len(ranked)} observed candidates pass.")
        return ranked[:count], [], "svg_observed_mean_rank", ranked[:config.preprocessing.candidate_gene_count]

    usable_genes = _genes_expressed_in_every_selection_unit(
        aligned,
        min_cells=config.preprocessing.min_cells_per_timepoint,
        group_key=config.preprocessing.gene_selection_group_key,
        groups=config.preprocessing.gene_selection_groups,
    )
    usable_gene_set = set(usable_genes)
    combined_usable = combined[:, usable_genes].copy()
    ranked_genes, ranking_method = _rank_genes_for_preprocessing(
        config,
        combined_usable,
        aligned,
        usable_genes,
    )
    ranked_genes = [gene for gene in ranked_genes if gene in usable_gene_set]
    candidate_pool = ranked_genes[: config.preprocessing.candidate_gene_count]
    candidate_pool_set = set(candidate_pool)

    priority_requested = _requested_priority_genes(config)
    priority_kept = [gene for gene in priority_requested if gene in candidate_pool_set]
    priority_selected = priority_kept[: config.preprocessing.target_gene_count]
    priority_overflow = priority_kept[config.preprocessing.target_gene_count :]
    missing_priority = [
        gene for gene in priority_requested if gene not in candidate_pool_set
    ] + priority_overflow

    priority_kept_set = set(priority_selected)
    ranked_fill = [gene for gene in ranked_genes if gene not in priority_kept_set]
    fill_count = max(
        config.preprocessing.target_gene_count - len(priority_selected),
        0,
    )
    selected_genes = priority_selected + ranked_fill[:fill_count]

    if not selected_genes:
        raise ValueError("No genes selected during preprocessing.")
    return selected_genes, missing_priority, f"priority_{ranking_method}", candidate_pool


def preprocess_datasets(
    config: ExperimentConfig,
    datasets: Sequence[DatasetInput] | None = None,
) -> dict[str, Path]:
    """Filter all time points and write outputs with the same ordered genes."""

    import pandas as pd
    import scanpy as sc

    datasets = list(datasets or config.preprocessing.datasets)
    if not datasets:
        raise ValueError("No datasets configured for preprocessing.")

    expression_state = validate_expression_states(config, datasets)
    raw_adatas = {}
    rows = []
    for dataset in datasets:
        adata_raw = _load_dataset(config, dataset)
        _validate_dataset(adata_raw, config, dataset)
        raw_adatas[dataset.name] = adata_raw
        rows.append(
            {
                "dataset": dataset.name,
                "expression_state": dataset.expression_state,
                "dataset_batch_label": dataset_batch_label(adata_raw, config, dataset),
                "raw_cells": int(adata_raw.n_obs),
                "raw_genes": int(adata_raw.n_vars),
            }
        )

    shared_genes = common_var_index(raw_adatas)
    filtered = {}
    for row in rows:
        dataset = next(item for item in datasets if item.name == row["dataset"])
        adata_common = raw_adatas[dataset.name][:, shared_genes].copy()
        if config.preprocessing.gene_ranking_method.lower() == "svg":
            # Cell QC is fixed on full input expression before gene selection.
            adata_filtered = adata_common.copy()
            sc.pp.filter_cells(adata_filtered, min_genes=config.preprocessing.min_genes)
            if config.preprocessing.normalization:
                sc.pp.normalize_total(adata_filtered, target_sum=1e4)
            if config.preprocessing.log1p:
                sc.pp.log1p(adata_filtered)
        else:
            adata_filtered = _filter_expression(adata_common, config.preprocessing)
        adata_filtered = _strip_preprocess_metadata(adata_filtered, config)
        filtered[dataset.name] = adata_filtered
        row["common_genes_initial"] = len(shared_genes)
        row["filtered_cells"] = int(adata_filtered.n_obs)
        row["filtered_genes"] = int(adata_filtered.n_vars)

    combined, common_genes, aligned = prepare_joint_preprocess_view(config, filtered, datasets)
    selected_genes, missing_priority, gene_selection, candidate_genes = (
        select_common_genes_for_preprocessing(
            config,
            combined,
            common_genes,
            aligned,
        )
    )

    output_root = config.resolve(config.preprocessing.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    gene_path = output_root / "common_genes.txt"
    gene_path.write_text("\n".join(selected_genes) + "\n", encoding="utf-8")
    candidate_path = output_root / "candidate_genes.txt"
    candidate_path.write_text("\n".join(candidate_genes) + "\n", encoding="utf-8")
    paths: dict[str, Path] = {"common_genes": gene_path, "candidate_genes": candidate_path}
    if missing_priority:
        missing_path = output_root / "missing_priority_genes.txt"
        missing_path.write_text("\n".join(missing_priority) + "\n", encoding="utf-8")
        paths["missing_priority_genes"] = missing_path

    output_adatas = {}
    for row in rows:
        dataset = next(item for item in datasets if item.name == row["dataset"])
        adata_out = aligned[dataset.name][:, selected_genes].copy()
        if config.preprocessing.preprocess_batch_key in adata_out.obs:
            del adata_out.obs[config.preprocessing.preprocess_batch_key]
        if "svg_preprocessing" in combined.uns:
            adata_out.uns["svg_preprocessing"] = combined.uns["svg_preprocessing"].copy()
        adata_out.var_names = selected_genes
        adata_out.obs[config.preprocessing.combined_dataset_key] = dataset.name
        output_path = _preprocessed_path(config, dataset)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        adata_out.write_h5ad(output_path)
        output_adatas[dataset.name] = adata_out
        row["gene_selection"] = gene_selection
        row["gene_ranking_method"] = config.preprocessing.gene_ranking_method.lower()
        row["validated_expression_state"] = expression_state
        row["common_genes_before_selection"] = len(common_genes)
        row["candidate_genes"] = len(candidate_genes)
        row["selected_genes"] = len(selected_genes)
        row["missing_priority_genes"] = len(missing_priority)
        row["output_path"] = str(output_path)
        paths[dataset.name] = output_path

    combined_out = sc.concat(
        output_adatas,
        join="outer",
        index_unique="-",
    )
    combined_path = output_root / config.preprocessing.combined_output_name
    if "svg_preprocessing" in combined.uns:
        combined_out.uns["svg_preprocessing"] = combined.uns["svg_preprocessing"].copy()
    combined_out.write_h5ad(combined_path)
    paths["combined"] = combined_path

    summary_path = output_root / "preprocess_summary.csv"
    pd.DataFrame(rows).to_csv(summary_path, index=False)
    paths["summary"] = summary_path
    return paths


def merge_completed_datasets(config, completed_files=None):
    """Combine explicitly completed datasets with the remaining prepared datasets.

    Provide a dataset-name to path mapping after running several reconstruction
    tasks; the default mapping contains this configuration's completed task only.
    """
    import scanpy as sc
    completed_files = ({config.data.dataset_name: config.resolve(config.outputs.completed_data)}
                       if completed_files is None else completed_files)
    parts = []
    for dataset in config.preprocessing.datasets:
        source = completed_files.get(dataset.name, _preprocessed_path(config, dataset))
        part = sc.read_h5ad(config.resolve(source))
        part = _strip_preprocess_metadata(part, config)
        part.obs[config.preprocessing.combined_dataset_key] = dataset.name
        parts.append(part)
    output = sc.concat(parts, join="outer", index_unique="-")
    path = config.resolve(config.outputs.combined_completed_data)
    path.parent.mkdir(parents=True, exist_ok=True)
    output.write_h5ad(path)
    return path


def inspect_datasets(config, datasets=None):
    """Write the existing per-dataset slice table and two Z-axis QC figures."""
    from stitch_core.plotting import plot_z_axis_slice_spacing, plot_z_axis_cell_counts
    import pandas as pd
    outputs = {}
    for dataset in config.preprocessing.datasets if datasets is None else datasets:
        adata = _load_dataset(config, dataset)
        _validate_dataset(adata, config, dataset)
        folder = config.resolve(config.preprocessing.qc_dir) / dataset.prefix
        folder.mkdir(parents=True, exist_ok=True)
        stats_path = folder / "expression_stats.csv"
        pd.Series(sample_expression_stats(adata)).to_csv(stats_path)
        summary = slice_z_qc_table(adata, config)
        summary.to_csv(folder / "slice_summary.csv", index=False)
        spacing = plot_z_axis_slice_spacing(summary, folder / "z_axis_slice_spacing.png",
                                           title=f"{dataset.name}: Z-axis slice spacing")
        counts = plot_z_axis_cell_counts(summary, folder / "z_axis_cell_counts.png",
                                        title=f"{dataset.name}: cell count per slice along Z")
        outputs[dataset.name] = {"summary": folder / "slice_summary.csv",
                                 "z_spacing": spacing, "z_counts": counts, "expression_stats": stats_path}
    return outputs


def slice_z_qc_table(adata, config):
    import numpy as np
    import pandas as pd

    slice_values = adata.obs[config.data.slice_key].astype(str)
    rows = []
    for slice_name in sorted(slice_values.unique().tolist()):
        sub = adata[slice_values == slice_name]
        coords = sub.obsm[config.data.spatial_key][:, :3]
        rows.append(
            {
                "slice": slice_name,
                "n_cells": int(sub.n_obs),
                "x_min": float(np.min(coords[:, 0])),
                "x_max": float(np.max(coords[:, 0])),
                "y_min": float(np.min(coords[:, 1])),
                "y_max": float(np.max(coords[:, 1])),
                "z_min": float(np.min(coords[:, 2])),
                "z_max": float(np.max(coords[:, 2])),
                "z_mean": float(np.mean(coords[:, 2])),
                "z_median": float(np.median(coords[:, 2])),
            }
        )
    if not rows:
        raise ValueError("No slices found for pre-QC.")

    summary = pd.DataFrame(rows).sort_values("z_median").reset_index(drop=True)
    summary["z_gap_prev"] = summary["z_median"].diff()
    summary["z_gap_next"] = summary["z_median"].shift(-1) - summary["z_median"]

    positive_gaps = summary["z_gap_prev"].dropna()
    positive_gaps = positive_gaps[positive_gaps > 0]
    median_gap = float(positive_gaps.median()) if len(positive_gaps) else 0.0
    large_gap_threshold = median_gap * config.preprocessing.large_z_gap_factor if median_gap > 0 else float("inf")
    summary["large_gap_prev"] = summary["z_gap_prev"] > large_gap_threshold
    summary["large_gap_next"] = summary["z_gap_next"] > large_gap_threshold

    median_cells = float(summary["n_cells"].median())
    threshold = median_cells * config.preprocessing.sparse_slice_fraction_of_median
    if config.preprocessing.sparse_slice_min_cells is not None:
        threshold = max(threshold, float(config.preprocessing.sparse_slice_min_cells))
    summary["sparse_threshold"] = threshold
    summary["is_sparse"] = summary["n_cells"] < threshold
    summary["cell_count_ratio_to_median"] = summary["n_cells"] / max(median_cells, 1.0)
    return summary


def sample_expression_stats(adata, n_cells=20000, n_genes=2000, seed=0):
    import numpy as np
    import scipy.sparse as sp
    rng = np.random.default_rng(seed)
    obs_idx = rng.choice(adata.n_obs, size=min(n_cells, adata.n_obs), replace=False)
    var_idx = rng.choice(adata.n_vars, size=min(n_genes, adata.n_vars), replace=False)
    X = adata[obs_idx, var_idx].X
    if sp.issparse(X):
        values = X.data
        row_sum_sample = np.asarray(adata[obs_idx, :].X.sum(axis=1)).ravel()
    else:
        values = X[X != 0]
        row_sum_sample = np.asarray(adata[obs_idx, :].X.sum(axis=1)).ravel()

    values = np.asarray(values)
    integer_like = np.mean(np.isclose(values, np.round(values))) if values.size else np.nan

    out = {
        "n_obs": adata.n_obs,
        "n_vars": adata.n_vars,
        "nonzero_sample": values.size,
        "integer_like_fraction": integer_like,
        "x_min": float(values.min()) if values.size else np.nan,
        "x_p50": float(np.percentile(values, 50)) if values.size else np.nan,
        "x_p95": float(np.percentile(values, 95)) if values.size else np.nan,
        "x_p99": float(np.percentile(values, 99)) if values.size else np.nan,
        "x_max": float(values.max()) if values.size else np.nan,
        "row_sum_p50": float(np.percentile(row_sum_sample, 50)),
        "row_sum_p95": float(np.percentile(row_sum_sample, 95)),
    }

    for col in ["n_counts", "total_counts"]:
        if col in adata.obs:
            obs_counts = np.asarray(adata.obs.iloc[obs_idx][col], dtype=float)
            rel_err = np.abs(row_sum_sample - obs_counts) / np.maximum(obs_counts, 1)
            out[f"row_sum_vs_{col}_median_rel_err"] = float(np.median(rel_err))
            out[f"row_sum_vs_{col}_p95_rel_err"] = float(np.percentile(rel_err, 95))

    return out
