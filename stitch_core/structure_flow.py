"""Reusable boundary matching, Structure Flow training and inference."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from scipy.sparse.csgraph import shortest_path
from sklearn.neighbors import kneighbors_graph
from torchdiffeq import odeint
from tqdm.auto import tqdm

from stitch_core.models import PlanarStructureNetwork, SpatialStructureNetwork
from stitch_core.utils import ZScoreProcessor
from .utils.checkpoint import read_checkpoint, write_checkpoint


@dataclass
class SliceMatching:
    """Physical coordinates and paired landmarks, reusable across ablations."""
    source: np.ndarray
    target: np.ndarray
    paired_source: np.ndarray
    paired_target: np.ndarray

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as handle:
            np.savez_compressed(handle, source=self.source, target=self.target,
                                paired_source=self.paired_source, paired_target=self.paired_target)
        return path

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as values:
            return cls(**{key: values[key] for key in ("source", "target", "paired_source", "paired_target")})


class StructureFlow:
    """Train and infer an XY or XYZ coordinate field.

    match is independently available for fair matching/velocity-field ablations.
    infer accepts one time or returns a time->coordinates dictionary for a sequence.
    Grid rules, raw output and merge/filter rules are configurable postprocessors.
    """

    def __init__(self, config):
        self.config = deepcopy(config)
        self.model = None
        self.matching = None
        self.history = []
        self.processor = self._make_processor()

    def _make_processor(self):
        method = self.config.structure_flow.normalization
        if method == "zscore":
            return ZScoreProcessor()
        if method == "standard":
            from sklearn.preprocessing import StandardScaler
            return StandardScaler()
        raise ValueError("Structure normalization must be zscore or standard.")

    def _fit_processor(self, matching):
        dims = self.config.structure_flow.dimensions
        self.processor.fit(np.vstack([matching.source[:, :dims], matching.target[:, :dims]]))

    def match(self, source, target, return_unfiltered=False):
        """Return independent Matching; no velocity field is trained.

        With return_unfiltered=True, return (matching, unfiltered_matching)
        from the same transport-plan samples, before the pair-distance filter.
        XY matching has no pair filter, so both returned matchings coincide.
        """
        settings = self.config.structure_flow
        key = self.config.data.spatial_key
        source_coords = np.asarray(source.obsm[key])[:, :3]
        target_coords = np.asarray(target.obsm[key])[:, :3]
        if len(source_coords) == 0 or len(target_coords) == 0:
            raise ValueError("Both boundary slices must contain observations.")
        processor = self._make_processor()
        processor.fit(np.vstack([source_coords[:, :settings.dimensions], target_coords[:, :settings.dimensions]]))
        if settings.matching == "xy_fgw" and settings.dimensions == 2:
            left, right = match_planar_slices(
                source_coords, target_coords, alpha=settings.fgw_alpha,
                coupling_method=settings.coupling_method)
            left, right = left.numpy(), right.numpy()
            unfiltered_left, unfiltered_right = left, right
        elif settings.matching == "local_fgw" and settings.dimensions == 3:
            class_key = (settings.class_key or self.config.data.label_key) if settings.use_annotations else None
            pairs = match_spatial_landmarks(
                source, target, processor, settings.n_landmarks, key, class_key,
                settings.subclass_key or class_key, self.config.runtime.device,
                fgw_alpha=settings.fgw_alpha, geodesic_neighbors=settings.geodesic_neighbors,
                filter_outliers=settings.filter_pairs, coupling_method=settings.coupling_method,
                return_unfiltered=return_unfiltered)
            left, right = pairs[:2]
            if return_unfiltered:
                unfiltered_left = processor.inverse_transform(pairs[2].cpu().numpy())
                unfiltered_right = processor.inverse_transform(pairs[3].cpu().numpy())
            left = processor.inverse_transform(left.cpu().numpy())
            right = processor.inverse_transform(right.cpu().numpy())
        else:
            raise ValueError("Use xy_fgw with dimensions=2 or local_fgw with dimensions=3.")
        matching = SliceMatching(source_coords.copy(), target_coords.copy(), left, right)
        if return_unfiltered:
            return matching, SliceMatching(source_coords.copy(), target_coords.copy(),
                                           unfiltered_left, unfiltered_right)
        return matching

    def _build_model(self):
        settings = self.config.structure_flow
        model_type = PlanarStructureNetwork if settings.dimensions == 2 else SpatialStructureNetwork
        return model_type(hidden_dim=settings.hidden_dim, num_layers=settings.num_layers,
                          num_frequencies=settings.num_frequencies).to(self.config.runtime.device)

    def train(self, source=None, target=None, matching=None, model=None):
        """Fit a field, or prepare direct interpolation without neural training."""
        self.matching = matching if matching is not None else self.match(source, target)
        self._fit_processor(self.matching)
        self.history = []
        settings = self.config.structure_flow
        if settings.method == "fgw_linear":
            self.model = None
            return self
        if settings.method != "flow":
            raise ValueError("structure_flow.method must be 'flow' or 'fgw_linear'.")
        dims = settings.dimensions
        left = torch.FloatTensor(self.processor.transform(self.matching.paired_source[:, :dims]))
        right = torch.FloatTensor(self.processor.transform(self.matching.paired_target[:, :dims]))
        self.model, self.history = train_structure_flow(
            model if model is not None else self._build_model(), left, right,
            batch_size=settings.batch_size, n_epochs=settings.epochs, lr=settings.lr,
            device=self.config.runtime.device, return_history=True,
            noise_std=getattr(settings, "noise_std", 0.0))
        self.model.eval()
        return self

    def _integrate(self, raw, start, end):
        settings = self.config.structure_flow
        if start == end:
            return raw[:, :settings.dimensions].copy()
        if settings.dimensions == 2:
            normalized = integrate_planar_coordinates(
                self.model, self.processor.transform(raw[:, :2]), start, end,
                settings.ode_steps, self.config.runtime.device)
            return self.processor.inverse_transform(normalized)
        return integrate_spatial_coordinates(
            self.model, raw, self.processor, start, end, steps=settings.ode_steps,
            device=self.config.runtime.device, batch_size=settings.inference_batch_size)

    def infer(self, times=None, method=None, postprocess=None, target_counts=None):
        """Generate coordinates, with optional interpolation or postprocessing overrides.

        A custom postprocessor takes (forward, backward, time, matching).
        'none' returns raw points; direct interpolation returns one point per pair.
        """
        times = self.config.task.times if times is None else times
        if not np.isscalar(times):
            return {float(time): self.infer(
                float(time), method, postprocess,
                target_counts.get(float(time)) if isinstance(target_counts, dict) else target_counts)
                    for time in times}
        time = float(times)
        if not 0 <= time <= 1:
            raise ValueError("Interpolation times must be between 0 and 1.")
        if self.matching is None:
            raise RuntimeError("Train or load Structure Flow before inference.")
        settings, matching = self.config.structure_flow, self.matching
        method = settings.method if method is None else method
        if method == "fgw_linear":
            forward = (1 - time) * matching.paired_source[:, :settings.dimensions] + time * matching.paired_target[:, :settings.dimensions]
            backward = forward
        elif method == "flow":
            if self.model is None:
                raise RuntimeError("Flow inference requires a trained velocity field.")
            forward = self._integrate(matching.source, 0., time)
            backward = self._integrate(matching.target, 1., time)
        else:
            raise ValueError("method must be 'flow' or 'fgw_linear'.")
        if settings.filter_outliers and settings.outlier_stage == "before_merge":
            forward = filter_coordinate_outliers(forward, settings.outlier_k, settings.outlier_z_threshold)
            backward = filter_coordinate_outliers(backward, settings.outlier_k, settings.outlier_z_threshold)
        policy = settings.postprocess if postprocess is None else postprocess
        if callable(policy):
            return policy(forward, backward, time, matching)
        configured_counts = self.config.task.target_cell_counts or {}
        count = (target_counts.get(time) if isinstance(target_counts, dict) else target_counts)
        if count is None:
            count = configured_counts.get(time, int((1 - time) * len(matching.source) + time * len(matching.target)))
        count = int(count)
        if policy in ("time_weighted", "topology"):
            if settings.dimensions != 2:
                raise ValueError("Grid postprocessing requires an XY field.")
            distance = calculate_visium_spot_distance(matching.source[:, :2])
            z = (1 - time) * float(matching.source[0, 2]) + time * float(matching.target[0, 2])
            if policy == "time_weighted":
                return snap_to_visium_grid_time_weighted(forward, backward, distance, count, time, z)
            return snap_to_visium_grid_topology_aware(
                forward, backward, distance, z,
                distance_threshold_ratio=settings.grid_distance_threshold_ratio,
                min_neighbors=settings.grid_min_neighbors)
        if policy == "merge":
            coords = merge_coordinate_predictions(forward, backward, count, time)
        elif policy == "none":
            coords = forward if method == "fgw_linear" else np.vstack([forward, backward])
        else:
            raise ValueError("postprocess must be time_weighted, topology, merge, none, or a callable.")
        if settings.dimensions == 2:
            z = (1 - time) * float(matching.source[0, 2]) + time * float(matching.target[0, 2])
            coords = np.column_stack([coords, np.full(len(coords), z)])
        if settings.filter_outliers and settings.outlier_stage == "after_merge":
            coords = filter_coordinate_outliers(coords, settings.outlier_k, settings.outlier_z_threshold)
        if settings.coordinate_dtype is not None:
            coords = coords.astype(settings.coordinate_dtype)
        return coords

    def save(self, path):
        return write_checkpoint(self.config.resolve(path), {
            "api_config": self.config, "matching": {key: getattr(self.matching, key) for key in SliceMatching.__dataclass_fields__}, "history": self.history,
            "model_state_dict": None if self.model is None else self.model.state_dict(),
        })

    @classmethod
    def load(cls, path, config=None, device=None, matching=None):
        state, config = read_checkpoint(path, config, device)
        result = cls(config)
        result.history = state.get("history", [])
        if matching is None:
            saved = state.get("matching")
            if saved is None:
                raise ValueError("Supply matching when loading a native structure checkpoint without saved boundaries.")
            matching = SliceMatching(**saved) if isinstance(saved, dict) else saved
        result.matching = matching
        result._fit_processor(matching)
        if "processor_mean" in state:
            if config.structure_flow.normalization != "standard":
                raise ValueError("Native batch structure checkpoints use standard coordinate normalization.")
            result.processor.mean_ = state["processor_mean"]
            result.processor.scale_ = state["processor_scale"]
        if state["model_state_dict"] is not None:
            result.model = result._build_model()
            result.model.load_state_dict(state["model_state_dict"])
            result.model.eval()
        return result


def sample_transport_plan(
    plan: np.ndarray,
    source_points: torch.Tensor | np.ndarray,
    target_points: torch.Tensor | np.ndarray,
    n_samples: int | None = None,
    replace: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample source/target pairs from an OT coupling matrix.

    OT-CFM uses the transport plan as a joint distribution over pairs
    ``(x0, x1)``. This helper keeps the soft coupling instead of collapsing it
    to a hard argmax assignment.
    """

    plan = np.asarray(plan, dtype=np.float64)
    if plan.ndim != 2:
        raise ValueError("transport plan must be a 2D matrix")
    if plan.size == 0:
        raise ValueError("transport plan is empty")

    flat_prob = np.clip(plan.reshape(-1), a_min=0.0, a_max=None)
    total_mass = flat_prob.sum()
    if not np.isfinite(total_mass) or total_mass <= 0:
        raise ValueError("transport plan has no positive finite mass")
    flat_prob = flat_prob / total_mass

    n_source, n_target = plan.shape
    if n_samples is None:
        n_samples = n_source
    if not replace and n_samples > np.count_nonzero(flat_prob):
        replace = True

    sampled_flat = np.random.choice(flat_prob.size, size=n_samples, replace=replace, p=flat_prob)
    source_idx, target_idx = np.unravel_index(sampled_flat, plan.shape)

    if isinstance(source_points, torch.Tensor):
        paired_source = source_points[source_idx]
    else:
        paired_source = torch.as_tensor(source_points[source_idx], dtype=torch.float32)
    if isinstance(target_points, torch.Tensor):
        paired_target = target_points[target_idx]
    else:
        paired_target = torch.as_tensor(target_points[target_idx], dtype=torch.float32)
    return paired_source, paired_target


def argmax_transport_plan(
    plan: np.ndarray,
    source_points: torch.Tensor | np.ndarray,
    target_points: torch.Tensor | np.ndarray,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Collapse an OT coupling matrix to the original hard argmax assignment."""

    plan = np.asarray(plan, dtype=np.float64)
    if plan.ndim != 2:
        raise ValueError("transport plan must be a 2D matrix")
    if plan.size == 0:
        raise ValueError("transport plan is empty")

    source_idx = np.arange(plan.shape[0])
    target_idx = np.argmax(plan, axis=1)

    if isinstance(source_points, torch.Tensor):
        paired_source = source_points[source_idx]
    else:
        paired_source = torch.as_tensor(source_points[source_idx], dtype=torch.float32)
    if isinstance(target_points, torch.Tensor):
        paired_target = target_points[target_idx]
    else:
        paired_target = torch.as_tensor(target_points[target_idx], dtype=torch.float32)
    return paired_source, paired_target


def sample_stratified_landmarks(
    adata,
    data_tensor: torch.Tensor,
    n_total_landmarks: int,
    class_key: str,
    subclass_key: str,
    device: str,
):
    """Sample landmarks with the class/subclass allocation used by the original script."""

    total_cells = len(adata)
    n_total_landmarks = min(n_total_landmarks, total_cells)
    obs_class = adata.obs[class_key].astype(str).values if class_key is not None else np.full(total_cells, "all")
    obs_subclass = adata.obs[subclass_key].astype(str).values if subclass_key in adata.obs else obs_class

    class_counts = Counter(obs_class)
    total_cells_count = sum(class_counts.values())
    class_quota = {
        label: max(1, int(n_total_landmarks * count / max(total_cells_count, 1)))
        for label, count in class_counts.items()
    }

    sampled_indices = []
    for label, quota in class_quota.items():
        class_mask = obs_class == label
        class_indices = np.where(class_mask)[0]
        if len(class_indices) == 0:
            continue

        sub_counts = Counter(obs_subclass[class_indices])
        floor_sub = max(1, quota // max(len(sub_counts), 1))
        for sub_label, count in sub_counts.items():
            pool = np.where((obs_subclass == sub_label) & class_mask)[0]
            sampled_indices.append(np.random.choice(pool, min(count, floor_sub), replace=False))

    if not sampled_indices:
        final_idx = np.random.choice(total_cells, n_total_landmarks, replace=False)
    else:
        final_idx = np.unique(np.concatenate(sampled_indices))
        if len(final_idx) < n_total_landmarks:
            pool = np.setdiff1d(np.arange(total_cells), final_idx)
            extra_n = min(n_total_landmarks - len(final_idx), len(pool))
            final_idx = np.concatenate([final_idx, np.random.choice(pool, extra_n, replace=False)])
        if len(final_idx) > n_total_landmarks:
            final_idx = np.random.choice(final_idx, n_total_landmarks, replace=False)

    np.random.shuffle(final_idx)
    idx_tensor = torch.tensor(final_idx, dtype=torch.long, device=device)
    class_labels = np.array([hash(label) % (2**31) for label in obs_class], dtype=np.int64)
    class_label_tensor = torch.tensor(class_labels, dtype=torch.long, device=device)
    return data_tensor[idx_tensor], class_label_tensor[idx_tensor]


def compute_geodesic_distance(coords_np: np.ndarray, n_neighbors: int = 5) -> np.ndarray:
    """Compute the kNN graph geodesic distances used for local FGW matching."""

    n_samples = coords_np.shape[0]
    if n_samples <= 1:
        return np.zeros((n_samples, n_samples))
    knn_graph = kneighbors_graph(
        coords_np,
        n_neighbors=min(n_neighbors, n_samples - 1),
        mode="distance",
        include_self=False,
    )
    geo_dist = shortest_path(csgraph=knn_graph, directed=False)
    valid = geo_dist[~np.isinf(geo_dist)]
    if len(valid) > 0:
        geo_dist[np.isinf(geo_dist)] = valid.max() * 2.0
    else:
        geo_dist = np.ones_like(geo_dist)
    return geo_dist


def match_spatial_landmarks(
    adata_source,
    adata_target,
    processor,
    n_landmarks: int,
    spatial_key: str,
    class_key: str,
    subclass_key: str,
    device: str,
    fgw_alpha: float = 0.6,
    geodesic_neighbors: int = 5,
    n_pairs_per_class: int | None = None,
    filter_outliers: bool = True,
    coupling_method: str = "sample",
    return_unfiltered: bool = False,
):
    """Pair source/target landmarks from class-wise FGW couplings."""

    import ot

    if coupling_method not in {"sample", "argmax"}:
        raise ValueError("coupling_method must be 'sample' or 'argmax'")

    raw_pos0 = adata_source.obsm[spatial_key][:, :3]
    raw_pos1 = adata_target.obsm[spatial_key][:, :3]
    data0_full = torch.FloatTensor(processor.transform(raw_pos0)).to(device)
    data1_full = torch.FloatTensor(processor.transform(raw_pos1)).to(device)

    lm0, cls0 = sample_stratified_landmarks(
        adata_source, data0_full, n_landmarks, class_key, subclass_key, device
    )
    lm1, cls1 = sample_stratified_landmarks(
        adata_target, data1_full, n_landmarks, class_key, subclass_key, device
    )

    lm0_cpu, lm1_cpu = lm0.cpu(), lm1.cpu()
    cls0_cpu, cls1_cpu = cls0.cpu(), cls1.cpu()
    paired_source_list = []
    paired_target_list = []
    unfiltered_pairs = []

    for class_hash in tqdm(torch.unique(cls0_cpu).numpy(), desc="Local FGW"):
        idx0 = (cls0_cpu == class_hash).nonzero(as_tuple=True)[0]
        idx1 = (cls1_cpu == class_hash).nonzero(as_tuple=True)[0]
        if len(idx0) == 0 or len(idx1) == 0:
            continue

        lm0_cls = lm0_cpu[idx0]
        lm1_cls = lm1_cpu[idx1]
        n0, n1 = len(lm0_cls), len(lm1_cls)

        with torch.no_grad():
            physical_cost = torch.cdist(lm0_cls, lm1_cls, p=2.0) ** 2
            physical_cost_np = (physical_cost / (physical_cost.max() + 1e-8)).numpy()
            c1_geo = compute_geodesic_distance(lm0_cls.numpy(), geodesic_neighbors)
            c2_geo = compute_geodesic_distance(lm1_cls.numpy(), geodesic_neighbors)
            c1_np = c1_geo / (c1_geo.max() + 1e-8)
            c2_np = c2_geo / (c2_geo.max() + 1e-8)
            p = np.ones(n0) / n0
            q = np.ones(n1) / n1

            pi = ot.gromov.fused_gromov_wasserstein(
                physical_cost_np,
                c1_np,
                c2_np,
                p,
                q,
                loss_fun="square_loss",
                alpha=fgw_alpha,
                max_iter=200,
                numItermaxEmd=1000000,
            )
            if coupling_method == "argmax":
                paired_source, paired_target = argmax_transport_plan(pi, lm0_cls, lm1_cls)
            else:
                pair_count = n_pairs_per_class or n0
                paired_source, paired_target = sample_transport_plan(
                    pi,
                    lm0_cls,
                    lm1_cls,
                    n_samples=pair_count,
                    replace=True,
                )

            if return_unfiltered:
                unfiltered_pairs.append((paired_source, paired_target))
            distances = torch.norm(paired_target - paired_source, dim=1)
            if filter_outliers and len(distances) > 5:
                median_dist = torch.median(distances)
                mad = torch.median(torch.abs(distances - median_dist))
                threshold = median_dist + 3.0 * (mad * 1.4826) + 1e-3
                valid_mask = distances < threshold
            else:
                valid_mask = torch.ones(len(distances), dtype=torch.bool, device=distances.device)

            paired_source_list.append(paired_source[valid_mask])
            paired_target_list.append(paired_target[valid_mask])

    if not paired_source_list:
        raise ValueError("No landmark pairs were retained after local FGW matching.")
    result = (torch.cat(paired_source_list).to(device), torch.cat(paired_target_list).to(device))
    if return_unfiltered:
        return (*result, torch.cat([p[0] for p in unfiltered_pairs]).to(device),
                torch.cat([p[1] for p in unfiltered_pairs]).to(device))
    return result


def match_planar_slices(
    source_coords,
    target_coords,
    alpha: float = 0.6,
    n_pairs: int | None = None,
    coupling_method: str = "sample",
):
    """Sample XY-only Visium pairs from a FGW transport plan.

    BRCA and DLPFC Visium sections are orthogonal stacks along z, so their
    structure flow is learned in XY and z is interpolated separately.
    """

    import ot
    from scipy.spatial.distance import cdist

    source_coords = np.asarray(source_coords)
    target_coords = np.asarray(target_coords)
    source_xy = source_coords[:, :2]
    target_xy = target_coords[:, :2]
    physical_cost = cdist(source_xy, target_xy, metric="euclidean")
    physical_cost = physical_cost / (physical_cost.max() + 1e-8)

    source_structure = cdist(source_xy, source_xy, metric="euclidean")
    target_structure = cdist(target_xy, target_xy, metric="euclidean")
    source_structure = source_structure / (source_structure.max() + 1e-8)
    target_structure = target_structure / (target_structure.max() + 1e-8)

    source_weights = np.ones(len(source_coords)) / len(source_coords)
    target_weights = np.ones(len(target_coords)) / len(target_coords)
    plan = ot.gromov.fused_gromov_wasserstein(
        physical_cost,
        source_structure,
        target_structure,
        source_weights,
        target_weights,
        loss_fun="square_loss",
        alpha=alpha,
        max_iter=200,
        numItermaxEmd=1000000,
    )
    if coupling_method == "argmax":
        return argmax_transport_plan(plan, source_coords, target_coords)
    if coupling_method != "sample":
        raise ValueError("coupling_method must be 'sample' or 'argmax'")
    return sample_transport_plan(plan, source_coords, target_coords, n_samples=n_pairs or len(source_coords))


def train_structure_flow(
    model,
    paired_source,
    paired_target,
    batch_size: int = 512,
    n_epochs: int = 1500,
    lr: float = 1e-3,
    device: str = "cuda",
    return_history: bool = False,
    noise_std: float = 0.0,
):
    """Fit paired-landmark velocities with optional constant-width Gaussian paths."""

    if not np.isfinite(noise_std) or noise_std < 0:
        raise ValueError("noise_std must be finite and nonnegative.")
    noise_generator = None
    if noise_std > 0:
        noise_generator = torch.Generator(device=device)
        noise_generator.manual_seed((torch.initial_seed() + 1) % (2**64))

    paired_source = paired_source.to(device)
    paired_target = paired_target.to(device)
    model.to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)
    loss_fn = nn.MSELoss()
    n_landmarks = paired_source.shape[0]
    history = []

    with tqdm(range(n_epochs), desc="Training StructureFlow", unit="epoch",
              miniters=1, mininterval=.2, dynamic_ncols=True) as pbar:
        for epoch in pbar:
            idx = torch.randint(0, n_landmarks, (batch_size,), device=device)
            x0, x1 = paired_source[idx], paired_target[idx]
            t = torch.rand(batch_size, 1, device=device)
            pos_t = (1 - t) * x0 + t * x1
            if noise_std > 0:
                noise = torch.randn(pos_t.shape, device=pos_t.device, dtype=pos_t.dtype,
                                    generator=noise_generator)
                pos_t = pos_t + noise_std * noise
            v_target = x1 - x0
            output = model(pos_t, t, None)
            v_pred = output[0] if isinstance(output, tuple) else output
            loss = loss_fn(v_pred, v_target)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            history.append({"epoch": epoch, "loss": loss.item()})
            pbar.set_postfix(loss=f"{loss.item():.5f}",
                             lr=f"{scheduler.get_last_lr()[0]:.2e}", refresh=False)
    return (model, history) if return_history else model


class StructureVelocityField(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, t, state):
        t_batch = t.view(1, 1).expand(state.shape[0], 1)
        with torch.no_grad():
            output = self.model(state, t_batch, None)
        return output[0] if isinstance(output, tuple) else output


@torch.no_grad()
def integrate_spatial_coordinates(model, coordinates, processor, t_start, t_end,
                                 steps=50, device="cuda", batch_size=4096,
                                 solver_method="midpoint"):
    """Integrate physical XYZ arrays directly, with the existing normalization."""
    model.eval()
    raw_pos = np.asarray(coordinates)[:, :3]
    pos_input = torch.FloatTensor(processor.transform(raw_pos))
    t_span = torch.linspace(t_start, t_end, steps).to(device)
    ode_func = StructureVelocityField(model).to(device)
    results = []
    for start in range(0, len(pos_input), batch_size):
        y0 = pos_input[start:start + batch_size].to(device)
        trajectory = odeint(ode_func, y0, t_span, method=solver_method)
        results.append(trajectory[-1].cpu())
    return processor.inverse_transform(torch.cat(results, dim=0).numpy())


@torch.no_grad()
def integrate_slice_coordinates(
    model, adata_source, processor, direction: str = "forward", z_ratio: float = .5,
    steps: int = 50, device: str = "cuda", spatial_key: str = "spatial",
    batch_size: int = 4096, solver_method: str = "midpoint",
):
    """Integrate a boundary AnnData with the shared XYZ solver."""
    return integrate_spatial_coordinates(
        model, adata_source.obsm[spatial_key], processor,
        0. if direction == "forward" else 1., z_ratio, steps, device,
        batch_size, solver_method)

def filter_coordinate_outliers(pos: np.ndarray, k: int = 15, z_thresh: float = 3.5) -> np.ndarray:
    """Statistical outlier removal used after bidirectional ODE inference."""

    if len(pos) <= k:
        return pos

    from sklearn.neighbors import NearestNeighbors

    nbrs = NearestNeighbors(n_neighbors=k + 1, algorithm="kd_tree", n_jobs=-1).fit(pos)
    distances, _ = nbrs.kneighbors(pos)
    mean_dist = distances[:, 1:].mean(axis=1)
    median_dist = np.median(mean_dist)
    mad = np.median(np.abs(mean_dist - median_dist))
    if mad == 0:
        mad = 1e-6
    threshold = median_dist + z_thresh * mad * 1.4826
    return pos[mean_dist < threshold]


def merge_coordinate_predictions(pos_fwd: np.ndarray, pos_bwd: np.ndarray, target_count: int, t_val: float) -> np.ndarray:
    """Merge forward/backward generated coordinates with the original weighting rule."""

    n_fwd = max(1, int(target_count * (1.0 - t_val)))
    n_bwd = max(1, target_count - n_fwd)
    sampled_fwd = pos_fwd[np.random.choice(len(pos_fwd), n_fwd, replace=False)] if len(pos_fwd) > n_fwd else pos_fwd
    sampled_bwd = pos_bwd[np.random.choice(len(pos_bwd), n_bwd, replace=False)] if len(pos_bwd) > n_bwd else pos_bwd
    merged = np.vstack([sampled_fwd, sampled_bwd])
    if len(merged) > target_count:
        merged = merged[np.random.choice(len(merged), target_count, replace=False)]
    return merged


@torch.no_grad()
def integrate_planar_coordinates(model, coords, t_start: float, t_end: float, steps: int, device: str):
    """Integrate an XY-only bidirectional structure-flow model."""

    model.eval()
    t_span = torch.linspace(t_start, t_end, steps, device=device)
    ode_func = StructureVelocityField(model).to(device)
    y0 = torch.FloatTensor(coords[:, :2] if np.asarray(coords).shape[1] > 2 else coords).to(device)
    trajectory = odeint(ode_func, y0, t_span, method="midpoint")
    return trajectory[-1].cpu().numpy()


def calculate_visium_spot_distance(coords: np.ndarray) -> float:
    """Estimate Visium hex-grid spacing from nearest-neighbor XY distances."""

    from scipy.spatial import cKDTree

    coords_xy = np.asarray(coords)[:, :2]
    tree = cKDTree(coords_xy)
    distances, _ = tree.query(coords_xy, k=2)
    return float(np.median(distances[:, 1]))


def generate_standard_hex_grid(x_min, x_max, y_min, y_max, distance):
    """Generate a standard staggered Visium-style hex grid."""

    dx = distance
    dy = distance * (np.sqrt(3) / 2)
    cols = int((x_max - x_min) / dx) + 4
    rows = int((y_max - y_min) / dy) + 4
    coords = []
    for row in range(rows):
        for col in range(cols):
            x_coord = x_min + col * dx + (row % 2) * (dx / 2)
            y_coord = y_min + row * dy
            coords.append([x_coord, y_coord])
    return np.asarray(coords)


def snap_to_visium_grid_time_weighted(raw_forward, raw_backward, distance, target_count, t_value, exact_z):
    """Snap BRCA-style bidirectional raw XY coordinates to a fixed-size hex grid."""

    from scipy.spatial import cKDTree

    all_coords = np.vstack([raw_forward, raw_backward])
    x_min, y_min = np.min(all_coords, axis=0)[:2] - distance * 3
    x_max, y_max = np.max(all_coords, axis=0)[:2] + distance * 3
    virtual_grid = generate_standard_hex_grid(x_min, x_max, y_min, y_max, distance)

    forward_tree = cKDTree(raw_forward[:, :2])
    backward_tree = cKDTree(raw_backward[:, :2])
    forward_distances, _ = forward_tree.query(virtual_grid)
    backward_distances, _ = backward_tree.query(virtual_grid)
    blended_distances = (1.0 - t_value) * forward_distances + t_value * backward_distances
    selected = np.argsort(blended_distances)[:target_count]
    snapped_xy = virtual_grid[selected]
    return np.hstack([snapped_xy, np.full((len(snapped_xy), 1), exact_z)])


def snap_to_visium_grid_topology_aware(
    raw_forward,
    raw_backward,
    distance,
    exact_z,
    distance_threshold_ratio=0.65,
    min_neighbors=3,
):
    """Snap DLPFC-style raw XY coordinates using distance and density filters."""

    from scipy.spatial import cKDTree

    all_raw = np.vstack([raw_forward, raw_backward])
    x_min, y_min = np.min(all_raw, axis=0)[:2] - distance * 2
    x_max, y_max = np.max(all_raw, axis=0)[:2] + distance * 2
    virtual_grid = generate_standard_hex_grid(x_min, x_max, y_min, y_max, distance)
    raw_tree = cKDTree(all_raw[:, :2])
    distances, _ = raw_tree.query(virtual_grid)
    distance_mask = distances < (distance * distance_threshold_ratio)
    neighbor_counts = np.array([len(items) for items in raw_tree.query_ball_point(virtual_grid, r=distance)])
    density_mask = neighbor_counts >= min_neighbors
    snapped_xy = virtual_grid[distance_mask & density_mask]
    return np.hstack([snapped_xy, np.full((len(snapped_xy), 1), exact_z)])
