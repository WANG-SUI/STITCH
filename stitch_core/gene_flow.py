"""Train and infer expression flows with normalization and sampling in one module."""
from copy import deepcopy
import random
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from stitch_core.data import PointSampler, FixedLabelRatioPointSampler, NeighborhoodSampler, build_spatial_graph
from .utils.checkpoint import read_checkpoint, write_checkpoint


class GeneFlow:
    """Point-wise STITCH or neighborhood STITCH-n.

    train accepts a sampler_factory(prepared_adata, config) for sampling ablations.
    infer accepts arrays or dictionaries and restores the original feature scale.
    Latent outputs are decoded separately by Autoencoder; expression mode needs no SAGA.
    """

    def __init__(self, config):
        self.config = deepcopy(config)
        self.model = None
        self.generator = None
        self.history = []
        self.training_statistics = {}
        self.mean, self.std = 0., 1.
        self.values = None
        self.genes = None

    @property
    def feature_key(self):
        return self.config.data.latent_key if self.config.gene_flow.representation == "latent" else None

    @property
    def mode(self):
        return self.config.gene_flow.mode

    def _build_model(self, values, dropout=0.):
        if self.mode == "stitch":
            from stitch_core.models import StitchGeneFlow, StitchGeneFlowWrapper
            velocity_type, wrapper = StitchGeneFlow, StitchGeneFlowWrapper
            extra = {}
        elif self.mode == "stitch-n":
            from stitch_core.models import StitchNGeneFlow, StitchNGeneFlowWrapper
            velocity_type, wrapper = StitchNGeneFlow, StitchNGeneFlowWrapper
            extra = {name: getattr(self.config.gene_flow, name) for name in
                     ("top_k", "context_start_time", "edge_dropout", "context_dropout")}
        else:
            raise ValueError("Gene Flow mode must be stitch or stitch-n.")
        velocity = velocity_type(
            gene_dim=values["gene_dim"], spatial_dim=values["spatial_dim"],
            model_dim=values["model_dim"], num_blocks=values["num_blocks"],
            dropout=dropout, **extra)
        return wrapper(velocity).to(self.config.runtime.device)

    def train(self, adata, sampler_factory=None, model=None):
        settings = self.config.gene_flow
        if settings.representation not in ("latent", "expression"):
            raise ValueError("gene_flow.representation must be 'latent' or 'expression'.")
        features = adata.obsm[self.feature_key] if self.feature_key is not None else adata.X
        features = features.toarray() if sp.issparse(features) else np.asarray(features)
        self.genes = list(adata.var_names)
        self.mean = features.mean(axis=0, keepdims=True) if settings.standardize_latent else 0.
        self.std = 1.
        if settings.standardize_latent:
            deviation = features.std(axis=0, keepdims=True)
            if settings.standardization == "floor":
                self.std = np.maximum(deviation, settings.std_epsilon)
            elif settings.standardization == "add_epsilon":
                self.std = deviation + settings.std_epsilon
            else:
                raise ValueError("standardization must be floor or add_epsilon.")
        prepared = adata.copy()
        normalized = (features - self.mean) / self.std
        if self.feature_key is None:
            prepared.X = normalized
        else:
            prepared.obsm[self.feature_key] = normalized
        self.values = dict(gene_dim=features.shape[1], spatial_dim=adata.obsm[self.config.data.spatial_key].shape[1],
                           model_dim=settings.model_dim, num_blocks=settings.num_blocks,
                           latent_mean=self.mean, latent_std=self.std)
        if sampler_factory is not None:
            sampler = sampler_factory(prepared, self.config)
        elif self.mode == "stitch" and settings.sampler == "fixed_label_ratio":
            key = settings.sampling_label_key
            ratio = settings.sampling_label_ratio
            if ratio is None:
                labels = prepared.obs[key].astype(str)
                reference = prepared.obs[self.config.data.slice_key].astype(str).isin(settings.sampling_reference_slices)
                if not reference.any():
                    raise ValueError("Importance sampling needs observed reference slices.")
                ratio = float(labels[reference].str.match(settings.sampling_label_regex).mean())
            self.values["sampling_label_ratio"] = ratio
            sampler = FixedLabelRatioPointSampler(
                prepared, self.config.runtime.device, gene_key=self.feature_key,
                spatial_key=self.config.data.spatial_key, slice_key=self.config.data.slice_key,
                label_key=key, label_regex=settings.sampling_label_regex, label_ratio=ratio)
        elif self.mode == "stitch":
            if settings.sampler != "point":
                raise ValueError("STITCH sampler must be point or fixed_label_ratio.")
            sampler = PointSampler(
                prepared, self.config.runtime.device, gene_key=self.feature_key,
                spatial_key=self.config.data.spatial_key, slice_key=self.config.data.slice_key)
        else:
            # SAGA caches already contain the graph used to learn these features.
            if "connectivities" not in prepared.obsp:
                build_spatial_graph(
                    prepared, model="Radius", rad_cutoff=settings.graph_radius, max_neigh=settings.max_neighbors,
                    spatial_key=self.config.data.spatial_key, slice_key=self.config.data.slice_key)
            sampler = NeighborhoodSampler(prepared, self.config.runtime.device, self.feature_key,
                                  self.config.data.spatial_key, self.config.data.slice_key,
                                  global_batch_size=settings.batch_size,
                                  local_query_slices=settings.local_query_slices)
        self.model = model.to(self.config.runtime.device) if model is not None else self._build_model(self.values, settings.dropout)
        self.history = self._fit(sampler)
        self.generator = GeneFlowGenerator(self.model, self.config.runtime.device, self.values)
        return self

    def _fit(self, sampler):
        """Own the optimization schedule and return this training run's history."""
        settings = self.config.gene_flow
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=settings.lr,
                                      weight_decay=settings.weight_decay)
        if settings.lr_schedule not in ("constant", "cosine"):
            raise ValueError("lr_schedule must be constant or cosine.")
        scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=settings.epochs)
                     if settings.lr_schedule == "cosine" else None)
        return _train_gene_flow(
            self.model, optimizer, self.config.runtime.device, sampler, settings.epochs,
            mode=self.mode, batch_size=settings.batch_size, steps_per_epoch=settings.steps_per_epoch,
            updates_per_batch=settings.updates_per_batch, global_prob=settings.global_sample_prob,
            scheduler=scheduler, statistics=self.training_statistics)

    def infer(self, coordinates, reference=None, num_samples=None, ode_steps=None, guidance_scale=None):
        """Return unstandardized features; coordinates are fixed across samples.

        Sampling is averaged in modeled feature space, before external decoding.
        reference is only accepted for STITCH-n and is normalized internally.
        """
        import anndata as ad
        if isinstance(coordinates, ad.AnnData):
            if self.genes is not None and list(coordinates.var_names) != self.genes:
                raise ValueError("AnnData genes must have the same order as the trained Gene Flow.")
            result = coordinates.copy()
            features = self.infer(result.obsm[self.config.data.spatial_key], reference,
                                  num_samples, ode_steps, guidance_scale)
            if self.feature_key is None:
                result.X = sp.csr_matrix(features)
            else:
                result.obsm[self.feature_key] = features
            return result
        if isinstance(coordinates, dict):
            if self.config.gene_flow.joint_inference:
                times = list(coordinates)
                counts = [len(coordinates[time]) for time in times]
                combined = self.infer(np.vstack(list(coordinates.values())), reference,
                                      num_samples, ode_steps, guidance_scale)
                boundaries = np.cumsum([0, *counts])
                return {time: combined[boundaries[index]:boundaries[index + 1]]
                        for index, time in enumerate(times)}
            return {time: self.infer(coords, reference, num_samples, ode_steps, guidance_scale)
                    for time, coords in coordinates.items()}
        if self.generator is None:
            raise RuntimeError("Train or load Gene Flow before inference.")
        if reference and self.mode == "stitch":
            raise ValueError("Point-wise STITCH has no reference-expression dependence; use STITCH-n for reference conditioning.")
        refs = []
        for adata in reference or []:
            prepared = adata.copy()
            features = prepared.obsm[self.feature_key] if self.feature_key is not None else prepared.X
            features = features.toarray() if sp.issparse(features) else np.asarray(features)
            normalized = (features - self.mean) / self.std
            if self.feature_key is None:
                prepared.X = normalized
            else:
                prepared.obsm[self.feature_key] = normalized
            refs.append(prepared)
        settings = self.config.gene_flow
        parameters = dict(
            target_coords=coordinates, ref_adatas=refs or None, mode=self.mode,
            n_samples=settings.num_samples if num_samples is None else num_samples,
            ode_steps=settings.ode_steps if ode_steps is None else ode_steps,
            radius=settings.graph_radius, gene_key=self.feature_key,
            spatial_key=self.config.data.spatial_key, n_neighbors=settings.max_neighbors)
        scale = settings.guidance_scale if guidance_scale is None else guidance_scale
        if scale < 1.:
            raise ValueError("The existing guidance implementation supports guidance_scale >= 1.")
        if scale != 1.:
            if self.mode != "stitch-n":
                raise ValueError("guidance_scale applies to STITCH-n.")
            features = self.generator.generate_with_guidance(**parameters, guidance_scale=scale)
        else:
            features = self.generator.generate(**parameters)
        return features * self.std + self.mean

    def save(self, path):
        return write_checkpoint(self.config.resolve(path), {
            "api_config": self.config, "model_state_dict": self.model.state_dict(),
            "config": self.values, "genes": self.genes, "history": self.history,
            "training_statistics": self.training_statistics,
        })

    @classmethod
    def load(cls, path, config=None, device=None):
        state, config = read_checkpoint(path, config, device)
        result = cls(config)
        weights = state.get("model_state_dict", state)
        if "gene_embed.weight" in weights:
            weights = {"model." + key: value for key, value in weights.items()}
        result.values = dict(
            gene_dim=weights["model.gene_embed.weight"].shape[1],
            spatial_dim=weights["model.spatial_mlp.0.weight"].shape[1],
            model_dim=config.gene_flow.model_dim, num_blocks=config.gene_flow.num_blocks,
        )
        result.values.update(state.get("config", {}))
        for key in ("latent_mean", "latent_std"):
            if key in state:
                result.values[key] = state[key]
        if config.gene_flow.standardize_latent:
            result.mean = result.values.get("latent_mean", 0.)
            result.std = result.values.get("latent_std", 1.)
        result.model = result._build_model(result.values)
        result.model.load_state_dict(weights)
        result.generator = GeneFlowGenerator(result.model, config.runtime.device, result.values)
        result.history, result.genes = state.get("history", state.get("loss_history", [])), state.get("genes")
        result.training_statistics = state.get("training_statistics", {})
        return result

def _train_gene_flow(model, optimizer, device, sampler, num_epochs, mode="stitch-n", batch_size=1000,
                     steps_per_epoch=1, updates_per_batch=5, global_prob=.3, scheduler=None,
                     history=None, statistics=None):
    """One numerical training loop for both point and neighborhood models.

    STITCH trains all sampled points. STITCH-n loss uses the selected centers.
    Optional local slice masks also noise their
    query-slice peers; observed reference nodes remain at time one.
    """
    if mode not in ("stitch", "stitch-n"):
        raise ValueError("Gene Flow mode must be stitch or stitch-n.")
    history = [] if history is None else history
    statistics = {} if statistics is None else statistics
    statistics.update(loss_evaluations=0, optimizer_steps=0, inactive_steps=0, learning_rates=[])
    print(f"Gene flow training | mode: {mode} | Epochs: {num_epochs}")
    with tqdm(range(num_epochs), desc="Training GeneFlow", unit="epoch",
              miniters=1, mininterval=.2, dynamic_ncols=True) as progress:
        for epoch in progress:
            statistics["learning_rates"].append(float(optimizer.param_groups[0]["lr"]))
            model.train()
            total_loss = 0.
            for _ in range(steps_per_epoch):
                sample_mode = "global" if random.random() < global_prob else "local"
                if mode == "stitch":
                    batch = sampler.get_batch(batch_size, mode=sample_mode)
                    x_real, pos = batch["x"], batch["pos"]
                elif sample_mode == "global":
                    batch = sampler.get_global_batch()
                    x_real, pos, edge_index = batch.x, batch.pos, batch.edge_index
                    mapping = torch.arange(batch.batch_size, device=device)
                    query_index = mapping
                else:
                    batch = sampler.get_local_batch(batch_size)
                    x_real, pos = batch["x"], batch["pos"]
                    edge_index, mapping = batch["edge_index"], batch["mapping"]
                    query_index = batch.get("query_mask", mapping)

                batch_loss = 0.
                for _ in range(updates_per_batch):
                    optimizer.zero_grad()
                    time = torch.rand(1, device=device)
                    if mode == "stitch":
                        times = time.expand(x_real.shape[0], 1)
                        noise = torch.randn_like(x_real)
                        x_t = (1 - time) * noise + time * x_real
                        target_velocity = x_real - noise
                        predicted_velocity = model(x=x_t, t=times, s=pos)
                    else:
                        times = torch.ones(x_real.shape[0], 1, device=device)
                        times[query_index] = time
                        noise = torch.randn_like(x_real)
                        x_t = x_real.clone()
                        x_t[query_index] = (1 - time) * noise[query_index] + time * x_real[query_index]
                        target_velocity = x_real[mapping] - noise[mapping]
                        predicted_velocity = model(x=x_t, t=times.squeeze(-1), s=pos,
                                                   edge_index=edge_index)[mapping]
                    loss = F.mse_loss(predicted_velocity, target_velocity)
                    statistics["loss_evaluations"] += 1
                    if loss.requires_grad:
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
                        optimizer.step()
                        statistics["optimizer_steps"] += 1
                    else:
                        statistics["inactive_steps"] += 1
                    batch_loss += loss.item()
                total_loss += batch_loss / updates_per_batch

            epoch_loss = total_loss / steps_per_epoch
            history.append(epoch_loss)
            learning_rate = scheduler.get_last_lr()[0] if scheduler else optimizer.param_groups[0]["lr"]
            if scheduler:
                scheduler.step()
            progress.set_postfix(loss=f"{epoch_loss:.4f}", lr=f"{learning_rate:.2e}", refresh=False)
    return history

class GeneFlowGenerator:
    """Midpoint integration with optional fixed references and CFG.

    GeneFlow.infer supplies the
    representation scale and configuration; both generation methods share one solver.
    """
    def __init__(self, model, device, config):
        self.model, self.device, self.config = model, device, config
        self.model.eval()

    def generate(self, target_coords, ref_adatas=None, mode="stitch-n", n_samples=3,
                 ode_steps=100, radius=9., gene_key="GAT_latent",
                 spatial_key="3d_align_spatial", n_neighbors=50):
        return self._generate(target_coords, ref_adatas, mode, n_samples, ode_steps,
                              radius, 1., gene_key, spatial_key, n_neighbors)

    def generate_with_guidance(self, target_coords, ref_adatas=None, mode="stitch-n", n_samples=3,
                     ode_steps=100, radius=9., guidance_scale=1.5, gene_key="GAT_latent",
                     spatial_key="3d_align_spatial", n_neighbors=50):
        return self._generate(target_coords, ref_adatas, mode, n_samples, ode_steps,
                              radius, guidance_scale, gene_key, spatial_key, n_neighbors)

    def _prepare_context(self, target_coords, ref_adatas, mode, radius,
                         gene_key, spatial_key, n_neighbors):
        target_pos = torch.FloatTensor(target_coords).to(self.device)
        reference_pos, reference_x = [], []
        for adata in ref_adatas or []:
            features = adata.obsm[gene_key] if gene_key in adata.obsm else adata.X
            features = features.toarray() if sp.issparse(features) else features
            reference_x.append(torch.FloatTensor(features).to(self.device))
            reference_pos.append(torch.FloatTensor(adata.obsm[spatial_key]).to(self.device))
        ref_x = torch.cat(reference_x, dim=0) if reference_x else None
        positions = torch.cat([target_pos, *reference_pos], dim=0) if reference_pos else target_pos
        edge_index = None
        if mode == "stitch-n":
            from sklearn.neighbors import NearestNeighbors
            from torch_geometric.utils import to_undirected
            coords = positions.cpu().numpy()
            neighbors = NearestNeighbors(n_neighbors=n_neighbors, algorithm="ball_tree").fit(coords)
            distances, indices = neighbors.kneighbors(coords)
            mask = distances < radius
            centers = np.repeat(np.arange(len(coords)), n_neighbors).reshape(len(coords), -1)
            edge_index = torch.LongTensor(np.vstack([indices[mask], centers[mask]])).to(self.device)
            edge_index = to_undirected(edge_index)
        return positions, ref_x, edge_index

    @torch.no_grad()
    def _generate(self, target_coords, ref_adatas, mode, n_samples, ode_steps,
                  radius, guidance_scale, gene_key, spatial_key, n_neighbors):
        if mode not in ("stitch", "stitch-n"):
            raise ValueError("Gene Flow mode must be stitch or stitch-n.")
        positions, ref_x, edge_index = self._prepare_context(
            target_coords, ref_adatas, mode, radius, gene_key, spatial_key, n_neighbors)
        n_target = len(target_coords)

        def velocity(state, times):
            if mode == "stitch-n" and guidance_scale > 1.:
                conditional = self.model(x=state, t=times, s=positions, edge_index=edge_index)
                unconditional = self.model(x=state, t=times, s=positions, edge_index=None)
                return unconditional + guidance_scale * (conditional - unconditional)
            arguments = {"s": positions}
            if mode == "stitch-n":
                arguments["edge_index"] = edge_index
            return self.model(x=state, t=times, **arguments)

        time_grid = torch.linspace(0, 1, ode_steps + 1, device=self.device)
        dt = 1. / ode_steps
        results = []
        for _ in range(n_samples):
            initial = torch.randn(n_target, self.config["gene_dim"], device=self.device)
            state = torch.cat([initial, ref_x], dim=0) if ref_x is not None else initial
            for step in range(ode_steps):
                times = time_grid[step].view(1, 1).expand(n_target, -1)
                mid_times = (time_grid[step] + .5 * dt).view(1, 1).expand(n_target, -1)
                if ref_x is not None:
                    reference_times = torch.ones(len(ref_x), 1, device=self.device)
                    times = torch.cat([times, reference_times], dim=0)
                    mid_times = torch.cat([mid_times, reference_times], dim=0)
                first = velocity(state, times)
                midpoint = state + .5 * dt * first
                if ref_x is not None:
                    midpoint[n_target:] = ref_x
                second = velocity(midpoint, mid_times)
                state = state + dt * second
                if ref_x is not None:
                    state[n_target:] = ref_x
            results.append(state[:n_target].cpu().numpy())
        return np.mean(np.array(results), axis=0)
