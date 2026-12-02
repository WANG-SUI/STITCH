"""Train SAGA and expose encoding and decoding as separate operations."""
from __future__ import annotations

from pathlib import Path
from typing import Any
from copy import deepcopy
from dataclasses import replace
import numpy as np
import scipy.sparse as sp
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from stitch_core.data import build_spatial_graph
from stitch_core.data.samplers import GraphBatchStream, SpatialSubgraphSampler
from stitch_core.models import SAGA
from stitch_core.configs.autoencoder import AutoencoderTrainingConfig, AutoencoderLossWeights
from .utils.checkpoint import load_checkpoint_state, read_checkpoint, write_checkpoint


def manifold_similarity_loss(latent: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Match pairwise cosine similarity matrices between latent and target spaces."""

    import torch
    import torch.nn.functional as F

    latent_norm = F.normalize(latent + 1e-9, p=2, dim=-1)
    target_norm = F.normalize(target + 1e-9, p=2, dim=-1)

    latent_sim = torch.mm(latent_norm, latent_norm.t())
    target_sim = torch.mm(target_norm, target_norm.t())

    batch_size = latent.size(0)
    mask = ~torch.eye(batch_size, dtype=torch.bool, device=latent.device)
    return F.mse_loss(latent_sim[mask], target_sim[mask])


def autoencoder_loss(
    reconstructed: torch.Tensor,
    target: torch.Tensor,
    latent: torch.Tensor,
    weights: AutoencoderLossWeights,
    logits: torch.Tensor | None = None,
    labels: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute a configurable SAGA objective without prescribing dataset-specific weights."""

    import torch
    import torch.nn.functional as F

    terms: dict[str, torch.Tensor] = {}

    zero = reconstructed.new_tensor(0.0)
    terms["mse"] = F.mse_loss(reconstructed, target) if weights.mse else zero
    terms["cosine"] = (
        1 - F.cosine_similarity(reconstructed + 1e-9, target + 1e-9, dim=1).mean()
        if weights.cosine
        else zero
    )
    terms["manifold"] = manifold_similarity_loss(latent, target) if weights.manifold else zero
    terms["latent_l2"] = torch.mean(torch.norm(latent, p=2, dim=1)) if weights.latent_l2 else zero

    if weights.classification and logits is not None and labels is not None:
        terms["classification"] = F.cross_entropy(logits, labels)
    else:
        terms["classification"] = zero

    total = (
        weights.mse * terms["mse"]
        + weights.cosine * terms["cosine"]
        + weights.manifold * terms["manifold"]
        + weights.latent_l2 * terms["latent_l2"]
        + weights.classification * terms["classification"]
    )
    return total, terms


class Autoencoder:
    """SAGA user interface. Encoding preserves X and writes the latent obsm key.

    train(adata) -> self; encode(adata) -> AnnData; decode(latent) -> array.
    decode also accepts a dictionary of virtual-slice latent matrices.
    Full-graph and subgraph trainers are selected by config.autoencoder.trainer.
    """

    def __init__(self, config):
        self.config = deepcopy(config)
        self.training_config = replace(
            config.autoencoder.training, spatial_key=config.data.spatial_key,
            slice_key=config.data.slice_key, latent_key=config.data.latent_key,
        )
        self.model = None
        self.history = []
        self.genes = None

    def _prepare(self, adata):
        if adata.n_vars != self.training_config.input_dim:
            raise ValueError("Input gene count must match autoencoder.training.input_dim.")
        if self.genes is not None and list(adata.var_names) != self.genes:
            raise ValueError("Input genes must have the same order as the trained autoencoder.")
        prepared = adata.copy()
        settings = self.config.autoencoder
        if settings.trainer == "full":
            build_spatial_graph(
                prepared, model="Radius", rad_cutoff=settings.graph_radius,
                max_neigh=settings.max_neighbors, symmetrize=True,
                spatial_key=self.config.data.spatial_key, slice_key=self.config.data.slice_key,
            )
        return prepared

    def train(self, adata, model=None):
        """Train on the supplied observed data; holdout selection is explicit upstream."""
        prepared = self._prepare(adata)
        self.genes = list(adata.var_names)
        self.model = model.to(self.config.runtime.device) if model is not None else build_autoencoder_model(self.training_config, self.config.runtime.device)
        settings = self.config.autoencoder
        if settings.trainer == "full":
            trainer = FullGraphAutoencoderTrainer(self.model, self.training_config, self.config.runtime.device)
        elif settings.trainer == "subgraph":
            trainer = SubgraphAutoencoderTrainer(
                self.model, self.training_config, self.config.runtime.device,
                batch_size=settings.batch_size, global_prob=settings.global_sample_prob,
                k_intra=settings.k_intra, k_inter=settings.k_inter, num_workers=settings.num_workers,
            )
        else:
            raise ValueError("autoencoder.trainer must be 'full' or 'subgraph'.")
        self.model, self.history = trainer.train(prepared)
        self.model.eval()
        return self

    @torch.no_grad()
    def encode(self, adata):
        """Return a copy with latent features. Do not overwrite observed expression."""
        if self.model is None:
            raise RuntimeError("Train or load the autoencoder before encoding.")
        prepared = self._prepare(adata)
        self.model.eval()
        settings = self.config.autoencoder
        if settings.trainer == "subgraph":
            return reconstruct_subgraph_data(
                self.model, prepared, self.training_config, self.config.runtime.device,
                k_intra=settings.k_intra, k_inter=settings.k_inter,
                batch_size=settings.inference_batch_size, reconstruct=False,
            )
        return reconstruct_data(
            self.model, prepared, self.training_config, self.config.runtime.device, reconstruct=False)

    def decode(self, latent):
        """Decode latent matrices in the trained gene order; batching is internal."""
        if isinstance(latent, dict):
            return {time: self.decode(values) for time, values in latent.items()}
        if self.model is None:
            raise RuntimeError("Train or load the autoencoder before decoding.")
        import anndata as ad
        if isinstance(latent, ad.AnnData):
            decoded = latent.copy()
            decoded.X = self.decode(latent.obsm[self.config.data.latent_key])
            return decoded
        return decode_features(self.model, latent, self.config.runtime.device,
                             self.config.autoencoder.inference_batch_size)

    def save(self, path):
        """Save weights, gene order, training settings and history."""
        return write_checkpoint(self.config.resolve(path), {
            "model_state_dict": self.model.state_dict(), "config": self.training_config.__dict__,
            "api_config": self.config, "genes": self.genes, "history": self.history,
        })

    @classmethod
    def load(cls, path, config=None, device=None):
        state, config = read_checkpoint(path, config, device)
        result = cls(config)
        result.model, result.training_config, _ = load_autoencoder_checkpoint(
            config.resolve(path), device=config.runtime.device, checkpoint=state)
        result.genes = state.get("genes")
        result.history = state.get("history", [])
        return result


def graph_edge_index(adata, adj_key_candidates: tuple[str, ...]) -> torch.Tensor:
    for key in adj_key_candidates:
        if key in adata.obsp:
            adj_matrix = adata.obsp[key]
            coo = adj_matrix.tocoo()
            return torch.tensor(np.vstack([coo.row, coo.col]), dtype=torch.long)
    raise ValueError(f"No adjacency matrix found in adata.obsp. Tried: {adj_key_candidates}")


def expression_array(adata) -> np.ndarray:
    return adata.X.toarray() if sp.issparse(adata.X) else np.asarray(adata.X)


def classify_slice_edges(adata, edge_index: torch.Tensor, slice_key: str, device: torch.device) -> torch.Tensor | None:
    """Return 0 for intra-slice edges and 1 for inter-slice edges when slice labels are available."""

    if slice_key not in adata.obs:
        return None
    slice_values = adata.obs[slice_key].astype(str).to_numpy()
    row = edge_index[0].cpu().numpy()
    col = edge_index[1].cpu().numpy()
    edge_type = (slice_values[row] != slice_values[col]).astype(np.int64)
    return torch.tensor(edge_type, dtype=torch.long, device=device)


def _graph_inputs(adata, config, device):
    """Prepare one ordered graph representation for training and encoding."""
    edges = graph_edge_index(adata, config.adj_key_candidates).to(device)
    edge_type = classify_slice_edges(adata, edges, config.slice_key, device)
    features = torch.tensor(expression_array(adata), device=device, dtype=torch.float32)
    positions = torch.tensor(adata.obsm[config.spatial_key], device=device, dtype=torch.float32)
    return features, edges, positions, edge_type


class FullGraphAutoencoderTrainer:
    """Full-graph SAGA trainer matching the original small/medium example workflow."""

    def __init__(self, model: SAGA, config: AutoencoderTrainingConfig, device: str | torch.device):
        self.model = model
        self.config = config
        self.device = torch.device(device)
        self.loss_history: list[dict[str, Any]] = []
        self.best_loss = float("inf")

    def _prepare_labels(self, adata) -> torch.Tensor | None:
        if self.config.label_key is None or self.config.label_key not in adata.obs:
            return None
        labels = adata.obs[self.config.label_key]
        if hasattr(labels, "cat"):
            codes = labels.cat.codes.to_numpy()
        else:
            _, codes = np.unique(labels.astype(str).to_numpy(), return_inverse=True)
        return torch.tensor(codes, dtype=torch.long, device=self.device)

    def train_step(self, adata, optimizer, epoch: int) -> dict[str, float]:
        self.model.train()
        optimizer.zero_grad()

        features, edge_index, spatial_coords, edge_type = _graph_inputs(adata, self.config, self.device)
        labels = self._prepare_labels(adata)

        outputs = self.model(features, edge_index, spatial_coords, edge_type=edge_type)
        if len(outputs) == 3:
            reconstructed, latent, logits = outputs
        else:
            reconstructed, latent = outputs
            logits = None

        total_loss, terms = autoencoder_loss(
            reconstructed=reconstructed,
            target=features,
            latent=latent,
            weights=self.config.loss_weights,
            logits=logits,
            labels=labels,
        )
        total_loss.backward()
        optimizer.step()

        row = {name: value.item() for name, value in terms.items()}
        row["total_loss"] = total_loss.item()
        row["epoch"] = epoch
        return row

    @torch.no_grad()
    def validate(self, adata) -> float:
        self.model.eval()
        features, edge_index, spatial_coords, edge_type = _graph_inputs(adata, self.config, self.device)
        outputs = self.model(features, edge_index, spatial_coords, edge_type=edge_type)
        reconstructed = outputs[0]
        return torch.nn.functional.mse_loss(reconstructed, features).item()

    def train(self, adata):
        optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.config.lr,
            weight_decay=self.config.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.config.max_epochs, eta_min=1e-6
        )

        with tqdm(range(self.config.max_epochs), desc="Training Autoencoder",
                  unit="epoch", miniters=1, mininterval=.2, dynamic_ncols=True) as progress:
            for epoch in progress:
                loss_dict = self.train_step(adata, optimizer, epoch)
                scheduler.step()
                loss_dict["lr"] = scheduler.get_last_lr()[0]

                if epoch % 10 == 0:
                    val_loss = self.validate(adata)
                    loss_dict["val_loss"] = val_loss
                    self.best_loss = min(self.best_loss, val_loss)

                progress.set_postfix(
                    loss=f"{loss_dict['total_loss']:.4f}", mse=f"{loss_dict.get('mse', 0):.4f}",
                    cosine=f"{loss_dict.get('cosine', 0):.4f}",
                    manifold=f"{loss_dict.get('manifold', 0):.4f}",
                    lr=f"{loss_dict['lr']:.2e}", refresh=False,
                )
                self.loss_history.append(loss_dict)
        return self.model, self.loss_history


class SubgraphAutoencoderTrainer:
    """Subgraph SAGA trainer for large 3D datasets with center-focused losses."""

    def __init__(
        self,
        model: SAGA,
        config: AutoencoderTrainingConfig,
        device: str | torch.device,
        batch_size: int = 5000,
        global_prob: float = 0.3,
        k_intra: int = 5,
        k_inter: int = 4,
        num_workers: int = 0,
        prefetch_factor: int | None = None,
    ):
        self.model = model
        self.config = config
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.global_prob = global_prob
        self.k_intra = k_intra
        self.k_inter = k_inter
        self.num_workers = num_workers
        self.prefetch_factor = prefetch_factor
        self.loss_history: list[dict[str, Any]] = []

    def train_step(self, batch_data, optimizer, epoch: int) -> dict[str, float]:
        self.model.train()
        optimizer.zero_grad()

        features = batch_data["x"].to(self.device)
        spatial_coords = batch_data["pos"].to(self.device)
        edge_index = batch_data["edge_index"].to(self.device)
        edge_type = batch_data.get("edge_type")
        if edge_type is not None:
            edge_type = edge_type.to(self.device)
        center_mask = batch_data["is_center_mask"].to(self.device)
        labels = batch_data.get("label")
        center_labels = labels.to(self.device)[center_mask] if labels is not None else None

        outputs = self.model(features, edge_index, spatial_coords, edge_type=edge_type)
        if len(outputs) == 3:
            reconstructed, latent, logits = outputs
        else:
            reconstructed, latent = outputs
            logits = None

        center_logits = logits[center_mask] if logits is not None else None
        total_loss, terms = autoencoder_loss(
            reconstructed=reconstructed[center_mask],
            target=features[center_mask],
            latent=latent[center_mask],
            weights=self.config.loss_weights,
            logits=center_logits,
            labels=center_labels,
        )
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
        optimizer.step()

        row = {name: value.item() for name, value in terms.items()}
        row["total_loss"] = total_loss.item()
        row["epoch"] = epoch
        row["mode"] = batch_data.get("mode", "")
        return row

    def train(self, adata):
        sampler = SpatialSubgraphSampler(
            adata,
            device=self.device,
            gene_key=None,
            spatial_key=self.config.spatial_key,
            slice_key=self.config.slice_key,
            label_key=self.config.label_key,
            k_intra=self.k_intra,
            k_inter=self.k_inter,
        )
        dataset = GraphBatchStream(
            sampler=sampler,
            batch_size=self.batch_size,
            global_prob=self.global_prob,
        )
        dataloader_kwargs = {
            "dataset": dataset,
            "batch_size": None,
            "num_workers": self.num_workers,
            "pin_memory": self.num_workers > 0,
        }
        if self.num_workers > 0 and self.prefetch_factor is not None:
            dataloader_kwargs["prefetch_factor"] = self.prefetch_factor
        dataloader = DataLoader(**dataloader_kwargs)
        data_iter = iter(dataloader)

        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.lr,
            weight_decay=self.config.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.config.max_epochs,
            eta_min=1e-6,
        )
        steps_per_epoch = max(1, adata.n_obs // self.batch_size)

        with tqdm(range(self.config.max_epochs), desc="Training Autoencoder",
                  unit="epoch", miniters=1, mininterval=.2, dynamic_ncols=True) as progress:
            for epoch in progress:
                epoch_rows = []
                for _ in range(steps_per_epoch):
                    epoch_rows.append(self.train_step(next(data_iter), optimizer, epoch))
                scheduler.step()

                numeric_keys = [key for key in epoch_rows[0] if key not in {"epoch", "mode"}]
                row = {key: float(np.mean([item[key] for item in epoch_rows])) for key in numeric_keys}
                row["epoch"] = epoch
                row["lr"] = scheduler.get_last_lr()[0]
                self.loss_history.append(row)

                progress.set_postfix(
                    loss=f"{row['total_loss']:.4f}", mse=f"{row.get('mse', 0):.4f}",
                    cosine=f"{row.get('cosine', 0):.4f}",
                    manifold=f"{row.get('manifold', 0):.4f}",
                    lr=f"{row['lr']:.2e}", refresh=False,
                )
        return self.model, self.loss_history


def build_autoencoder_model(config: AutoencoderTrainingConfig, device: str | torch.device) -> SAGA:
    model = SAGA(
        input_dim=config.input_dim,
        hidden_dims=config.hidden_dims,
        latent_dim=config.latent_dim,
        conv_spatial_input_dim=config.conv_spatial_input_dim,
        distance_decay_inter_init=config.distance_decay_inter_init,
        num_heads=config.num_heads,
        dropout=config.dropout,
        use_spatial_gat=config.use_spatial_gat,
        decoder_hidden_dims=config.decoder_hidden_dims,
        num_classes=config.num_classes,
        return_classifier=config.num_classes is not None and config.loss_weights.classification > 0,
    )
    return model.to(device)


def autoencoder_config_from_checkpoint(values: dict) -> AutoencoderTrainingConfig:
    values = dict(values)
    if "loss_weights" in values and isinstance(values["loss_weights"], AutoencoderLossWeights):
        pass
    elif "loss_weights" in values and isinstance(values["loss_weights"], dict):
        values["loss_weights"] = AutoencoderLossWeights(**values["loss_weights"])
    else:
        values["loss_weights"] = AutoencoderLossWeights(
            mse=float(values.pop("recon_weight", 1.0)),
            cosine=float(values.pop("cosine_weight", 0.0)),
            latent_l2=float(values.pop("reg_weight", 0.0)),
            manifold=float(values.pop("contrastive_weight", 0.0)),
            classification=float(values.pop("classification_weight", 0.0)),
        )
    allowed_keys = set(AutoencoderTrainingConfig.__dataclass_fields__)
    values = {key: value for key, value in values.items() if key in allowed_keys}
    return AutoencoderTrainingConfig(**values)


def load_autoencoder_checkpoint(model_path: str | Path, device: str | torch.device, checkpoint=None):
    """Load a SAGA checkpoint saved by the migrated notebooks."""

    if checkpoint is None:
        checkpoint = load_checkpoint_state(model_path, device)
    config = autoencoder_config_from_checkpoint(checkpoint["config"])
    model = build_autoencoder_model(config, device)
    state_dict = dict(checkpoint["model_state_dict"])
    for key, value in list(state_dict.items()):
        if key.endswith(".distance_decay"):
            prefix = key[: -len(".distance_decay")]
            state_dict.setdefault(f"{prefix}.distance_decay_intra", value)
            state_dict.setdefault(f"{prefix}.distance_decay_inter", value)
            del state_dict[key]
    model.load_state_dict(state_dict)
    model.eval()
    return model, config, checkpoint


@torch.no_grad()
def decode_features(model: SAGA, latent, device: str | torch.device, batch_size: int = 4096):
    """Decode feature batches using the same implementation for both SAGA routes."""
    model.eval()
    values = np.asarray(latent)
    batches = [model.decode(torch.as_tensor(values[start:start + batch_size], dtype=torch.float32,
                                            device=device)).cpu().numpy()
               for start in range(0, len(values), batch_size)]
    return np.vstack(batches) if batches else np.empty((0, model.output_layer.out_features), dtype=np.float32)


@torch.no_grad()
def reconstruct_data(model: SAGA, adata, config: AutoencoderTrainingConfig, device: str | torch.device, reconstruct: bool = True):
    """Encode AnnData; optionally replace X with reconstruction."""

    import scipy.sparse as sparse

    device = torch.device(device)
    model.eval()
    features, edge_index, spatial_coords, edge_type = _graph_inputs(adata, config, device)
    if not reconstruct:
        encoded = adata.copy()
        encoded.obsm[config.latent_key] = model.encode(
            features, edge_index, spatial_coords, edge_type=edge_type).cpu().numpy()
        return encoded
    outputs = model(features, edge_index, spatial_coords, edge_type=edge_type)
    reconstructed, latent = outputs[0], outputs[1]

    reconstructed_adata = adata.copy()
    reconstructed_adata.X = sparse.csr_matrix(reconstructed.cpu().numpy())
    reconstructed_adata.obsm[config.latent_key] = latent.cpu().numpy()
    reconstructed_adata.obsm["original_expression"] = expression_array(adata)
    return reconstructed_adata


def train_autoencoder_full_graph(
    adata,
    config: AutoencoderTrainingConfig,
    device: str | torch.device,
    save_path: str | Path | None = None,
):
    """Train SAGA on the full graph and optionally save a compatible checkpoint."""

    model = build_autoencoder_model(config, device)
    trainer = FullGraphAutoencoderTrainer(model=model, config=config, device=device)
    trained_model, loss_history = trainer.train(adata)
    reconstructed_adata = reconstruct_data(trained_model, adata, config, device)

    if save_path is not None:
        write_checkpoint(save_path, {
            "model_state_dict": trained_model.state_dict(), "config": config.__dict__,
        })

    return trained_model, reconstructed_adata, loss_history


@torch.no_grad()
def reconstruct_subgraph_data(
    model: SAGA,
    adata,
    config: AutoencoderTrainingConfig,
    device: str | torch.device,
    k_intra: int = 5,
    k_inter: int = 4,
    batch_size: int = 4096,
    reconstruct: bool = True,
):
    """Run SAGA inference slice by slice using the same 3D-KNN context as subgraph training."""

    import scipy.sparse as sparse

    device = torch.device(device)
    model.eval()
    sampler = SpatialSubgraphSampler(
        adata,
        device=device,
        gene_key=None,
        spatial_key=config.spatial_key,
        slice_key=config.slice_key,
        k_intra=k_intra,
        k_inter=k_inter,
    )
    features_np = expression_array(adata)
    latent_matrix = np.zeros((adata.n_obs, config.latent_dim), dtype=np.float32)

    for slice_name in sampler.sorted_slices:
        target_indices = sampler.slice_indices[slice_name]
        slice_id = sampler.sorted_slices.index(slice_name)
        for start in range(0, len(target_indices), batch_size):
            center_indices = target_indices[start : start + batch_size]

            sources = []
            targets = []
            edge_types = []
            center_coords = sampler.pos_np[center_indices]
            current_slice = sampler.sorted_slices[slice_id]
            _, local_indices = sampler.slice_trees[current_slice].query(
                center_coords,
                k=min(k_intra + 1, len(sampler.slice_indices[current_slice])),
                workers=1,
            )
            local_indices = np.atleast_2d(local_indices)
            local_global = sampler.slice_indices[current_slice][local_indices]
            sources.append(local_global.reshape(-1))
            targets.append(np.repeat(center_indices, local_global.shape[1]))
            edge_types.append(np.zeros(local_global.size, dtype=int))

            adjacent_ids = []
            if slice_id > 0:
                adjacent_ids.append(slice_id - 1)
            if slice_id < len(sampler.sorted_slices) - 1:
                adjacent_ids.append(slice_id + 1)
            for adjacent_id in adjacent_ids:
                adjacent_slice = sampler.sorted_slices[adjacent_id]
                _, adjacent_local = sampler.slice_trees[adjacent_slice].query(
                    center_coords,
                    k=min(k_inter, len(sampler.slice_indices[adjacent_slice])),
                    workers=1,
                )
                adjacent_local = np.atleast_2d(adjacent_local)
                adjacent_global = sampler.slice_indices[adjacent_slice][adjacent_local]
                sources.append(adjacent_global.reshape(-1))
                targets.append(np.repeat(center_indices, adjacent_global.shape[1]))
                edge_types.append(np.ones(adjacent_global.size, dtype=int))

            all_sources = np.concatenate(sources)
            all_targets = np.concatenate(targets)
            batch_nodes = np.unique(np.concatenate([center_indices, all_sources]))
            src_mapped = np.searchsorted(batch_nodes, all_sources)
            dst_mapped = np.searchsorted(batch_nodes, all_targets)
            edge_index = torch.tensor(np.vstack([src_mapped, dst_mapped]), dtype=torch.long, device=device)
            edge_type = torch.tensor(np.concatenate(edge_types), dtype=torch.long, device=device)
            batch_nodes_tensor = torch.tensor(batch_nodes, dtype=torch.long)
            batch_x = torch.tensor(features_np[batch_nodes], dtype=torch.float32, device=device)
            batch_pos = torch.tensor(sampler.pos_np[batch_nodes], dtype=torch.float32, device=device)

            latent_all = model.encode(batch_x, edge_index, batch_pos, edge_type=edge_type)
            node_map = {idx: local for local, idx in enumerate(batch_nodes)}
            target_local = [node_map[idx] for idx in center_indices]
            latent_matrix[center_indices] = latent_all[target_local].cpu().numpy()

    reconstructed_adata = adata.copy()
    reconstructed_adata.obsm[config.latent_key] = latent_matrix
    if not reconstruct:
        return reconstructed_adata
    reconstructed_adata.X = sparse.csr_matrix(decode_features(model, latent_matrix, device, batch_size))
    reconstructed_adata.obsm["original_expression"] = features_np
    return reconstructed_adata


def train_autoencoder_subgraph(
    adata,
    config: AutoencoderTrainingConfig,
    device: str | torch.device,
    batch_size: int = 5000,
    global_prob: float = 0.3,
    k_intra: int = 5,
    k_inter: int = 4,
    num_workers: int = 0,
    prefetch_factor: int | None = None,
    save_path: str | Path | None = None,
):
    """Train SAGA with the large-data subgraph workflow and optionally save a checkpoint."""

    model = build_autoencoder_model(config, device)
    trainer = SubgraphAutoencoderTrainer(
        model=model,
        config=config,
        device=device,
        batch_size=batch_size,
        global_prob=global_prob,
        k_intra=k_intra,
        k_inter=k_inter,
        num_workers=num_workers,
        prefetch_factor=prefetch_factor,
    )
    trained_model, loss_history = trainer.train(adata)
    reconstructed_adata = reconstruct_subgraph_data(
        trained_model,
        adata,
        config,
        device,
        k_intra=k_intra,
        k_inter=k_inter,
    )

    if save_path is not None:
        write_checkpoint(save_path, {
            "model_state_dict": trained_model.state_dict(), "config": config.__dict__,
        })

    return trained_model, reconstructed_adata, loss_history
