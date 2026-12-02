from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv

from .gat_layers import SpatialAwareGATConv


class SAGA(nn.Module):
    """Spatial-aware graph autoencoder used by STITCH.

    This preserves the original SAGA encoder-decoder structure while adding two compatibility options used by
    dataset-specific research scripts:

    - optional classifier head for spot-level examples;
    - optional `edge_type` argument accepted by `encode`/`forward` for callers that pass it.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int],
        latent_dim: int,
        conv_spatial_input_dim: int,
        num_heads: int = 8,
        dropout: float = 0.1,
        use_spatial_gat: bool = True,
        decoder_hidden_dims: Optional[List[int]] = None,
        num_classes: Optional[int] = None,
        return_classifier: bool = False,
        distance_decay_inter_init: float = 0.5,
    ):
        super().__init__()

        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.use_spatial_gat = use_spatial_gat
        self.return_classifier = return_classifier

        self.encoder_layers = nn.ModuleList()
        prev_dim = input_dim

        for i, hidden_dim in enumerate(hidden_dims):
            is_last = i == len(hidden_dims) - 1
            if is_last:
                if use_spatial_gat:
                    self.encoder_layers.append(
                        SpatialAwareGATConv(
                            prev_dim,
                            latent_dim,
                            conv_spatial_input_dim,
                            heads=1,
                            concat=False,
                            distance_decay_inter_init=distance_decay_inter_init,
                            dropout=dropout,
                        )
                    )
                else:
                    self.encoder_layers.append(
                        GATConv(prev_dim, latent_dim, heads=1, dropout=dropout, concat=False)
                    )
            else:
                if use_spatial_gat:
                    self.encoder_layers.append(
                        SpatialAwareGATConv(
                            prev_dim,
                            hidden_dim,
                            conv_spatial_input_dim,
                            heads=num_heads,
                            concat=True,
                            distance_decay_inter_init=distance_decay_inter_init,
                            dropout=dropout,
                        )
                    )
                else:
                    self.encoder_layers.append(
                        GATConv(prev_dim, hidden_dim, heads=num_heads, dropout=dropout, concat=True)
                    )
                prev_dim = hidden_dim * num_heads

        decoder_dims = hidden_dims[::-1] if decoder_hidden_dims is None else decoder_hidden_dims
        self.decoder_layers = nn.ModuleList()

        prev_dim = latent_dim
        for hidden_dim in decoder_dims:
            self.decoder_layers.append(nn.Linear(prev_dim, hidden_dim))
            prev_dim = hidden_dim

        self.output_layer = nn.Linear(prev_dim, input_dim)
        self.classifier = nn.Linear(latent_dim, num_classes) if num_classes is not None else None

        self.dropout = nn.Dropout(dropout)
        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def encode(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        spatial_coords: Optional[torch.Tensor] = None,
        edge_type: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = x
        for i, layer in enumerate(self.encoder_layers):
            if isinstance(layer, SpatialAwareGATConv) and spatial_coords is not None:
                h_new = layer(h, edge_index, spatial_coords, edge_type=edge_type)
            else:
                h_new = layer(h, edge_index)

            if h_new.shape == h.shape:
                h = h_new + h
            else:
                h = h_new

            if i < len(self.encoder_layers) - 1:
                h = F.elu(h)
                h = self.dropout(h)
        return h

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        h = latent
        for layer in self.decoder_layers:
            h = F.elu(layer(h))
            h = self.dropout(h)
        return self.output_layer(h)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        spatial_coords: Optional[torch.Tensor] = None,
        edge_type: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        latent = self.encode(x, edge_index, spatial_coords, edge_type=edge_type)
        reconstructed = self.decode(latent)
        if self.return_classifier:
            if self.classifier is None:
                raise ValueError("return_classifier=True requires num_classes")
            return reconstructed, latent, self.classifier(latent)
        return reconstructed, latent
