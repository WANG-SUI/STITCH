"""Bidirectional structure-flow model used for two-slice interpolation."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class PositionalEncoding3D(nn.Module):
    """Fourier positional features for 3D coordinates."""

    def __init__(self, num_frequencies: int = 5):
        super().__init__()
        self.num_frequencies = num_frequencies

    def forward(self, x):
        coords = x[:, :3]
        features = [coords]
        for idx in range(self.num_frequencies):
            features.append(torch.sin((2.0**idx) * math.pi * coords))
            features.append(torch.cos((2.0**idx) * math.pi * coords))
        return torch.cat(features, dim=-1)


class PositionalEncoding2D(nn.Module):
    """Fourier positional features for XY-only Visium coordinates."""

    def __init__(self, num_frequencies: int = 6):
        super().__init__()
        self.num_frequencies = num_frequencies

    def forward(self, x):
        coords = x[:, :2]
        features = [coords]
        for idx in range(self.num_frequencies):
            features.append(torch.sin((2.0**idx) * math.pi * coords))
            features.append(torch.cos((2.0**idx) * math.pi * coords))
        return torch.cat(features, dim=-1)


class AdaLNBlock(nn.Module):
    """Adaptive layer-normalized feed-forward block."""

    def __init__(self, hidden_dim: int, cond_dim: int, dropout: float = 0.0):
        super().__init__()
        self.norm2 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.ada_mlp = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, 3 * hidden_dim))
        nn.init.zeros_(self.ada_mlp[-1].weight)
        nn.init.zeros_(self.ada_mlp[-1].bias)
        self.ff = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )

    def forward(self, x, style):
        shift_ff, scale_ff, gate_ff = self.ada_mlp(style).chunk(3, dim=1)
        return x + gate_ff * self.ff(self.norm2(x) * (1 + scale_ff) + shift_ff)


class SpatialStructureNetwork(nn.Module):
    """Vector field for bidirectional two-slice structure interpolation."""

    def __init__(self, hidden_dim: int = 256, num_layers: int = 4, num_frequencies: int = 5):
        super().__init__()
        self.pos_encoder = PositionalEncoding3D(num_frequencies=num_frequencies)
        encoded_dim = 3 + 3 * 2 * num_frequencies
        self.x_proj = nn.Linear(encoded_dim, hidden_dim)
        self.t_proj = nn.Sequential(nn.Linear(1, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))
        self.blocks = nn.ModuleList(
            [AdaLNBlock(hidden_dim=hidden_dim, cond_dim=hidden_dim) for _ in range(num_layers)]
        )
        self.final_norm = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.out_proj = nn.Linear(hidden_dim, 3)

    def forward(self, coords_t, t, _probs=None):
        if t.shape[0] != coords_t.shape[0]:
            t = t.expand(coords_t.shape[0], -1)
        x = self.x_proj(self.pos_encoder(coords_t))
        style = self.t_proj(t)
        for block in self.blocks:
            x = block(x, style)
        return self.out_proj(self.final_norm(x)), None


class PlanarStructureNetwork(nn.Module):
    """XY-only vector field for orthogonal Visium section interpolation."""

    def __init__(self, hidden_dim: int = 256, num_layers: int = 4, num_frequencies: int = 6):
        super().__init__()
        self.pos_encoder = PositionalEncoding2D(num_frequencies=num_frequencies)
        encoded_dim = 2 + 2 * 2 * num_frequencies
        self.x_proj = nn.Linear(encoded_dim, hidden_dim)
        self.t_proj = nn.Sequential(nn.Linear(1, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))
        self.blocks = nn.ModuleList(
            [AdaLNBlock(hidden_dim=hidden_dim, cond_dim=hidden_dim) for _ in range(num_layers)]
        )
        self.final_norm = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.out_proj = nn.Linear(hidden_dim, 2)

    def forward(self, coords_t, t, _probs=None):
        if t.shape[0] != coords_t.shape[0]:
            t = t.expand(coords_t.shape[0], -1)
        x = self.x_proj(self.pos_encoder(coords_t))
        style = self.t_proj(t)
        for block in self.blocks:
            x = block(x, style)
        return self.out_proj(self.final_norm(x)), None
