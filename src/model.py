"""Antisymmetric pairwise head over frozen ESM-2 embeddings.

Sign reversal is built in, not learned: the head g is applied to [z_a, z_b] and
to [z_b, z_a], and the output is the difference. So

    f(a, b) = g([z_a, z_b]) - g([z_b, z_a])  =>  f(a, b) = -f(b, a)  exactly,
    f(a, a) = 0  exactly,

for every parameter setting (Benevenuta et al. 2021). Loop consistency
    f(a,b) + f(b,c) + f(c,a) = 0
cannot be imposed this way -- it holds iff f decomposes as u(b) - u(a) -- so it
enters the objective as a penalty instead.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class AntisymmetricPairModel(nn.Module):
    def __init__(self, dim: int, hidden: int = 256, depth: int = 2,
                 dropout: float = 0.1):
        super().__init__()
        layers, d = [], 2 * dim
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.LayerNorm(hidden), nn.GELU(),
                       nn.Dropout(dropout)]
            d = hidden
        layers += [nn.Linear(d, 1)]
        self.g = nn.Sequential(*layers)

    def forward(self, za: torch.Tensor, zb: torch.Tensor) -> torch.Tensor:
        """Predicted energy difference E(b) - E(a). Shape (B,)."""
        fwd = self.g(torch.cat([za, zb], dim=-1))
        rev = self.g(torch.cat([zb, za], dim=-1))
        return (fwd - rev).squeeze(-1)


class SiameseScoreModel(nn.Module):
    """Ablation: predict a single score per sequence, take the difference.

    This is loop-consistent and antisymmetric *by construction* -- the fully
    constrained end of the spectrum the proposal describes -- but it cannot
    express any pair interaction. Used as the lambda -> infinity reference point.
    """

    def __init__(self, dim: int, hidden: int = 256, depth: int = 2,
                 dropout: float = 0.1):
        super().__init__()
        layers, d = [], dim
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.LayerNorm(hidden), nn.GELU(),
                       nn.Dropout(dropout)]
            d = hidden
        layers += [nn.Linear(d, 1)]
        self.u = nn.Sequential(*layers)

    def forward(self, za, zb):
        return (self.u(zb) - self.u(za)).squeeze(-1)


class FreeFormPairModel(nn.Module):
    """Ablation: no symmetry at all. g([z_a, z_b]) straight through."""

    def __init__(self, dim: int, hidden: int = 256, depth: int = 2,
                 dropout: float = 0.1):
        super().__init__()
        layers, d = [], 2 * dim
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.LayerNorm(hidden), nn.GELU(),
                       nn.Dropout(dropout)]
            d = hidden
        layers += [nn.Linear(d, 1)]
        self.g = nn.Sequential(*layers)

    def forward(self, za, zb):
        return self.g(torch.cat([za, zb], dim=-1)).squeeze(-1)


ARCHITECTURES = {
    "antisym": AntisymmetricPairModel,
    "siamese": SiameseScoreModel,
    "freeform": FreeFormPairModel,
}
