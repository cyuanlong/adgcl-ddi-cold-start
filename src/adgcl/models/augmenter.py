"""Learnable edge augmenter + projection head for adversarial-IB contrastive
pretraining.

The augmenter scores each edge and emits a keep-probability in [0,1]; a
Gumbel-sigmoid (concrete) relaxation makes the sampled mask differentiable so
the augmenter can be trained by gradients flowing through the encoder.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ProjectionHead(nn.Module):
    def __init__(self, dim: int, proj: int = 128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, proj))

    def forward(self, x):
        return self.net(x)


class EdgeAugmenter(nn.Module):
    """Edge keep-probabilities from endpoint atom features + bond features."""

    def __init__(self, node_dim: int, edge_dim: int, hidden: int = 128):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(2 * node_dim + edge_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x, edge_index, edge_attr, temperature: float = 1.0):
        u, v = edge_index
        h = torch.cat([x[u], x[v], edge_attr], dim=-1)
        logit = self.mlp(h).squeeze(-1)
        if self.training:
            # Gumbel-sigmoid: differentiable Bernoulli keep-mask
            uni = torch.rand_like(logit).clamp_(1e-6, 1 - 1e-6)
            gumbel = torch.log(uni) - torch.log(1 - uni)
            mask = torch.sigmoid((logit + gumbel) / temperature)
        else:
            mask = torch.sigmoid(logit)
        return mask
