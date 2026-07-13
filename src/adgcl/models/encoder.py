"""Edge-aware GINE encoder with optional per-edge weights.

Same architecture used in M1 (random init) and M2 (contrastive-pretrained init),
so the only thing that changes between them is the initialization -> any S1/S2
gain is attributable to pretraining, not architecture.
"""
from __future__ import annotations

import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import global_add_pool

from adgcl.models.conv import WeightedGINEConv


class GINEEncoder(nn.Module):
    def __init__(self, atom_dim: int, bond_dim: int, hidden: int = 300,
                 num_layers: int = 5, dropout: float = 0.3):
        super().__init__()
        self.input = nn.Linear(atom_dim, hidden)
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        for _ in range(num_layers):
            mlp = nn.Sequential(
                nn.Linear(hidden, 2 * hidden), nn.ReLU(),
                nn.Linear(2 * hidden, hidden),
            )
            self.convs.append(WeightedGINEConv(mlp, bond_dim, hidden))
            self.bns.append(nn.BatchNorm1d(hidden))
        self.dropout = dropout
        self.out_dim = hidden

    def forward(self, x, edge_index, edge_attr, batch, edge_weight=None,
                return_nodes=False):
        h = self.input(x)
        for conv, bn in zip(self.convs, self.bns):
            m = conv(h, edge_index, edge_attr, edge_weight)
            m = bn(m)
            m = F.relu(m)
            m = F.dropout(m, self.dropout, training=self.training)
            h = h + m
        if return_nodes:          # per-node embeddings (for attribute-masking SSL)
            return h
        return global_add_pool(h, batch)
