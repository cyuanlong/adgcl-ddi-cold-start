"""GINE message passing with optional per-edge weights.

The weight lets the adversarial augmenter *soft-drop* edges differentiably:
message_e is scaled by edge_weight_e in [0,1]. With edge_weight=None this is a
standard edge-aware GINE layer (equivalent to the M1 encoder).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing


class WeightedGINEConv(MessagePassing):
    def __init__(self, mlp: nn.Module, edge_dim: int, hidden: int):
        super().__init__(aggr="add")
        self.mlp = mlp
        self.edge_lin = nn.Linear(edge_dim, hidden)
        self.eps = nn.Parameter(torch.zeros(1))

    def forward(self, x, edge_index, edge_attr, edge_weight=None):
        out = self.propagate(edge_index, x=x, edge_attr=edge_attr,
                             edge_weight=edge_weight)
        return self.mlp((1 + self.eps) * x + out)

    def message(self, x_j, edge_attr, edge_weight):
        m = F.relu(x_j + self.edge_lin(edge_attr))
        if edge_weight is not None:
            m = m * edge_weight.view(-1, 1)
        return m
