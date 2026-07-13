"""Drug-pair DDI classifier (M1 baseline).

Shared GINE encoder embeds each drug; the pair is represented by
[h1, h2, h1*h2, |h1-h2|] (keeps direction via h1,h2 while adding symmetric
interaction terms) and classified by an MLP into the DDI types.

Deliberately NO PCA in the middle (the original draft's PCA broke the claimed
end-to-end training); dimensionality is handled by the learned head.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from adgcl.models.baselines import (GatedMPNNEncoder, GraphKANEncoder,
                                     GraphTransformerEncoder, SSIDDIEncoder,
                                     WeightedGraphTransformerEncoder)
from adgcl.models.encoder import GINEEncoder


def build_encoder(encoder_type, atom_dim, bond_dim, hidden, num_layers, dropout):
    if encoder_type == "gine":
        return GINEEncoder(atom_dim, bond_dim, hidden, num_layers, dropout)
    if encoder_type == "ssiddi":
        return SSIDDIEncoder(atom_dim, bond_dim, hidden, n_blocks=num_layers,
                             heads=2, dropout=dropout)
    if encoder_type == "gtransformer":      # DrugDAGT line (2024)
        return GraphTransformerEncoder(atom_dim, bond_dim, hidden, num_layers,
                                       heads=4, dropout=dropout)
    if encoder_type == "gmpnn":             # GMPNN-CS line (2022)
        return GatedMPNNEncoder(atom_dim, bond_dim, hidden, num_layers, dropout)
    if encoder_type == "gkan":              # MGKAN line (2026), structure-only port
        return GraphKANEncoder(atom_dim, bond_dim, hidden, num_layers, dropout)
    if encoder_type == "gtx":               # mask-aware graph transformer (ours, pretrainable)
        return WeightedGraphTransformerEncoder(atom_dim, bond_dim, hidden, num_layers,
                                               heads=4, dropout=dropout)
    raise ValueError(f"unknown encoder type: {encoder_type}")


class DDIModel(nn.Module):
    def __init__(self, atom_dim: int, bond_dim: int, num_classes: int,
                 hidden: int = 300, num_layers: int = 5, dropout: float = 0.3,
                 encoder_type: str = "gine"):
        super().__init__()
        self.enc = build_encoder(encoder_type, atom_dim, bond_dim, hidden,
                                 num_layers, dropout)
        d = self.enc.out_dim
        self.head = nn.Sequential(
            nn.Linear(4 * d, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, b1, b2):
        h1 = self.enc(b1.x, b1.edge_index, b1.edge_attr, b1.batch)
        h2 = self.enc(b2.x, b2.edge_index, b2.edge_attr, b2.batch)
        feat = torch.cat([h1, h2, h1 * h2, (h1 - h2).abs()], dim=-1)
        return self.head(feat)
