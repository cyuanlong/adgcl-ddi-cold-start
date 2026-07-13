"""Published-baseline encoders, re-implemented to run under our common protocol
(same cold S0/S1/S2 split, same 86-class head, same metrics) so the comparison
isolates the architecture, not the task/eval formulation.

SSIDDIEncoder: faithful port of SSI-DDI's substructure encoder (Nyamabo et al.,
Briefings in Bioinformatics 2021) — a stack of GAT blocks, each producing a
substructure-level readout via self-attention graph pooling (SAGPooling). The
original scores triples with co-attention + RESCAL under a relation-aware binary
objective; here we expose the multi-scale substructure embedding so it plugs into
our shared-encoder pair classifier, keeping the task identical across methods.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import (GATConv, GINConv, LayerNorm, MessagePassing,
                                SAGPooling, TransformerConv, global_add_pool,
                                global_mean_pool)
from torch_geometric.utils import softmax, to_dense_adj, to_dense_batch


class SSIDDIEncoder(nn.Module):
    def __init__(self, atom_dim: int, bond_dim: int, hidden: int = 300,
                 n_blocks: int = 4, heads: int = 2, dropout: float = 0.3):
        super().__init__()
        assert hidden % heads == 0, "hidden must be divisible by heads"
        head_out = hidden // heads
        self.initial_norm = LayerNorm(atom_dim)
        self.convs = nn.ModuleList()
        self.pools = nn.ModuleList()
        self.norms = nn.ModuleList()
        in_f = atom_dim
        for _ in range(n_blocks):
            self.convs.append(GATConv(in_f, head_out, heads))
            self.pools.append(SAGPooling(head_out * heads, min_score=-1))
            self.norms.append(LayerNorm(head_out * heads))
            in_f = head_out * heads          # = hidden
        self.dropout = dropout
        self.out_dim = hidden                # sum of per-block substructure readouts

    def forward(self, x, edge_index, edge_attr, batch, edge_weight=None):
        x = self.initial_norm(x, batch)
        reps = []
        for conv, pool, norm in zip(self.convs, self.pools, self.norms):
            x = conv(x, edge_index)                       # GAT on full graph
            att_x, _, _, att_batch, _, _ = pool(x, edge_index, batch=batch)
            reps.append(global_add_pool(att_x, att_batch))  # substructure readout
            x = F.elu(norm(x, batch))
            x = F.dropout(x, self.dropout, training=self.training)
        return torch.stack(reps, dim=0).sum(0)            # multi-scale [B, hidden]


class GraphTransformerEncoder(nn.Module):
    """DrugDAGT line (Xu et al., BMC Biology 2024): edge-aware graph-transformer
    encoder (multi-head self-attention message passing + residual/LayerNorm).
    Captures the dual-attention graph-transformer backbone under our protocol.
    """

    def __init__(self, atom_dim: int, bond_dim: int, hidden: int = 300,
                 num_layers: int = 5, heads: int = 4, dropout: float = 0.3):
        super().__init__()
        assert hidden % heads == 0
        self.input = nn.Linear(atom_dim, hidden)
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(TransformerConv(hidden, hidden // heads, heads=heads,
                                              edge_dim=bond_dim, dropout=dropout))
            self.norms.append(LayerNorm(hidden))
        self.dropout = dropout
        self.out_dim = hidden

    def forward(self, x, edge_index, edge_attr, batch, edge_weight=None):
        h = self.input(x)
        for conv, norm in zip(self.convs, self.norms):
            m = F.elu(conv(h, edge_index, edge_attr))
            h = norm(h + F.dropout(m, self.dropout, training=self.training), batch)
        return global_mean_pool(h, batch)


class _GatedMPNNLayer(MessagePassing):
    def __init__(self, hidden: int, edge_dim: int):
        super().__init__(aggr="add")
        self.msg = nn.Sequential(nn.Linear(2 * hidden + edge_dim, hidden), nn.ReLU())
        self.gate = nn.Sequential(nn.Linear(2 * hidden + edge_dim, hidden), nn.Sigmoid())
        self.gru = nn.GRUCell(hidden, hidden)

    def forward(self, x, edge_index, edge_attr):
        m = self.propagate(edge_index, x=x, edge_attr=edge_attr)
        return self.gru(m, x)

    def message(self, x_i, x_j, edge_attr):
        z = torch.cat([x_i, x_j, edge_attr], dim=-1)
        return self.msg(z) * self.gate(z)          # gated message


class GatedMPNNEncoder(nn.Module):
    """GMPNN-CS line (Nyamabo et al., Briefings in Bioinformatics 2022): gated
    message-passing with a GRU update, edge-feature aware. Captures the gated-MPNN
    substructure-correlation backbone under our protocol.
    """

    def __init__(self, atom_dim: int, bond_dim: int, hidden: int = 300,
                 num_layers: int = 5, dropout: float = 0.3):
        super().__init__()
        self.input = nn.Linear(atom_dim, hidden)
        self.layers = nn.ModuleList(
            [_GatedMPNNLayer(hidden, bond_dim) for _ in range(num_layers)])
        self.dropout = dropout
        self.out_dim = hidden

    def forward(self, x, edge_index, edge_attr, batch, edge_weight=None):
        h = self.input(x)
        for layer in self.layers:
            h = layer(h, edge_index, edge_attr)
            h = F.dropout(h, self.dropout, training=self.training)
        return global_add_pool(h, batch)


# ----------------------------------------------------------------------------
# MGKAN line (Kolmogorov-Arnold, ICASSP 2026): KAN basis replaces the GNN MLP.
# MGKAN's full model needs DDI/co-interaction/similarity NETWORKS (no cold-start
# for novel drugs by construction); we port its KAN component to the molecular
# setting as a Graph-KAN encoder, for a fair structure-only comparison.
# ----------------------------------------------------------------------------
class ChebyKANLinear(nn.Module):
    """Chebyshev-polynomial KAN layer (learnable basis activations)."""

    def __init__(self, in_f: int, out_f: int, degree: int = 4):
        super().__init__()
        self.degree = degree
        self.coeff = nn.Parameter(
            torch.randn(in_f, out_f, degree + 1) / ((in_f * (degree + 1)) ** 0.5))

    def forward(self, x):
        x = torch.tanh(x)                                  # to [-1, 1]
        cheb = [torch.ones_like(x), x]
        for _ in range(2, self.degree + 1):
            cheb.append(2 * x * cheb[-1] - cheb[-2])
        T = torch.stack(cheb, dim=-1)                      # [N, in_f, degree+1]
        return torch.einsum("nik,iok->no", T, self.coeff)  # [N, out_f]


class GraphKANEncoder(nn.Module):
    def __init__(self, atom_dim: int, bond_dim: int, hidden: int = 300,
                 num_layers: int = 5, dropout: float = 0.3):
        super().__init__()
        self.input = nn.Linear(atom_dim, hidden)
        self.convs = nn.ModuleList(
            [GINConv(ChebyKANLinear(hidden, hidden), train_eps=True)
             for _ in range(num_layers)])
        self.bns = nn.ModuleList([nn.BatchNorm1d(hidden) for _ in range(num_layers)])
        self.dropout = dropout
        self.out_dim = hidden

    def forward(self, x, edge_index, edge_attr, batch, edge_weight=None):
        h = self.input(x)
        for conv, bn in zip(self.convs, self.bns):
            m = F.relu(bn(conv(h, edge_index)))
            h = h + F.dropout(m, self.dropout, training=self.training)
        return global_add_pool(h, batch)


# ----------------------------------------------------------------------------
# MolBridge line (atom-level joint graph refinement, 2025): the two drugs' atoms
# form ONE joint graph; multi-head self-attention learns cross-molecular atom
# interactions A_r, adaptively blended with the real block-diagonal bonds A'.
# Molecular-structure-only; this is a joint PAIR model (not a shared encoder).
# ----------------------------------------------------------------------------
class MolBridgeModel(nn.Module):
    def __init__(self, atom_dim: int, bond_dim: int, num_classes: int,
                 hidden: int = 300, num_layers: int = 5, heads: int = 4,
                 dropout: float = 0.3):
        super().__init__()
        self.proj = nn.Linear(atom_dim, hidden)
        self.attn = nn.ModuleList(
            [nn.MultiheadAttention(hidden, heads, dropout=dropout, batch_first=True)
             for _ in range(num_layers)])
        self.lns = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(num_layers)])
        self.ffns = nn.ModuleList([
            nn.Sequential(nn.Linear(hidden, 2 * hidden), nn.ReLU(),
                          nn.Linear(2 * hidden, hidden)) for _ in range(num_layers)])
        self.alpha = nn.Parameter(torch.tensor(0.5))
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden, num_classes))

    def forward(self, b1, b2):
        x1, m1 = to_dense_batch(b1.x, b1.batch)            # [P, n1, atom_dim]
        x2, m2 = to_dense_batch(b2.x, b2.batch)            # [P, n2, atom_dim]
        n1, n2 = x1.size(1), x2.size(1)
        x = torch.cat([x1, x2], dim=1)                     # [P, n1+n2, atom_dim]
        mask = torch.cat([m1, m2], dim=1)                  # [P, n1+n2] valid nodes
        A1 = to_dense_adj(b1.edge_index, b1.batch, max_num_nodes=n1)
        A2 = to_dense_adj(b2.edge_index, b2.batch, max_num_nodes=n2)
        P = x.size(0)
        Ap = torch.zeros(P, n1 + n2, n1 + n2, device=x.device)
        Ap[:, :n1, :n1] = A1
        Ap[:, n1:, n1:] = A2                               # block-diagonal bonds

        H = self.proj(x)
        key_pad = ~mask                                    # True = padded
        reps = []
        for attn, ln, ffn in zip(self.attn, self.lns, self.ffns):
            _, A_r = attn(H, H, H, key_padding_mask=key_pad, need_weights=True,
                          average_attn_weights=True)        # [P, N, N] learned
            A = (1 - self.alpha) * Ap + self.alpha * A_r    # adaptive blend
            H = ln(H + torch.bmm(A, H))                     # GCN + residual/LN
            H = H + ffn(H)
            reps.append(H)
        H = torch.stack(reps, dim=0).sum(0)                 # multi-scale
        H = H * mask.unsqueeze(-1)
        h = H.sum(1) / mask.sum(1, keepdim=True).clamp(min=1)  # masked mean pool
        return self.head(h)


# ----------------------------------------------------------------------------
# Mask-aware graph transformer: same graph-transformer backbone as DrugDAGT but
# the per-edge attention can be scaled by the augmenter's keep-mask (edge_weight).
# This lets our FULL adversarial-IB pretraining run on the strongest architecture,
# so "best backbone + our pretraining" can be compared to "best backbone supervised".
# ----------------------------------------------------------------------------
class WeightedTransformerConv(MessagePassing):
    def __init__(self, in_ch, out_ch, heads, edge_dim, dropout):
        super().__init__(aggr="add", node_dim=0)
        self.H, self.D = heads, out_ch
        self.lin_q = nn.Linear(in_ch, heads * out_ch)
        self.lin_k = nn.Linear(in_ch, heads * out_ch)
        self.lin_v = nn.Linear(in_ch, heads * out_ch)
        self.lin_e = nn.Linear(edge_dim, heads * out_ch)
        self.dropout = dropout

    def forward(self, x, edge_index, edge_attr, edge_weight=None):
        H, D = self.H, self.D
        q = self.lin_q(x).view(-1, H, D)
        k = self.lin_k(x).view(-1, H, D)
        v = self.lin_v(x).view(-1, H, D)
        e = self.lin_e(edge_attr).view(-1, H, D)
        out = self.propagate(edge_index, q=q, k=k, v=v, e=e, edge_weight=edge_weight)
        return out.view(-1, H * D)

    def message(self, q_i, k_j, v_j, e, index, edge_weight):
        alpha = (q_i * (k_j + e)).sum(-1) / (self.D ** 0.5)     # [E, H]
        alpha = softmax(alpha, index)
        if edge_weight is not None:
            alpha = alpha * edge_weight.view(-1, 1)             # mask scales attention
        alpha = F.dropout(alpha, self.dropout, training=self.training)
        return (v_j + e) * alpha.unsqueeze(-1)                  # [E, H, D]


class WeightedGraphTransformerEncoder(nn.Module):
    """Edge-mask-aware graph transformer (accepts edge_weight for the augmenter)."""

    def __init__(self, atom_dim, bond_dim, hidden=300, num_layers=5, heads=4, dropout=0.3):
        super().__init__()
        assert hidden % heads == 0
        self.input = nn.Linear(atom_dim, hidden)
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(WeightedTransformerConv(hidden, hidden // heads, heads,
                                                      bond_dim, dropout))
            self.norms.append(LayerNorm(hidden))
        self.dropout = dropout
        self.out_dim = hidden

    def forward(self, x, edge_index, edge_attr, batch, edge_weight=None):
        h = self.input(x)
        for conv, norm in zip(self.convs, self.norms):
            m = F.elu(conv(h, edge_index, edge_attr, edge_weight))
            h = norm(h + F.dropout(m, self.dropout, training=self.training), batch)
        return global_mean_pool(h, batch)
