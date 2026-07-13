"""Drug-pair dataset + collate.

Drug graphs are featurized once and held in a dict; the dataset only stores
index lists into the pair table, so every split is a cheap view over the same
in-memory graphs. Collate builds two PyG Batches (one per side of the pair).
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import torch
from torch.utils.data import Dataset
from torch_geometric.data import Batch, Data

Pair = Tuple[str, str, int]


def clean_graphs(graphs: Dict[str, Data]) -> Dict[str, Data]:
    """Strip non-tensor attrs (smiles/drug_id) so Batch collation stays clean."""
    out = {}
    for did, g in graphs.items():
        out[did] = Data(x=g.x, edge_index=g.edge_index, edge_attr=g.edge_attr)
    return out


class PairDDIDataset(Dataset):
    def __init__(self, graphs: Dict[str, Data], pairs: List[Pair],
                 indices: List[int]):
        self.graphs = graphs
        self.pairs = pairs
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        d1, d2, t = self.pairs[self.indices[i]]
        return self.graphs[d1], self.graphs[d2], t

    def labels(self):
        return [self.pairs[k][2] for k in self.indices]


def collate(samples):
    g1s, g2s, ys = zip(*samples)
    b1 = Batch.from_data_list(list(g1s))
    b2 = Batch.from_data_list(list(g2s))
    y = torch.tensor(ys, dtype=torch.long)
    return b1, b2, y
