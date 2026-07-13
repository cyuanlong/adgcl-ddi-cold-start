"""Featurize a SMILES corpus (one SMILES per line) into a list of clean PyG
graphs for contrastive pretraining.

Run:
  PYTHONPATH=src python scripts/build_pretrain_corpus.py \
      --smi data/raw/zinc250k.smi --out data/processed/zinc_graphs.pt
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import torch
from torch_geometric.data import Data
from tqdm import tqdm

from adgcl.data.featurize import smiles_to_data


def main(smi_path, out_path, limit=None):
    smiles = [l.strip() for l in open(smi_path) if l.strip()]
    if limit:
        smiles = smiles[:limit]
    graphs, bad = [], 0
    for smi in tqdm(smiles, desc="featurize corpus"):
        g = smiles_to_data(smi)
        if g is None:
            bad += 1
            continue
        graphs.append(Data(x=g.x, edge_index=g.edge_index, edge_attr=g.edge_attr))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    torch.save(graphs, out_path)
    print(f"saved {len(graphs)} graphs ({bad} invalid) -> {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smi", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    main(args.smi, args.out, args.limit)
