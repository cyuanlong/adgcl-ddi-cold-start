"""Build the processed dataset: featurize unique drugs once, assemble the typed
pair list, compute the configured split, and cache everything.

Outputs (under data/processed/):
  drug_graphs.pt   dict[drug_id -> PyG Data]   (featurized once, reused)
  pairs.pt         list[(d1, d2, type)]
  split_<scheme>.json
  stats.json
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter

import pandas as pd
import torch
import yaml
from tqdm import tqdm

from adgcl.data.featurize import ATOM_FDIM, BOND_FDIM, smiles_to_data
from adgcl.data.splits import (assert_no_drug_leakage, cold_drug_split,
                               random_split, temporal_split)


def _read_csvs(raw_dir, cfg):
    smiles_df = pd.read_csv(os.path.join(raw_dir, cfg["drug_smiles"]))
    ddi_df = pd.read_csv(os.path.join(raw_dir, cfg["ddis"]))
    return smiles_df, ddi_df


def build(config_path: str, limit: int | None = None):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    dcfg = cfg["data"]
    raw_dir = dcfg["raw_dir"]
    out_dir = dcfg["processed_dir"]
    os.makedirs(out_dir, exist_ok=True)

    smiles_df, ddi_df = _read_csvs(raw_dir, dcfg)
    if limit:
        ddi_df = ddi_df.head(limit)
    # drop malformed rows (the release has a stray blank line)
    ddi_df = ddi_df.dropna(subset=["d1", "d2", "type"])
    ddi_df["type"] = ddi_df["type"].astype(int)

    # featurize unique drugs once
    smiles_map = dict(zip(smiles_df["drug_id"], smiles_df["smiles"]))
    graphs, bad = {}, set()
    for did, smi in tqdm(smiles_map.items(), desc="featurize drugs"):
        g = smiles_to_data(smi, drug_id=did)
        if g is None:
            bad.add(did)
        else:
            graphs[did] = g

    # keep only pairs whose both drugs featurized OK
    pairs = []
    for d1, d2, t in zip(ddi_df["d1"], ddi_df["d2"], ddi_df["type"]):
        if d1 in graphs and d2 in graphs:
            pairs.append((str(d1), str(d2), int(t)))

    # split
    scheme = cfg["split"]["scheme"]
    if scheme == "random":
        split = random_split(len(pairs), cfg["split"]["ratios"], cfg["seed"])
    elif scheme == "cold":
        split = cold_drug_split(pairs, cfg["split"]["test_drug_frac"],
                                cfg["split"]["valid_frac"],
                                cfg["split"].get("seen_test_frac", 0.1),
                                cfg["seed"])
        assert_no_drug_leakage(pairs, split)
    elif scheme == "temporal":
        split = temporal_split(pairs)
    else:
        raise ValueError(f"unknown split scheme: {scheme}")

    # persist
    torch.save(graphs, os.path.join(out_dir, "drug_graphs.pt"))
    torch.save(pairs, os.path.join(out_dir, "pairs.pt"))
    with open(os.path.join(out_dir, f"split_{scheme}.json"), "w") as f:
        json.dump(split, f)

    type_counts = Counter(t for _, _, t in pairs)
    stats = {
        "num_drugs_ok": len(graphs),
        "num_drugs_bad_smiles": len(bad),
        "num_pairs": len(pairs),
        "num_types": len(type_counts),
        "atom_fdim": ATOM_FDIM,
        "bond_fdim": BOND_FDIM,
        "split_scheme": scheme,
        "split_sizes": {k: len(v) for k, v in split.items()
                        if isinstance(v, list)},
        "imbalance_ratio": (max(type_counts.values()) / min(type_counts.values())
                            if type_counts else None),
    }
    with open(os.path.join(out_dir, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--limit", type=int, default=None,
                    help="cap #DDI rows for a quick run")
    args = ap.parse_args()
    build(args.config, args.limit)
