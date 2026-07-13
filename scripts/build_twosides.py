"""Build the TWOSIDES second dataset (multi-label polypharmacy side effects):
parse the CSV, featurise drugs from inline SMILES, build per-pair multi-hot
labels over the 963 side-effect types, and make a drug-disjoint cold split.
Outputs under data/processed/twosides/.
"""
import json, os, sys
from collections import defaultdict
import torch
from tqdm import tqdm
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from adgcl.data.featurize import smiles_to_data  # noqa
from adgcl.data.splits import cold_drug_split, assert_no_drug_leakage  # noqa

CSV = "data/raw/twosides_ge_500.csv"
OUT = "data/processed/twosides"
os.makedirs(OUT, exist_ok=True)

smiles, pair_labels = {}, defaultdict(set)
with open(CSV) as f:
    f.readline()  # header
    for line in tqdm(f, desc="parse twosides"):
        parts = line.rstrip("\n").split(",")
        if len(parts) < 6:
            continue
        d1, s1, d2, s2, _y, ny = parts[0], parts[1], parts[2], parts[3], parts[4], parts[5]
        smiles.setdefault(d1, s1); smiles.setdefault(d2, s2)
        a, b = (d1, d2) if d1 <= d2 else (d2, d1)
        pair_labels[(a, b)].add(int(ny))

n_rel = 1 + max(max(v) for v in pair_labels.values())
print(f"drugs {len(smiles)}  pairs {len(pair_labels)}  relations {n_rel}")

graphs, bad = {}, set()
for did, smi in tqdm(smiles.items(), desc="featurise"):
    g = smiles_to_data(smi, drug_id=did)
    (graphs.__setitem__(did, g) if g is not None else bad.add(did))

pairs, labels = [], []
for (d1, d2), rels in pair_labels.items():
    if d1 in graphs and d2 in graphs:
        pairs.append((d1, d2)); labels.append(sorted(rels))

split = cold_drug_split([(d1, d2, 0) for d1, d2 in pairs],
                        test_drug_frac=0.2, valid_frac=0.1, seen_test_frac=0.1, seed=42)
assert_no_drug_leakage([(d1, d2, 0) for d1, d2 in pairs], split)

torch.save(graphs, f"{OUT}/drug_graphs.pt")
torch.save(pairs, f"{OUT}/pairs.pt")
torch.save(labels, f"{OUT}/labels.pt")
json.dump({"n_rel": n_rel}, open(f"{OUT}/meta.json", "w"))
json.dump(split, open(f"{OUT}/split_cold.json", "w"))
print({k: len(v) for k, v in split.items() if isinstance(v, list)},
      "bad_smiles", len(bad))
