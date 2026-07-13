"""Scaffold split (structural OOD): hold out 20% of Bemis-Murcko scaffolds so
that test drugs carry chemical scaffolds never seen in training. This is a
stricter, chemistry-aware proxy for 'genuinely new drugs' (new chemical matter),
complementing the random drug-disjoint split. Writes data/processed/split_scaffold.json
with the same keys as the cold split (train/valid/test/s1_test/s2_test).
"""
import json, os, random
from collections import defaultdict
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

proc = "data/processed"
pairs = torch.load(f"{proc}/pairs.pt", weights_only=False)
sm = pd.read_csv("data/raw/drug_smiles.csv")
smi = dict(zip(sm["drug_id"], sm["smiles"]))

drugs = sorted({d for p in pairs for d in (p[0], p[1])})
scaf = {}
for d in drugs:
    try:
        scaf[d] = MurckoScaffold.MurckoScaffoldSmiles(smiles=smi.get(d, ""))
    except Exception:
        scaf[d] = ""
by = defaultdict(list)
for d in drugs:
    by[scaf[d]].append(d)
scaffolds = sorted(by.keys())
random.Random(42).shuffle(scaffolds)
n_test = int(0.2 * len(scaffolds))
test_scaf = set(scaffolds[:n_test])
test_drugs = {d for s in test_scaf for d in by[s]}

seen, s1, s2 = [], [], []
for k, (d1, d2, _t) in enumerate(pairs):
    a, b = d1 in test_drugs, d2 in test_drugs
    (s2 if (a and b) else s1 if (a or b) else seen).append(k)
random.Random(43).shuffle(seen)
nval = int(0.1 * len(seen)); nst = int(0.1 * len(seen))
valid, test, train = seen[:nval], seen[nval:nval + nst], seen[nval + nst:]
split = {"scheme": "scaffold", "train": train, "valid": valid, "test": test,
         "s1_test": s1, "s2_test": s2, "test_drugs": sorted(test_drugs)}
# leakage check
td = set(test_drugs)
for k in train + valid + test:
    assert pairs[k][0] not in td and pairs[k][1] not in td
json.dump(split, open(f"{proc}/split_scaffold.json", "w"))
print(f"scaffolds {len(scaffolds)} (test {len(test_scaf)}), test_drugs {len(test_drugs)}")
print({k: len(v) for k, v in split.items() if isinstance(v, list)})
