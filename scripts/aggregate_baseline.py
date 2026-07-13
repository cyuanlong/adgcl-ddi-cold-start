"""Head-to-head at full labels under our cold split (3 seeds, mean+/-std):
published baseline (SSI-DDI, our re-impl) vs our GINE random vs our method
(GINE + ZINC-250k adversarial-IB pretrain). All same task/split/metrics.
"""
import json
import os
import sys

import numpy as np

runs = sys.argv[1] if len(sys.argv) > 1 else "runs"
def trip(stem):
    return [f"{stem}_s42_full", f"{stem}_s1_full", f"{stem}_s2_full"]


METHODS = [
    ("GMPNN-CS (re-impl '22)", trip("gmpnn")),
    ("SSI-DDI (re-impl '21)", trip("ssiddi")),
    ("DrugDAGT-GT (re-impl '24)", trip("gtransformer")),
    ("MolBridge (re-impl '25)", trip("molbridge")),
    ("Graph-KAN/MGKAN ('26)", trip("gkan")),
    ("GINE (random)", ["s42_full_rand", "s1_full_rand", "s2_full_rand"]),
    ("Ours (GINE+ZINC-IB)", ["s42z_full_pre", "s1z_full_pre", "s2z_full_pre"]),
]
SPLITS = [("test", "warm"), ("s1_test", "S1"), ("s2_test", "S2")]


def load(tag):
    p = os.path.join(runs, tag + ".json")
    return json.load(open(p))["results"] if os.path.exists(p) else None


def cell(tags, key):
    vals = [load(t)[key]["macro_f1"] for t in tags if load(t) and key in load(t)]
    return (f"{np.mean(vals):.3f}±{np.std(vals):.3f}", len(vals)) if vals else ("-", 0)


print(f"{'method':<22}" + "".join(f"{nm:>14}" for _, nm in SPLITS) + "   (n)")
for name, tags in METHODS:
    row = f"{name:<22}"
    n = 0
    for key, _ in SPLITS:
        s, n = cell(tags, key)
        row += f"{s:>14}"
    print(row + f"   ({n})")
