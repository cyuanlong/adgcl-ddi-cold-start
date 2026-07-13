"""3-seed aggregation of the key IB contrast rho=0.7 vs rho=1.0 (full-label
macro-F1). Seed 42 = rho{r}_full_pre; seeds 1,2 = rho{r}_s{seed}_full_pre.
Prints mean+/-std per split and the (0.7 - 1.0) gap = bottleneck-on minus off.
"""
import json
import os
import sys

import numpy as np

runs = sys.argv[1] if len(sys.argv) > 1 else "runs"
RHOS = ["0.7", "1.0"]
SPLITS = [("test", "warm"), ("s1_test", "S1"), ("s2_test", "S2")]


def load(tag):
    p = os.path.join(runs, tag + ".json")
    return json.load(open(p))["results"] if os.path.exists(p) else None


def collect(rho, key):
    tags = [f"rho{rho}_full_pre", f"rho{rho}_s1_full_pre", f"rho{rho}_s2_full_pre"]
    vals = [load(t)[key]["macro_f1"] for t in tags if load(t) and key in load(t)]
    return vals


print(f"{'split':<6}{'rho=0.7 (IB on)':>18}{'rho=1.0 (IB off)':>18}{'Δ(on-off)':>12}")
for key, nm in SPLITS:
    v7, v1 = collect("0.7", key), collect("1.0", key)
    s7 = f"{np.mean(v7):.3f}±{np.std(v7):.3f}" if v7 else "-"
    s1 = f"{np.mean(v1):.3f}±{np.std(v1):.3f}" if v1 else "-"
    d = f"{np.mean(v7) - np.mean(v1):+.3f}" if v7 and v1 else "-"
    print(f"{nm:<6}{s7:>18}{s1:>18}{d:>12}   (n={len(v7)},{len(v1)})")
