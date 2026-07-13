"""3-seed comparison of encoder init: random vs pre-1.7k vs pre-250k(ZINC).
Prints mean +/- std macro-F1 over seeds {42,1,2} per (budget, split), plus the
pre-250k minus random delta.
"""
import json
import os
import sys

import numpy as np

runs = sys.argv[1] if len(sys.argv) > 1 else "runs"
SEEDS = ["42", "1", "2"]
BUDGETS = ["4k", "16k", "full"]
SPLITS = [("test", "warm"), ("s1_test", "S1"), ("s2_test", "S2")]
CONDS = [("random", "s{s}_{b}_rand"),
         ("pre-1.7k", "s{s}_{b}_pre"),
         ("pre-250k", "s{s}z_{b}_pre")]


def load(tag):
    p = os.path.join(runs, tag + ".json")
    return json.load(open(p))["results"] if os.path.exists(p) else None


def stats(tmpl, b, key):
    vals = []
    for s in SEEDS:
        r = load(tmpl.format(s=s, b=b))
        if r and key in r:
            vals.append(r[key]["macro_f1"])
    return (np.mean(vals), np.std(vals), len(vals)) if vals else (None, None, 0)


print(f"{'budget':<7}{'split':<6}"
      + "".join(f"{c[0]:>16}" for c in CONDS) + f"{'Δ250k-rand':>12}")
for b in BUDGETS:
    for key, nm in SPLITS:
        line = f"{b:<7}{nm:<6}"
        means = {}
        for cname, tmpl in CONDS:
            m, sd, n = stats(tmpl, b, key)
            means[cname] = m
            line += f"{(f'{m:.3f}±{sd:.3f}' if m is not None else '-'):>16}"
        if means["random"] is not None and means["pre-250k"] is not None:
            line += f"{means['pre-250k'] - means['random']:>+12.3f}"
        print(line)
    print()
