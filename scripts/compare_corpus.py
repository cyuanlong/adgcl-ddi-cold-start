"""Compare seed-42 macro-F1 across encoder init: random vs 1.7k-drug pretrain
vs 250k-ZINC pretrain, at each label budget. Shows whether scaling the
pretraining corpus lifts novel-drug (S1/S2) generalization.
"""
import json
import os
import sys

runs = sys.argv[1] if len(sys.argv) > 1 else "runs"


def load(tag):
    p = os.path.join(runs, tag + ".json")
    return json.load(open(p))["results"] if os.path.exists(p) else None


def cell(d, key):
    return f"{d[key]['macro_f1']:.3f}" if d and key in d else "  -  "


print(f"{'budget':<7}{'split':<6}{'random':>9}{'pre-1.7k':>10}{'pre-250k':>10}"
      f"{'Δ(250k-rand)':>14}")
for b in ["4k", "16k", "full"]:
    r, p1, p2 = load(f"s42_{b}_rand"), load(f"s42_{b}_pre"), load(f"s42z_{b}_pre")
    for key, nm in [("test", "warm"), ("s1_test", "S1"), ("s2_test", "S2")]:
        d = ""
        if r and p2 and key in r and key in p2:
            d = f"{p2[key]['macro_f1'] - r[key]['macro_f1']:+.3f}"
        print(f"{b:<7}{nm:<6}{cell(r,key):>9}{cell(p1,key):>10}"
              f"{cell(p2,key):>10}{d:>14}")
    print()
