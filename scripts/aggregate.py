"""Aggregate multi-seed runs into mean +/- std tables.

Reads runs/s<seed>_<budget>_<cond>.json (cond in {rand,pre}) and prints, per
(budget, cond), the mean +/- std of macro-F1 / acc / macro-AUPRC across seeds
for each test split. Also prints the pretrained-minus-random delta.

Run:  python scripts/aggregate.py [runs_dir]
"""
import glob
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np

runs_dir = sys.argv[1] if len(sys.argv) > 1 else "runs"
PAT = re.compile(r"s(\d+)_(\w+?)_(rand|pre)$")
SPLITS = [("test", "warm"), ("s1_test", "S1"), ("s2_test", "S2")]
BUDGET_ORDER = {"4k": 0, "16k": 1, "full": 2}

# acc[(budget,cond,split)] -> list of (macro_f1, acc, auprc) across seeds
bucket = defaultdict(lambda: defaultdict(list))
seeds_seen = set()
for fp in glob.glob(os.path.join(runs_dir, "*.json")):
    tag = json.load(open(fp)).get("tag", "")
    m = PAT.match(tag)
    if not m:
        continue
    seed, budget, cond = m.group(1), m.group(2), m.group(3)
    seeds_seen.add(seed)
    res = json.load(open(fp))["results"]
    for key, _ in SPLITS:
        if key in res:
            r = res[key]
            bucket[(budget, cond)][key].append(
                (r["macro_f1"], r["acc"], r["macro_auprc"]))


def ms(vals, i):
    a = np.array([v[i] for v in vals])
    return a.mean(), a.std()


budgets = sorted({b for b, _ in bucket}, key=lambda b: BUDGET_ORDER.get(b, 99))
print(f"seeds: {sorted(seeds_seen)}  (n={len(seeds_seen)})\n")
print(f"{'budget':<7}{'cond':<6}{'split':<6}"
      f"{'macroF1':>16}{'acc':>16}{'AUPRC':>16}")
for b in budgets:
    for cond in ("rand", "pre"):
        if (b, cond) not in bucket:
            continue
        for key, nm in SPLITS:
            vals = bucket[(b, cond)].get(key)
            if not vals:
                continue
            f_m, f_s = ms(vals, 0); a_m, a_s = ms(vals, 1); p_m, p_s = ms(vals, 2)
            print(f"{b:<7}{cond:<6}{nm:<6}"
                  f"{f_m:>8.3f}±{f_s:<6.3f}{a_m:>8.3f}±{a_s:<6.3f}"
                  f"{p_m:>8.3f}±{p_s:<6.3f}")
    # delta (pre - rand) on macro-F1
    if (b, "rand") in bucket and (b, "pre") in bucket:
        for key, nm in SPLITS:
            rv = bucket[(b, "rand")].get(key); pv = bucket[(b, "pre")].get(key)
            if rv and pv:
                d = np.mean([v[0] for v in pv]) - np.mean([v[0] for v in rv])
                print(f"{b:<7}{'ΔF1':<6}{nm:<6}{d:>+8.3f}")
    print()
