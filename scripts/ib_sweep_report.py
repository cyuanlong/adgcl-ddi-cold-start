"""Report the IB-strength sweep: keep_target (rho) vs achieved keep_ratio and
full-label macro-F1 on warm/S1/S2. Shows the bottleneck sweet spot.
"""
import json
import os
import re
import sys

runs = sys.argv[1] if len(sys.argv) > 1 else "runs"
RHOS = ["0.5", "0.7", "0.8", "0.9", "1.0"]


def keep_achieved(rho):
    log = os.path.join(runs, f"pretrain_rho{rho}.log")
    if not os.path.exists(log):
        return "-"
    lines = [l for l in open(log) if "keep_ratio" in l]
    if not lines:
        return "-"
    m = re.search(r"keep_ratio ([\d.]+)", lines[-1])
    return m.group(1) if m else "-"


def f1(res, key):
    return f"{res[key]['macro_f1']:.3f}" if res and key in res else "-"


print(f"{'rho(target)':<12}{'keep(actual)':<14}{'warm':>8}{'S1':>8}{'S2':>8}")
for r in RHOS:
    p = os.path.join(runs, f"rho{r}_full_pre.json")
    res = json.load(open(p))["results"] if os.path.exists(p) else None
    print(f"{r:<12}{keep_achieved(r):<14}"
          f"{f1(res,'test'):>8}{f1(res,'s1_test'):>8}{f1(res,'s2_test'):>8}")
