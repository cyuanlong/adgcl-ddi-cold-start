"""Scaffold-split (structural OOD) results: macro-F1, ours vs random (3 seeds)
and the strongest baseline DrugDAGT (1 seed)."""
import json, os, sys
import numpy as np
runs = sys.argv[1] if len(sys.argv) > 1 else "runs"
SEEDS = ["42", "1", "2"]
SPL = [("test", "warm"), ("s1_test", "S1"), ("s2_test", "S2")]
def res(t):
    p = os.path.join(runs, t + ".json")
    return json.load(open(p))["results"] if os.path.exists(p) else None
def ms(tags, key):
    v = [res(t)[key]["macro_f1"] for t in tags if res(t) and key in res(t)]
    return f"{np.mean(v):.3f}±{np.std(v):.3f}" if len(v) > 1 else (f"{v[0]:.3f}" if v else "-")
ROWS = [("Random init", [f"scaf_rand_s{s}" for s in SEEDS]),
        ("DrugDAGT", [f"scaf_drugdagt_s{s}" for s in SEEDS]),
        ("Ours (adv-IB)", [f"scaf_ours_s{s}" for s in SEEDS])]
print(f"{'method':<20}" + "".join(f"{nm:>16}" for _, nm in SPL))
for name, tags in ROWS:
    print(f"{name:<20}" + "".join(f"{ms(tags, k):>16}" for k, _ in SPL))
