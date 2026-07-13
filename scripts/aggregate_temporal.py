import json, os, sys
import numpy as np
runs = sys.argv[1] if len(sys.argv) > 1 else "runs"
SEEDS = ["42", "1", "2"]
SPL = [("test", "warm(pre-2010)"), ("s1_test", "S1(1 new)"), ("s2_test", "S2(both new)")]
def res(t):
    p = os.path.join(runs, t + ".json")
    return json.load(open(p))["results"] if os.path.exists(p) else None
def ms(stem, key):
    v = [res(f"{stem}_s{s}")[key]["macro_f1"] for s in SEEDS if res(f"{stem}_s{s}")]
    return f"{np.mean(v):.3f}±{np.std(v):.3f}" if v else "-"
print(f"{'method':<16}" + "".join(f"{nm:>18}" for _, nm in SPL))
for name, stem in [("Random init", "temp_rand"), ("DrugDAGT", "temp_drugdagt"),
                   ("Ours (adv-IB)", "temp_ours")]:
    print(f"{name:<16}" + "".join(f"{ms(stem, k):>18}" for k, _ in SPL))
