"""TWOSIDES second-dataset results: ours vs random, macro-AUPRC and macro-AUROC,
mean +/- sd over 3 seeds."""
import json, os, sys
import numpy as np
runs = sys.argv[1] if len(sys.argv) > 1 else "runs"
SEEDS = ["42", "1", "2"]
SPL = [("test", "warm"), ("s1_test", "S1"), ("s2_test", "S2")]
def res(t):
    p = os.path.join(runs, t + ".json")
    return json.load(open(p))["results"] if os.path.exists(p) else None
def ms(stem, key, metric):
    v = [res(f"{stem}_s{s}")[key][metric] for s in SEEDS if res(f"{stem}_s{s}")]
    return f"{np.mean(v):.3f}±{np.std(v):.3f}" if v else "-"
for metric in ["macro_auprc", "macro_auroc"]:
    print(f"\n=== TWOSIDES {metric} (3 seeds) ===")
    print(f"{'method':<16}" + "".join(f"{nm:>16}" for _, nm in SPL))
    for name, stem in [("Random init", "ts_rand"), ("Ours (adv-IB)", "ts_ours")]:
        print(f"{name:<16}" + "".join(f"{ms(stem, k, metric):>16}" for k, _ in SPL))
