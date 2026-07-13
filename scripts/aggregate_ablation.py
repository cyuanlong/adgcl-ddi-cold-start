"""Ablation summary (full-label macro-F1, 3 seeds): no pretraining -> random-aug
pretraining -> adversarial-IB pretraining (ours). Isolates the two design choices
(pretraining at all; learned-adversarial vs random augmentation)."""
import json, os, sys
import numpy as np
runs = sys.argv[1] if len(sys.argv) > 1 else "runs"
SEEDS = ["42", "1", "2"]
SPLITS = [("test", "warm"), ("s1_test", "S1"), ("s2_test", "S2")]
ROWS = [
    ("No pretraining (random init)", "s{s}_full_rand"),
    ("+ random-aug pretraining", "rndaug_s{s}_full"),
    ("+ adversarial-IB pretraining (ours)", "s{s}z_full_pre"),
]
def res(t):
    p = os.path.join(runs, t + ".json")
    return json.load(open(p))["results"] if os.path.exists(p) else None
def ms(tmpl, key):
    v = [res(tmpl.format(s=s))[key]["macro_f1"] for s in SEEDS
         if res(tmpl.format(s=s)) and key in res(tmpl.format(s=s))]
    return (f"{np.mean(v):.3f}±{np.std(v):.3f}", len(v)) if v else ("-", 0)
print(f"{'variant':<38}" + "".join(f"{nm:>14}" for _, nm in SPLITS) + "  (n)")
for name, tmpl in ROWS:
    cells = [ms(tmpl, k) for k, _ in SPLITS]
    print(f"{name:<38}" + "".join(f"{c[0]:>14}" for c in cells) + f"  ({cells[-1][1]})")
