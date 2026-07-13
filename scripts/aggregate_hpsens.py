"""Report the hyperparameter-sensitivity sweep (full-label macro-F1, seed 42)."""
import json, os, sys
runs = sys.argv[1] if len(sys.argv) > 1 else "runs"
ROWS = [("hp_L3", "layers = 3"), ("hp_L5", "layers = 5 (default)"),
        ("hp_L7", "layers = 7"), ("hp_H128", "hidden = 128"),
        ("hp_H512", "hidden = 512")]
def r(t):
    p = os.path.join(runs, t + "_full.json")
    return json.load(open(p))["results"] if os.path.exists(p) else None
print(f"{'config':<22}{'S1':>8}{'S2':>8}{'warm':>8}")
for tag, desc in ROWS:
    d = r(tag)
    if d:
        print(f"{desc:<22}{d['s1_test']['macro_f1']:>8.3f}"
              f"{d['s2_test']['macro_f1']:>8.3f}{d['test']['macro_f1']:>8.3f}")
    else:
        print(f"{desc:<22}{'-':>8}{'-':>8}{'-':>8}")
