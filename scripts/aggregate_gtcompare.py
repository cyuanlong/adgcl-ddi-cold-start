import json, os, sys
runs = sys.argv[1] if len(sys.argv) > 1 else "runs"
def r(t, key):
    p = os.path.join(runs, t + ".json")
    return f"{json.load(open(p))['results'][key]['macro_f1']:.3f}" if os.path.exists(p) else "-"
# split -> (ours-GINE tag, DrugDAGT-supervised tag, ours-GT tag)
M = {"cold": ("s42z_full_pre", "gtransformer_s42_full", "gtpre_cold_s42"),
     "temporal": ("temp_ours_s42", "temp_drugdagt_s42", "gtpre_temporal_s42"),
     "scaffold": ("scaf_ours_s42", "scaf_drugdagt_s42", "gtpre_scaffold_s42")}
for sp, (gine, dagt, gt) in M.items():
    print(f"\n=== {sp} split (seed42, macro-F1) ===")
    print(f"{'':<22}{'S1':>8}{'S2':>8}")
    for name, tag in [("Ours-GINE", gine), ("DrugDAGT (sup. GT)", dagt), ("Ours-GT (pretrained GT)", gt)]:
        print(f"{name:<22}{r(tag,'s1_test'):>8}{r(tag,'s2_test'):>8}")
