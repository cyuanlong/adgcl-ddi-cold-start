import json, os, sys
runs = sys.argv[1] if len(sys.argv) > 1 else "runs"
def r(t, key):
    p = os.path.join(runs, t + ".json")
    return f"{json.load(open(p))['results'][key]['macro_f1']:.3f}" if os.path.exists(p) else "-"
M = {"cold": ("s42z_full_pre", "gtransformer_s42_full"),
     "temporal": ("temp_ours_s42", "temp_drugdagt_s42"),
     "scaffold": ("scaf_ours_s42", "scaf_drugdagt_s42")}
for sp, (gine, dagt) in M.items():
    print(f"\n=== {sp} (seed42, macro-F1) ===")
    print(f"{'':<30}{'warm':>8}{'S1':>8}{'S2':>8}")
    for name, tag in [("Ours-GINE (main)", gine), ("DrugDAGT (old GT, sup)", dagt),
                      ("Sup-GTx (same GT, sup)", f"gtx_sup_{sp}_s42"),
                      ("Ours-GTx (GT + our pretrain)", f"gtx_ours_{sp}_s42")]:
        print(f"{name:<30}{r(tag,'test'):>8}{r(tag,'s1_test'):>8}{r(tag,'s2_test'):>8}")
