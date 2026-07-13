"""Paper figures (journal style: unified palette, panel labels, consistent fonts).
  figA  label-efficiency (random vs ours), panels (a) S1, (b) S2
  figB  IB on/off dissociation
  figC  head-to-head vs baselines, panels (a) S1, (b) S2
Saves PNGs to runs/figures/.
"""
import json, os
import matplotlib
import numpy as np
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa

RUNS, OUT = "runs", "runs/figures"
os.makedirs(OUT, exist_ok=True)
SEEDS = ["42", "1", "2"]
RAND, OURS, GREY, ON = "#4C72B0", "#C44E52", "#B0B0B0", "#C44E52"
plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans",
                     "axes.grid": True, "grid.alpha": 0.25, "axes.axisbelow": True,
                     "axes.spines.top": False, "axes.spines.right": False})


def res(t):
    p = os.path.join(RUNS, t + ".json")
    return json.load(open(p))["results"] if os.path.exists(p) else None


def ms(tags, key):
    v = [res(t)[key]["macro_f1"] for t in tags if res(t) and key in res(t)]
    return (np.mean(v), np.std(v)) if v else (np.nan, 0.0)


def panel(ax, lab):
    ax.text(-0.14, 1.04, lab, transform=ax.transAxes, fontsize=13, fontweight="bold")


# ---- Fig A: label efficiency ----
budgets, xlab = ["4k", "16k", "full"], ["4k", "16k", "82k"]
figA, axes = plt.subplots(1, 2, figsize=(9, 3.6))
for ax, key, ttl, lab in zip(axes, ["s1_test", "s2_test"],
                             ["S1 — one new drug", "S2 — both drugs new"], ["(a)", "(b)"]):
    rm = [ms([f"s{s}_{bd}_rand" for s in SEEDS], key) for bd in budgets]
    om = [ms([f"s{s}z_{bd}_pre" for s in SEEDS], key) for bd in budgets]
    x = np.arange(len(budgets))
    ax.errorbar(x, [a[0] for a in rm], yerr=[a[1] for a in rm], marker="o", ms=6,
                color=RAND, capsize=3, lw=2, label="Random init")
    ax.errorbar(x, [a[0] for a in om], yerr=[a[1] for a in om], marker="s", ms=6,
                color=OURS, capsize=3, lw=2, label="Ours (adv-IB)")
    ax.set_xticks(x); ax.set_xticklabels(xlab)
    ax.set_xlabel("# labelled DDI pairs"); ax.set_ylabel("macro-F1")
    ax.set_title(ttl, fontsize=11); ax.legend(fontsize=9, frameon=False); panel(ax, lab)
figA.tight_layout(); figA.savefig(f"{OUT}/figA_label_efficiency.png", dpi=160)

# ---- Fig B: IB on/off ----
keys, glab = ["test", "s1_test", "s2_test"], ["warm", "S1", "S2"]
on = [ms(["rho0.7_full_pre"] + [f"rho0.7_s{s}_full_pre" for s in ("1", "2")], k) for k in keys]
off = [ms(["rho1.0_full_pre"] + [f"rho1.0_s{s}_full_pre" for s in ("1", "2")], k) for k in keys]
figB, ax = plt.subplots(figsize=(5.2, 3.8))
x = np.arange(len(keys)); w = 0.36
ax.bar(x - w / 2, [a[0] for a in on], w, yerr=[a[1] for a in on], capsize=3,
       color=ON, label="IB on (ρ=0.7)")
ax.bar(x + w / 2, [a[0] for a in off], w, yerr=[a[1] for a in off], capsize=3,
       color=GREY, label="IB off (ρ=1.0)")
ax.set_xticks(x); ax.set_xticklabels(glab); ax.set_ylabel("macro-F1")
ax.set_title("Information bottleneck: on vs off"); ax.legend(fontsize=9, frameon=False)
figB.tight_layout(); figB.savefig(f"{OUT}/figB_ib_dissociation.png", dpi=160)

# ---- Fig C: baselines ----
M = [("GMPNN-CS'22", "gmpnn"), ("SSI-DDI'21", "ssiddi"), ("DrugDAGT'24", "gtransformer"),
     ("MolBridge'25", "molbridge"), ("MGKAN'26", "gkan"), ("GINE-rand", None), ("Ours", None)]
figC, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, key, ttl, lab in zip(axes, ["s1_test", "s2_test"],
                             ["S1 — one new drug", "S2 — both drugs new"], ["(a)", "(b)"]):
    vals = []
    for nm, stem in M:
        if nm == "GINE-rand":
            vals.append(ms([f"s{s}_full_rand" for s in SEEDS], key))
        elif nm == "Ours":
            vals.append(ms([f"s{s}z_full_pre" for s in SEEDS], key))
        else:
            vals.append(ms([f"{stem}_s{s}_full" for s in SEEDS], key))
    colors = [GREY] * (len(M) - 1) + [OURS]
    ax.bar(np.arange(len(M)), [v[0] for v in vals], yerr=[v[1] for v in vals],
           capsize=3, color=colors)
    ax.set_xticks(np.arange(len(M)))
    ax.set_xticklabels([m[0] for m in M], rotation=40, ha="right", fontsize=8.5)
    ax.set_ylabel("macro-F1"); ax.set_title(ttl, fontsize=11)
    ax.set_ylim(0, max(v[0] for v in vals) * 1.22); panel(ax, lab)
figC.tight_layout(); figC.savefig(f"{OUT}/figC_baselines.png", dpi=160)
print("saved restyled figA, figB, figC")
