"""Combined multi-panel 'mechanism' figure (Nature-Communications density):
  (a) label-efficiency S1   (b) label-efficiency S2
  (c) corpus-size effect    (d) information bottleneck on/off
Saves runs/figures/figM_mechanism.png.
"""
import json, os
import matplotlib
import numpy as np
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa

RUNS, OUT = "runs", "runs/figures"
os.makedirs(OUT, exist_ok=True)
SEEDS = ["42", "1", "2"]
RAND, OURS, GREY, MID = "#4C72B0", "#C44E52", "#B0B0B0", "#55A868"
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25,
                     "axes.axisbelow": True, "axes.spines.top": False,
                     "axes.spines.right": False})


def res(t):
    p = os.path.join(RUNS, t + ".json")
    return json.load(open(p))["results"] if os.path.exists(p) else None


def ms(tags, key):
    v = [res(t)[key]["macro_f1"] for t in tags if res(t) and key in res(t)]
    return (np.mean(v), np.std(v)) if v else (np.nan, 0.0)


def lab(ax, t):
    ax.text(-0.16, 1.05, t, transform=ax.transAxes, fontsize=13, fontweight="bold")


fig, ax = plt.subplots(2, 2, figsize=(9.2, 7.0))
bud, xl = ["4k", "16k", "full"], ["4k", "16k", "82k"]

# (a),(b) label efficiency
for j, (key, ttl) in enumerate([("s1_test", "S1 — one new drug"),
                                 ("s2_test", "S2 — both drugs new")]):
    a = ax[0, j]
    rm = [ms([f"s{s}_{bd}_rand" for s in SEEDS], key) for bd in bud]
    om = [ms([f"s{s}z_{bd}_pre" for s in SEEDS], key) for bd in bud]
    x = np.arange(len(bud))
    a.errorbar(x, [u[0] for u in rm], yerr=[u[1] for u in rm], marker="o",
               color=RAND, capsize=3, lw=2, label="Random init")
    a.errorbar(x, [u[0] for u in om], yerr=[u[1] for u in om], marker="s",
               color=OURS, capsize=3, lw=2, label="Ours (adv-IB)")
    a.set_xticks(x); a.set_xticklabels(xl); a.set_xlabel("# labelled DDI pairs")
    a.set_ylabel("macro-F1"); a.set_title(ttl, fontsize=10)
    a.legend(fontsize=8, frameon=False); lab(a, "(a)" if j == 0 else "(b)")

# (c) corpus size (S1 & S2, three conditions at full labels)
a = ax[1, 0]
conds = [("Random", "s{s}_full_rand", RAND), ("1.7k corpus", "s{s}_full_pre", MID),
         ("250k corpus", "s{s}z_full_pre", OURS)]
x = np.arange(2); w = 0.26
for i, (nm, tmpl, col) in enumerate(conds):
    s1 = ms([tmpl.format(s=s) for s in SEEDS], "s1_test")
    s2 = ms([tmpl.format(s=s) for s in SEEDS], "s2_test")
    a.bar(x + (i - 1) * w, [s1[0], s2[0]], w, yerr=[s1[1], s2[1]], capsize=2,
          color=col, label=nm)
a.set_xticks(x); a.set_xticklabels(["S1", "S2"]); a.set_ylabel("macro-F1")
a.set_title("Pretraining-corpus size (full labels)", fontsize=10)
a.legend(fontsize=8, frameon=False); lab(a, "(c)")

# (d) IB on/off
a = ax[1, 1]
keys, gl = ["test", "s1_test", "s2_test"], ["warm", "S1", "S2"]
on = [ms(["rho0.7_full_pre"] + [f"rho0.7_s{s}_full_pre" for s in ("1", "2")], k) for k in keys]
off = [ms(["rho1.0_full_pre"] + [f"rho1.0_s{s}_full_pre" for s in ("1", "2")], k) for k in keys]
x = np.arange(3); w = 0.36
a.bar(x - w / 2, [u[0] for u in on], w, yerr=[u[1] for u in on], capsize=2,
      color=OURS, label="IB on (ρ=0.7)")
a.bar(x + w / 2, [u[0] for u in off], w, yerr=[u[1] for u in off], capsize=2,
      color=GREY, label="IB off (ρ=1.0)")
a.set_xticks(x); a.set_xticklabels(gl); a.set_ylabel("macro-F1")
a.set_title("Information bottleneck on vs off", fontsize=10)
a.legend(fontsize=8, frameon=False); lab(a, "(d)")

fig.tight_layout()
fig.savefig(f"{OUT}/figM_mechanism.png", dpi=160)
print("saved figM_mechanism.png")
