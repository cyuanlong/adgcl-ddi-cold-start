"""Two-phase architecture schematic (Figure 1) for the paper.
Phase 1: label-free adversarial-IB contrastive pretraining.
Phase 2: transfer to supervised 86-type DDI classification.
Saves runs/figures/figE_architecture.png.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

C = {"enc": "#cfe2f3", "aug": "#f9cb9c", "view": "#d9ead3", "head": "#ead1dc",
     "loss": "#fff2cc", "neutral": "#eeeeee"}


def box(ax, x, y, w, h, text, color, fs=9, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.6",
                 linewidth=1.1, edgecolor="#555", facecolor=color))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight=("bold" if bold else "normal"))


def arrow(ax, x1, y1, x2, y2, style="-|>", color="#444", lw=1.3, ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                 mutation_scale=12, linewidth=lw, color=color, linestyle=ls,
                 shrinkA=2, shrinkB=2))


fig, ax = plt.subplots(figsize=(11, 5.2))
ax.set_xlim(0, 100); ax.set_ylim(0, 52); ax.axis("off")

# ---- Phase 1 (top) ----
ax.text(1, 49.5, "Phase 1 — label-free adversarial information-bottleneck "
        "contrastive pretraining", fontsize=11, fontweight="bold", color="#1F3864")
box(ax, 2, 33, 12, 7, "Molecule\nG (graph)", C["neutral"], 9)
box(ax, 20, 40, 16, 6, "Full view", C["view"], 9)
box(ax, 20, 28, 17, 7, "Adversarial augmenter Aφ\n(learns edge keep-prob)", C["aug"], 8)
box(ax, 41, 28, 14, 6, "Compressed\nview", C["view"], 9)
box(ax, 60, 33, 15, 8, "Shared GINE\nencoder fθ", C["enc"], 9, bold=True)
box(ax, 79, 36, 9, 5, "proj h", C["enc"], 8)
box(ax, 79, 29, 9, 5, "proj h", C["enc"], 8)
box(ax, 90, 32, 9, 7, "InfoNCE\n(agree)", C["loss"], 8)

arrow(ax, 14, 38, 20, 43)           # G -> full
arrow(ax, 14, 35, 20, 31.5)         # G -> augmenter
arrow(ax, 37, 31.5, 41, 31)         # augmenter -> compressed
arrow(ax, 36, 43, 60, 39)           # full -> encoder
arrow(ax, 55, 31, 60, 35)           # compressed -> encoder
arrow(ax, 75, 38, 79, 38.5)         # enc -> proj1
arrow(ax, 75, 35, 79, 31.5)         # enc -> proj2
arrow(ax, 88, 38.5, 90, 36.5)
arrow(ax, 88, 31.5, 90, 34.5)
ax.text(50, 24.5, "min_θ encoder  /  max_φ augmenter   ·   keep-ratio budget  (mean keep ≈ ρ)   ·   "
        "no DDI labels", ha="center", fontsize=8.5, style="italic", color="#444")

# divider
ax.plot([1, 99], [21, 21], color="#bbb", linewidth=0.8, linestyle="--")

# ---- Phase 2 (bottom) ----
ax.text(1, 18.5, "Phase 2 — transfer to supervised 86-type DDI classification",
        fontsize=11, fontweight="bold", color="#1F3864")
box(ax, 2, 10, 11, 6, "Drug i\n(graph)", C["neutral"], 9)
box(ax, 2, 2, 11, 6, "Drug j\n(graph)", C["neutral"], 9)
box(ax, 22, 6, 17, 8, "Shared GINE encoder fθ\n(pretrained)", C["enc"], 8.5, bold=True)
box(ax, 47, 6, 22, 8, "[ hi ‖ hj ‖ hi⊙hj ‖ |hi−hj| ]", C["head"], 8.5)
box(ax, 75, 6, 9, 8, "MLP", C["head"], 9)
box(ax, 88, 6, 11, 8, "86 DDI\ntypes", C["loss"], 9, bold=True)

arrow(ax, 13, 13, 22, 11)
arrow(ax, 13, 5, 22, 9)
arrow(ax, 39, 10, 47, 10)
arrow(ax, 69, 10, 75, 10)
arrow(ax, 84, 10, 88, 10)
# transfer arrow from phase-1 encoder to phase-2 encoder
arrow(ax, 67, 33, 33, 14.5, color="#1F3864", lw=1.6, ls=(0, (4, 2)))
ax.text(48, 23.5, "transfer pretrained encoder", fontsize=8, color="#1F3864",
        style="italic", rotation=0)

os.makedirs("runs/figures", exist_ok=True)
fig.tight_layout()
fig.savefig("runs/figures/figE_architecture.png", dpi=160, bbox_inches="tight")
print("saved runs/figures/figE_architecture.png")
