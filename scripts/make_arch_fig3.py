"""Transformer-style architecture: tight vertical flow, nested N× containers, residual bypass.
Left = Phase 1 (pretraining), Right = Phase 2 (prediction), shared GINE encoder (nested ×5)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

MSG="#F6C99A"; UPD="#BBD6EA"; ADD="#F6E7A0"; POOL="#CBD5E8"; INP="#F3D6DE"
VIEW="#C9E4C5"; LOSS="#F6E7A0"; CLS="#E7CFE0"; CONT="#EDEDED"; EC="#333333"

fig, ax = plt.subplots(figsize=(11.2, 13.6))
ax.set_xlim(0, 112); ax.set_ylim(0, 138); ax.axis("off")

def box(x, y, w, h, text, fc, fs=8.5, bold=False, ec=EC, lw=1.2, z=4):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=1.1,rounding_size=2.2",
                                fc=fc, ec=ec, lw=lw, zorder=z))
    ax.text(x+w/2, y+h/2, text, ha="center", va="center", fontsize=fs,
            weight=("bold" if bold else "normal"), zorder=z+1)
    return dict(cx=x+w/2, t=(x+w/2, y+h), b=(x+w/2, y), l=(x, y+h/2), r=(x+w, y+h/2),
                x=x, y=y, w=w, h=h)

def cont(x, y, w, h, nx="× 5"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=1.4,rounding_size=3",
                                fc=CONT, ec="#9a9a9a", lw=1.3, zorder=1))
    ax.text(x+w+2.5, y+h/2, nx, ha="left", va="center", fontsize=10, weight="bold", color="#555")

def up(p_b_of_top, p_t_of_bottom, color=EC, lw=1.4, ls="-"):
    # arrow from bottom-box top to top-box bottom
    ax.add_patch(FancyArrowPatch(p_b_of_top, p_t_of_bottom, arrowstyle="-|>", mutation_scale=12,
                                 lw=lw, color=color, linestyle=ls, shrinkA=1, shrinkB=1, zorder=2))

def resid(x, y0, y1):
    ax.add_patch(FancyArrowPatch((x, y0), (x, y1), connectionstyle="arc3,rad=-0.55",
                                 arrowstyle="-|>", mutation_scale=11, lw=1.2, color="#666", zorder=2))

def head(x, y, t, fs=12):
    ax.text(x, y, t, fontsize=fs, weight="bold", color="#1F3864", ha="left", va="center")

# ================= PHASE 1 (left column, x center ~ 33) =================
head(4, 133, "Phase 1 · label-free adversarial-IB pretraining", fs=11)
mol  = box(22, 6, 24, 7, "Molecule  G = (V, E)", INP, 9)
full = box(6,  20, 20, 6, "Full view", VIEW, 8.5)
aug  = box(30, 20, 26, 6, "Edge augmenter A_φ", MSG, 8.5)
up(full["t"], (16, 33)); up(aug["t"], (43, 33))
up(mol["t"], full["b"]); up(mol["t"], aug["b"])
# encoder container (shared, nested ×5)
cont(10, 33, 46, 26, "× 5")
e1 = box(13, 35, 40, 7, "Mask-gated message passing  (Eq 3)", MSG, 8)
e2 = box(13, 44, 40, 7, "GINE update: MLP → BN → ReLU  (Eq 4)", UPD, 8)
add1 = box(24, 53, 18, 4.5, "⊕  Add", ADD, 8)
up(e1["t"], e2["b"]); up(e2["t"], add1["b"])
resid(12.5, 36, 55)  # residual bypass
ax.text(7, 46, "residual", rotation=90, fontsize=7, color="#666", ha="center", va="center")
enc1_top = (33, 59)
up((33, 59), (33, 62))
pool = box(16, 63, 34, 6, "Sum pooling  h ∈ R³⁰⁰  (Eq 5)", POOL, 8.5)
proj = box(20, 74, 26, 6, "Projection g_ψ  (Eq 8)", POOL, 8.5)
nce  = box(18, 85, 30, 7, "InfoNCE  (Eq 10)", LOSS, 9, bold=True)
up(add1["t"], pool["b"]); up(pool["t"], proj["b"]); up(proj["t"], nce["b"])
ax.text(33, 97, "min$_{θ,ψ}$ / max$_φ$   s.t.  Ω = (mean(m) − ρ)²   ·   no labels",
        fontsize=8, style="italic", ha="center", color="#555")

# ================= PHASE 2 (right column, x center ~ 84) =================
head(64, 133, "Phase 2 · supervised 86-type DDI", fs=11)
di = box(64, 20, 18, 6, "Drug i", INP, 8.5)
dj = box(86, 20, 18, 6, "Drug j", INP, 8.5)
cont(64, 33, 40, 12, "× 5")
enc2 = box(67, 35, 34, 8, "GINE encoder f_θ  (pretrained)", UPD, 8.5, bold=True)
up(di["t"], (78, 33)); up(dj["t"], (90, 33))
pair = box(62, 50, 44, 7, "[ h_i ‖ h_j ‖ h_i⊙h_j ‖ |h_i−h_j| ]  (Eq 13)", CLS, 8)
mlp  = box(70, 62, 28, 6, "MLP c_ω  (Eq 14)", CLS, 8.5)
sm   = box(66, 73, 36, 6, "Softmax → 86 DDI types", LOSS, 8.5, bold=True)
up(enc2["t"], pair["b"]); up(pair["t"], mlp["b"]); up(mlp["t"], sm["b"])

# transfer arrow (encoder Phase1 -> Phase2), dashed like cross-connection
up((50, 46), (66, 39), color="#2E5496", ls="--", lw=1.6)
ax.text(52, 50, "transfer f_θ", fontsize=8, style="italic", color="#2E5496")

# divider
ax.plot([4, 108], [104, 104], color="#cccccc", lw=1)

# ================= AUGMENTER INTERNAL (bottom strip) =================
head(4, 100, "", fs=1)
ax.text(4, 109, "Edge augmenter A_φ  (Eqs 6–7)", fontsize=12, weight="bold", color="#1F3864", va="center")
a1 = box(4,   116, 24, 7, "[ x_u ‖ x_v ‖ x_(uv) ]", INP, 8.5)
a2 = box(33,  116, 13, 7, "MLP_φ", MSG, 8.5)
a3 = box(51,  116, 22, 7, "σ → keep-prob π_(uv)", UPD, 8.5)
a4 = box(78,  116, 24, 7, "Gumbel-sigmoid (τ)", UPD, 8.5)
a5 = box(4,   127, 24, 7, "mask m_(uv) ∈ [0,1]", MSG, 8.5, bold=True)
up((28,119.5),(33,119.5)); up((46,119.5),(51,119.5)); up((73,119.5),(78,119.5))
# wrap down to mask
ax.add_patch(FancyArrowPatch((90,123),(16,127), connectionstyle="arc3,rad=0.25",
             arrowstyle="-|>", mutation_scale=12, lw=1.3, color="#666"))

fig.savefig("runs/figures/figE_architecture.png", dpi=180, bbox_inches="tight")
print("saved")
