"""Publication-quality architecture figure (Transformer-paper style):
(a) overall two-phase pipeline, (b) mask-aware GINE layer, (c) edge augmenter."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ENC="#BBD6EA"; AUG="#F6C99A"; VIEW="#C9E4C5"; PROJ="#CBD5E8"; LOSS="#F6E7A0"
CLS="#E7CFE0"; INP="#E6E6E6"; OP="#FFFFFF"; EC="#3a3a3a"

fig, ax = plt.subplots(figsize=(12.8, 15.2))
ax.set_xlim(0, 128); ax.set_ylim(0, 152); ax.axis("off"); ax.invert_yaxis()

def box(x, y, w, h, text, fc=OP, fs=10, bold=False, ec=EC, lw=1.3):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=1.4,rounding_size=3",
                                fc=fc, ec=ec, lw=lw))
    ax.text(x+w/2, y+h/2, text, ha="center", va="center", fontsize=fs,
            weight=("bold" if bold else "normal"), zorder=5)
    return dict(cx=x+w/2, cy=y+h/2, t=(x+w/2, y), b=(x+w/2, y+h),
                l=(x, y+h/2), r=(x+w, y+h/2), x=x, y=y, w=w, h=h)

def arr(p1, p2, color=EC, lw=1.4, ls="-"):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=13, lw=lw,
                                 color=color, linestyle=ls, shrinkA=1, shrinkB=1, zorder=1))

def panel(x, y, t, fs=13):
    ax.text(x, y, t, fontsize=fs, weight="bold", color="#1F3864", ha="left", va="center")

# =================== (a) OVERALL ===================
panel(2, 5, "(a)  Overall architecture")
ax.text(4, 11, "Phase 1 · label-free adversarial-IB contrastive pretraining",
        fontsize=10.5, weight="bold", color="#2E5496", ha="left")
g   = box(4,  26, 22, 9,  "Molecular graph\nG = (V, E)", INP, 9.5)
full= box(40, 15, 22, 8,  "Full view", VIEW, 9.5)
aug = box(40, 30, 26, 9,  "Edge augmenter A_φ\n(learns keep-prob)", AUG, 9)
comp= box(74, 30, 20, 8,  "Compressed\nview  (mask m)", VIEW, 9)
enc = box(86, 15, 20, 12, "Shared\nGINE encoder\nf_θ  (×5)", ENC, 9.5, bold=True)
prj1= box(110,13, 14, 7,  "proj g_ψ", PROJ, 9)
prj2= box(110,24, 14, 7,  "proj g_ψ", PROJ, 9)
loss= box(110,40, 16, 8,  "InfoNCE\n(agree)", LOSS, 9.5)
arr(g["r"], full["l"]); arr(g["r"], aug["l"]); arr(aug["r"], comp["l"])
arr(full["r"], (enc["x"], enc["cy"]-3)); arr(comp["b"], (enc["x"], enc["cy"]+3))
arr(enc["r"], prj1["l"]); arr(enc["r"], prj2["l"])
arr(prj1["r"], loss["l"]); arr(prj2["r"], loss["l"])
ax.text(64, 53,
        "min$_{θ,ψ}$ L$_{NCE}$   ·   max$_{φ}$ subject to keep-ratio budget  Ω(φ) = (mean(m) − ρ)²   ·   no DDI labels",
        fontsize=8.8, style="italic", ha="center", color="#444")

ax.text(4, 66, "Phase 2 · transfer to supervised 86-type DDI classification",
        fontsize=10.5, weight="bold", color="#2E5496", ha="left")
di  = box(4,  74, 18, 7,  "Drug i", INP, 9.5)
dj  = box(4,  85, 18, 7,  "Drug j", INP, 9.5)
enc2= box(32, 76, 22, 11, "Shared f_θ\n(pretrained)", ENC, 9.5, bold=True)
pair= box(62, 76, 32, 11, "[ h_i ‖ h_j ‖\nh_i⊙h_j ‖ |h_i−h_j| ]", CLS, 9)
mlp = box(100,78, 12, 7,  "MLP c_ω", CLS, 9)
out = box(116,77, 9,  9,  "86\ntypes", LOSS, 9, bold=True)
arr(di["r"], (enc2["x"], enc2["cy"]-2)); arr(dj["r"], (enc2["x"], enc2["cy"]+2))
arr(enc2["r"], pair["l"]); arr(pair["r"], mlp["l"]); arr(mlp["r"], out["l"])
arr((enc["cx"], enc["b"][1]), (enc2["cx"]+2, enc2["t"][1]), color="#2E5496", ls="--", lw=1.7)
ax.text(66, 71, "transfer pretrained encoder", fontsize=8.5, style="italic", color="#2E5496")

ax.plot([2, 126], [98, 98], color="#cccccc", lw=1)

# =================== (b) GINE LAYER ===================
panel(2, 103, "(b)  Mask-aware GINE layer  (Eqs 3–4)")
hin  = box(4,  118, 24, 7, "neighbor h_u^(l),  bond x_(uv)", INP, 8.5)
msg  = box(34, 118, 22, 7, "ReLU( h_u + W_e·x_(uv) )", OP, 8.5)
gate = box(62, 118, 14, 7, "× m_(uv)\nmask gate", AUG, 8.5)
agg  = box(82, 118, 12, 7, "Σ → a_v", OP, 8.5)
hself= box(4,  130, 24, 6, "self  (1+ε)·h_v^(l)", INP, 8.5)
mlpb = box(98, 118, 16, 7, "MLP→BN\n→ReLU", ENC, 8.5)
hout = box(100,130, 22, 6, "⊕ h_v^(l)  →  h_v^(l+1)", ENC, 8.5, bold=True)
arr(hin["r"], msg["l"]); arr(msg["r"], gate["l"]); arr(gate["r"], agg["l"])
arr(agg["r"], mlpb["l"]); arr(hself["r"], (mlpb["x"], mlpb["cy"]+3.2))
arr(mlpb["b"], (hout["cx"]-6, hout["t"][1]))

# =================== (c) EDGE AUGMENTER ===================
panel(2, 141, "(c)  Edge augmenter A_φ  (Eqs 6–7)")
c1 = box(4,   145, 24, 6, "[ x_u ‖ x_v ‖ x_(uv) ]", INP, 8.5)
c2 = box(34,  145, 14, 6, "MLP_φ", AUG, 8.5)
c3 = box(54,  145, 20, 6, "σ → keep-prob π_(uv)", OP, 8.5)
c4 = box(80,  145, 22, 6, "Gumbel-sigmoid (τ)", OP, 8.5)
c5 = box(108, 145, 16, 6, "mask m_(uv)\n∈ [0,1]", AUG, 8.5, bold=True)
arr(c1["r"], c2["l"]); arr(c2["r"], c3["l"]); arr(c3["r"], c4["l"]); arr(c4["r"], c5["l"])

fig.savefig("runs/figures/figE_architecture.png", dpi=175, bbox_inches="tight")
print("saved figE_architecture.png")
