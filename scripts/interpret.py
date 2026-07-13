"""Interpretability case study: run the trained edge augmenter on known drugs and
colour each bond by its learned keep-probability (blue=retained/important,
red=dropped/redundant). Retained bonds should concentrate on pharmacophores.
Saves runs/figures/figD_interpretability.png.
"""
import io
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import matplotlib
import numpy as np
import torch
from PIL import Image
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from adgcl.data.featurize import ATOM_FDIM, BOND_FDIM, smiles_to_data  # noqa: E402
from adgcl.models.augmenter import EdgeAugmenter  # noqa: E402

DRUGS = {
    "Aspirin": "CC(=O)Oc1ccccc1C(=O)O",
    "Warfarin": "CC(=O)CC(c1ccccc1)C1=C(O)c2ccccc2OC1=O",
    "Ibuprofen": "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
    "Diclofenac": "O=C(O)Cc1ccccc1Nc1c(Cl)cccc1Cl",
}

aug = EdgeAugmenter(ATOM_FDIM, BOND_FDIM)
aug.load_state_dict(torch.load("runs/pretrain_interp_aug.pt", map_location="cpu"))
aug.eval()
cmap = plt.get_cmap("coolwarm_r")


def bond_keep(smi):
    g = smiles_to_data(smi)
    with torch.no_grad():
        m = aug(g.x, g.edge_index, g.edge_attr).numpy()   # eval -> sigmoid
    nb = m.shape[0] // 2                                   # avg the 2 directions
    return np.array([(m[2 * k] + m[2 * k + 1]) / 2 for k in range(nb)])


imgs = {}
for name, smi in DRUGS.items():
    mol = Chem.MolFromSmiles(smi)
    probs = bond_keep(smi)
    bidx = list(range(mol.GetNumBonds()))
    colors = {b: tuple(cmap(float(probs[b]))[:3]) for b in bidx}
    d = rdMolDraw2D.MolDraw2DCairo(360, 300)
    d.DrawMolecule(mol, highlightAtoms=[], highlightBonds=bidx,
                   highlightBondColors=colors)
    d.FinishDrawing()
    imgs[name] = Image.open(io.BytesIO(d.GetDrawingText()))
    print(f"{name}: keep {probs.min():.2f}-{probs.max():.2f} (mean {probs.mean():.2f})")

fig, axes = plt.subplots(1, len(DRUGS), figsize=(3.2 * len(DRUGS), 3.4))
for ax, (name, img) in zip(axes, imgs.items()):
    ax.imshow(img); ax.set_title(name); ax.axis("off")
fig.suptitle("Augmenter bond keep-probability  (blue = retained / important, "
             "red = dropped / redundant)")
os.makedirs("runs/figures", exist_ok=True)
fig.tight_layout(); fig.savefig("runs/figures/figD_interpretability.png", dpi=150)
print("saved runs/figures/figD_interpretability.png")
