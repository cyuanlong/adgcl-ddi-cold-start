"""t-SNE of learned pair representations on UNSEEN drugs (S2, both-new), coloured
by the most common interaction types — random encoder vs ours. If ours separates
types where random does not, the label-free representation is genuinely useful on
novel drugs. Saves runs/figures/figT_tsne.png.
"""
import json, os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa
from sklearn.manifold import TSNE  # noqa
from adgcl.data.dataset import PairDDIDataset, clean_graphs, collate  # noqa
from adgcl.models.model import DDIModel  # noqa
from torch.utils.data import DataLoader  # noqa

proc, K = "data/processed", 86
graphs = clean_graphs(torch.load(f"{proc}/drug_graphs.pt", weights_only=False))
pairs = torch.load(f"{proc}/pairs.pt", weights_only=False)
split = json.load(open(f"{proc}/split_cold.json"))
ad = graphs[next(iter(graphs))].x.size(1); bd = graphs[next(iter(graphs))].edge_attr.size(1)
dev = "cuda" if torch.cuda.is_available() else "cpu"

idx = split["s1_test"]
ytr = np.array([pairs[k][2] for k in idx])
top = [c for c, _ in sorted(((c, (ytr == c).sum()) for c in set(ytr)),
                            key=lambda z: -z[1])[:6]]
sel = np.array([i for i, k in enumerate(idx) if pairs[k][2] in top])
rng = np.random.default_rng(0)
if len(sel) > 2500:
    sel = rng.choice(sel, 2500, replace=False)
sub = [idx[i] for i in sel]
ysub = np.array([pairs[k][2] for k in sub])


@torch.no_grad()
def feats(ckpt):
    m = DDIModel(ad, bd, K, 300, 5, 0.3).to(dev)
    m.load_state_dict(torch.load(ckpt, map_location=dev, weights_only=True)); m.eval()
    dl = DataLoader(PairDDIDataset(graphs, pairs, sub), batch_size=512,
                    collate_fn=collate, num_workers=0)
    out = []
    for b1, b2, _ in dl:
        h1 = m.enc(b1.x.to(dev), b1.edge_index.to(dev), b1.edge_attr.to(dev), b1.batch.to(dev))
        h2 = m.enc(b2.x.to(dev), b2.edge_index.to(dev), b2.edge_attr.to(dev), b2.batch.to(dev))
        out.append(torch.cat([h1, h2, h1 * h2, (h1 - h2).abs()], -1).cpu().numpy())
    return np.concatenate(out)


fig, axes = plt.subplots(1, 2, figsize=(9, 4))
cmap = plt.get_cmap("tab10")
for ax, ckpt, ttl, lb in zip(axes, ["runs/s42_full_rand.pt", "runs/s42z_full_pre.pt"],
                             ["Random encoder", "Ours (adv-IB)"], ["(a)", "(b)"]):
    print("t-SNE for", ttl, flush=True)
    z = TSNE(n_components=2, init="pca", perplexity=30, random_state=0).fit_transform(feats(ckpt))
    for j, c in enumerate(top):
        m = ysub == c
        ax.scatter(z[m, 0], z[m, 1], s=5, color=cmap(j), label=f"type {c}", alpha=0.6)
    ax.set_title(ttl, fontsize=11); ax.set_xticks([]); ax.set_yticks([])
    ax.text(-0.05, 1.04, lb, transform=ax.transAxes, fontsize=13, fontweight="bold")
axes[1].legend(fontsize=7, frameon=False, markerscale=2, ncol=2, loc="best")
fig.suptitle("Learned pair representations on unseen drugs (S1), by interaction type")
os.makedirs("runs/figures", exist_ok=True)
fig.tight_layout(); fig.savefig("runs/figures/figT_tsne.png", dpi=160)
print("saved figT_tsne.png")
