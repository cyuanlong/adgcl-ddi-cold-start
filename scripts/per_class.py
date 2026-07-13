"""Per-class / rare-class analysis. Loads two trained checkpoints (ours and the
random-init baseline), runs them on the cold-split test sets, computes per-class
F1, and buckets classes by training frequency (head >=1000, medium 100-999,
tail <100). Reports mean per-class F1 per bucket — does pretraining help the
rare, clinically critical interaction types disproportionately?
"""
import json, os, sys
import numpy as np
import torch
from sklearn.metrics import f1_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from adgcl.data.dataset import PairDDIDataset, clean_graphs, collate  # noqa
from adgcl.models.model import DDIModel  # noqa
from torch.utils.data import DataLoader  # noqa

proc, K = "data/processed", 86
graphs = clean_graphs(torch.load(f"{proc}/drug_graphs.pt", weights_only=False))
pairs = torch.load(f"{proc}/pairs.pt", weights_only=False)
split = json.load(open(f"{proc}/split_cold.json"))
atom_dim = graphs[next(iter(graphs))].x.size(1)
bond_dim = graphs[next(iter(graphs))].edge_attr.size(1)
dev = "cuda" if torch.cuda.is_available() else "cpu"

# training class frequencies -> buckets
cnt = np.bincount([pairs[k][2] for k in split["train"]], minlength=K)
bucket = np.where(cnt >= 1000, 0, np.where(cnt >= 100, 1, 2))  # 0 head,1 mid,2 tail
names = ["head (>=1000)", "medium (100-999)", "tail (<100)"]


@torch.no_grad()
def per_class_f1(ckpt, idx, tag=""):
    print(f"  [{tag}] loading {ckpt} ...", flush=True)
    m = DDIModel(atom_dim, bond_dim, K, 300, 5, 0.3).to(dev)
    m.load_state_dict(torch.load(ckpt, map_location=dev, weights_only=True)); m.eval()
    dl = DataLoader(PairDDIDataset(graphs, pairs, idx), batch_size=1024,
                    collate_fn=collate, num_workers=0)
    ys, ps = [], []
    for b1, b2, y in dl:
        ps.append(m(b1.to(dev), b2.to(dev)).argmax(-1).cpu().numpy()); ys.append(y.numpy())
    print(f"  [{tag}] done ({len(idx)} pairs)", flush=True)
    return f1_score(np.concatenate(ys), np.concatenate(ps),
                    labels=list(range(K)), average=None, zero_division=0)


for split_key, label in [("s1_test", "S1"), ("s2_test", "S2")]:
    fr = per_class_f1("runs/s42_full_rand.pt", split[split_key], f"{label} rand")
    fo = per_class_f1("runs/s42z_full_pre.pt", split[split_key], f"{label} ours")
    print(f"\n=== {label}: per-class macro-F1 by training frequency ===")
    print(f"{'bucket':<18}{'#cls':>6}{'random':>10}{'ours':>10}{'Δ':>8}")
    for bk in range(3):
        sel = bucket == bk
        if sel.sum() == 0:
            continue
        r, o = fr[sel].mean(), fo[sel].mean()
        print(f"{names[bk]:<18}{int(sel.sum()):>6}{r:>10.3f}{o:>10.3f}{o-r:>+8.3f}")
