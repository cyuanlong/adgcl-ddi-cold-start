"""TWOSIDES multi-label training: shared GINE encoder + a 963-way side-effect
head, BCE loss. Demonstrates that the same ZINC-pretrained encoder transfers to a
second dataset/task. Metric: macro-AUPRC (and macro-AUROC) over side-effect types.

Run: PYTHONPATH=src python -m adgcl.twosides_train --tag ts_ours \
        --init-encoder runs/pretrain_zinc_s42.pt
"""
from __future__ import annotations
import argparse, json, os, time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torch_geometric.data import Batch, Data
from sklearn.metrics import average_precision_score, roc_auc_score

from adgcl.models.model import DDIModel
from adgcl.data.dataset import clean_graphs

PROC = "data/processed/twosides"


class TS(Dataset):
    def __init__(self, graphs, pairs, labels, idx, n_rel):
        self.g, self.p, self.l, self.idx, self.R = graphs, pairs, labels, idx, n_rel

    def __len__(self): return len(self.idx)

    def __getitem__(self, i):
        k = self.idx[i]; d1, d2 = self.p[k]
        y = torch.zeros(self.R); y[self.l[k]] = 1.0
        return self.g[d1], self.g[d2], y


def collate(s):
    g1, g2, y = zip(*s)
    return Batch.from_data_list(list(g1)), Batch.from_data_list(list(g2)), torch.stack(y)


@torch.no_grad()
def evaluate(model, dl, dev, R):
    model.eval(); ys, ps = [], []
    for b1, b2, y in dl:
        p = torch.sigmoid(model(b1.to(dev), b2.to(dev)).float()).cpu().numpy()
        ps.append(p); ys.append(y.numpy())
    Y, P = np.concatenate(ys), np.concatenate(ps)
    keep = Y.sum(0) > 0
    aup = np.mean([average_precision_score(Y[:, c], P[:, c]) for c in np.where(keep)[0]])
    auroc = np.mean([roc_auc_score(Y[:, c], P[:, c]) for c in np.where(keep)[0]
                     if 0 < Y[:, c].sum() < len(Y)])
    return {"macro_auprc": float(aup), "macro_auroc": float(auroc),
            "n": int(len(Y)), "n_types": int(keep.sum())}


def main(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    import random; random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    graphs = clean_graphs(torch.load(f"{PROC}/drug_graphs.pt", weights_only=False))
    pairs = torch.load(f"{PROC}/pairs.pt", weights_only=False)
    labels = torch.load(f"{PROC}/labels.pt", weights_only=False)
    split = json.load(open(f"{PROC}/split_cold.json"))
    R = json.load(open(f"{PROC}/meta.json"))["n_rel"]
    ad = graphs[next(iter(graphs))].x.size(1); bd = graphs[next(iter(graphs))].edge_attr.size(1)

    def loader(idx, sh): return DataLoader(TS(graphs, pairs, labels, idx, R),
                                           batch_size=512, shuffle=sh, collate_fn=collate,
                                           num_workers=6, persistent_workers=True)
    tr = loader(split["train"], True)
    tests = {k: loader(split[k], False) for k in ("test", "s1_test", "s2_test") if k in split}

    model = DDIModel(ad, bd, R, 300, 5, 0.3).to(dev)
    if a.init_encoder:
        model.enc.load_state_dict(torch.load(a.init_encoder, map_location=dev, weights_only=True))
        print("loaded encoder", a.init_encoder)
    opt = torch.optim.Adam(model.parameters(), lr=5e-4, weight_decay=1e-4)
    crit = nn.BCEWithLogitsLoss()
    print(f"R={R} train={len(split['train'])} tests={ {k: len(split[k]) for k in tests} }")
    for ep in range(1, a.epochs + 1):
        model.train(); t0 = time.time(); tot = 0
        for b1, b2, y in tr:
            opt.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = crit(model(b1.to(dev), b2.to(dev)), y.to(dev))
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
            tot += loss.item()
        if ep % 5 == 0 or ep == a.epochs:
            v = evaluate(model, tests["test"], dev, R)
            print(f"ep{ep:03d} loss {tot/len(tr):.4f} warm-AUPRC {v['macro_auprc']:.4f} {time.time()-t0:.0f}s")
    res = {k: evaluate(model, dl, dev, R) for k, dl in tests.items()}
    print("=== TWOSIDES (macro-AUPRC / macro-AUROC) ===")
    nm = {"test": "warm", "s1_test": "S1", "s2_test": "S2"}
    for k in tests:
        print(f"  {nm[k]:<5} AUPRC {res[k]['macro_auprc']:.4f}  AUROC {res[k]['macro_auroc']:.4f}")
    os.makedirs("runs", exist_ok=True)
    json.dump({"tag": a.tag, "results": res}, open(f"runs/{a.tag}.json", "w"))
    print("saved runs/%s.json" % a.tag)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--init-encoder", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=30)
    main(ap.parse_args())
