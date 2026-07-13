"""Network/KG-style baseline: a GCN over the DDI interaction network (the mechanism KGNN /
SumGNN / Decagon rely on), under our cold-start protocol.

Each drug is a node initialised with molecular-composition features (mean atom feature vector),
and a 2-layer GCN propagates over the TRAINING DDI edges to build relational drug embeddings.
Warm drugs sit in a rich neighbourhood; a drug unseen in training is an ISOLATED node (no DDI
edges) and receives only a transform of its own features — exactly the cold-start situation of
network/KG models, which need external edges a brand-new drug does not have. This makes the
"network models cannot cold-start" claim empirical rather than asserted (structure node
features give new drugs a fair chance, so any collapse is due to the dead relational signal).

Run: PYTHONPATH=src python -m adgcl.kg_baseline --tag kg_cold_s42 --seed 42
"""
from __future__ import annotations
import argparse, json, os
import numpy as np, torch, torch.nn as nn, yaml
from torch_geometric.nn import GCNConv
from adgcl.data.dataset import clean_graphs
from adgcl.losses import compute_class_weights
from adgcl.metrics import compute_metrics


class DDIGCN(nn.Module):
    def __init__(self, in_dim, hidden, num_classes, dropout=0.3):
        super().__init__()
        self.inp = nn.Linear(in_dim, hidden)
        self.g1 = GCNConv(hidden, hidden); self.g2 = GCNConv(hidden, hidden)
        self.bn1 = nn.BatchNorm1d(hidden); self.bn2 = nn.BatchNorm1d(hidden)
        self.drop = dropout
        self.head = nn.Sequential(nn.Linear(4 * hidden, hidden), nn.BatchNorm1d(hidden),
                                  nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, num_classes))

    def embed(self, x, ei):
        import torch.nn.functional as F
        h = self.inp(x)
        h = F.dropout(F.relu(self.bn1(self.g1(h, ei))), self.drop, self.training) + h
        h = F.dropout(F.relu(self.bn2(self.g2(h, ei))), self.drop, self.training) + h
        return h

    def forward(self, x, ei, i1, i2):
        h = self.embed(x, ei); e1, e2 = h[i1], h[i2]
        return self.head(torch.cat([e1, e2, e1 * e2, (e1 - e2).abs()], dim=-1))


def main(config_path, tag, seed):
    cfg = yaml.safe_load(open(config_path)); NC = cfg["data"]["num_classes"]
    import random; random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    proc = cfg["data"]["processed_dir"]
    graphs = clean_graphs(torch.load(os.path.join(proc, "drug_graphs.pt"), weights_only=False))
    pairs = torch.load(os.path.join(proc, "pairs.pt"), weights_only=False)
    split = json.load(open(os.path.join(proc, "split_cold.json")))
    drugs = sorted(graphs.keys()); d2n = {d: k for k, d in enumerate(drugs)}
    # node features = mean atom feature per drug (molecular composition)
    X = torch.stack([graphs[d].x.float().mean(0) for d in drugs]).to(dev)
    # training DDI network edges (undirected), test drugs remain isolated -> honest cold start
    e = [[], []]
    for i in split["train"]:
        a, b, _ = pairs[i]
        if a in d2n and b in d2n:
            e[0] += [d2n[a], d2n[b]]; e[1] += [d2n[b], d2n[a]]
    ei = torch.tensor(e, dtype=torch.long, device=dev)
    model = DDIGCN(X.size(1), 300, NC).to(dev)
    cw = compute_class_weights([pairs[i][2] for i in split["train"]], NC).to(dev)
    crit = nn.CrossEntropyLoss(weight=cw); opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    def idxs(keys):
        return (torch.tensor([d2n[pairs[i][0]] for i in keys], device=dev),
                torch.tensor([d2n[pairs[i][1]] for i in keys], device=dev),
                torch.tensor([pairs[i][2] for i in keys], device=dev))
    tr = list(split["train"]); bs = 8192; best, best_state, bad = -1, None, 0
    for ep in range(1, 81):
        model.train(); random.shuffle(tr)
        for s in range(0, len(tr), bs):
            i1, i2, y = idxs(tr[s:s+bs])
            opt.zero_grad(); loss = crit(model(X, ei, i1, i2), y); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            i1, i2, y = idxs(split["valid"]); lg = model(X, ei, i1, i2)
            f1 = compute_metrics(y.cpu().numpy(), lg.argmax(-1).cpu().numpy(),
                                 torch.softmax(lg.float(), -1).cpu().numpy(), NC)["macro_f1"]
        if f1 > best: best, best_state, bad = f1, {k: v.cpu().clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 8: break
    model.load_state_dict(best_state); model.eval(); res = {}
    with torch.no_grad():
        for k in ("test", "s1_test", "s2_test"):
            if k not in split: continue
            i1, i2, y = idxs(split[k]); lg = model(X, ei, i1, i2)
            res[k] = compute_metrics(y.cpu().numpy(), lg.argmax(-1).cpu().numpy(),
                                     torch.softmax(lg.float(), -1).cpu().numpy(), NC)
    print(f"[{tag}] warm {res['test']['macro_f1']:.3f} | S1 {res['s1_test']['macro_f1']:.3f} | "
          f"S2 {res['s2_test']['macro_f1']:.3f}", flush=True)
    os.makedirs("runs", exist_ok=True); json.dump({"tag": tag, "results": res}, open(f"runs/{tag}.json", "w"), indent=2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml"); ap.add_argument("--tag", default="kg_cold_s42")
    ap.add_argument("--seed", type=int, default=42); a = ap.parse_args()
    main(a.config, a.tag, a.seed)
