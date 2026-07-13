"""Drug-identity (network/KG-style) baseline: proof that identity-based models cannot cold-start.

Each drug is a LEARNED embedding indexed by its identity (as knowledge-graph / network models
effectively do: a node with learned parameters). No molecular structure is used. Train drugs get
real embeddings; drugs unseen in training (S1/S2) have no node -> map to a shared UNK embedding,
exactly the situation a KG/network model faces for a brand-new drug with no edges. Expectation:
strong on warm (both drugs seen), collapse on S1/S2 -> substantiates that structure-only
representations are required for novel-drug DDI, not asserted.

Run: PYTHONPATH=src python -m adgcl.id_baseline --tag idbase_cold_s42 --seed 42
"""
from __future__ import annotations
import argparse, json, os, time
import numpy as np, torch, torch.nn as nn, yaml
from adgcl.losses import compute_class_weights
from adgcl.metrics import compute_metrics


class IDModel(nn.Module):
    def __init__(self, n_drugs, dim, num_classes, dropout=0.3):
        super().__init__()
        self.emb = nn.Embedding(n_drugs + 1, dim)   # last row = UNK (unseen drug)
        nn.init.normal_(self.emb.weight, std=0.1)
        self.head = nn.Sequential(nn.Linear(4 * dim, dim), nn.BatchNorm1d(dim), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(dim, num_classes))

    def forward(self, i1, i2):
        e1, e2 = self.emb(i1), self.emb(i2)
        return self.head(torch.cat([e1, e2, e1 * e2, (e1 - e2).abs()], dim=-1))


def main(config_path, tag, seed, dim=300):
    cfg = yaml.safe_load(open(config_path))
    cfg["seed"] = seed
    import random; random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    proc = cfg["data"]["processed_dir"]; NC = cfg["data"]["num_classes"]
    pairs = torch.load(os.path.join(proc, "pairs.pt"), weights_only=False)
    split = json.load(open(os.path.join(proc, "split_cold.json")))
    # drug->idx from TRAIN drugs only; UNK = n_train for unseen drugs
    train_drugs = sorted({pairs[i][0] for i in split["train"]} | {pairs[i][1] for i in split["train"]})
    d2i = {d: k for k, d in enumerate(train_drugs)}; UNK = len(train_drugs)
    def idx(d): return d2i.get(d, UNK)
    def batch_of(idxs):
        i1 = torch.tensor([idx(pairs[i][0]) for i in idxs], device=device)
        i2 = torch.tensor([idx(pairs[i][1]) for i in idxs], device=device)
        y = torch.tensor([pairs[i][2] for i in idxs], device=device)
        return i1, i2, y
    model = IDModel(len(train_drugs), dim, NC).to(device)
    cw = compute_class_weights([pairs[i][2] for i in split["train"]], NC).to(device)
    crit = nn.CrossEntropyLoss(weight=cw)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    tr = list(split["train"]); bs = 4096
    best, best_state, bad = -1, None, 0
    for epoch in range(1, 61):
        model.train(); random.shuffle(tr)
        for s in range(0, len(tr), bs):
            i1, i2, y = batch_of(tr[s:s+bs])
            opt.zero_grad(); loss = crit(model(i1, i2), y); loss.backward(); opt.step()
        # val
        model.eval()
        with torch.no_grad():
            i1, i2, y = batch_of(split["valid"])
            f1 = compute_metrics(y.cpu().numpy(), model(i1, i2).argmax(-1).cpu().numpy(),
                                 torch.softmax(model(i1, i2).float(), -1).cpu().numpy(), NC)["macro_f1"]
        if f1 > best: best, best_state, bad = f1, {k: v.cpu().clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 8: break
    model.load_state_dict(best_state); model.eval()
    res = {}
    with torch.no_grad():
        for k in ("test", "s1_test", "s2_test"):
            if k not in split: continue
            i1, i2, y = batch_of(split[k]); logit = model(i1, i2)
            p = torch.softmax(logit.float(), -1).cpu().numpy()
            res[k] = compute_metrics(y.cpu().numpy(), logit.argmax(-1).cpu().numpy(), p, NC)
    print(f"[{tag}] warm {res['test']['macro_f1']:.3f} | S1 {res['s1_test']['macro_f1']:.3f} | "
          f"S2 {res['s2_test']['macro_f1']:.3f}", flush=True)
    os.makedirs("runs", exist_ok=True)
    json.dump({"tag": tag, "results": res}, open(f"runs/{tag}.json", "w"), indent=2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--tag", default="idbase_cold_s42")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    main(a.config, a.tag, a.seed)
