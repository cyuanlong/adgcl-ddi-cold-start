"""Contrastive pretraining of the graph-TRANSFORMER backbone with our objective
(random edge-drop augmentation; the ablation shows this captures most of the
pretraining benefit). This composes our label-free pretraining with a stronger
architecture, to address the finding that under aggressive temporal/scaffold
shift the GINE backbone — not the objective — is limiting.

Run: PYTHONPATH=src python -m adgcl.pretrain_transformer --corpus data/processed/zinc_graphs.pt \
        --epochs 20 --batch-size 1024 --keep 0.8 --out runs/pretrain_gt_s42.pt
"""
from __future__ import annotations
import argparse, os, time
import torch
import torch.nn.functional as F
import yaml
from torch_geometric.loader import DataLoader as GeoLoader

from adgcl.data.dataset import clean_graphs
from adgcl.models.augmenter import ProjectionHead
from adgcl.models.baselines import GraphTransformerEncoder
from adgcl.pretrain import info_nce


def random_prune(ei, ea, keep):
    m = torch.rand(ei.size(1), device=ei.device) < keep
    return ei[:, m], ea[m]


def main(a):
    cfg = yaml.safe_load(open(a.config))
    ec = cfg["encoder"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    data_list = (torch.load(a.corpus, weights_only=False) if a.corpus else
                 list(clean_graphs(torch.load("data/processed/drug_graphs.pt",
                                              weights_only=False)).values()))
    ad = data_list[0].x.size(1); bd = data_list[0].edge_attr.size(1)
    loader = GeoLoader(data_list, batch_size=a.batch_size, shuffle=True, drop_last=True,
                       num_workers=8, persistent_workers=True, pin_memory=True)
    enc = GraphTransformerEncoder(ad, bd, ec["hidden_dim"], ec["num_layers"],
                                  heads=4, dropout=ec["dropout"]).to(dev)
    proj = ProjectionHead(enc.out_dim, 128).to(dev)
    opt = torch.optim.Adam(list(enc.parameters()) + list(proj.parameters()), lr=1e-3)
    print(f"GT pretrain: {len(data_list)} graphs keep={a.keep} dev={dev}", flush=True)
    for ep in range(1, a.epochs + 1):
        enc.train(); proj.train(); t0 = time.time(); tot = 0
        for batch in loader:
            batch = batch.to(dev); ei, ea, x, bt = batch.edge_index, batch.edge_attr, batch.x, batch.batch
            z1 = proj(enc(x, ei, ea, bt))
            ei2, ea2 = random_prune(ei, ea, a.keep)
            z2 = proj(enc(x, ei2, ea2, bt))
            loss = info_nce(z1, z2, 0.2)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(enc.parameters(), 5.0); opt.step()
            tot += loss.item()
        print(f"ep{ep:03d} nce {tot/len(loader):.4f} {time.time()-t0:.0f}s", flush=True)
    os.makedirs("runs", exist_ok=True)
    torch.save(enc.state_dict(), a.out)
    print("saved", a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--corpus", default=None)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--keep", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="runs/pretrain_gt_s42.pt")
    main(ap.parse_args())
