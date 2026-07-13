"""Adversarial information-bottleneck graph contrastive pretraining (label-free).

For each molecule we contrast the full graph against an augmenter-perturbed view.
Min-max with a keep-ratio budget that prevents the trivial "drop everything"
collapse:

    encoder/proj  (theta):  minimize   InfoNCE(z_full, z_aug)
    augmenter     (phi):    minimize  -InfoNCE(z_full, z_aug)         (adversary)
                                       + lambda * (mean(keep) - rho)^2 (IB budget)

The budget pins ~rho fraction of edges kept; within that budget the adversary
drops the edges that most hurt agreement, forcing the encoder to encode the
substructure that actually matters. NO DDI labels are used here.

Run:  PYTHONPATH=src python -m adgcl.pretrain --config configs/default.yaml
"""
from __future__ import annotations

import argparse
import os
import time

import torch
import torch.nn.functional as F
import yaml
from torch_geometric.loader import DataLoader as GeoLoader

from adgcl.data.dataset import clean_graphs
from adgcl.models.augmenter import EdgeAugmenter, ProjectionHead
from adgcl.models.encoder import GINEEncoder


def info_nce(z1, z2, tau: float):
    z1 = F.normalize(z1, dim=-1)
    z2 = F.normalize(z2, dim=-1)
    logits = z1 @ z2.t() / tau
    labels = torch.arange(z1.size(0), device=z1.device)
    return 0.5 * (F.cross_entropy(logits, labels)
                  + F.cross_entropy(logits.t(), labels))


def main(config_path, seed=None, out=None, corpus=None, epochs=None,
         batch_size=None, keep_target=None, random_aug=False,
         hidden=None, layers=None, add_drugbank=False, init_enc=None,
         encoder="gine"):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    if seed is not None:
        cfg["seed"] = seed
    pc, ec = cfg["pretrain"], cfg["encoder"]
    if epochs:
        pc["epochs"] = epochs
    if batch_size:
        pc["batch_size"] = batch_size
    if keep_target is not None:
        pc["keep_target"] = keep_target
    if hidden is not None:
        ec["hidden_dim"] = hidden
    if layers is not None:
        ec["num_layers"] = layers
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(cfg["seed"])

    proc = cfg["data"]["processed_dir"]
    if corpus:
        data_list = torch.load(corpus, weights_only=False)   # clean list[Data]
    else:
        graphs = clean_graphs(torch.load(os.path.join(proc, "drug_graphs.pt"),
                                         weights_only=False))
        data_list = list(graphs.values())
    if add_drugbank:   # append all DrugBank drug structures (labels NOT used) in memory
        db = clean_graphs(torch.load(os.path.join(proc, "drug_graphs.pt"),
                                     weights_only=False))
        data_list = list(data_list) + list(db.values())
        print(f"+ {len(db)} DrugBank structures -> corpus {len(data_list)}", flush=True)
    atom_dim = data_list[0].x.size(1)
    bond_dim = data_list[0].edge_attr.size(1)
    nw = pc.get("num_workers", 8)
    loader = GeoLoader(data_list, batch_size=pc["batch_size"], shuffle=True,
                       drop_last=True, num_workers=nw,
                       persistent_workers=nw > 0, pin_memory=True)

    from adgcl.models.model import build_encoder
    enc = build_encoder(encoder, atom_dim, bond_dim, ec["hidden_dim"],
                        ec["num_layers"], ec["dropout"]).to(device)
    if init_enc:   # warm-start (continued / domain-adaptive pretraining)
        enc.load_state_dict(torch.load(init_enc, map_location=device, weights_only=True))
        print(f"warm-started encoder from {init_enc}", flush=True)
    proj = ProjectionHead(enc.out_dim, pc["proj_dim"]).to(device)
    aug = EdgeAugmenter(atom_dim, bond_dim).to(device)

    opt_enc = torch.optim.Adam(list(enc.parameters()) + list(proj.parameters()),
                               lr=pc["lr"])
    opt_aug = torch.optim.Adam(aug.parameters(), lr=pc["lr"])

    tau, rho, lam, at = (pc["temperature"], pc["keep_target"],
                         pc["ib_lambda"], pc["aug_temp"])
    print(f"pretrain: {len(data_list)} graphs atom={atom_dim} bond={bond_dim} "
          f"device={device} tau={tau} rho={rho} lambda={lam}")

    for epoch in range(1, pc["epochs"] + 1):
        enc.train(); proj.train(); aug.train()
        t0 = time.time()
        nce_sum = keep_sum = nb = 0.0
        for batch in loader:
            batch = batch.to(device)
            ei, ea, x, b = batch.edge_index, batch.edge_attr, batch.x, batch.batch

            if random_aug:
                # ablation: fixed random edge dropping at keep-ratio rho (no learning)
                with torch.no_grad():
                    mask_d = (torch.rand(ei.size(1), device=device) < rho).float()
                z1 = proj(enc(x, ei, ea, b))
                z2 = proj(enc(x, ei, ea, b, edge_weight=mask_d))
                nce = info_nce(z1, z2, tau)
                opt_enc.zero_grad(); nce.backward(); opt_enc.step()
                nce_sum += nce.item(); keep_sum += rho; nb += 1
                continue

            # ---- encoder/proj step (augmenter fixed) ----
            with torch.no_grad():
                mask_d = aug(x, ei, ea, at)
            z1 = proj(enc(x, ei, ea, b))
            z2 = proj(enc(x, ei, ea, b, edge_weight=mask_d))
            nce = info_nce(z1, z2, tau)
            opt_enc.zero_grad(); opt_aug.zero_grad()
            nce.backward(); opt_enc.step()

            # ---- augmenter step (encoder fixed) ----
            mask = aug(x, ei, ea, at)
            z1b = proj(enc(x, ei, ea, b)).detach()
            z2b = proj(enc(x, ei, ea, b, edge_weight=mask))
            keep = mask.mean()
            aug_loss = -info_nce(z1b, z2b, tau) + lam * (keep - rho) ** 2
            opt_enc.zero_grad(); opt_aug.zero_grad()
            aug_loss.backward(); opt_aug.step()

            nce_sum += nce.item(); keep_sum += keep.item(); nb += 1

        print(f"epoch {epoch:03d} | nce {nce_sum/nb:.4f} | "
              f"keep_ratio {keep_sum/nb:.3f} | {time.time()-t0:.1f}s")

    os.makedirs("runs", exist_ok=True)
    out = out or os.path.join("runs", "pretrain_encoder.pt")
    torch.save(enc.state_dict(), out)
    torch.save(aug.state_dict(), out.replace(".pt", "_aug.pt"))  # for interpretability
    print(f"saved {out} (+ augmenter)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--corpus", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--keep-target", type=float, default=None)
    ap.add_argument("--random-aug", action="store_true",
                    help="ablation: fixed random edge dropping (no learned augmenter)")
    ap.add_argument("--hidden", type=int, default=None)
    ap.add_argument("--layers", type=int, default=None)
    ap.add_argument("--add-drugbank", action="store_true")
    ap.add_argument("--init-enc", default=None)
    ap.add_argument("--encoder", default="gine", help="gine | gtx")
    args = ap.parse_args()
    main(args.config, args.seed, args.out, args.corpus, args.epochs,
         args.batch_size, args.keep_target, args.random_aug, args.hidden,
         args.layers, args.add_drugbank, args.init_enc, args.encoder)
