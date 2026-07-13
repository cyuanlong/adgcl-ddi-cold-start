"""Attribute-masking self-supervised pretraining (AttrMask; Hu et al., ICLR'20) baseline.

SAME GINE backbone / SAME corpus / SAME finetuning as our adversarial-IB method, so a
downstream difference isolates the pretraining OBJECTIVE (predictive attribute masking
vs our contrastive information bottleneck), not the architecture. Mask a fraction of atom
feature vectors to zero, encode, and reconstruct the original atom attributes of the
masked nodes (BCE over the 39-dim one-hot features). NO DDI labels are used.

Run: PYTHONPATH=src python -m adgcl.pretrain_attrmask --corpus data/processed/zinc_graphs.pt \
     --add-drugbank --epochs 20 --out runs/pretrain_attrmask_zinc.pt
"""
from __future__ import annotations
import argparse, os, time
import torch, torch.nn as nn, torch.nn.functional as F
import yaml
from torch_geometric.loader import DataLoader as GeoLoader
from adgcl.data.dataset import clean_graphs
from adgcl.models.model import build_encoder


def main(config_path, seed=None, out=None, corpus=None, epochs=None,
         batch_size=None, mask_rate=0.25, add_drugbank=False):
    cfg = yaml.safe_load(open(config_path))
    if seed is not None: cfg["seed"] = seed
    pc, ec = cfg["pretrain"], cfg["encoder"]
    if epochs: pc["epochs"] = epochs
    if batch_size: pc["batch_size"] = batch_size
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(cfg["seed"])
    proc = cfg["data"]["processed_dir"]
    if corpus:
        data_list = torch.load(corpus, weights_only=False)
    else:
        data_list = list(clean_graphs(torch.load(os.path.join(proc, "drug_graphs.pt"),
                                                  weights_only=False)).values())
    if add_drugbank:
        db = clean_graphs(torch.load(os.path.join(proc, "drug_graphs.pt"), weights_only=False))
        data_list = list(data_list) + list(db.values())
        print(f"+ {len(db)} DrugBank structures -> corpus {len(data_list)}", flush=True)
    atom_dim = data_list[0].x.size(1); bond_dim = data_list[0].edge_attr.size(1)
    nw = pc.get("num_workers", 8)
    loader = GeoLoader(data_list, batch_size=pc["batch_size"], shuffle=True, drop_last=True,
                       num_workers=nw, persistent_workers=nw > 0, pin_memory=True)
    enc = build_encoder("gine", atom_dim, bond_dim, ec["hidden_dim"], ec["num_layers"],
                        ec["dropout"]).to(device)
    head = nn.Linear(enc.out_dim, atom_dim).to(device)          # reconstruct atom attributes
    opt = torch.optim.Adam(list(enc.parameters()) + list(head.parameters()), lr=pc["lr"])
    print(f"attrmask pretrain: {len(data_list)} graphs atom={atom_dim} mask_rate={mask_rate} "
          f"device={device}", flush=True)
    for epoch in range(1, pc["epochs"] + 1):
        enc.train(); head.train(); t0 = time.time(); loss_sum = nb = 0.0
        for batch in loader:
            batch = batch.to(device)
            x, ei, ea, b = batch.x, batch.edge_index, batch.edge_attr, batch.batch
            n = x.size(0)
            m = torch.rand(n, device=device) < mask_rate
            if m.sum() == 0: continue
            target = x[m].clone()
            xin = x.clone(); xin[m] = 0.0                        # mask = zero the attributes
            h = enc(xin, ei, ea, b, return_nodes=True)
            pred = head(h[m])
            loss = F.binary_cross_entropy_with_logits(pred, target)
            opt.zero_grad(); loss.backward(); opt.step()
            loss_sum += loss.item(); nb += 1
        print(f"epoch {epoch:03d} | recon_bce {loss_sum/nb:.4f} | {time.time()-t0:.1f}s", flush=True)
    os.makedirs("runs", exist_ok=True)
    out = out or "runs/pretrain_attrmask.pt"
    torch.save(enc.state_dict(), out)
    print(f"saved {out}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--corpus", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--mask-rate", type=float, default=0.25)
    ap.add_argument("--add-drugbank", action="store_true")
    a = ap.parse_args()
    main(a.config, a.seed, a.out, a.corpus, a.epochs, a.batch_size, a.mask_rate, a.add_drugbank)
