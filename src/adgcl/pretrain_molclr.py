"""MolCLR baseline (Wang et al., Nat. Mach. Intell.'22): molecular contrastive pretraining with
RANDOM molecular augmentations (atom masking + bond deletion), SAME GINE backbone / corpus /
finetune as ours. Standard strong molecular-SSL baseline; unlike ours the augmentation is random,
not learned/adversarial, and there is no information bottleneck. No labels.
Run: PYTHONPATH=src python -m adgcl.pretrain_molclr --corpus data/processed/zinc_graphs.pt --add-drugbank --epochs 20 --batch-size 1024 --out runs/pretrain_molclr_zinc.pt
"""
from __future__ import annotations
import argparse, os, time, torch, yaml
from torch_geometric.loader import DataLoader as GeoLoader
from adgcl.data.dataset import clean_graphs
from adgcl.models.augmenter import ProjectionHead
from adgcl.models.model import build_encoder
from adgcl.pretrain import info_nce

def view(x, ei, ea, mask_rate=0.25, drop_rate=0.25):
    # atom masking: zero a fraction of node features; bond deletion: edge_weight 0 on a fraction of edges
    xm = x.clone()
    nm = torch.rand(x.size(0), device=x.device) < mask_rate
    xm[nm] = 0.0
    ew = (torch.rand(ei.size(1), device=x.device) >= drop_rate).float()
    return xm, ew

def main(cfgp, seed, out, corpus, epochs, batch_size, add_drugbank):
    cfg=yaml.safe_load(open(cfgp))
    if seed is not None: cfg["seed"]=seed
    pc,ec=cfg["pretrain"],cfg["encoder"]
    if epochs: pc["epochs"]=epochs
    if batch_size: pc["batch_size"]=batch_size
    dev="cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(cfg["seed"])
    proc=cfg["data"]["processed_dir"]
    data=torch.load(corpus,weights_only=False) if corpus else list(clean_graphs(torch.load(f"{proc}/drug_graphs.pt",weights_only=False)).values())
    if add_drugbank:
        db=clean_graphs(torch.load(f"{proc}/drug_graphs.pt",weights_only=False)); data=list(data)+list(db.values())
        print(f"+ {len(db)} DrugBank -> {len(data)}",flush=True)
    ad,bd=data[0].x.size(1),data[0].edge_attr.size(1)
    ld=GeoLoader(data,batch_size=pc["batch_size"],shuffle=True,drop_last=True,num_workers=(pc.get("num_workers",8) or 0),persistent_workers=bool(pc.get("num_workers",8)),pin_memory=True)
    enc=build_encoder("gine",ad,bd,ec["hidden_dim"],ec["num_layers"],ec["dropout"]).to(dev)
    proj=ProjectionHead(enc.out_dim,pc["proj_dim"]).to(dev)
    opt=torch.optim.Adam(list(enc.parameters())+list(proj.parameters()),lr=pc["lr"]); tau=pc["temperature"]
    print(f"MolCLR: {len(data)} graphs tau={tau} device={dev}",flush=True)
    for ep in range(1,pc["epochs"]+1):
        enc.train();proj.train(); t0=time.time(); ns=nb=0.0
        for b in ld:
            b=b.to(dev); ei,ea,x,bt=b.edge_index,b.edge_attr,b.x,b.batch
            x1,e1=view(x,ei,ea); x2,e2=view(x,ei,ea)
            z1=proj(enc(x1,ei,ea,bt,edge_weight=e1)); z2=proj(enc(x2,ei,ea,bt,edge_weight=e2))
            nce=info_nce(z1,z2,tau); opt.zero_grad(); nce.backward(); opt.step(); ns+=nce.item(); nb+=1
        print(f"epoch {ep:03d} | nce {ns/nb:.4f} | {time.time()-t0:.1f}s",flush=True)
    os.makedirs("runs",exist_ok=True); out=out or "runs/pretrain_molclr.pt"; torch.save(enc.state_dict(),out); print(f"saved {out}",flush=True)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    for a,k in [("--config",{"default":"configs/default.yaml"}),("--seed",{"type":int,"default":None}),("--out",{"default":None}),("--corpus",{"default":None}),("--epochs",{"type":int,"default":None}),("--batch-size",{"type":int,"default":None})]:
        ap.add_argument(a,**k)
    ap.add_argument("--add-drugbank",action="store_true"); ar=ap.parse_args()
    main(ar.config,ar.seed,ar.out,ar.corpus,ar.epochs,ar.batch_size,ar.add_drugbank)
