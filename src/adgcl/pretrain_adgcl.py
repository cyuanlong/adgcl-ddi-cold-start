"""AD-GCL baseline (Suresh et al., NeurIPS'21): learned ADVERSARIAL edge augmentation with a
linear edge-drop regulariser, SAME GINE backbone / SAME corpus / SAME finetune as ours. Isolates
our contribution: adversarial augmentation ALONE (compression, no keep-ratio budget, no
sufficiency-as-knob) vs our adversarial-IB. Augmenter maximises InfoNCE (makes views disagree)
while a regulariser pushes it to drop edges; encoder minimises InfoNCE. No labels.
Run: PYTHONPATH=src python -m adgcl.pretrain_adgcl --corpus data/processed/zinc_graphs.pt --add-drugbank --epochs 20 --batch-size 1024 --out runs/pretrain_adgcl_zinc.pt
"""
from __future__ import annotations
import argparse, os, time, torch, torch.nn.functional as F, yaml
from torch_geometric.loader import DataLoader as GeoLoader
from adgcl.data.dataset import clean_graphs
from adgcl.models.augmenter import EdgeAugmenter, ProjectionHead
from adgcl.models.model import build_encoder
from adgcl.pretrain import info_nce

def main(cfgp, seed, out, corpus, epochs, batch_size, add_drugbank, reg):
    cfg=yaml.safe_load(open(cfgp)); 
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
    proj=ProjectionHead(enc.out_dim,pc["proj_dim"]).to(dev); aug=EdgeAugmenter(ad,bd).to(dev)
    oe=torch.optim.Adam(list(enc.parameters())+list(proj.parameters()),lr=pc["lr"]); oa=torch.optim.Adam(aug.parameters(),lr=pc["lr"])
    tau,at=pc["temperature"],pc["aug_temp"]
    print(f"AD-GCL: {len(data)} graphs tau={tau} reg={reg} device={dev}",flush=True)
    for ep in range(1,pc["epochs"]+1):
        enc.train();proj.train();aug.train(); t0=time.time(); ns=ks=nb=0.0
        for b in ld:
            b=b.to(dev); ei,ea,x,bt=b.edge_index,b.edge_attr,b.x,b.batch
            with torch.no_grad(): m=aug(x,ei,ea,at)
            z1=proj(enc(x,ei,ea,bt)); z2=proj(enc(x,ei,ea,bt,edge_weight=m)); nce=info_nce(z1,z2,tau)
            oe.zero_grad();oa.zero_grad();nce.backward();oe.step()
            m2=aug(x,ei,ea,at); z1b=proj(enc(x,ei,ea,bt)).detach(); z2b=proj(enc(x,ei,ea,bt,edge_weight=m2)); keep=m2.mean()
            al=-info_nce(z1b,z2b,tau)+reg*(1.0-keep)      # AD-GCL: adversarial + linear drop regulariser (penalise keeping)
            oe.zero_grad();oa.zero_grad();al.backward();oa.step()
            ns+=nce.item();ks+=keep.item();nb+=1
        print(f"epoch {ep:03d} | nce {ns/nb:.4f} | keep {ks/nb:.3f} | {time.time()-t0:.1f}s",flush=True)
    os.makedirs("runs",exist_ok=True); out=out or "runs/pretrain_adgcl.pt"; torch.save(enc.state_dict(),out); print(f"saved {out}",flush=True)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    for a,k in [("--config",{"default":"configs/default.yaml"}),("--seed",{"type":int,"default":None}),("--out",{"default":None}),("--corpus",{"default":None}),("--epochs",{"type":int,"default":None}),("--batch-size",{"type":int,"default":None}),("--reg",{"type":float,"default":1.0})]:
        ap.add_argument(a,**k)
    ap.add_argument("--add-drugbank",action="store_true"); ar=ap.parse_args()
    main(ar.config,ar.seed,ar.out,ar.corpus,ar.epochs,ar.batch_size,ar.add_drugbank,ar.reg)
