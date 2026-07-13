"""Fingerprint floor: Morgan/ECFP (2048-bit, radius 2) per drug + a 2-layer MLP pair classifier,
under the same cold-start protocol. The cheap, brutal structure-only baseline every DDI paper
should report: if fingerprints get close, the GNN story weakens; if not, it is strengthened.
Run: PYTHONPATH=src python -m adgcl.ecfp_baseline --tag ecfp_cold_s42 --seed 42
"""
from __future__ import annotations
import argparse, json, os, numpy as np, torch, torch.nn as nn, yaml
from rdkit import Chem
from rdkit.Chem import AllChem
from adgcl.losses import compute_class_weights
from adgcl.metrics import compute_metrics

def main(cfgp, tag, seed, nbits=2048):
    cfg=yaml.safe_load(open(cfgp)); NC=cfg["data"]["num_classes"]; proc=cfg["data"]["processed_dir"]; raw=cfg["data"]["raw_dir"]
    import random; random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    dev="cuda" if torch.cuda.is_available() else "cpu"
    import csv
    smi={r["drug_id"]:r["smiles"] for r in csv.DictReader(open(f"{raw}/drug_smiles.csv"))}
    fp={}
    for d,s in smi.items():
        m=Chem.MolFromSmiles(s)
        if m is None: continue
        v=np.zeros((nbits,),dtype=np.float32); AllChem.GetHashedMorganFingerprint  # noqa
        bv=AllChem.GetMorganFingerprintAsBitVect(m,2,nBits=nbits)
        onbits=list(bv.GetOnBits()); v[onbits]=1.0; fp[d]=v
    pairs=torch.load(f"{proc}/pairs.pt",weights_only=False); split=json.load(open(f"{proc}/split_cold.json"))
    def feat(idxs):
        X=[];Y=[]
        for i in idxs:
            a,b,y=pairs[i]
            if a not in fp or b not in fp: continue
            fa,fb=fp[a],fp[b]; X.append(np.concatenate([fa,fb,fa*fb,np.abs(fa-fb)])); Y.append(y)
        return torch.tensor(np.array(X),dtype=torch.float32), torch.tensor(Y)
    Xtr,Ytr=feat(split["train"]); Xva,Yva=feat(split["valid"])
    tests={k:feat(split[k]) for k in ("test","s1_test","s2_test") if k in split}
    cw=compute_class_weights(Ytr.numpy(),NC).to(dev)
    model=nn.Sequential(nn.Linear(Xtr.size(1),512),nn.BatchNorm1d(512),nn.ReLU(),nn.Dropout(0.3),nn.Linear(512,NC)).to(dev)
    opt=torch.optim.Adam(model.parameters(),lr=1e-3,weight_decay=1e-4); crit=nn.CrossEntropyLoss(weight=cw)
    Xtr,Ytr=Xtr.to(dev),Ytr.to(dev); bs=4096; best=-1;bstate=None;bad=0
    for ep in range(1,61):
        model.train(); perm=torch.randperm(Xtr.size(0),device=dev)
        for s in range(0,Xtr.size(0),bs):
            idx=perm[s:s+bs]; opt.zero_grad(); loss=crit(model(Xtr[idx]),Ytr[idx].to(dev)); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            lg=model(Xva.to(dev)); f1=compute_metrics(Yva.numpy(),lg.argmax(-1).cpu().numpy(),torch.softmax(lg.float(),-1).cpu().numpy(),NC)["macro_f1"]
        if f1>best: best,bstate,bad=f1,{k:v.cpu().clone() for k,v in model.state_dict().items()},0
        else:
            bad+=1
            if bad>=8: break
    model.load_state_dict(bstate); model.eval(); res={}
    with torch.no_grad():
        for k,(X,Y) in tests.items():
            lg=model(X.to(dev)); res[k]=compute_metrics(Y.numpy(),lg.argmax(-1).cpu().numpy(),torch.softmax(lg.float(),-1).cpu().numpy(),NC)
    print(f"[{tag}] warm {res['test']['macro_f1']:.3f} | S1 {res['s1_test']['macro_f1']:.3f} | S2 {res['s2_test']['macro_f1']:.3f}",flush=True)
    os.makedirs("runs",exist_ok=True); json.dump({"tag":tag,"results":res},open(f"runs/{tag}.json","w"),indent=2)

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--config",default="configs/default.yaml"); ap.add_argument("--tag",default="ecfp_cold_s42"); ap.add_argument("--seed",type=int,default=42); ar=ap.parse_args()
    main(ar.config,ar.tag,ar.seed)
