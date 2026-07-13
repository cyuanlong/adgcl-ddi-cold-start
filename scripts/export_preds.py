import json, os, csv, yaml, torch, numpy as np
from adgcl.data.dataset import clean_graphs
from adgcl.models.model import DDIModel
cfg=yaml.safe_load(open("configs/default.yaml"))
proc=cfg["data"]["processed_dir"]; NC=86
graphs=clean_graphs(torch.load(f"{proc}/drug_graphs.pt",weights_only=False))
pairs=torch.load(f"{proc}/pairs.pt",weights_only=False)
adim=graphs[next(iter(graphs))].x.size(1); bdim=graphs[next(iter(graphs))].edge_attr.size(1)
dev="cuda" if torch.cuda.is_available() else "cpu"
print("type range:", min(t for _,_,t in pairs), max(t for _,_,t in pairs))
def run(split_file, ckpt, out_csv, splits):
    sp=json.load(open(f"{proc}/{split_file}"))
    m=DDIModel(adim,bdim,NC,300,5,0.3,encoder_type="gine").to(dev)
    m.load_state_dict(torch.load(ckpt,map_location=dev,weights_only=True)); m.eval()
    rows=[]
    with torch.no_grad():
        for s in splits:
            if s not in sp: continue
            for idx in sp[s]:
                d1,d2,t=pairs[idx]
                if d1 not in graphs or d2 not in graphs: continue
                g1=graphs[d1].to(dev); g2=graphs[d2].to(dev)
                from torch_geometric.data import Batch
                b1=Batch.from_data_list([g1]); b2=Batch.from_data_list([g2])
                logit=m(b1,b2); p=torch.softmax(logit.float(),-1)[0].cpu().numpy()
                pred=int(p.argmax()); conf=float(p[pred])
                rows.append([d1,d2,int(t),pred,round(conf,4),s])
    with open(out_csv,"w",newline="") as f:
        w=csv.writer(f); w.writerow(["d1","d2","true_type","pred_type","conf","split"]); w.writerows(rows)
    print(f"{out_csv}: {len(rows)} rows")
run("split_cold.json","runs/s42z_full_pre.pt","runs/preds_cold.csv",["test","s1_test","s2_test"])
run("split_temporal.json","runs/temp_ours_s42.pt","runs/preds_temporal.csv",["test","s1_test","s2_test"])
