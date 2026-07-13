"""Paired bootstrap significance: macro-F1 difference (ours - baseline) on the
cold-test splits, with 95% CI and a one-sided p-value. Uses existing seed-42
checkpoints (no retraining). Baselines: best on each split (GMPNN-CS, DrugDAGT).
"""
import json, os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from sklearn.metrics import f1_score  # noqa
from adgcl.data.dataset import PairDDIDataset, clean_graphs, collate  # noqa
from adgcl.models.model import DDIModel  # noqa
from torch.utils.data import DataLoader  # noqa

proc, K = "data/processed", 86
graphs = clean_graphs(torch.load(f"{proc}/drug_graphs.pt", weights_only=False))
pairs = torch.load(f"{proc}/pairs.pt", weights_only=False)
split = json.load(open(f"{proc}/split_cold.json"))
ad = graphs[next(iter(graphs))].x.size(1); bd = graphs[next(iter(graphs))].edge_attr.size(1)
dev = "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def preds(ckpt, enc_type, idx):
    m = DDIModel(ad, bd, K, 300, 5, 0.3, encoder_type=enc_type).to(dev)
    m.load_state_dict(torch.load(ckpt, map_location=dev, weights_only=True)); m.eval()
    dl = DataLoader(PairDDIDataset(graphs, pairs, idx), batch_size=1024,
                    collate_fn=collate, num_workers=0)
    ys, ps = [], []
    for b1, b2, y in dl:
        ps.append(m(b1.to(dev), b2.to(dev)).argmax(-1).cpu().numpy()); ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(ps)


def boot(yt, pa, pb, B=2000, seed=0):
    rng = np.random.default_rng(seed); n = len(yt); d = []
    for _ in range(B):
        ix = rng.integers(0, n, n)
        fa = f1_score(yt[ix], pa[ix], labels=list(range(K)), average="macro", zero_division=0)
        fb = f1_score(yt[ix], pb[ix], labels=list(range(K)), average="macro", zero_division=0)
        d.append(fa - fb)
    d = np.array(d)
    return d.mean(), np.percentile(d, 2.5), np.percentile(d, 97.5), (d <= 0).mean()


CMP = [("s1_test", "S1", "runs/gmpnn_s42_full.pt", "gmpnn", "GMPNN-CS"),
       ("s2_test", "S2", "runs/gtransformer_s42_full.pt", "gtransformer", "DrugDAGT")]
print(f"{'split':<6}{'vs baseline':<12}{'ΔmacroF1':>10}{'95% CI':>20}{'p(Δ<=0)':>10}")
for key, lab, bck, btype, bname in CMP:
    yt, po = preds("runs/s42z_full_pre.pt", "gine", split[key])
    _, pb = preds(bck, btype, split[key])
    m, lo, hi, p = boot(yt, po, pb)
    print(f"{lab:<6}{bname:<12}{m:>+10.3f}{f'[{lo:+.3f}, {hi:+.3f}]':>20}{p:>10.3f}")
