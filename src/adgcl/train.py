"""M1 supervised baseline trainer.

Trains a shared-encoder DDI classifier on the cold split's seen-seen ``train``
and evaluates the SAME model on three test distributions:
    test    seen-seen (warm reference)
    s1_test one drug unseen
    s2_test both drugs unseen
The go/no-go question for the whole project: does macro-F1 degrade
warm -> S1 -> S2? If yes, the novel-drug generalization story holds.

Run:
    PYTHONPATH=src python -m adgcl.train --config configs/default.yaml
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from adgcl.data.dataset import PairDDIDataset, clean_graphs, collate
from adgcl.losses import build_loss, compute_class_weights
from adgcl.metrics import compute_metrics
from adgcl.models.model import DDIModel


def set_seed(seed):
    import random
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_loader(graphs, pairs, idx, bs, workers, shuffle):
    ds = PairDDIDataset(graphs, pairs, idx)
    return DataLoader(ds, batch_size=bs, shuffle=shuffle, collate_fn=collate,
                      num_workers=workers, pin_memory=True,
                      persistent_workers=workers > 0)


@torch.no_grad()
def evaluate(model, loader, device, num_classes):
    model.eval()
    ys, preds, probs = [], [], []
    for b1, b2, y in loader:
        b1, b2 = b1.to(device), b2.to(device)
        logits = model(b1, b2)
        p = torch.softmax(logits.float(), dim=-1)
        p = torch.nan_to_num(p, nan=0.0, posinf=1.0, neginf=0.0)
        preds.append(p.argmax(-1).cpu().numpy())
        probs.append(p.cpu().numpy())
        ys.append(y.numpy())
    return compute_metrics(np.concatenate(ys), np.concatenate(preds),
                           np.concatenate(probs), num_classes)


def main(config_path, tag=None, init_encoder=None, freeze_encoder=False,
         max_train=None, seed=None, encoder=None, batch_size=None,
         hidden=None, layers=None, split_scheme=None):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    if seed is not None:
        cfg["seed"] = seed
    if max_train:
        cfg["train"]["max_train"] = max_train
    if encoder:
        cfg["encoder"]["type"] = encoder
    if batch_size:
        cfg["train"]["batch_size"] = batch_size
    if hidden is not None:
        cfg["encoder"]["hidden_dim"] = hidden
    if layers is not None:
        cfg["encoder"]["num_layers"] = layers
    if split_scheme is not None:
        cfg["split"]["scheme"] = split_scheme
    set_seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    dcfg, tcfg, ecfg = cfg["data"], cfg["train"], cfg["encoder"]
    proc = dcfg["processed_dir"]
    num_classes = dcfg["num_classes"]
    scheme = cfg["split"]["scheme"]

    graphs = clean_graphs(torch.load(os.path.join(proc, "drug_graphs.pt"),
                                     weights_only=False))
    pairs = torch.load(os.path.join(proc, "pairs.pt"), weights_only=False)
    split = json.load(open(os.path.join(proc, f"split_{scheme}.json")))
    atom_dim = graphs[next(iter(graphs))].x.size(1)
    bond_dim = graphs[next(iter(graphs))].edge_attr.size(1)

    bs, workers = tcfg["batch_size"], tcfg.get("num_workers", 4)
    train_idx = list(split["train"])
    if tcfg.get("max_train") and len(train_idx) > tcfg["max_train"]:
        import random as _rnd
        _rnd.Random(cfg["seed"]).shuffle(train_idx)
        train_idx = train_idx[:tcfg["max_train"]]
    train_loader = make_loader(graphs, pairs, train_idx, bs, workers, True)
    valid_loader = make_loader(graphs, pairs, split["valid"], bs, workers, False)
    test_splits = [k for k in ("test", "s1_test", "s2_test") if k in split]
    test_loaders = {k: make_loader(graphs, pairs, split[k], bs, workers, False)
                    for k in test_splits}

    enc_type = ecfg.get("type", "gine")
    if enc_type == "molbridge":             # joint cross-attention pair model
        from adgcl.models.baselines import MolBridgeModel
        model = MolBridgeModel(atom_dim, bond_dim, num_classes,
                               ecfg["hidden_dim"], ecfg["num_layers"],
                               dropout=ecfg["dropout"]).to(device)
    else:
        model = DDIModel(atom_dim, bond_dim, num_classes, ecfg["hidden_dim"],
                         ecfg["num_layers"], ecfg["dropout"],
                         encoder_type=enc_type).to(device)
    init_path = init_encoder or tcfg.get("init_encoder")
    if init_path and enc_type in ("gine", "gtransformer", "gtx"):
        sd = torch.load(init_path, map_location=device, weights_only=True)
        model.enc.load_state_dict(sd)
        print(f"loaded pretrained encoder: {init_path}")
    print(f"encoder={enc_type}")
    cw = compute_class_weights([pairs[k][2] for k in train_idx],
                               num_classes).to(device)
    if freeze_encoder or tcfg.get("freeze_encoder"):
        for p in model.enc.parameters():
            p.requires_grad_(False)
        print("encoder FROZEN (linear probe)")
    criterion = build_loss(tcfg.get("loss", "wce"), cw, tcfg.get("focal_gamma", 2.0))
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad],
                           lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    # bf16 autocast: same exponent range as fp32 -> no overflow from sum-pooling
    use_amp = tcfg.get("amp", True)

    print(f"device={device} atom_dim={atom_dim} bond_dim={bond_dim} "
          f"train={len(split['train'])} valid={len(split['valid'])} "
          f"tests={ {k: len(split[k]) for k in test_splits} }")

    best_f1, best_state, bad = -1.0, None, 0
    for epoch in range(1, tcfg["epochs"] + 1):
        model.train()
        t0, tot = time.time(), 0.0
        for b1, b2, y in train_loader:
            b1, b2, y = b1.to(device), b2.to(device), y.to(device)
            opt.zero_grad()
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.bfloat16):
                loss = criterion(model(b1, b2), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += loss.item()
        val = evaluate(model, valid_loader, device, num_classes)
        print(f"epoch {epoch:03d} | loss {tot/len(train_loader):.4f} | "
              f"val macroF1 {val['macro_f1']:.4f} acc {val['acc']:.4f} | "
              f"{time.time()-t0:.1f}s")
        if val["macro_f1"] > best_f1:
            best_f1 = val["macro_f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= tcfg.get("patience", 8):
                print(f"early stop at epoch {epoch} (best val macroF1 {best_f1:.4f})")
                break

    model.load_state_dict(best_state)
    results = {k: evaluate(model, ld, device, num_classes)
               for k, ld in test_loaders.items()}

    print("\n================ DEGRADATION TABLE (same model) ================")
    print(f"{'split':<10}{'n':>9}{'acc':>9}{'macroF1':>10}{'macroAUPRC':>12}")
    name = {"test": "warm(S0)", "s1_test": "S1(1-new)", "s2_test": "S2(2-new)"}
    for k in test_splits:
        m = results[k]
        print(f"{name.get(k,k):<10}{m['n']:>9}{m['acc']:>9.4f}"
              f"{m['macro_f1']:>10.4f}{m['macro_auprc']:>12.4f}")

    os.makedirs("runs", exist_ok=True)
    name = tag or f"m1_{scheme}"
    out = {"config": cfg, "tag": name, "init_encoder": init_path,
           "best_val_macro_f1": best_f1, "results": results}
    with open(os.path.join("runs", f"{name}.json"), "w") as f:
        json.dump(out, f, indent=2)
    torch.save(best_state, os.path.join("runs", f"{name}.pt"))
    print(f"\nsaved runs/{name}.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--init-encoder", default=None)
    ap.add_argument("--freeze-encoder", action="store_true")
    ap.add_argument("--max-train", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--encoder", default=None, help="gine|ssiddi|gtransformer|gmpnn|gkan|molbridge")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--hidden", type=int, default=None)
    ap.add_argument("--layers", type=int, default=None)
    ap.add_argument("--split", default=None, help="override split scheme (e.g. scaffold)")
    args = ap.parse_args()
    main(args.config, args.tag, args.init_encoder, args.freeze_encoder,
         args.max_train, args.seed, args.encoder, args.batch_size,
         args.hidden, args.layers, args.split)
