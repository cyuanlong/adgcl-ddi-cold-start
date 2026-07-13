#!/bin/bash
# Reviewer-mandated new baselines. Order: ECFP floor, MolCLR, AD-GCL (unstable, last). GPU-guarded, nohup.
cd /root/autodl-tmp/adgcl-ddi; source .venv/bin/activate; export PYTHONPATH=src
wait_gpu(){ while true; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits); [ "$f" -ge 6000 ] && break; echo "wait gpu ($f)"; sleep 20; done; }
CORPUS="data/processed/zinc_graphs.pt"
# --- ECFP fingerprint floor (fast, no pretrain) ---
for s in 42 1 2; do wait_gpu; python -u -m adgcl.ecfp_baseline --tag ecfp_cold_s$s --seed $s > runs/ecfp_s$s.log 2>&1; done
# --- MolCLR pretrain + 3-seed finetune ---
[ -f runs/pretrain_molclr_zinc.pt ] || { wait_gpu; python -u -m adgcl.pretrain_molclr --corpus $CORPUS --add-drugbank --epochs 20 --batch-size 1024 --out runs/pretrain_molclr_zinc.pt > runs/pretrain_molclr.log 2>&1; }
for s in 42 1 2; do wait_gpu; python -u -m adgcl.train --encoder gine --init-encoder runs/pretrain_molclr_zinc.pt --split cold --seed $s --tag molclr_cold_s$s > runs/ft_molclr_s$s.log 2>&1; done
# --- AD-GCL pretrain (reg=0.2) + 3-seed finetune ---
[ -f runs/pretrain_adgcl_zinc.pt ] || { wait_gpu; python -u -m adgcl.pretrain_adgcl --corpus $CORPUS --add-drugbank --epochs 20 --batch-size 1024 --reg 0.2 --out runs/pretrain_adgcl_zinc.pt > runs/pretrain_adgcl.log 2>&1; }
for s in 42 1 2; do wait_gpu; python -u -m adgcl.train --encoder gine --init-encoder runs/pretrain_adgcl_zinc.pt --split cold --seed $s --tag adgcl_cold_s$s > runs/ft_adgcl_s$s.log 2>&1; done
touch runs/newbaselines_done.flag; echo "ALL DONE"
