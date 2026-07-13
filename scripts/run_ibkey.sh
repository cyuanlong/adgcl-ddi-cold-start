#!/bin/bash
# Multi-seed the key IB contrast: rho=0.7 (sweet spot) vs rho=1.0 (bottleneck
# OFF). Seeds 1,2 (seed 42 already in runs/rho{0.7,1.0}_full_pre.json).
cd /root/autodl-tmp/adgcl-ddi
source .venv/bin/activate
export OMP_NUM_THREADS=8 PYTHONPATH=src
rm -f runs/ibkey_done.flag
for s in 1 2; do
  for rho in 0.7 1.0; do
    PT=runs/pretrain_rho${rho}_s${s}.pt
    python -u -m adgcl.pretrain --config configs/default.yaml --seed $s \
      --corpus data/processed/zinc_graphs.pt --epochs 20 --batch-size 1024 \
      --keep-target $rho --out $PT > runs/pretrain_rho${rho}_s${s}.log 2>&1
    python -u -m adgcl.train --config configs/default.yaml --seed $s \
      --init-encoder $PT --tag rho${rho}_s${s}_full_pre \
      > runs/rho${rho}_s${s}_full_pre.log 2>&1
  done
done
echo DONE > runs/ibkey_done.flag
