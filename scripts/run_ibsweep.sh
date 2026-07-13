#!/bin/bash
# "One-knob" IB-strength sweep: vary keep_target (rho). Lower rho = drop more
# edges = stronger information bottleneck. Pretrain on ZINC-250k (seed 42) at
# each rho, then full-label fine-tune. Tags: rho<r>_full_pre.
cd /root/autodl-tmp/adgcl-ddi
source .venv/bin/activate
export OMP_NUM_THREADS=8 PYTHONPATH=src
rm -f runs/ibsweep_done.flag
for rho in 0.5 0.7 0.8 0.9 1.0; do
  PT=runs/pretrain_rho${rho}.pt
  python -u -m adgcl.pretrain --config configs/default.yaml --seed 42 \
    --corpus data/processed/zinc_graphs.pt --epochs 20 --batch-size 1024 \
    --keep-target $rho --out $PT > runs/pretrain_rho${rho}.log 2>&1
  python -u -m adgcl.train --config configs/default.yaml --seed 42 \
    --init-encoder $PT --tag rho${rho}_full_pre > runs/rho${rho}_full_pre.log 2>&1
done
echo DONE > runs/ibsweep_done.flag
