#!/bin/bash
# Multi-seed ZINC-250k: seeds 1,2 (seed 42 already done). Per seed: pretrain on
# ZINC then fine-tune 4k/16k/full. Tags: s<seed>z_<budget>_pre.
cd /root/autodl-tmp/adgcl-ddi
source .venv/bin/activate
export OMP_NUM_THREADS=8 PYTHONPATH=src
rm -f runs/zincms_done.flag
for s in 1 2; do
  PT=runs/pretrain_zinc_s$s.pt
  python -u -m adgcl.pretrain --config configs/default.yaml --seed $s \
    --corpus data/processed/zinc_graphs.pt --epochs 20 --batch-size 1024 \
    --out $PT > runs/pretrain_zinc_s$s.log 2>&1
  for budget in 4k 16k full; do
    case $budget in
      4k)   MT="--max-train 4000" ;;
      16k)  MT="--max-train 16000" ;;
      full) MT="" ;;
    esac
    python -u -m adgcl.train --config configs/default.yaml --seed $s $MT \
      --init-encoder $PT --tag s${s}z_${budget}_pre > runs/s${s}z_${budget}_pre.log 2>&1
  done
done
echo DONE > runs/zincms_done.flag
