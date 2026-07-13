#!/bin/bash
# Multi-seed label-efficiency matrix: 3 seeds x {pretrain} x {4k,16k,full} x {rand,pre}
set -e
cd /root/autodl-tmp/adgcl-ddi
source .venv/bin/activate
export OMP_NUM_THREADS=8 PYTHONPATH=src
rm -f runs/multiseed_done.flag
CFG=configs/default.yaml
for s in 42 1 2; do
  PT=runs/pretrain_s$s.pt
  python -m adgcl.pretrain --config $CFG --seed $s --out $PT > runs/pretrain_s$s.log 2>&1
  for budget in 4k 16k full; do
    case $budget in
      4k)   MT="--max-train 4000" ;;
      16k)  MT="--max-train 16000" ;;
      full) MT="" ;;
    esac
    python -m adgcl.train --config $CFG --seed $s $MT \
      --tag s${s}_${budget}_rand > runs/s${s}_${budget}_rand.log 2>&1
    python -m adgcl.train --config $CFG --seed $s $MT --init-encoder $PT \
      --tag s${s}_${budget}_pre > runs/s${s}_${budget}_pre.log 2>&1
  done
done
echo DONE > runs/multiseed_done.flag
