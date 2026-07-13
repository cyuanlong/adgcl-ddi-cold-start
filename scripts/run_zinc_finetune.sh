#!/bin/bash
# Wait for ZINC pretraining to finish, then fine-tune (seed 42) at 4k/16k/full
# with the ZINC-pretrained encoder. Tags: s42z_<budget>_pre.
cd /root/autodl-tmp/adgcl-ddi
source .venv/bin/activate
export OMP_NUM_THREADS=8 PYTHONPATH=src
rm -f runs/zinc_done.flag
PT=runs/pretrain_zinc_s42.pt
# wait until pretraining wrote the encoder
while ! grep -qa "saved $PT" runs/pretrain_zinc.log 2>/dev/null; do sleep 20; done
for budget in 4k 16k full; do
  case $budget in
    4k)   MT="--max-train 4000" ;;
    16k)  MT="--max-train 16000" ;;
    full) MT="" ;;
  esac
  python -m adgcl.train --config configs/default.yaml --seed 42 $MT \
    --init-encoder $PT --tag s42z_${budget}_pre > runs/s42z_${budget}_pre.log 2>&1
done
echo DONE > runs/zinc_done.flag
