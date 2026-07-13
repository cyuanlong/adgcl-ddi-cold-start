#!/bin/bash
# SSI-DDI baseline under OUR cold split, full labels, seeds 1,2
# (seed 42 = ssiddi_s42_full, launched separately).
cd /root/autodl-tmp/adgcl-ddi
source .venv/bin/activate
export OMP_NUM_THREADS=8 PYTHONPATH=src
rm -f runs/baseline_done.flag
for s in 1 2; do
  python -u -m adgcl.train --config configs/default.yaml --seed $s \
    --encoder ssiddi --tag ssiddi_s${s}_full > runs/ssiddi_s${s}_full.log 2>&1
done
echo DONE > runs/baseline_done.flag
