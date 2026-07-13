#!/bin/bash
# DrugDAGT-line (graph transformer) + GMPNN-CS-line (gated MPNN) baselines under
# our cold split, full labels, seeds 42/1/2.
cd /root/autodl-tmp/adgcl-ddi
source .venv/bin/activate
export OMP_NUM_THREADS=8 PYTHONPATH=src
rm -f runs/baselines2_done.flag
for enc in gtransformer gmpnn; do
  for s in 42 1 2; do
    python -u -m adgcl.train --config configs/default.yaml --seed $s \
      --encoder $enc --tag ${enc}_s${s}_full > runs/${enc}_s${s}_full.log 2>&1
  done
done
echo DONE > runs/baselines2_done.flag
