#!/bin/bash
# gkan (2026 KAN line) x3 + molbridge (2025) x3, STRICTLY sequential and only
# after baselines2 finishes, so we never stack GPU jobs on top of the user's
# other training. molbridge uses a small batch (dense pair attention).
cd /root/autodl-tmp/adgcl-ddi
source .venv/bin/activate
export OMP_NUM_THREADS=8 PYTHONPATH=src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while pgrep -f run_baselines2 >/dev/null; do sleep 30; done
rm -f runs/baselines3_done.flag
for s in 42 1 2; do
  python -u -m adgcl.train --config configs/default.yaml --seed $s \
    --encoder gkan --tag gkan_s${s}_full > runs/gkan_s${s}_full.log 2>&1
done
for s in 42 1 2; do
  python -u -m adgcl.train --config configs/default.yaml --seed $s \
    --encoder molbridge --batch-size 128 --tag molbridge_s${s}_full \
    > runs/molbridge_s${s}_full.log 2>&1
done
echo DONE > runs/baselines3_done.flag
