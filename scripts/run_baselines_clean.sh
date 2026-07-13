#!/bin/bash
# Clean serial baseline runner with a GPU-memory guard, so we never OOM (ours or
# the user's other jobs). Runs gtransformer x3, gmpnn x3 (batch 512) and
# molbridge x3 (batch 64, dense pair attention) STRICTLY one at a time, each only
# after enough GPU memory is free.
cd /root/autodl-tmp/adgcl-ddi
source .venv/bin/activate
export OMP_NUM_THREADS=8 PYTHONPATH=src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

wait_gpu () {   # wait until >= $1 MiB free on GPU 0
  while true; do
    f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    [ "$f" -ge "$1" ] && break
    sleep 30
  done
}

rm -f runs/baselines_clean_done.flag
for enc in gtransformer gmpnn; do
  for s in 42 1 2; do
    wait_gpu 8000
    python -u -m adgcl.train --config configs/default.yaml --seed $s \
      --encoder $enc --batch-size 512 --tag ${enc}_s${s}_full \
      > runs/${enc}_s${s}_full.log 2>&1
  done
done
for s in 42 1 2; do
  wait_gpu 7000
  python -u -m adgcl.train --config configs/default.yaml --seed $s \
    --encoder molbridge --batch-size 64 --tag molbridge_s${s}_full \
    > runs/molbridge_s${s}_full.log 2>&1
done
echo DONE > runs/baselines_clean_done.flag
