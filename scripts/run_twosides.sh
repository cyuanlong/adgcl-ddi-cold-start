#!/bin/bash
# TWOSIDES second-dataset comparison: ours (ZINC-pretrained encoder) vs random,
# 3 seeds, multi-label side-effect prediction under the same cold split.
cd /root/autodl-tmp/adgcl-ddi
source .venv/bin/activate
export OMP_NUM_THREADS=8 PYTHONPATH=src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
wait_gpu () { while true; do
  f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  [ "$f" -ge 7000 ] && break; sleep 30; done; }
rm -f runs/twosides_done.flag
for s in 42 1 2; do
  wait_gpu
  python -u -m adgcl.twosides_train --tag ts_ours_s$s --seed $s \
    --init-encoder runs/pretrain_zinc_s$s.pt --epochs 30 > runs/ts_ours_s$s.log 2>&1
  wait_gpu
  python -u -m adgcl.twosides_train --tag ts_rand_s$s --seed $s \
    --epochs 30 > runs/ts_rand_s$s.log 2>&1
done
echo DONE > runs/twosides_done.flag
