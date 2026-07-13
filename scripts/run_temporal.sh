#!/bin/bash
# Temporal / prospective split: ours (ZINC-pretrained) vs random (3 seeds) + the
# strongest baseline DrugDAGT (1 seed), on split_temporal.json. Train on drugs
# approved <= cutoff, test on drugs approved later.
cd /root/autodl-tmp/adgcl-ddi
source .venv/bin/activate
export OMP_NUM_THREADS=8 PYTHONPATH=src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
wait_gpu () { while true; do
  f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  [ "$f" -ge 8000 ] && break; sleep 30; done; }
rm -f runs/temporal_done.flag
for s in 42 1 2; do
  wait_gpu
  python -u -m adgcl.train --config configs/default.yaml --split temporal --seed $s \
    --init-encoder runs/pretrain_zinc_s$s.pt --tag temp_ours_s$s > runs/temp_ours_s$s.log 2>&1
  wait_gpu
  python -u -m adgcl.train --config configs/default.yaml --split temporal --seed $s \
    --tag temp_rand_s$s > runs/temp_rand_s$s.log 2>&1
done
for s in 42 1 2; do
  wait_gpu
  python -u -m adgcl.train --config configs/default.yaml --split temporal --seed $s \
    --encoder gtransformer --tag temp_drugdagt_s$s > runs/temp_drugdagt_s$s.log 2>&1
done
echo DONE > runs/temporal_done.flag
