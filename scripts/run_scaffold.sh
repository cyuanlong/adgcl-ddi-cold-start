#!/bin/bash
# Scaffold-split (structural OOD) fine-tuning: ours (ZINC-pretrained) vs random
# (3 seeds) + the strongest baseline DrugDAGT (1 seed), all on split_scaffold.json.
cd /root/autodl-tmp/adgcl-ddi
source .venv/bin/activate
export OMP_NUM_THREADS=8 PYTHONPATH=src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
wait_gpu () { while true; do
  f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  [ "$f" -ge "$1" ] && break; sleep 30; done; }
rm -f runs/scaffold_done.flag
for s in 42 1 2; do
  wait_gpu 8000
  python -u -m adgcl.train --config configs/default.yaml --split scaffold --seed $s \
    --init-encoder runs/pretrain_zinc_s$s.pt --tag scaf_ours_s$s > runs/scaf_ours_s$s.log 2>&1
  wait_gpu 8000
  python -u -m adgcl.train --config configs/default.yaml --split scaffold --seed $s \
    --tag scaf_rand_s$s > runs/scaf_rand_s$s.log 2>&1
done
wait_gpu 8000
python -u -m adgcl.train --config configs/default.yaml --split scaffold --seed 42 \
  --encoder gtransformer --tag scaf_drugdagt_s42 > runs/scaf_drugdagt_s42.log 2>&1
echo DONE > runs/scaffold_done.flag
