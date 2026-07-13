#!/bin/bash
# Hyperparameter sensitivity: #GNN layers {3,5,7} and hidden dim {128,300,512}.
# Each config re-pretrains on ZINC (15 epochs, 1 seed) then full-label fine-tunes.
# GPU-guarded + serial so we never crowd the user's other jobs.
cd /root/autodl-tmp/adgcl-ddi
source .venv/bin/activate
export OMP_NUM_THREADS=8 PYTHONPATH=src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
wait_gpu () { while true; do
  f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  [ "$f" -ge "$1" ] && break; sleep 30; done; }
rm -f runs/hpsens_done.flag
run () {  # $1=tag $2=layers $3=hidden
  PT=runs/pretrain_$1.pt
  wait_gpu 9000
  python -u -m adgcl.pretrain --config configs/default.yaml --seed 42 \
    --corpus data/processed/zinc_graphs.pt --epochs 15 --batch-size 1024 \
    --layers $2 --hidden $3 --out $PT > runs/pretrain_$1.log 2>&1
  wait_gpu 8000
  python -u -m adgcl.train --config configs/default.yaml --seed 42 \
    --init-encoder $PT --layers $2 --hidden $3 --tag $1_full > runs/$1_full.log 2>&1
}
run hp_L3   3 300
run hp_L5   5 300
run hp_L7   7 300
run hp_H128 5 128
run hp_H512 5 512
echo DONE > runs/hpsens_done.flag
