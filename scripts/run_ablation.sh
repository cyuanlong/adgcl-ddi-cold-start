#!/bin/bash
# Ablation: fixed RANDOM edge-drop pretraining (no learned adversarial augmenter)
# on ZINC-250k at keep=0.7, then full-label fine-tune. Isolates the contribution
# of the *learned adversarial* augmentation vs random augmentation. 3 seeds,
# GPU-guarded and serial so we never crowd the user's other jobs.
cd /root/autodl-tmp/adgcl-ddi
source .venv/bin/activate
export OMP_NUM_THREADS=8 PYTHONPATH=src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
wait_gpu () { while true; do
  f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  [ "$f" -ge "$1" ] && break; sleep 30; done; }
rm -f runs/ablation_done.flag
for s in 42 1 2; do
  PT=runs/pretrain_rndaug_s$s.pt
  wait_gpu 9000
  python -u -m adgcl.pretrain --config configs/default.yaml --seed $s \
    --corpus data/processed/zinc_graphs.pt --epochs 20 --batch-size 1024 \
    --keep-target 0.7 --random-aug --out $PT > runs/pretrain_rndaug_s$s.log 2>&1
  wait_gpu 8000
  python -u -m adgcl.train --config configs/default.yaml --seed $s \
    --init-encoder $PT --tag rndaug_s${s}_full > runs/rndaug_s${s}_full.log 2>&1
done
echo DONE > runs/ablation_done.flag
