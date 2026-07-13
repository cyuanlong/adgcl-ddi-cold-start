#!/bin/bash
cd /root/autodl-tmp/adgcl-ddi; source .venv/bin/activate
export OMP_NUM_THREADS=8 PYTHONPATH=src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
wait_gpu(){ while true; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits|head -1); [ "$f" -ge 5500 ] && break; sleep 30; done; }
rm -f runs/gtx_done.flag
wait_gpu
python -u -m adgcl.pretrain --config configs/default.yaml --seed 42 --corpus data/processed/zinc_graphs.pt --add-drugbank --encoder gtx --epochs 18 --batch-size 384 --keep-target 0.7 --out runs/pretrain_gtx_s42.pt > runs/pretrain_gtx.log 2>&1
for sp in cold temporal scaffold; do
  wait_gpu
  python -u -m adgcl.train --config configs/default.yaml --split $sp --seed 42 --encoder gtx --init-encoder runs/pretrain_gtx_s42.pt --tag gtx_ours_${sp}_s42 > runs/gtx_ours_${sp}_s42.log 2>&1
  wait_gpu
  python -u -m adgcl.train --config configs/default.yaml --split $sp --seed 42 --encoder gtx --tag gtx_sup_${sp}_s42 > runs/gtx_sup_${sp}_s42.log 2>&1
done
echo DONE > runs/gtx_done.flag
