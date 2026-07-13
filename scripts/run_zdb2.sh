#!/bin/bash
cd /root/autodl-tmp/adgcl-ddi; source .venv/bin/activate
export OMP_NUM_THREADS=8 PYTHONPATH=src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
wait_gpu(){ while true; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits|head -1); [ "$f" -ge 8000 ] && break; sleep 30; done; }
# wait for combined corpus to exist
while [ ! -f data/processed/zinc_db_graphs.pt ]; do sleep 20; done
rm -f runs/zdb_done.flag
wait_gpu
python -u -m adgcl.pretrain --config configs/default.yaml --seed 42 --corpus data/processed/zinc_db_graphs.pt --epochs 20 --batch-size 1024 --keep-target 0.7 --out runs/pretrain_zdb_s42.pt > runs/pretrain_zdb.log 2>&1
for sp in cold temporal scaffold; do
  wait_gpu
  python -u -m adgcl.train --config configs/default.yaml --split $sp --seed 42 --init-encoder runs/pretrain_zdb_s42.pt --tag zdb_${sp}_s42 > runs/zdb_${sp}_s42.log 2>&1
done
echo DONE > runs/zdb_done.flag
