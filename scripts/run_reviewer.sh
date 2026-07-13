#!/bin/bash
# Reviewer-response experiments: (1) AttrMask SSL baseline (same GINE+ZINC as ours),
# (2) drug-identity cold-start-failure baseline. Run serial, GPU-guarded, nohup-safe.
cd /root/autodl-tmp/adgcl-ddi
source .venv/bin/activate
export PYTHONPATH=src
wait_gpu(){ while true; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits); [ "$f" -ge 6000 ] && break; echo "wait gpu ($f MiB)"; sleep 20; done; }

# --- (1) AttrMask pretraining on ZINC + DrugBank structures (fair: same corpus as ours) ---
if [ ! -f runs/pretrain_attrmask_zinc.pt ]; then
  wait_gpu
  python -u -m adgcl.pretrain_attrmask --corpus data/processed/zinc_graphs.pt --add-drugbank \
    --epochs 20 --batch-size 512 --out runs/pretrain_attrmask_zinc.pt > runs/pretrain_attrmask.log 2>&1
fi
# finetune AttrMask-pretrained encoder, 3 seeds, cold split
for s in 42 1 2; do
  wait_gpu
  python -u -m adgcl.train --encoder gine --init-encoder runs/pretrain_attrmask_zinc.pt \
    --split cold --seed $s --tag attrmask_cold_s$s > runs/ft_attrmask_s$s.log 2>&1
done
# --- (2) drug-identity baseline (cold-start failure), 3 seeds ---
for s in 42 1 2; do
  wait_gpu
  python -u -m adgcl.id_baseline --tag idbase_cold_s$s --seed $s > runs/idbase_s$s.log 2>&1
done
touch runs/reviewer_done.flag
echo "ALL DONE"
