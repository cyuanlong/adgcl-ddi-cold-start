#!/bin/bash
cd /root/autodl-tmp/adgcl-ddi; source .venv/bin/activate
export OMP_NUM_THREADS=8 PYTHONPATH=src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
wait_gpu(){ while true; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits|head -1); [ "$f" -ge 8000 ] && break; sleep 30; done; }
rm -f runs/zdb_done.flag
# combine corpus: ZINC + all DrugBank drug structures (labels NOT used)
python -c "import torch; from adgcl.data.dataset import clean_graphs; z=torch.load('data/processed/zinc_graphs.pt',weights_only=False); db=list(clean_graphs(torch.load('data/processed/drug_graphs.pt',weights_only=False)).values()); torch.save(z+db,'data/processed/zinc_db_graphs.pt'); print('corpus',len(z),'+',len(db),'=',len(z)+len(db))"
# pretrain GINE (adversarial-IB) on combined corpus
wait_gpu
python -u -m adgcl.pretrain --config configs/default.yaml --seed 42 --corpus data/processed/zinc_db_graphs.pt --epochs 20 --batch-size 1024 --keep-target 0.7 --out runs/pretrain_zdb_s42.pt > runs/pretrain_zdb.log 2>&1
# finetune on the 3 splits
for sp in cold temporal scaffold; do
  wait_gpu
  python -u -m adgcl.train --config configs/default.yaml --split $sp --seed 42 --init-encoder runs/pretrain_zdb_s42.pt --tag zdb_${sp}_s42 > runs/zdb_${sp}_s42.log 2>&1
done
echo DONE > runs/zdb_done.flag
