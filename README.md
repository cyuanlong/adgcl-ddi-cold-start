# ADGCL-DDI — Label-free Adversarial Information-Bottleneck Graph Contrastive Learning for Cold-start Drug–Drug Interaction Prediction

Predicting drug–drug interactions (DDIs) for **brand-new drugs** — where no interaction
labels and no drug-network edges are available — by pretraining a molecular encoder with a
**label-free adversarial information bottleneck**, then transferring it to a lightweight pair
classifier.

![Method overview](docs/overview.png)

## What is the idea

The method turns a molecule (structure only) into a representation that is *sufficient* to
judge an interaction yet *blind* to the drug's identity. Three ideas make it work:

1. **Sufficiency without labels.** The information-bottleneck sufficiency term `I(Z;Y)`, which
   normally needs task labels a new drug lacks, is replaced by self-agreement `I(Z;Z')` between
   a molecule and its own compressed view (InfoNCE).
2. **Adversarial compression.** A learnable edge augmenter `A_φ` seeks the most aggressive
   compression the encoder can still recognise — a saddle-point `min_θ max_φ` game over
   discrete masks made differentiable by a Gumbel-sigmoid straight-through estimator.
3. **A stable keep-ratio budget.** A squared budget `Ω(φ) = (mean(m) − ρ)²` pins a unique,
   stable keep-ratio `ρ`, whereas a linear drop-penalty is knife-edge and collapses to
   drop-all or keep-all.

The retained minimal-sufficient substructure is the interaction-causing pharmacophore, giving
built-in interpretability, and the pretrained encoder transfers to unseen drugs (cold-start
S1/S2 splits) with predictions corroborated by real-world FAERS signals.

## Repository layout

```
src/adgcl/            core implementation
  data/               featurisation, dataset build, drug-disjoint splits
  models/             GINE encoder, edge augmenter, pair model, baselines
  pretrain.py         label-free adversarial-IB contrastive pretraining
  train.py            pair-classifier fine-tuning / linear probe
  losses.py           InfoNCE, keep-ratio budget, class-weighted CE
  *baseline*.py       AttrMask / MolCLR / AD-GCL / ECFP / KG / id baselines
scripts/              multi-seed runners, ablations, FAERS validation, analysis
configs/default.yaml  all hyper-parameters
data/                 redistributable corpora + setup instructions (see data/README.md)
```

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # PyTorch, PyTorch Geometric, RDKit, scikit-learn
export PYTHONPATH=src
```

## Data

`data/raw/` ships the redistributable corpora — `zinc250k.smi` (pretraining) and
`twosides_ge_500.zip` (the TWOSIDES second benchmark). The **86-type DrugBank DDI benchmark is
not redistributable** and must be obtained separately; see [`data/README.md`](data/README.md)
for the required files and columns, then build the processed graphs:

```bash
python -m adgcl.data.build --config configs/default.yaml
```

## Usage

```bash
export PYTHONPATH=src

# 1) Label-free adversarial-IB pretraining on ZINC250k
python -m adgcl.pretrain --config configs/default.yaml --seed 42 \
       --corpus data/raw/zinc250k.smi --out runs/pretrain_zinc_s42.pt

# 2) Fine-tune the pair classifier on the cold-start split
python -m adgcl.train --config configs/default.yaml --seed 42 \
       --init-encoder runs/pretrain_zinc_s42.pt --tag adgcl_cold

# 3) Label-efficiency / linear probe (freeze the encoder, cap labels)
python -m adgcl.train --config configs/default.yaml --seed 42 \
       --init-encoder runs/pretrain_zinc_s42.pt --freeze-encoder --max-train 4000

# 4) Per-bond keep-probabilities for interpretability
python scripts/interpret.py            # see the script header for arguments
```

Multi-seed and ablation drivers (corpus size, bottleneck strength, objective, scaffold and
temporal splits, TWOSIDES, FAERS) live in `scripts/run_*.sh` with matching
`scripts/aggregate_*.py` reporters.

## Headline results (86-type DrugBank, drug-disjoint, macro-F1, 3 seeds)

| Split | Description | ADGCL-DDI |
|-------|-------------|-----------|
| warm  | both drugs seen | 0.837 |
| S1    | one drug new | **0.633** |
| S2    | both drugs new (cold-start) | **0.270** |

ADGCL-DDI leads on the label-scarce cold-start splits (S1, S2) over identity, fingerprint,
supervised-GNN, and self-supervised objectives (AttrMask, GraphCL, MolCLR, AD-GCL); see the
paper for the full comparison.

## Citation

If you use this code, please cite the accompanying paper (under review). A BibTeX entry will be
added here once available.

## License

Code is released under the [MIT License](LICENSE). Data in `data/raw/` is redistributed under
its respective upstream licenses (ZINC; TWOSIDES / OFFSIDES from the Tatonetti Lab). The
DrugBank DDI benchmark is **not** included and is subject to DrugBank's own license.
