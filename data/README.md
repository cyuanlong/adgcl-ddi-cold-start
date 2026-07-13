# Data setup

## Included (redistributable)

| File | Source | Use |
|------|--------|-----|
| `raw/zinc250k.smi` | ZINC (free for research) | unlabeled pretraining corpus (~250k drug-like molecules) |
| `raw/twosides_ge_500.zip` | TWOSIDES / OFFSIDES, Tatonetti Lab | second benchmark (multi-label polypharmacy side effects); `unzip` before use |

## Not included — the 86-type DrugBank DDI benchmark

The primary benchmark is derived from **DrugBank**, whose license does **not** permit
redistribution. Obtain it yourself (a free DrugBank academic license grants access to the
full-database XML), then place the following files under `data/raw/` with the columns below
(as referenced by `configs/default.yaml`):

| File | Columns |
|------|---------|
| `drug_smiles.csv` | `,drug_id,smiles` |
| `ddis.csv` | `,d1,d2,type,split,smiles1,smiles2` — `type ∈ {0,…,85}` |
| `Interaction_information.csv` | interaction-type descriptions (86 rows) |

The 86-category split follows the widely used DrugBank DDI benchmark (Ryu et al., *PNAS* 2018;
also used by SSI-DDI, GMPNN-CS and others). Once the three files are in place, build the
processed graphs and drug-disjoint (warm / S1 / S2) splits:

```bash
export PYTHONPATH=src
python -m adgcl.data.build --config configs/default.yaml
```

This writes `data/processed/`. Cold-start behaviour (`split.scheme: cold`,
`test_drug_frac: 0.2`) holds out 20% of drugs so they never appear in training or validation.
