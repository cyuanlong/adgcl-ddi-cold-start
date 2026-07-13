import pandas as pd
from rdkit import Chem
sm = pd.read_csv("data/raw/drug_smiles.csv")
rows = []
for d, s in zip(sm["drug_id"], sm["smiles"]):
    try:
        m = Chem.MolFromSmiles(s)
        rows.append((d, Chem.MolToInchiKey(m) if m else ""))
    except Exception:
        rows.append((d, ""))
pd.DataFrame(rows, columns=["drug_id", "inchikey"]).to_csv("data/processed/inchikeys.csv", index=False)
print("wrote", len(rows), "inchikeys;", sum(1 for _, k in rows if k), "non-empty")
