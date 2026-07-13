"""SMILES -> attributed molecular graph (PyG Data).

Fixes vs the original ADGCL-DDI draft:
  * bond/edge features are real one-hot vectors AND are actually attached as
    `edge_attr` (the original GIN code ignored edge features entirely);
  * atom features are proper one-hot encodings with an explicit "other" bucket
    (the original fed raw enum ints / 6 scalars while claiming a 39-dim vector).

ATOM_FDIM / BOND_FDIM are computed from the encoders below so downstream models
can read them directly instead of hard-coding a dimension.
"""
from __future__ import annotations

from typing import Optional

import torch
from rdkit import Chem
from torch_geometric.data import Data

# ---- allowable sets (last slot reserved for "other" unless noted) ------------
ATOM_SYMBOLS = ["C", "N", "O", "S", "F", "P", "Cl", "Br", "I", "B", "Si"]
DEGREES = [0, 1, 2, 3, 4, 5]
FORMAL_CHARGES = [-2, -1, 0, 1, 2]
HYBRIDIZATIONS = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
]
NUM_HS = [0, 1, 2, 3, 4]

BOND_TYPES = [
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
]
STEREOS = [
    Chem.rdchem.BondStereo.STEREONONE,
    Chem.rdchem.BondStereo.STEREOZ,
    Chem.rdchem.BondStereo.STEREOE,
]


def _one_hot(value, choices, with_other: bool = True):
    vec = [0] * (len(choices) + (1 if with_other else 0))
    if value in choices:
        vec[choices.index(value)] = 1
    elif with_other:
        vec[-1] = 1
    # if not found and with_other is False -> all zeros (caller guarantees coverage)
    return vec


def atom_features(atom) -> list:
    return (
        _one_hot(atom.GetSymbol(), ATOM_SYMBOLS)
        + _one_hot(atom.GetTotalDegree(), DEGREES)
        + _one_hot(atom.GetFormalCharge(), FORMAL_CHARGES)
        + _one_hot(atom.GetHybridization(), HYBRIDIZATIONS)
        + _one_hot(atom.GetTotalNumHs(), NUM_HS)
        + [int(atom.GetIsAromatic()), int(atom.IsInRing())]
    )


def bond_features(bond) -> list:
    return (
        _one_hot(bond.GetBondType(), BOND_TYPES, with_other=False)
        + [int(bond.GetIsConjugated()), int(bond.IsInRing())]
        + _one_hot(bond.GetStereo(), STEREOS)
    )


ATOM_FDIM = (
    len(ATOM_SYMBOLS) + 1
    + len(DEGREES) + 1
    + len(FORMAL_CHARGES) + 1
    + len(HYBRIDIZATIONS) + 1
    + len(NUM_HS) + 1
    + 2
)
BOND_FDIM = len(BOND_TYPES) + 2 + len(STEREOS) + 1


def smiles_to_data(smiles: str, drug_id: Optional[str] = None) -> Optional[Data]:
    """Return a PyG ``Data`` or ``None`` if the SMILES is invalid/empty."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        return None

    x = torch.tensor([atom_features(a) for a in mol.GetAtoms()], dtype=torch.float)

    edge_index, edge_attr = [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        bf = bond_features(bond)
        edge_index += [[i, j], [j, i]]          # undirected -> both directions
        edge_attr += [bf, bf]

    if len(edge_index) == 0:                     # single-atom molecules
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, BOND_FDIM), dtype=torch.float)
    else:
        edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_attr, dtype=torch.float)

    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
    data.smiles = smiles
    if drug_id is not None:
        data.drug_id = drug_id
    return data


if __name__ == "__main__":
    d = smiles_to_data("CC(=O)Oc1ccccc1C(=O)O", "aspirin")  # aspirin
    print(f"ATOM_FDIM={ATOM_FDIM} BOND_FDIM={BOND_FDIM}")
    print(d)
    assert d.x.size(1) == ATOM_FDIM
    assert d.edge_attr.size(1) == BOND_FDIM
    print("featurize OK")
