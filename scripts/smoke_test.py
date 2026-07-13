"""M0 sanity check — no full dataset or GPU required.

Verifies:
  1. featurization produces correct, edge-aware tensors;
  2. random (S0) and cold (S1/S2) splits partition correctly;
  3. the cold split is genuinely drug-disjoint (no leakage).

Run:  python scripts/smoke_test.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from adgcl.data.featurize import ATOM_FDIM, BOND_FDIM, smiles_to_data
from adgcl.data.splits import (assert_no_drug_leakage, cold_drug_split,
                               random_split)

# a few real drugs (id, SMILES)
SAMPLE = [
    ("DB00945", "CC(=O)Oc1ccccc1C(=O)O"),                 # aspirin
    ("DB00682", "CC(C)Cc1ccc(C(C)C(=O)O)cc1"),            # ibuprofen-like
    ("DB01076", "CC(C)c1c(C(=O)Nc2ccccc2)c(-c2ccccc2)..."),  # invalid on purpose
    ("DB00564", "ClC1=CC2=C(C=C1)N=C1N(CCCN3CCN(C)CC3)c3ccccc3Sc1C2"),
    ("DB00759", "CCN(CC)CCNC(=O)c1cc(Cl)c(N)cc1OC"),
]


def test_featurize():
    ok, bad = 0, 0
    for did, smi in SAMPLE:
        g = smiles_to_data(smi, did)
        if g is None:
            bad += 1
            continue
        assert g.x.size(1) == ATOM_FDIM, "atom feature dim mismatch"
        assert g.edge_attr.size(1) == BOND_FDIM, "bond feature dim mismatch"
        assert g.edge_index.size(0) == 2
        ok += 1
    print(f"[featurize] dims atom={ATOM_FDIM} bond={BOND_FDIM} | ok={ok} bad={bad}")
    assert ok >= 3 and bad >= 1, "expected most valid + the planted invalid one"


def _synthetic_pairs(n_drugs=40, n_pairs=600, n_types=10, seed=0):
    import random
    rng = random.Random(seed)
    drugs = [f"D{i:03d}" for i in range(n_drugs)]
    pairs = []
    for _ in range(n_pairs):
        a, b = rng.sample(drugs, 2)
        pairs.append((a, b, rng.randrange(n_types)))
    return pairs


def test_splits():
    pairs = _synthetic_pairs()

    s0 = random_split(len(pairs))
    total = len(s0["train"]) + len(s0["valid"]) + len(s0["test"])
    assert total == len(pairs)
    assert len(set(s0["train"]) & set(s0["test"])) == 0
    print(f"[random/S0] train/valid/test = "
          f"{len(s0['train'])}/{len(s0['valid'])}/{len(s0['test'])}")

    cold = cold_drug_split(pairs, test_drug_frac=0.25, valid_frac=0.1)
    assert_no_drug_leakage(pairs, cold)   # raises if any leakage
    covered = (len(cold["train"]) + len(cold["valid"])
               + len(cold["s1_test"]) + len(cold["s2_test"]))
    assert covered == len(pairs)
    print(f"[cold] train/valid/s1/s2 = "
          f"{len(cold['train'])}/{len(cold['valid'])}/"
          f"{len(cold['s1_test'])}/{len(cold['s2_test'])} | "
          f"held-out drugs = {len(cold['test_drugs'])}")
    print("[cold] drug-disjoint leakage check PASSED")


if __name__ == "__main__":
    test_featurize()
    test_splits()
    print("\nM0 smoke test: ALL PASSED")
