"""Leakage-aware split schemes for DDI pairs.

The central methodological point of this project: report **drug-disjoint**
(inductive) generalization, not just a random pair split.

Schemes
-------
random (S0):  shuffle pairs, split by pair. Drugs leak across folds. Reported
              only as a (leaky) reference.
cold:         hold out a fraction of *drugs* as unseen. Yields
                train  = pairs with both drugs seen
                valid  = carved from train (seen-seen)
                s1     = pairs with exactly one unseen drug  (one-new)
                s2     = pairs with both drugs unseen         (both-new)
temporal:     train on interactions present before a cutoff, test on those
              added after. Requires per-pair dates (DrugBank version diff) that
              ``ddis.csv`` does not carry -> raises until that metadata is wired.

Every function returns dict[str, list[int]] of indices into ``pairs`` (plus
metadata keys), so callers stay decoupled from how graphs are stored.
"""
from __future__ import annotations

import random
from typing import List, Tuple

Pair = Tuple[str, str, int]   # (drug_id_1, drug_id_2, type)


def random_split(num_pairs: int, ratios=(0.7, 0.15, 0.15), seed: int = 42):
    idx = list(range(num_pairs))
    random.Random(seed).shuffle(idx)
    n_tr = int(ratios[0] * num_pairs)
    n_va = int(ratios[1] * num_pairs)
    return {
        "scheme": "random",
        "train": idx[:n_tr],
        "valid": idx[n_tr:n_tr + n_va],
        "test": idx[n_tr + n_va:],
    }


def cold_drug_split(pairs: List[Pair], test_drug_frac: float = 0.2,
                    valid_frac: float = 0.1, seen_test_frac: float = 0.1,
                    seed: int = 42):
    """Drug-disjoint split.

    From the seen-seen pool we carve a validation set AND a seen-seen *test*
    set, so a single model trained on ``train`` can be scored on three test
    distributions that differ only in drug novelty:
        test    seen-seen   (warm / S0-like reference)
        s1_test one-new
        s2_test both-new
    This isolates the cold-start generalization gap cleanly.
    """
    drugs = sorted({d for p in pairs for d in (p[0], p[1])})
    random.Random(seed).shuffle(drugs)
    n_test = int(test_drug_frac * len(drugs))
    test_drugs = set(drugs[:n_test])

    seen, s1, s2 = [], [], []
    for k, (d1, d2, _t) in enumerate(pairs):
        a, b = d1 in test_drugs, d2 in test_drugs
        if not a and not b:
            seen.append(k)
        elif a and b:
            s2.append(k)
        else:
            s1.append(k)

    random.Random(seed + 1).shuffle(seen)
    n_val = int(valid_frac * len(seen))
    n_st = int(seen_test_frac * len(seen))
    valid = seen[:n_val]
    test = seen[n_val:n_val + n_st]
    train = seen[n_val + n_st:]

    return {
        "scheme": "cold",
        "train": train,
        "valid": valid,
        "test": test,         # seen-seen (warm reference)
        "s1_test": s1,        # one unseen drug
        "s2_test": s2,        # both unseen
        "test_drugs": sorted(test_drugs),
    }


def temporal_split(*_args, **_kwargs):
    raise NotImplementedError(
        "temporal split needs per-pair approval/version dates not present in "
        "ddis.csv. Wire DrugBank version-diff metadata first (planned for M1)."
    )


def assert_no_drug_leakage(pairs: List[Pair], split: dict) -> None:
    """Validate a cold split: train/valid must not touch held-out drugs, and
    s2 pairs must have both drugs held out."""
    test_drugs = set(split["test_drugs"])
    for key in ("train", "valid", "test"):
        for k in split[key]:
            d1, d2, _ = pairs[k]
            assert d1 not in test_drugs and d2 not in test_drugs, (
                f"leakage: held-out drug in {key} pair {pairs[k]}")
    for k in split["s2_test"]:
        d1, d2, _ = pairs[k]
        assert d1 in test_drugs and d2 in test_drugs, (
            f"s2 pair not both-unseen: {pairs[k]}")
