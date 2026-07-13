"""Temporal / prospective split: train on drugs approved on or before a cutoff
year, test on drugs approved AFTER it — a true 'predict interactions for drugs
that entered the market later' evaluation. Drugs without a known approval year are
treated as background (training-eligible). Writes data/processed/split_temporal.json
with cold-split keys (train/valid/test/s1_test/s2_test).

Usage: python scripts/build_temporal_split.py <cutoff_year>
"""
import csv, json, os, random, sys
import torch

proc = "data/processed"
cutoff = int(sys.argv[1]) if len(sys.argv) > 1 else 2010
pairs = torch.load(f"{proc}/pairs.pt", weights_only=False)
year = {}
for r in csv.DictReader(open(f"{proc}/approval_years.csv")):
    if r["year"]:
        year[r["drug_id"]] = int(r["year"])

drugs = sorted({d for p in pairs for d in (p[0], p[1])})
test_drugs = {d for d in drugs if year.get(d, -1) > cutoff}     # approved after cutoff
seen, s1, s2 = [], [], []
for k, (d1, d2, _t) in enumerate(pairs):
    a, b = d1 in test_drugs, d2 in test_drugs
    (s2 if (a and b) else s1 if (a or b) else seen).append(k)
random.Random(43).shuffle(seen)
nval = int(0.1 * len(seen)); nst = int(0.1 * len(seen))
valid, test, train = seen[:nval], seen[nval:nval + nst], seen[nval + nst:]
split = {"scheme": "temporal", "cutoff": cutoff, "train": train, "valid": valid,
         "test": test, "s1_test": s1, "s2_test": s2, "test_drugs": sorted(test_drugs)}
td = set(test_drugs)
for k in train + valid + test:
    assert pairs[k][0] not in td and pairs[k][1] not in td
json.dump(split, open(f"{proc}/split_temporal.json", "w"))
print(f"cutoff {cutoff}: post-cutoff drugs {len(test_drugs)} / {len(drugs)} "
      f"({len(year)} have a year)")
print({k: len(v) for k, v in split.items() if isinstance(v, list)})
