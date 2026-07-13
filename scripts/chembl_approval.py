import csv, json, time, urllib.request, urllib.parse
rows = list(csv.DictReader(open("data/processed/inchikeys.csv")))
out = []
base = "https://www.ebi.ac.uk/chembl/api/data/molecule.json?molecule_structures__standard_inchi_key="
for i, r in enumerate(rows):
    yr = ""
    try:
        u = base + urllib.parse.quote(r["inchikey"])
        d = json.load(urllib.request.urlopen(u, timeout=20))
        m = d.get("molecules", [])
        if m and m[0].get("first_approval"):
            yr = m[0]["first_approval"]
    except Exception:
        pass
    out.append((r["drug_id"], yr))
    if i % 100 == 0:
        print(i, "done,", sum(1 for _, y in out if y), "with year", flush=True)
    time.sleep(0.08)
import csv as c
w = c.writer(open("data/processed/approval_years.csv", "w"))
w.writerow(["drug_id", "year"]); w.writerows(out)
ny = [int(y) for _, y in out if y]
print("TOTAL", len(out), "| with year:", len(ny), f"({100*len(ny)/len(out):.0f}%)")
if ny:
    import statistics as s
    print("year range", min(ny), "-", max(ny), "median", int(s.median(ny)))
    for cut in [2000, 2005, 2010, 2014]:
        print(f"  approved >{cut}: {sum(1 for y in ny if y>cut)}")
