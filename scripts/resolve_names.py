import csv, json, urllib.request, urllib.parse, time
rows=list(csv.DictReader(open("data_inchikeys.csv")))
out={}
def title(ik):
    try:
        u=f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/inchikey/{ik}/property/Title/JSON"
        d=json.load(urllib.request.urlopen(u,timeout=20))
        return d["PropertyTable"]["Properties"][0].get("Title","")
    except Exception:
        return ""
n=0
with open("drug_names.csv","w",newline="") as f:
    w=csv.writer(f); w.writerow(["drug_id","inchikey","name"])
    for r in rows:
        did,ik=r["drug_id"],r["inchikey"]
        nm=title(ik); n+=1
        w.writerow([did,ik,nm]); f.flush()
        time.sleep(0.22)
        if n%100==0: print(f"{n}/{len(rows)} resolved",flush=True)
print("done",n)
