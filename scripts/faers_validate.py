import csv, json, urllib.request, urllib.parse, time, statistics as st
API="https://api.fda.gov/drug/event.json?search="
CACHE={}
def rc(s):
    if s in CACHE: return CACHE[s]
    for attempt in range(3):
        try:
            v=json.load(urllib.request.urlopen(API+s+"&limit=1",timeout=25)).get("meta",{}).get("results",{}).get("total",0)
            CACHE[s]=v; return v
        except urllib.error.HTTPError as e:
            if e.code==404: CACHE[s]=0; return 0      # no matches
            if e.code==429: time.sleep(5); continue    # rate limit
            CACHE[s]=0; return 0
        except Exception: time.sleep(2)
    CACHE[s]=0; return 0
def gv(n): return urllib.parse.quote(f'"{n}"')
def G(a): return f'patient.drug.openfda.generic_name:{gv(a.upper())}'
def R(terms): return "("+"+OR+".join(f'patient.reaction.reactionmeddrapt:{gv(t)}' for t in terms)+")"
# emergent DDI type -> MedDRA event group (cleanest, "combined-risk" phenotypes)
EVENTS={
 "serotonin_syndrome":{"types":{78},"terms":["SEROTONIN SYNDROME"]},
 "rhabdomyolysis":{"types":{70},"terms":["RHABDOMYOLYSIS","BLOOD CREATINE PHOSPHOKINASE INCREASED","MYOPATHY"]},
 "QTc_torsades":{"types":{31,75},"terms":["ELECTROCARDIOGRAM QT PROLONGED","TORSADE DE POINTES","LONG QT SYNDROME","VENTRICULAR TACHYCARDIA"]},
 "hyperkalemia":{"types":{28},"terms":["HYPERKALAEMIA","BLOOD POTASSIUM INCREASED"]},
 "hypoglycemia":{"types":{63},"terms":["HYPOGLYCAEMIA","BLOOD GLUCOSE DECREASED","HYPOGLYCAEMIC COMA"]},
 "nephrotoxicity":{"types":{20},"terms":["ACUTE KIDNEY INJURY","RENAL FAILURE","RENAL IMPAIRMENT","BLOOD CREATININE INCREASED"]},
 "hepatotoxicity":{"types":{19},"terms":["DRUG-INDUCED LIVER INJURY","HEPATOTOXICITY","HEPATIC FUNCTION ABNORMAL","LIVER INJURY"]},
 "bleeding":{"types":{26},"terms":["HAEMORRHAGE","GASTROINTESTINAL HAEMORRHAGE","CEREBRAL HAEMORRHAGE","EPISTAXIS","HAEMATURIA","MELAENA","HAEMATEMESIS"]},
}
PK_TYPES={5,6,8,9,10,11,0}  # absorption/serum-conc PK controls (non-emergent)
names={r["drug_id"]:r["name"] for r in csv.DictReader(open("drug_names.csv")) if r["name"]}
rows=list(csv.DictReader(open("runs/preds_cold.csv")))
def IR(a,b,terms):
    Rg=R(terms)
    nA,nB=rc(G(a)),rc(G(b))
    if nA<50 or nB<50: return None  # need enough post-marketing data
    nAB=rc(f'{G(a)}+AND+{G(b)}')
    if nAB<20: return None
    nAe=rc(f'{G(a)}+AND+{Rg}'); nBe=rc(f'{G(b)}+AND+{Rg}'); nABe=rc(f'{G(a)}+AND+{G(b)}+AND+{Rg}')
    pAB=nABe/nAB; pA=nAe/nA; pB=nBe/nB
    return {"nABe":nABe,"nAB":nAB,"IR":pAB/max(pA,pB,1e-9),"pAB":pAB,"pA":pA,"pB":pB}
def pick(pred_filter, K):
    seen=set(); out=[]
    for r in sorted(rows,key=lambda x:-float(x["conf"])):
        pt=int(r["pred_type"]); d1,d2=r["d1"],r["d2"]
        if not pred_filter(r): continue
        if d1 not in names or d2 not in names: continue
        key=tuple(sorted([names[d1],names[d2]]))
        if key in seen: continue
        seen.add(key); out.append((names[d1],names[d2],pt,float(r["conf"]),r["split"]))
        if len(out)>=K: break
    return out
KTRY=16
results={}
for ev,cfg in EVENTS.items():
    tset=cfg["types"]; terms=cfg["terms"]
    pos=pick(lambda r:int(r["pred_type"]) in tset and int(r["pred_type"])==int(r["true_type"]) and float(r["conf"])>0.5, KTRY)
    print(f"\n=== {ev} ({len(pos)} 候选高置信正例) ===",flush=True)
    posIR=[]
    for a,b,pt,cf,sp in pos:
        res=IR(a,b,terms)
        if res: posIR.append(res["IR"]); print(f"  [{sp}] {a}+{b} (type{pt},conf{cf:.2f}): IR={res['IR']:.1f} n={res['nABe']}/{res['nAB']}",flush=True)
    ctrl=pick(lambda r:int(r["pred_type"]) in PK_TYPES, KTRY)
    ctrlIR=[]
    for a,b,pt,cf,sp in ctrl:
        res=IR(a,b,terms)
        if res: ctrlIR.append(res["IR"])
    results[ev]={"pos":posIR,"ctrl":ctrlIR}
    if posIR: print(f"  >>> 正例 IR 中位={st.median(posIR):.2f} (n={len(posIR)}) | 对照 IR 中位={st.median(ctrlIR) if ctrlIR else float('nan'):.2f} (n={len(ctrlIR)})",flush=True)
json.dump(results,open("runs/faers_validate_results.json","w"),indent=2)
print("\n===== 汇总 =====")
for ev,d in results.items():
    p,c=d["pos"],d["ctrl"]
    if p: print(f"{ev:16s}: 正例IR中位={st.median(p):5.2f}(n={len(p)})  对照IR中位={st.median(c) if c else float('nan'):5.2f}(n={len(c)})")
