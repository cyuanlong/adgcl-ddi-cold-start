import csv, json, urllib.request, urllib.parse, time, statistics as st
API="https://api.fda.gov/drug/event.json?search="
CACHE={}
def rc(s):
    if s in CACHE: return CACHE[s]
    for _ in range(3):
        try:
            v=json.load(urllib.request.urlopen(API+s+"&limit=1",timeout=25)).get("meta",{}).get("results",{}).get("total",0)
            CACHE[s]=v; return v
        except urllib.error.HTTPError as e:
            if e.code in (404,): CACHE[s]=0; return 0
            time.sleep(4)
        except Exception: time.sleep(2)
    CACHE[s]=0; return 0
def gv(n): return urllib.parse.quote(f'"{n.upper()}"')
def G(a): return f'patient.drug.openfda.generic_name:{gv(a)}'
def R(terms): return "("+"+OR+".join(f'patient.reaction.reactionmeddrapt:{gv(t)}' for t in terms)+")"
EVENT_TERMS={
 "serotonin syndrome":["SEROTONIN SYNDROME"],
 "rhabdomyolysis":["RHABDOMYOLYSIS","BLOOD CREATINE PHOSPHOKINASE INCREASED","MYOPATHY"],
 "QTc/torsades":["ELECTROCARDIOGRAM QT PROLONGED","TORSADE DE POINTES","LONG QT SYNDROME"],
 "hyperkalemia":["HYPERKALAEMIA","BLOOD POTASSIUM INCREASED"],
 "hypoglycemia":["HYPOGLYCAEMIA","BLOOD GLUCOSE DECREASED"],
 "nephrotoxicity":["ACUTE KIDNEY INJURY","RENAL FAILURE"],
 "hepatotoxicity":["DRUG-INDUCED LIVER INJURY","HEPATOTOXICITY","LIVER INJURY"],
 "bleeding":["HAEMORRHAGE","GASTROINTESTINAL HAEMORRHAGE","CEREBRAL HAEMORRHAGE"],
}
def IR(a,b,terms):
    nA,nB=rc(G(a)),rc(G(b)); nAB=rc(f'{G(a)}+AND+{G(b)}')
    if nAB<10: return None
    Rg=R(terms)
    nAe=rc(f'{G(a)}+AND+{Rg}'); nBe=rc(f'{G(b)}+AND+{Rg}'); nABe=rc(f'{G(a)}+AND+{G(b)}+AND+{Rg}')
    pAB=nABe/nAB; pA=nAe/nA if nA else 0; pB=nBe/nB if nB else 0
    return {"IR":pAB/max(pA,pB,1e-9),"nABe":nABe,"nAB":nAB}
# curated high-conf cold-start emergent confirmations
CASES=[("L-Tryptophan","Citalopram","serotonin syndrome","s1"),
       ("Tedizolid Phosphate","Venlafaxine","serotonin syndrome","s1"),
       ("Raltegravir","Pravastatin","rhabdomyolysis","s1"),
       ("Gemfibrozil","Simvastatin","rhabdomyolysis","s0"),
       ("Ribavirin","Emtricitabine","hepatotoxicity","s1"),
       ("Fluconazole","Simvastatin","rhabdomyolysis","s0"),
       ("Linezolid","Sertraline","serotonin syndrome","s0"),
       ("Clarithromycin","Atorvastatin","rhabdomyolysis","s0")]
out=[]
for a,b,pred_ev,sp in CASES:
    rp=IR(a,b,EVENT_TERMS[pred_ev])
    if not rp:
        print(f"{a}+{b}: nAB太小,跳过",flush=True); continue
    # control: same pair, IR over all OTHER events; take median as background specificity
    ctrl=[]
    for ev,terms in EVENT_TERMS.items():
        if ev==pred_ev: continue
        r=IR(a,b,terms)
        if r: ctrl.append(r["IR"])
    cmed=st.median(ctrl) if ctrl else float('nan')
    spec=rp["IR"]/max(cmed,1e-9)
    out.append({"pair":f"{a}+{b}","split":sp,"event":pred_ev,"IR":round(rp["IR"],2),
                "ctrl_IR":round(cmed,2),"specificity":round(spec,1),"n":f'{rp["nABe"]}/{rp["nAB"]}'})
    print(f'{a}+{b} [{sp}] -> {pred_ev}: IR={rp["IR"]:.2f} (对照中位={cmed:.2f}, 特异度×{spec:.1f}) n={rp["nABe"]}/{rp["nAB"]}',flush=True)
json.dump(out,open("runs/faers_casestudy.json","w"),indent=2)
print("\nsaved runs/faers_casestudy.json")
