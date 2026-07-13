import json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
OURS,GREY,S1C="#C44E52","#B0B0B0","#4C72B0"
d=json.load(open("runs/faers_casestudy.json"))
d=sorted(d,key=lambda x:x["IR"])
labels=[f'{x["pair"]}' for x in d]
ev=[x["event"] for x in d]
ir=[x["IR"] for x in d]; cir=[x["ctrl_IR"] for x in d]
split=[x["split"].upper() for x in d]; nn=[x["n"] for x in d]
y=np.arange(len(d)); h=0.38
fig,ax=plt.subplots(figsize=(9.2,5.4))
ax.barh(y+h/2, ir, h, color=OURS, label="Predicted DDI event (FAERS interaction ratio)")
ax.barh(y-h/2, cir, h, color=GREY, label="Same pair, unrelated events (control)")
ax.axvline(1.0, ls="--", c="k", lw=1, alpha=.6)
ax.text(1.02,-0.9,"IR = 1\n(no interaction)",fontsize=7.5,va="top")
for i,x in enumerate(d):
    ax.text(ir[i]+0.15, y[i]+h/2, f'IR={ir[i]:.1f}  (n={nn[i]})', va="center", fontsize=8, color=OURS)
    tag="S1 cold-start" if split[i]=="S1" else "warm"
    ax.text(-0.15, y[i], f'{labels[i]}\n→ {ev[i]}  [{tag}]', va="center", ha="right", fontsize=8)
ax.set_yticks([]); ax.set_xlim(0, max(ir)+2.2); ax.set_ylim(-0.8,len(d)-0.2)
ax.set_xlabel("FAERS event-specific interaction ratio  IR = P(E|A,B) / max(P(E|A), P(E|B))")
ax.set_title("Model-predicted emergent DDIs are corroborated by real-world FAERS pharmacovigilance",
             fontsize=10.5, pad=10)
ax.legend(loc="lower right", fontsize=8, frameon=True)
ax.spines[["top","right"]].set_visible(False)
fig.tight_layout(); fig.savefig("runs/figures/figF_faers.png", dpi=170, bbox_inches="tight")
print("saved runs/figures/figF_faers.png")
