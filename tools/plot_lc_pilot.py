import json, statistics as st
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
curve=[json.loads(l) for l in open("results/lc_pilot_curve.jsonl")]
test=[json.loads(l) for l in open("results/lc_pilot_test.jsonl")]
C={"proposed":"#2a6fdb","notrust":"#d9822b"}; L={"proposed":"Proposed (trust + gate)","notrust":"No trust"}
fig,ax=plt.subplots(2,2,figsize=(10,7))
for v in C:
    for j,(k,lab) in enumerate([("sc_exposure","Urgent jobs sent to attackers (%)"),("sc_miss","Urgent deadlines missed (%)")]):
        its=sorted({r["iteration"] for r in curve})
        m=[100*st.mean(r[k] for r in curve if r["variant"]==v and r["iteration"]==i) for i in its]
        sm=[st.mean(m[max(0,i-4):i+5]) for i in range(len(m))]
        a=ax[0][j]; a.plot([i+1 for i in its],m,color=C[v],alpha=.2,lw=1); a.plot([i+1 for i in its],sm,color=C[v],lw=2,label=L[v])
        a.set_title("Training episodes: "+lab,fontsize=10); a.set_xlabel("Training iteration"); a.set_ylim(0, 25 if j else 15)
        b=ax[1][j]; xs=[30,60,90,120]
        mu=[100*st.mean(r["steady_"+k] for r in test if r["variant"]==v and r["iterations"]==x) for x in xs]
        sd=[100*st.stdev([st.mean(r["steady_"+k] for r in test if r["variant"]==v and r["iterations"]==x and r["train_seed"]==s) for s in (111000,112000,113000)]) for x in xs]
        b.errorbar(xs,mu,yerr=sd,color=C[v],marker="o",lw=2,capsize=4,label=L[v])
        b.set_title("Held-out test (steady state): "+lab,fontsize=10); b.set_xlabel("Training iterations"); b.set_xticks(xs)
for b in ax[1]: b.set_ylim(0,None)
for a in ax.flat: a.grid(alpha=.3); a.spines[["top","right"]].set_visible(False)
ax[0][0].legend(frameon=False); ax[1][0].legend(frameon=False)
fig.text(.5,.005,"Mean of 3 training seeds (faint: per iteration, bold: 9-iteration moving mean). Test: 3 networks x 5 seeds, 300 s, held-out 08:00-08:30; bars = sd across networks.",ha="center",fontsize=8)
fig.tight_layout(rect=(0,.03,1,1)); fig.savefig("results/lc_pilot_curves.png",dpi=150)
