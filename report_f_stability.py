"""Paired training-seed stability summaries on the original development views."""
from pathlib import Path
import sys
import numpy as np
from repeat_f_debias import ARMS,SEEDS,FIRST,t
from evaluate_f_debias import validate

FIELDS=("clean","random_mean","random_50","skeleton18","pose_tail16","upper","lower",
        "both_tail16","height_90","height_110")
DOMAINS=("XRF55_tracked","XRF55","Combined","SAFER","UP-Fall")
SCORES={"XRF55_tracked":"sit_recall","XRF55":"sit_recall",
        "Combined":"macro_f1","SAFER":"macro_f1","UP-Fall":"macro_f1"}


def stats(v):
    v=np.asarray(v,float)
    t.require(v.shape==(5,) and np.isfinite(v).all(),"Five finite training-seed values required")
    return dict(mean=float(v.mean()),sd=float(v.std(ddof=1)),median=float(np.median(v)),
                minimum=float(v.min()),maximum=float(v.max()))


def compare(a,b):
    delta=np.subtract(a,b)
    return dict(**stats(delta),wins=int((delta>1e-9).sum()),ties=int((np.abs(delta)<=1e-9).sum()),
                losses=int((delta< -1e-9).sum()))


def extract(out,seed):
    proof=t.read(out/"verification.json")
    t.require(proof["status"]=="PASS" and proof["seed"]==seed and not proof["test_used"]
              and proof["engine"]==t.REV,"Unverified seed")
    for n,h in proof["files"].items():
        t.checked(out/n,h)
    inf=t.read(t.checked(out/"inference_receipt.json",proof["inference"]))
    t.checked(out.parent/"receipt.json",inf["training"])
    for n,h in inf["files"].items():
        t.checked(out/n,h)
    for n,h in inf["snapshot"].items():
        t.checked(out/"snapshot"/n,h)
    cfg,models,training=validate(out.parent)
    t.require(cfg["seed"]==seed and models==t.read(out/"snapshot/config.json")["models"],"Wrong training seed")
    raw=t.read(out/"inference.json")
    conditions={(k,s):v["inputs"] for k,d in raw["predictions"].items() for s,v in d.items()}
    t.require(len(conditions)==175,"Incomplete inputs")
    meta={r["arm"]:r for r in training}
    epoch={(r["domain"],r["arm"]):r for r in t.rows(out/"epoch10.csv") if r["scenario"]=="clean"}
    scores=[]
    for r in t.rows(out/"overview.csv"):
        domain,arm,measure=r["domain"],r["arm"],r["measure"]
        if arm not in ARMS:
            continue
        key=epoch[domain,arm]
        values={k:100*float(r[k]) for k in FIELDS}
        values.update(epoch10=100*float(key[measure]))
        values.update({k+"_drop":values["clean"]-values[k] for k in ("random_mean","skeleton18")})
        scores.append(dict(seed=seed,arm=arm,domain=domain,measure=measure,
                      best=meta[arm]["epoch"],epochs=meta[arm]["epochs"],**values))
    return scores,conditions


def aggregate(scores):
    summary=[]; paired=[]
    for domain,measure in sorted({(r["domain"],r["measure"]) for r in scores}):
        local=[r for r in scores if r["domain"]==domain and r["measure"]==measure]
        by={(r["arm"],r["seed"]):r for r in local}
        t.require(len(local)==len(by)==15,"Missing or duplicate seed pair")
        for k in (*FIELDS,"epoch10","random_mean_drop","skeleton18_drop"):
            key=dict(domain=domain,measure=measure,condition=k)
            vectors={arm:[by[arm,s][k] for s in SEEDS] for arm in ARMS}
            for arm,v in vectors.items():
                summary.append(dict(**key,arm=arm,**stats(v)))
            direction=-1 if measure=="false_sit" else 1
            if k.endswith("_drop"):
                direction*=-1
            for a,b in [("F3","F0"),("F3","F2"),("F2","F0")]:
                paired.append(dict(**key,arm=a,baseline=b,positive_means="better",
                              **compare(np.multiply(vectors[a],direction),np.multiply(vectors[b],direction))))
    return summary,paired


def plot(root,scores):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(13,7.8))
    fig.subplots_adjust(left=.07,right=.97,bottom=.14,top=.79,wspace=.24,hspace=.55)
    colors=("#516781","#ad550c","#007762")
    for row,(domain,metric) in enumerate([("XRF55_tracked","sit_recall"),("Combined","macro_f1")]):
        for col,(k,title) in enumerate([("clean","Clean"),("random_50","50% joint loss"),("skeleton18","18 contiguous outages")]):
            ax=axes[row,col]
            for a,c in zip(ARMS,colors):
                v=[r[k] for r in scores if r["domain"]==domain and r["measure"]==metric and r["arm"]==a]
                ax.plot(range(5),v,color=c,label=a,marker="o",lw=2 if a=="F3" else 1.5,ms=5)
            ax.set_xticks(range(5),SEEDS)
            ax.set_title(title,loc="left",fontsize=11,weight="bold")
            if row==0:
                ax.set_ylim(-3,104)
            if col==0:
                ax.set_ylabel("Sitting recall (%)" if row==0 else "Macro-F1 (%)")
            ax.grid(axis="y",color="#d8e2e6")
            ax.spines[["top","right"]].set_visible(False)
    fig.text(.055,.935,"Do the gains repeat across training seeds?",weight="bold",fontsize=18,color="#133448")
    fig.text(.055,.88,"Top row   XRF55 with tracked boxes (112 seated windows)     /     Bottom row   SAFER + UP-Fall validation (5,157 windows)",fontsize=11)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper right",bbox_to_anchor=(.97,.98),ncol=3,frameon=False)
    fig.text(.055,.045,"Each point is one selected checkpoint. The bottom panels use separate scales. Random loss averages five fixed masks per level.",fontsize=10)
    for ext in ("png","pdf"):
        fig.savefig(root/("stability."+ext),dpi=150)
    plt.close(fig)


def run(root):
    records=[]; sources={}; reference=None
    for seed in SEEDS:
        if seed==2026:
            out=FIRST
        else:
            candidates=list((root/str(seed)).glob("evaluation_*/verification.json"))
            t.require(len(candidates)==1,"Expected one completed evaluation per seed")
            out=candidates[0].parent
        scores,conditions=extract(out,seed)
        if reference is None:
            reference=conditions
        t.require(conditions==reference,"Different perturbations across training seeds")
        sources[str(seed)]=dict(path=str(out),verification=t.checksum(out/"verification.json"))
        records.extend(scores)
    summary,pairs=aggregate(records)
    for name,data in [("per_seed",records),("summary",summary),("paired",pairs)]:
        t.write_rows(root/(name+".csv"),data)
    plot(root,records)
    t.write_json(root/"stability.json",dict(status="PASS",sources=sources,arms=list(ARMS),
            conditions=len(reference),engine=t.REV,test_used=False,script=t.checksum(Path(__file__)),
            files={n:t.checksum(root/n) for n in ("per_seed.csv","summary.csv","paired.csv","stability.png","stability.pdf")}))
    print("PASS",root)


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve())
