"""Matched training-seed comparisons. Use only development evaluation receipts."""
from pathlib import Path
import sys
import numpy as np
from repeat_k import FIRST_K,ARMS,MAP,SEEDS,t,source
from report_f_stability import stats,compare

GROUPS=(*ARMS,*(MAP[k] for k in ARMS))
PAIRS=(("K3","K0"),("K3","K1"),("K1","K0"),*((k,MAP[k]) for k in ARMS))
FIELDS=("clean","random_mean","random_50","skeleton18","pose","upper","lower","pose_tail16","both_tail16")


def extract(folder,seed):
    proof=t.read(folder/"verification.json")
    t.require(proof["status"]=="PASS" and proof["seed"]==seed and proof["engine"]==t.REV
              and not proof["test_used"] and proof["conditions"]==175,"Missing proof")
    for name,h in proof["files"].items():
        t.checked(folder/name,h)
    receipt=t.read(folder/"receipt.json")
    for name,h in receipt["files"].items():
        t.checked(folder/"snapshot"/name,h)
    for name,h in t.read(t.checked(folder.parent/"receipt.json",receipt["training"])).items():
        t.checked(folder.parent/name,h)
    task=t.read(folder/"snapshot/config.json")
    cfg=t.read(folder.parent/"config.json")
    t.require(cfg["seed"]==seed and not cfg["test_used"],"Seed mismatch")
    orig=source(seed)
    prior=t.read(t.checked(orig/"inference_receipt.json",t.read(orig/"verification.json")["inference"]))
    parents=t.read(t.checked(orig/"snapshot/config.json",prior["snapshot"]["config.json"]))["models"]
    for arm in ARMS:
        model=task["models"][arm]
        parent=parents[MAP[arm]]
        t.require(all(model[k]==v for k,v in parent.items()),"Incorrect parent")
        t.checked(model["weights"],model["sha"])
        t.checked(model["adapter"],model["adapter_sha"])
    pred=t.read(folder/"inference.json")["predictions"]
    hashes={(d,k):v["inputs"] for d,conditions in pred.items() for k,v in conditions.items()}
    t.require(len(hashes)==175,"Incomplete scenarios")
    records=[]
    for r in t.rows(folder/"overview.csv"):
        a=r["arm"]
        if a not in GROUPS:
            continue
        scores={field:100*float(r[field]) for field in FIELDS}
        records.append(dict(seed=seed,arm=a,domain=r["domain"],measure=r["measure"],
                            selected=task["models"][a]["selected"] if a in ARMS else parents[a]["epoch"],
                            **scores))
    t.require(len(records)==66,"Missing domain or metric")
    return records,hashes


def aggregate(records):
    summary=[]; diffs=[]
    for d,m in sorted({(r["domain"],r["measure"]) for r in records}):
        section=[r for r in records if r["domain"]==d and r["measure"]==m]
        by={(r["arm"],r["seed"]):r for r in section}
        t.require(len(by)==len(section)==30,"Missing or duplicate training seeds")
        for field in FIELDS:
            name=dict(domain=d,measure=m,condition=field)
            v={a:np.array([by[a,s][field] for s in SEEDS]) for a in GROUPS}
            for a in GROUPS:
                summary.append(dict(**name,arm=a,**stats(v[a])))
            sign=-1 if m=="false_sit" else 1
            for a,b in PAIRS:
                diffs.append(dict(**name,arm=a,baseline=b,**compare(sign*v[a],sign*v[b])))
    return summary,diffs


def draw(root,records):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(13,8))
    fig.subplots_adjust(left=.075,right=.97,top=.79,bottom=.15,wspace=.24,hspace=.55)
    for i,(domain,m) in enumerate([("Tracked","sit_recall"),("Combined","macro_f1")]):
        for j,field in enumerate(("clean","skeleton18","random_50" if not i else "both_tail16")):
            ax=axes[i,j]
            for a,c in zip(ARMS,("#596b81","#ba500e","#007762")):
                v={r["seed"]:r[field] for r in records if (r["domain"],r["arm"],r["measure"])==(domain,a,m)}
                ax.plot(range(5),[v[s] for s in SEEDS],label=a,color=c,marker="o",lw=2)
            ax.set_xticks(range(5),SEEDS)
            ax.set_title({"clean":"Clean","skeleton18":"18 skeleton outages","random_50":"50% joint loss",
                          "both_tail16":"Both inputs lost for 16 steps"}[field],loc="left",fontsize=11,weight="bold")
            if j==0:
                ax.set_ylabel("Sitting recall (%)" if not i else "Macro-F1 (%)")
            if not i:
                ax.set_ylim(0,105)
            ax.grid(axis="y",color="#d8e2e6")
            ax.spines[["top","right"]].set_visible(False)
    fig.text(.055,.934,"K0, K1 and K3 across five paired training seeds",weight="bold",fontsize=18,color="#133448")
    fig.text(.055,.876,"Top   XRF55 with tracked boxes (112 seated windows)     /     Bottom   SAFER + UP-Fall (5,157 validation windows)",fontsize=11)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper right",bbox_to_anchor=(.97,.98),ncol=3,frameon=False)
    fig.text(.055,.05,"Each point uses a separately selected checkpoint. Lower panels use independent scales. Both inputs means skeleton and box motion.",fontsize=10)
    for ext in ("png","pdf"):
        fig.savefig(root/("k_stability."+ext),dpi=150)
    plt.close(fig)


def run(root):
    records=[]; sources={}; original=None
    for seed in SEEDS:
        if seed==2026:
            folder=FIRST_K
        else:
            matches=list((root/str(seed)).glob("eval_*/verification.json"))
            t.require(len(matches)==1,"Expected one verified evaluation")
            folder=matches[0].parent
        data,inputs=extract(folder,seed)
        if original is None:
            original=inputs
        t.require(original==inputs,"Conditions changed")
        records.extend(data)
        sources[str(seed)]=dict(folder=str(folder),proof=t.checksum(folder/"verification.json"))
    summary,diffs=aggregate(records)
    for name,data in [("per_seed",records),("summary",summary),("paired",diffs)]:
        t.write_rows(root/(name+".csv"),data)
    draw(root,records)
    t.write_json(root/"verification.json",dict(status="PASS",test_used=False,scenarios=len(original),
             sources=sources,engine=t.REV,script=t.checksum(Path(__file__)),files={n:t.checksum(root/n)
             for n in ("per_seed.csv","summary.csv","paired.csv","k_stability.png","k_stability.pdf")}))
    print("PASS",root)


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve())
