"""Check repeatability, summarize matched outcomes and plot diagnostic effects."""
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from audit_three_way import verified
from diagnose_semantic_walk import t, rows


def plot(out,cases,summary,detail):
    panel = [("sway","Torso"),("hip_sway","Hip"),("joints","Joints"),("boxes","Box"),
             ("camera","Camera"),("camera_boxes","Cam + box"),("combined","All three")]
    fig = plt.figure(figsize=(12.2,7.4),facecolor="white")
    ink,teal,muted = "#132f44","#086b66","#4e667b"
    fig.text(.05,.92,"Standing errors under controlled input changes",color=ink,weight="bold",fontsize=20)
    fig.text(.05,.87,"Semantic2D   /   Floors 4 and 8   /   Five frozen visual seeds   /   121 development windows",color=muted,fontsize=11)
    fig.text(.05,.783,"How many walking predictions changed to standing?",fontsize=12,weight="bold",color=ink)
    fig.text(.665,.783,"Effect on walking recall",fontsize=12,weight="bold",color=ink)
    ax=fig.add_axes([.137,.259,.457,.425])
    grid=np.array([[int(detail[c["window"],k]["fixed"]) for k,_ in panel] for c in cases])
    from matplotlib.colors import LinearSegmentedColormap
    ax.imshow(grid,cmap=LinearSegmentedColormap.from_list("green",["#f0f4f6","#97d9c9",teal]),vmin=0,vmax=5,aspect="auto")
    ax.set_xticks(range(len(panel)),[n for k,n in panel])
    ax.set_yticks(range(6),[r["case"].split("_")[0]+"   ID "+r["case"].split("_")[1] for r in cases])
    ax.tick_params(length=0,labelsize=9,pad=7,labelcolor=ink)
    ax.spines[:].set_visible(False)
    ax.xaxis.tick_top()
    for j,c in enumerate(cases):
        for k,n in enumerate(grid[j]):
            ax.text(k,j,f"{n}/{c['errors']}",color="white" if n>=4 else ink,ha="center",va="center",fontsize=10)
    bx=fig.add_axes([.741,.25,.228,.459])
    values=[("M10","M10")]+panel
    rates=[float(summary[k]["walk_recall"])*100 for k,n in values]
    bx.barh(range(8),rates,color=["#678094", *[teal if k=="camera" else "#92b7c2" for k,n in panel]],height=.57)
    bx.set(ylim=(7.6,-.6),xlim=(0,102),xticks=[])
    bx.set_yticks(range(8),[n for k,n in values])
    bx.tick_params(length=0,labelsize=9,labelcolor=ink)
    bx.spines[:].set_visible(False)
    for j,v in enumerate(rates):
        bx.text(v+2,j,f"{v:.1f}%",color=ink,va="center",fontsize=9)
    fig.text(.05,.157,"Each denominator counts M10 errors for one window across seeds. A change to sitting is still an error.",color=ink,fontsize=10)
    fig.text(.05,.108,"Camera subtracts local background flow. All three combines camera compensation, box smoothing and joint smoothing.",color=muted,fontsize=9.5)
    fig.text(.05,.064,"These retrospective comparisons use centered filters and fixed tracking decisions. They do not measure live deployment performance.",color=muted,fontsize=9.5)
    for ext in ("png","pdf"):
        fig.savefig(out/("standing."+ext),dpi=125)
    plt.close(fig)


def audit(a,b,out):
    proof=verified(a)
    t.require(a.resolve()!=b.resolve() and verified(b)==proof,"Repeat mismatch")
    for k,h in proof["code"].items():
        t.checked(t.HERE/k,h)
    summary={r["arm"]:r for r in rows(a/"summary.csv")}
    detail={(r["window"],r["arm"]):r for r in rows(a/"by_window.csv")}
    allrows=rows(a/"standing.csv")
    cases=[r for r in allrows if r["group"]=="case"]
    frames=rows(a/"frames.csv")
    t.require(len(frames)==114 and all(sum(f["case"]==r["case"] for f in frames)==19 for r in cases),"Incomplete frames")
    medians=[]
    for key in ("torso_sway_pct","hip_ankle_sway_pct","torso_jitter_pct","box_jitter_pct",
                "base_path_m","yaw_deg","foot_net_px","bg_net_px","relative_net_px"):
        rec=dict(metric=key)
        for group in ("case","control"):
            values=[float(r[key]) for r in allrows if r["group"]==group and r[key]]
            rec[group+"_n"]=len(values)
            rec[group]=np.median(values)
        medians.append(rec)
    t.write_rows(out/"medians.csv",medians)
    with np.load(a/"predictions.npz") as d:
        pred=d["pred"]
        old=pred[0]
        y=d["y"]
        err=(old==0)&(y==1)
        for arm,p in zip(d["arms"],pred,strict=True):
            r=summary[arm]
            t.require(np.array_equal(old<0,p<0) and (int(r["recovered"]),int(r["stay_walk"]),
                      int(r["shifted_to_sit"]))==tuple(int((err&(p==k)).sum()) for k in (1,0,2)), "Count")
            for c in cases:
                i=list(d["window"]).index(c["window"])
                s=detail[c["window"],arm]
                t.require(s["m10"]=="".join(map(str,p[:,i])) and int(s["fixed"])==
                          int((err[:,i]&(p[:,i]==1)).sum()),"Per-case mismatch")
    plot(out,cases,summary,detail)
    t.write_json(out/"audit.json",dict(status="PASS",test_used=False,engine=t.REV,
        runs=[t.checksum(p/"verification.json") for p in (a,b)],code=t.checksum(Path(__file__)),
        files={p.name:t.checksum(p) for p in sorted(out.iterdir())}))


if __name__=="__main__":
    a,b=map(Path,sys.argv[1:3])
    if len(sys.argv)==4:
        audit(a,b,Path(sys.argv[3]))
    else:
        t.engine(t.OST.resolve())
        from open_scientisttwo.runner import execute
        out=a/("audit_"+b.name)
        out.mkdir()
        execute([sys.executable,"-B",str(Path(__file__).resolve()),str(a),str(b),str(out)],t.HERE,timeout=600)
        t.require((out/"audit.json").exists(),"Incomplete audit")
        print("PASS",out)
