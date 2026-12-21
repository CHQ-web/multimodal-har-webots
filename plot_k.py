"""Plot K versus its matching F parent on paired external and validation scenarios."""
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from train_k import t,MAP


def plot(out):
    proof=t.read(out/"verification.json")
    t.require(proof["status"]=="PASS" and not proof["test_used"],"Unverified")
    data=t.rows(t.checked(out/"overview.csv",proof["files"]["overview.csv"]))
    fields=[("clean","Original"),("skeleton18","18 outages"),("pose_tail16","Tail 16"),("both_tail16","Both tail 16")]
    fig,axes=plt.subplots(2,4,figsize=(13,6.3))
    fig.subplots_adjust(left=.10,right=.98,top=.75,bottom=.18,wspace=.38,hspace=.70)
    fig.text(.04,.92,"What changes when J3 is added to each backbone?",weight="bold",fontsize=17,color="#163343")
    fig.text(.04,.855,"Top   XRF55 tracked boxes, Sitting recall (%)      /      Bottom   SAFER + UP-Fall, three-class Macro-F1 (%)",fontsize=11)
    for i,(domain,metric) in enumerate([("Tracked","sit_recall"),("Combined","macro_f1")]):
        rows={r["arm"]:r for r in data if r["domain"]==domain and r["measure"]==metric}
        for ax,(field,title) in zip(axes[i],fields):
            ax.set_title(title,weight="bold",fontsize=11)
            for j,(k,f) in enumerate(MAP.items()):
                a,b=[float(rows[name][field])*100 for name in (f,k)]
                ax.plot([a,b],[j,j],color="#adbac2",lw=2,zorder=1)
                ax.scatter(a,j,color="#cd743c",s=35,label="F" if not j else None)
                ax.scatter(b,j,color="#007973",s=45,marker="D",label="K" if not j else None)
                ax.text(1.04,j,f"{b-a:+.1f}",transform=ax.get_yaxis_transform(),ha="left",va="center",fontsize=9)
            ax.set_xlim(-3,103)
            ax.set_ylim(3.6,-.6)
            ax.set_xticks([0,50,100])
            ax.set_yticks(range(4),[f"{v} / {k}" for k,v in MAP.items()] if ax is axes[i,0] else [])
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0)
            ax.set_axisbelow(True)
            ax.grid(axis="x",color="#dce5e6")
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper right",ncol=2,frameon=False)
    fig.text(.04,.081,"Numbers show K minus F in percentage points. Tail 16 removes the skeleton. Both tail 16 also removes motion features.",fontsize=10)
    fig.text(.04,.038,"A high single-class recall can coincide with frequent Standing errors. Seed 2026, development data only.",fontsize=10)
    for ext in ("png","pdf"):
        fig.savefig(out/("K_comparison."+ext),dpi=140,bbox_inches="tight")


if __name__=="__main__":
    plot(Path(sys.argv[1]))
