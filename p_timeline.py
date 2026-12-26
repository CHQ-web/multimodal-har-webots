"""Local review: display all four action traces at real frame indices."""
import json
import sys
from pathlib import Path
import numpy as np
from continuous_timeline import PAGE
from p_continuity import ARMS
from continuous_safer import t


def build(root):
    proof=t.read(root/"verification.json")
    t.require(proof["status"]=="PASS" and list(ARMS)==proof["arms"],"Wrong run")
    def file(name):
        return t.checked(root/name,proof["files"][name])
    events=t.rows(file("events.csv"))
    data=[]
    counts=[]
    def encode(a):
        return "".join("-" if x<0 else str(int(x)) for x in a)
    for j in range(1,5):
        with np.load(file(f"video{j}.npz")) as a:
            y=a["y"]
            p=a["pred"]
            sel=(p[3,0]>=0)&(p[0,0]<0)&(y>=0)
            counts.append(dict(video=j,added=int(sel.sum()),correct=float((p[3,:,sel]==y[sel,None]).sum()/len(proof["seeds"]))))
            data.append(dict(y=encode(y),seeds=proof["seeds"],
                pred=[[encode(line) for line in seed] for seed in p.transpose(1,0,2)],
                reason=encode(np.where(p[3,0]>=0,-1,np.where(a["count"]>1,1,np.where(a["count"]==0,0,2)))),
                rises=sorted({int(e["start"]) for e in events if int(e["video"])==j and e["old"]=="2" and e["target"]=="1"})))
    t.write_rows(root/"additional.csv",counts)
    page=PAGE.replace("__DATA__",json.dumps(data)).replace("__ARMS__",json.dumps(ARMS))
    page=page.replace('height="560"','height="660"').replace("1100,280","1100,330")
    page=page.replace("j==4","j==5").replace("i==4","i==5").replace("x,267","x,310")
    page=page.replace("缺口","P4缺口").replace("连续推理 ·","P1–P4 ·")
    (root/"timeline.html").write_text(page,encoding="utf8")


if __name__=="__main__":
    build(Path(sys.argv[1]))
