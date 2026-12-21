"""Independent post-hoc sustained confirmation and relapse audit."""
import csv
import json
import hashlib
from pathlib import Path
from statistics import mean
import sys


def audit(folder):
    receipt=json.loads((folder/"verification.json").read_text(encoding="utf8"))
    for name,digest in receipt["files"].items():
        if hashlib.sha256((folder/name).read_bytes()).hexdigest()!=digest:
            raise ValueError(name)
    with (folder/"traces.csv").open(encoding="utf-8-sig",newline="") as f:
        rows=[r for r in csv.DictReader(f) if r["action"]=="Sitting->Standing"]
    for arm in receipt["arms"]:
        for source in ("clean","pose","both","gap"):
            group=[r for r in rows if r["arm"]==arm and
                   (r["source"]==source or (source=="gap" and r["source"]!="clean"))]
            relapse=[]
            stable=[]
            for r in group:
                q=r["trace"][1:]
                first=q.find("111")
                j=int(r["n"])//2
                if int(r["delay"])!=40*(first+2 if first>=0 else 32) or int(r["walk"])!=(q[j]=="0"):
                    raise ValueError("Trace mismatch")
                relapse.append(first>=0 and "0" in q[first+3:])
                stable.append(40*min(32,len(q.rstrip("1"))+2))
            print(arm,source,dict(n=len(group),first_walk=sum(int(r["walk"]) for r in group),
                  premature=sum(int(r["pre_stand"]) for r in group),relapse=sum(relapse),
                  sustained_ms=mean(stable),sustained_n=sum(t<1280 for t in stable)))


if __name__=="__main__":
    audit(Path(sys.argv[1]))
