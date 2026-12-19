"""Offline Open-ScientistTwo replay plus export of verified UP-Fall subject candidates."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
import shutil
import numpy as np

from ost_upfall.data import inputs
from ost_upfall.eval import signature
from ost_upfall.model import evaluate_clip
from prepare_upfall_qa import CACHE, HERE, check
from upfall_pose import ROOT,read,checksum,write_json
from real_data import table
from replay_ost_safer import OST, REV, engine


def run(out,ost):
    audits=engine(ost.resolve())
    cfg=read(CACHE/"inputs.json")
    check(cfg["packer"]==checksum(HERE/"prepare_upfall_qa.py"),"Stale cache")
    out.mkdir(parents=True)
    print("Output",out,flush=True)
    claims=[]
    lines=["# UP-Fall candidate pose coverage","", "| Experiment | Coverage |","| --- | ---: |"]
    scores={}
    by_clip=[]
    groups=defaultdict(Counter)
    for split,partition,stride in [("train","train",8),("validation","val",16)]:
        dst=out/"snapshots"/split
        dst.mkdir(parents=True)
        for name in ("data.py","eval.py","task_spec.json","model.py"):
            shutil.copyfile(HERE/"ost_upfall"/name,dst/name)
        write_json(dst/"config.json",dict(cfg,items=[r for r in cfg["items"] if r["split"]==partition]))
        hashes={p.name:checksum(p) for p in dst.iterdir()}
        guard=audits.hashes(dst)
        result=audits.evaluate(dst,mode="full",split=split)
        audits.protect(dst,guard)
        scores[split]=result["totals"]
        write_json(out/(split+".json"),result)
        value=result["target_pose_coverage"]
        claims.append(dict(snapshot="snapshots/"+split,label=split,files=hashes,model_sha256=hashes["model.py"],
                           mode="full",split=split,extra=False,metric="target_pose_coverage",value=value))
        lines.append(f"| {split} | {value:.9f} |")
        print(split,scores[split]["target_good"],"accepted windows",scores[split]["accepted"],flush=True)
    write_json(out/"claims.json",claims)
    (out/"report.md").write_text("\n".join(lines)+"\n",encoding="ascii")
    count=audits.verify_claims(out,out/"claims.json",out/"report.md")
    check(count==2,"Missing replay")
    for split,stride in (("train",8),("validation",16)):
        totals=Counter()
        dst=out/"filtered"/split
        dst.mkdir(parents=True)
        expected=read(out/(split+".json"))["signatures"]
        for r,data in inputs(out/"snapshots"/split,split):
            stats,arrays=evaluate_clip(data,r["camera"],int(r["expected_frames"]),stride)
            name=r["clip"]
            check(signature(arrays)==expected[name],name)
            totals.update(stats)
            path=dst/(name+".npz")
            np.savez(path,**arrays)
            with np.load(path,allow_pickle=False) as saved:
                check(signature(dict(saved))==expected[name],"Export mismatch")
            by_clip.append(dict(split=split,clip=name,subject=r["subject"],camera=r["camera"],
                                label=r["label"],sha256=checksum(path),**stats))
            for key in [(split,r["label"],r["camera"]),(split,r["label"],"both")]:
                groups[key].update(stats)
        check(dict(totals)==scores[split],"Export totals")
    table(out/"clips.csv",by_clip,list(by_clip[0]))
    groups=[dict(split=s,label=l,camera=c,**v) for (s,l,c),v in sorted(groups.items())]
    table(out/"groups.csv",groups,list(groups[0]))
    write_json(out/"verification.json",dict(status="PASS",engine=REV,test_used=False,
               verified_claims=count,verified_exports=len(by_clip),
               files={p.name:checksum(p) for p in out.iterdir() if p.is_file()}))
    print("PASS",len(by_clip),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT/"processed/upfall_identity_v1")
    parser.add_argument("--ost",type=Path,default=OST)
    args=parser.parse_args()
    run(args.output.resolve()/datetime.now().strftime("%Y%m%d_%H%M%S_%f"),args.ost)
