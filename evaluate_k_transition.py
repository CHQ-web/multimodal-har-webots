"""Replay five K training seeds on the pinned validation boundary cohort."""
import shutil
from datetime import datetime
from pathlib import Path
from repeat_k import t,SEEDS,ARMS
from transition_metrics import trace_rows,paired
from evaluate_transition_v2 import summarize_all

K=t.RESULTS/"fusion_k_stability/run_20261221_231722"
T=t.RESULTS/"transitions_v2/20261218_225407_135844/run_20261218_230543_479205"


def prepare(dst):
    proof=t.read(T/"verification.json")
    k=t.read(K/"verification.json")
    for p in (proof,k):
        t.require(p["status"]=="PASS" and p["engine"]==t.REV and not p["test_used"],"Missing receipt")
    for name in ("data.py","baseline_model.py","masked_gcn_tcn.py","history_model.py","gate_model.py","model.py","eval.py"):
        shutil.copyfile(t.checked(T/"snapshot"/name,proof["snapshot"][name]),dst/("shared.py" if name=="eval.py" else name))
    t.checked(t.HERE/"transition_metrics.py",proof["snapshot"]["transition_metrics.py"])
    shutil.copyfile(t.HERE/"ost_k_transition/eval.py",dst/"eval.py")
    models=[]
    for s in SEEDS:
        rec=k["sources"][str(s)]
        folder=Path(rec["folder"])
        v=t.read(t.checked(folder/"verification.json",rec["proof"]))
        t.require(v["seed"]==s and v["status"]=="PASS" and not v["test_used"],"Wrong seed")
        meta=t.read(t.checked(folder/"receipt.json",v["files"]["receipt.json"]))
        src=t.read(t.checked(folder/"snapshot/config.json",meta["files"]["config.json"]))
        for a in ARMS:
            model=src["models"][a]
            t.require(model["arm"]=={"K0":"F0","K1":"F2","K3":"F3"}[a],"Wrong F")
            models.append(dict(model,training_seed=s,group=a))
    cfg=dict(input=str(T/"inputs.npz"),sha=proof["files"]["inputs.npz"],models=models)
    t.write_json(dst/"config.json",cfg)
    t.write_json(dst/"task_spec.json",dict(title="K transitions",primary_metric="events",eval_timeout=1800))
    events=t.read(t.checked(T/"events.json",proof["files"]["events.json"]))
    old=t.read(t.checked(T/"predictions.json",proof["files"]["predictions.json"]))
    t.require(len(events)==82 and sum(e["action"]=="Sitting->Standing" for e in events)==6,"Wrong events")
    return events,models,old


def run():
    audits=t.engine(t.OST.resolve())
    out=t.RESULTS/"k_transition"/datetime.now().strftime("run_%Y%m%d_%H%M%S")
    print(out,flush=True)
    dst=out/"snapshot"
    dst.mkdir(parents=True)
    events,models,old=prepare(dst)
    t.write_json(out/"events.json",events)
    lock=audits.hashes(dst)
    files={p.name:t.checksum(p) for p in dst.iterdir()}
    for i in (1,2):
        print("Validation pass",i,flush=True)
        r=audits.evaluate(dst,mode="full",split="validation",timeout=1800)
        audits.protect(dst,lock)
        for name,h in files.items():
            t.checked(dst/name,h)
        if i==1:
            for a,b in zip(r["conditions"],old["conditions"],strict=True):
                t.require(a["input_sha"]==b["input_sha"] and a["labels"][0]==b["labels"][2],"J3 replay mismatch")
            t.write_json(out/"predictions.json",r)
        else:
            t.require(r==t.read(out/"predictions.json"),"Pass mismatch")
    data=trace_rows(r,events,models)
    pairs=list(paired(data))
    t.require(len(pairs)==7380 and len(data)==25830,"Pair count")
    for name,items in [("traces",list(data.values())),("paired",pairs),("summary",summarize_all(pairs))]:
        t.write_rows(out/(name+".csv"),items)
    t.write_json(out/"verification.json",dict(status="PASS",passes=2,test_used=False,engine=t.REV,
        script=t.checksum(Path(__file__)),snapshot=files,files={p.name:t.checksum(p) for p in out.iterdir() if p.is_file()}))
    print("PASS",out)


if __name__=="__main__":
    run()
