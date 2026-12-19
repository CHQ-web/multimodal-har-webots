"""Independent Open-ScientistTwo replays of the selected 15 models on continuous action changes."""
import argparse
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import shutil

from real_data import BASE, CLASSES, checksum, table, write_json
from replay_ost_safer import engine, HERE, OST, REV
from safer_quality import read,require
from train_fusion_j_seeds import SEEDS,MODELS
from transition_data_v2 import build
from transition_metrics import paired,trace_rows,summarize

TRAINED = BASE/"results/fusion_j_seeds_v2/20261218_223658_492330/evaluation_20261218_224637_489277"


def snapshot(dst,events):
    proof = read(TRAINED/"verification.json")
    require(proof["status"]=="PASS" and proof["passes"]==2 and proof["engine"]==REV
            and not proof["test_used"],"Unverified weights")
    src = TRAINED/"snapshot"
    dst.mkdir()
    for name,h in proof["snapshot"].items():
        require(checksum(src/name)==h,"Changed seed snapshot "+name)
        if name not in ("eval.py","config.json","protocol.py","outages.py"):
            shutil.copyfile(src/name,dst/name)
    shutil.copyfile(HERE/"ost_fusion_j/transition_eval.py",dst/"eval.py")
    shutil.copyfile(HERE/"transition_metrics.py",dst/"transition_metrics.py")
    spec = read(src/"task_spec.json")
    write_json(dst/"task_spec.json",dict(spec,title="Delay from carried joints on annotated changes",
               primary_metric="J2_delay_ms",higher_is_better=False))
    models = read(src/"config.json")
    require([(m["training_seed"],m["group"]) for m in models]==[(s,a) for s in SEEDS for a in MODELS]
            and len({m["weight_sha"] for m in models})==1,"Wrong seed cohort")
    x = dst.parent/"inputs.npz"
    y = dst.parent/"events.json"
    cfg = dict(models=models,count=len(events),classes=list(CLASSES),input=str(x),input_sha=checksum(x),
               events=str(y),events_sha=checksum(y),test_used=False)
    write_json(dst/"config.json",cfg)
    return cfg


def summarize_all(pairs):
    groups = defaultdict(list)
    for r in pairs:
        label = r["kind"]
        for key,val in (("all","all"),("domain",r["domain"]),("action",r["action"]),
                        ("seed",r["seed"]),("subject",r["subject"]),("source",r["source"]),
                        ("duration",r["frames"]),("condition",r["source"]+str(r["frames"]))):
            groups[label,r["model"],key,str(val)].append(r)
        if label=="switch":
            direct = r["bridge"]=="direct"
            groups[label,r["model"],"type","direct" if direct else "bridge"].append(r)
            if not r["pre_new"]:
                groups[label,r["model"],"sensitivity","not_already_target"].append(r)
            if direct and r["pre_old"]:
                groups[label,r["model"],"sensitivity","direct_pre_old"].append(r)
    return [dict(kind=k,model=m,group=g,level=v,**summarize(data))
            for (k,m,g,v),data in sorted(groups.items())]


def run(folder):
    audits = engine(OST.resolve())
    out = folder/("run_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir()
    print("Output",out,flush=True)
    events = build(folder,out)
    print("Switch events",sum(e["kind"]=="switch" for e in events),"of",len(events),flush=True)
    dst = out/"snapshot"
    cfg = snapshot(dst,events)
    lock = audits.hashes(dst)
    hashes = {p.name:checksum(p) for p in dst.iterdir()}
    write_json(out/"design.json",dict(test_used=False,source_receipt=checksum(folder/"receipt.json"),
        models_receipt=checksum(TRAINED/"verification.json"),models=str(TRAINED),
        frame_ms=40,target_ticks=32,return_ticks=24,confirmation=3,placement="center",
        intervention="keep gate signals fixed, reset carried joints at injected loss vs hold",
        primary="event-weighted capped delay difference in ms, hold minus cut",
        code={p:checksum(HERE/p) for p in ("transition_data_v2.py","transition_metrics.py",
                            "evaluate_transition_v2.py","ost_fusion_j/transition_eval.py")}))
    for i in range(2):
        print("Validation pass",i+1,flush=True)
        result = audits.evaluate(dst,mode="full",split="validation",timeout=1800)
        audits.protect(dst,lock)
        require(hashes=={p.name:checksum(p) for p in dst.iterdir()},"Modified snapshot")
        if i==1:
            require(result==read(out/"predictions.json"),"Mismatch on full replay")
            break
        write_json(out/"predictions.json",result)
        data = trace_rows(result,events,cfg["models"])
        pairs = list(paired(data))
        require(len(data)==len(events)*7*15*3 and len(pairs)==len(events)*6*15
                and len(data)*33==result["emitted_predictions"],"Wrong pair counts")
        summaries = summarize_all(pairs)
        for r in summaries:
            if r["kind"]=="switch" and r["group"]=="all":
                require(r["delta_grid_ms"]==result["effects"][r["model"]]["delta_grid_ms"],"Wrong endpoint")
                print(r["model"],"hold - cut",r["delta_grid_ms"],r["delta_recheck_ms"],flush=True)
        for name,rows in [("traces",list(data.values())),("paired",pairs),("summary",summaries)]:
            table(out/(name+".csv"),rows,list(rows[0]))
        write_json(out/"summary.json",summaries)
    write_json(out/"verification.json",dict(status="PASS",passes=2,engine=REV,test_used=False,
                snapshot=hashes,paired=len(pairs),predictions=result["emitted_predictions"],
                files={f.name:checksum(f) for f in out.iterdir() if f.is_file()}))
    print("Verified",out)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("extraction",type=Path)
    run(p.parse_args().extraction.resolve())
