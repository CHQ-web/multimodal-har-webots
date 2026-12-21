"""Matched, frozen A/F/I/J3 diagnostics on the previous XRF55 Sitting cohort."""
from datetime import datetime
from pathlib import Path
import numpy as np
from evaluate_xrf_sitting import (A,J,RESULTS,OST,REV,CLASSES,SOURCE_SHA,engine,cohort,prepare,
                                  checked,checksum,read,require,write_json,table,protect)
from report_xrf_sitting import rates

PRIOR = RESULTS/"xrf_sitting_generalization/run_20261221_132048_721591"
KEYS = (A,"F_2026","I_2026",J)
ARMS = ("A","F","I","J3")


def setup(dst,d):
    proof=read(PRIOR/"verification.json")
    require(proof["status"]=="PASS" and proof["engine"]==REV and not proof["test_used"],"Previous audit")
    for f,h in proof["sha"].items():
        checked(PRIOR/f,h)
    old=read(PRIOR/"pass1.json")
    cfg=prepare(dst,d)
    a,j=cfg["models"][A],cfg["models"][J]
    require(cfg["feature_sha"]==old["input_sha"] and j["backbone"]=="F" and
            j["epoch"]==10 and j["gate_epoch"]==3 and j["selected"]==6, "Not the frozen comparison")
    f={k:j[k] for k in ("epoch","device","windows","weights","weight_sha","training_seed")}
    i=dict(f,backbone="F",gate=j["gate"],gate_sha=j["gate_sha"],gate_epoch=j["gate_epoch"])
    cfg.update(models=dict(zip(KEYS,[a,dict(f,group="F"),dict(i,group="I"),j])),primary=list(KEYS))
    write_json(dst/"config.json",cfg)
    return cfg,old


def run():
    audits=engine(OST.resolve())
    d=cohort()
    out=RESULTS/"xrf_sitting_afij"/datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    dst=out/"snapshot"
    dst.mkdir(parents=True)
    print(out,flush=True)
    cfg,old=setup(dst,d)
    protect(cfg)
    lock=audits.hashes(dst)
    def snapshot():
        return {p.name:checksum(p) for p in dst.iterdir() if p.is_file()}
    hashes=snapshot()
    write_json(out/"plan.json",dict(arms=ARMS,order=KEYS,engine=REV,seed=2026,
        split="external development",training=False,test_used=False,windows=112,subjects=18,
        input_sha=cfg["feature_sha"],source_sha=SOURCE_SHA,snapshot=hashes,prior=checksum(PRIOR/"pass1.json")))
    for n in (1,2):
        print("Open-ScientistTwo full validation",n,flush=True)
        r=audits.evaluate(dst,mode="full",split="validation")
        audits.protect(dst,lock)
        protect(cfg)
        require(snapshot()==hashes and r["input_sha"]==old["input_sha"] and list(r["outputs"])==list(KEYS),
                "Changed targets or inputs")
        for key,v in r["outputs"].items():
            z=np.asarray(v["logits"])
            require(z.shape==(112,3) and np.isfinite(z).all() and z.argmax(1).tolist()==v["pred"],"Scores")
            if key in (A,J):
                require(v==old["outputs"][key],"Previous predictions or logits changed")
            print(key,np.bincount(v["pred"],minlength=3).tolist(),flush=True)
        write_json(out/f"pass{n}.json",r)
    require(r==read(out/"pass1.json"),"Two passes differ")
    proof=dict(status="PASS",passes=2,engine=REV,prior_logits_match=[A,J],test_used=False,
               gpu=r["gpu"],torch=r["torch"],script=checksum(Path(__file__)),
               sha={f:checksum(out/f) for f in ("plan.json","pass1.json","pass2.json")})
    write_json(out/"verification.json",proof)
    print("PASS",out)


if __name__=="__main__":
    run()
