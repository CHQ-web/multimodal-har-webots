"""Replay the archived F mask draws, without an optimizer or any test data."""
import csv
import hashlib
from pathlib import Path
import numpy as np
import torch
from evaluate_xrf_sitting import RESULTS,BASE,HERE,read,require,checked,checksum,write_json,table
from train_fusion_ef import temporal_masks, POLICY

EF=RESULTS/"fusion_ef_v2/20261218_144214_988807"
ROOT=BASE/"processed/xrf_f_diagnosis_v1"


def run():
    torch.set_num_threads(1)
    receipt=read(EF/"receipt.json")
    cfg=read(checked(EF/"config.json",receipt["config.json"]))
    require(cfg["temporal"]==POLICY and not cfg["test_used"] and cfg["seed"]==2026,"Protocol")
    for name in ["train_fusion_ef.py","train_fusion_v2.py"]:
        checked(HERE/name,cfg["code"][name])
    path=Path(cfg["data"])
    meta=read(checked(path/"windows.json",cfg["windows_sha256"]))
    arch=checked(EF/"F/training_masks.csv",receipt[str(Path("F/training_masks.csv"))])
    with arch.open(encoding="utf-8-sig") as stream:
        original=list(csv.DictReader(stream))
    with np.load(checked(path/"train.npz",meta["splits"]["train"]["sha256"]),allow_pickle=False) as d:
        visible=torch.from_numpy(d["X"][...,3])>.5
        y,domain=d["y"],d["domain"]
    n=len(y)
    require(n==40003 and len(original)==25,"Unexpected cohort")
    order_loader=torch.utils.data.DataLoader(range(n),batch_size=n,shuffle=True,
                       generator=torch.Generator().manual_seed(cfg["seed"]))
    groups={"all":np.ones(n,bool)}
    for src in ["SAFER","UP-Fall"]:
        for i,name in enumerate(meta["classes"]):
            groups[src+"_"+name]=(domain==src)&(y==i)
    counts=visible.numpy().sum((1,2))
    rows=[]
    for epoch,row in enumerate(original,1):
        order=list(order_loader)[0]
        drop,info=temporal_masks(order,visible,cfg,epoch,"F")
        for key,v in dict(info,epoch=epoch,order_sha256=hashlib.sha256(order.numpy()).hexdigest(),
                          mask_sha256=hashlib.sha256(drop.numpy()).hexdigest(),
                          dropped=int(drop.numpy().sum()),visible=int(counts.sum())).items():
            require(str(v)==row[key],f"Mask mismatch {key} {epoch}")
        lost=drop.numpy().sum((1,2))
        none=np.logical_and(visible.numpy(),~drop.numpy()).sum(2)==0
        for name,ix in groups.items():
            rows.append(dict(epoch=epoch,scope=name,n=int(ix.sum()),visible=int(counts[ix].sum()),
                         dropped=int(lost[ix].sum()),empty_last=int(none[ix,-1].sum()),
                         empty_steps=int(none[ix].sum())))
    ROOT.mkdir(exist_ok=True,parents=True)
    table(ROOT/"mask_replay.csv",rows,list(rows[0]))
    summary={}
    for stop in (10,25):
        block=original[:stop]
        v=sum(int(r["visible"]) for r in block)
        details={}
        for name in groups:
            records=[r for r in rows if r["scope"]==name and r["epoch"]<=stop]
            details[name]=dict(drop_pct=100*sum(r["dropped"] for r in records)/sum(r["visible"] for r in records),
                    empty_last_pct=100*sum(r["empty_last"] for r in records)/sum(r["n"] for r in records))
        summary[str(stop)]=dict(block_pct=100*sum(int(r["block_joints"]) for r in block)/v,
             block_window_pct=100*sum(int(r["block_windows"]) for r in block)/(n*stop),groups=details)
    write_json(ROOT/"training_audit.json",dict(matched_epochs=len(original),windows_sha=cfg["windows_sha256"],
        original_sha=checksum(arch),script=checksum(Path(__file__)),replay_sha=checksum(ROOT/"mask_replay.csv"),
        summary=summary))
    print("Verified all 25 masks",summary["10"])

if __name__=="__main__":
    run()
