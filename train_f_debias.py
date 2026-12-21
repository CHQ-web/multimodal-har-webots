"""Paired F ablation. Keep the reference backbone and the archived F mask generator."""
import argparse
import csv
import hashlib
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
from train_fusion_v2 import (TrainingStep, tensor_data, validation, criterion_for, setup_run,
                             MODELS, write_rows, load_fusion, CLASSES)
from train_fusion_ef import POLICY, SOURCES, temporal_masks
from evaluate_xrf_sitting import RESULTS, HERE, REV, OST, engine, read, checked, checksum, write_json, require

ARCHIVE = RESULTS / "fusion_ef_v2/20261218_144214_988807"
OUTPUT = RESULTS / "fusion_f_debias"
ARMS = ("F0", "F1", "F2", "F3")
SWAP = [0,2,1,4,3,6,5,8,7,10,9,12,11,14,13,16,15]


def rows(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def digest(tensor):
    return hashlib.sha256(tensor.cpu().numpy().tobytes()).hexdigest()


def features(m,arm):
    require(arm in ARMS,"Unknown arm")
    v=m.clone()
    if arm in ("F1","F3"):
        v[...,2:4]=0
    return v


def reflect(x,m):
    # Reflect every time step of a window together, including confidence and visibility.
    z=x[:,:,SWAP].clone()
    z[...,0].neg_()
    v=m.clone()
    v[...,0].neg_()
    return z,v


def inputs(x,m,drop,flip):
    # Mask anatomical joints before reflecting their labels. Never mutate the source.
    z=x.masked_fill(drop[...,None],0)
    b=m.clone()
    if flip is not None:
        reflected,velocity=reflect(z,b)
        z=torch.where(flip[:,None,None,None],reflected,z)
        b=torch.where(flip[:,None,None],velocity,b)
    return z,b


def train(out,tag,cfg,data,archive_masks):
    folder=out/tag
    folder.mkdir()
    setup_run(cfg)
    torch.cuda.reset_peak_memory_stats()
    x,m,y=tensor_data(data["train"])
    m=features(m,tag)
    vx,vm,vy=tensor_data(data["validation"])
    val=(vx,features(vm,tag),vy)
    criterion,_=criterion_for(data["train"]["y"],torch.device("cuda"))
    net=MODELS["reference"]().cuda()
    buf=(torch.empty_like(x),torch.empty_like(m),y)
    step=TrainingStep(net,buf,criterion,cfg)
    visible=torch.from_numpy(data["train"]["X"][...,3])>.5
    loader=torch.utils.data.DataLoader(range(len(y)),batch_size=len(y),shuffle=True,
                     generator=torch.Generator().manual_seed(cfg["seed"]))
    hist=[]; masks=[]; best=(-1.,float("-inf")); selected=0
    start=time.perf_counter()
    for epoch in range(1,cfg["epochs"]+1):
        order=list(loader)[0]
        drop,details=temporal_masks(order,visible,cfg,epoch,"F")
        values=dict(epoch=epoch,visible=int(visible.sum()),dropped=int(drop.sum()),
                    order_sha256=digest(order),mask_sha256=digest(drop),**details)
        if epoch<=len(archive_masks):
            require(all(str(v)==archive_masks[epoch-1][k] for k,v in values.items()),"Archive mismatch")
        flip=None
        if tag in ("F2","F3"):
            gen=torch.Generator().manual_seed(4000000+cfg["seed"]+epoch)
            flip=torch.rand(len(y),generator=gen)<.5
        a,b=inputs(x,m,drop.cuda(),None if flip is None else flip.cuda())
        buf[0].copy_(a); buf[1].copy_(b)
        require(int(torch.count_nonzero(buf[0][...,3]))==values["visible"]-values["dropped"],"Visibility")
        masks.append(dict(**values,flipped=0 if flip is None else int(flip.sum()),
                          flip_sha256="" if flip is None else digest(flip)))
        loss=step.epoch(order.cuda())
        valid,score=validation(net,val,criterion,cfg["batch_size"])
        key=score["macro_f1"],-valid
        hist.append(dict(epoch=epoch,train_loss=loss,validation_loss=valid,
                         validation_accuracy=score["accuracy"],validation_macro_f1=key[0]))
        if key>best or epoch==10:
            payload=dict(model="reference",arm=tag,state_dict=net.state_dict(),epoch=epoch,
                         windows_sha256=cfg["windows_sha256"],classes=list(CLASSES))
            if epoch==10:
                torch.save(payload,folder/"epoch10.pth")
            if key>best:
                best=key; selected=epoch; best_score=score
                torch.save(payload,folder/"best.tmp")
                (folder/"best.tmp").replace(folder/"best.pth")
        write_rows(folder/"training_masks.csv",masks)
        write_rows(folder/"history.csv",hist)
        with (out/"progress.log").open("a",encoding="utf8") as f:
            print(f"{tag} epoch {epoch} macro_f1={key[0]:.5f} best={selected} elapsed={time.perf_counter()-start:.1f}s",file=f)
        if epoch-selected>=cfg["patience"]:
            break
    write_json(folder/"metrics.json",dict(best_epoch=selected,validation=best_score,
                training_seconds=time.perf_counter()-start,epochs_run=len(hist),test_used=False,
                optimizer_steps=step.steps,peak_mib=torch.cuda.max_memory_allocated()/2**20,
                checkpoint_sha256=checksum(folder/"best.pth"),epoch10_sha=checksum(folder/"epoch10.pth")))


def worker(out):
    cfg=read(out/"config.json")
    require(cfg["code"]=={f:checksum(HERE/f) for f in (*SOURCES,"train_f_debias.py")} and
            not cfg["test_used"] and cfg["temporal"]==POLICY and cfg["arms"]==list(ARMS),"Training lock")
    checked(Path(cfg["data"])/"windows.json",cfg["windows_sha256"])
    data=load_fusion(cfg["data"])
    torch.set_num_threads(1)
    receipt=read(ARCHIVE/"receipt.json")
    def original(name):
        return checked(ARCHIVE/"F"/name,receipt[str(Path("F")/name)])
    archive_masks=rows(original("training_masks.csv")) if cfg["seed"]==2026 else []
    with torch.cuda.stream(torch.cuda.Stream()):
        for tag in ARMS:
            if tag=="F0" and cfg["seed"]==2026:
                meta=read(original("metrics.json"))
                require(meta["best_epoch"]==10 and not meta["test_used"],"Frozen F0")
                checked(original("best.pth"),meta["checkpoint_sha256"])
                with (out/"progress.log").open("a",encoding="utf8") as f:
                    print("F0 archived F, best epoch 10",file=f)
                continue
            train(out,tag,cfg,data,archive_masks)
    write_json(out/"receipt.json",{str(p.relative_to(out)):checksum(p)
              for p in out.rglob("*") if p.is_file()})


def launch(seed):
    engine(OST.resolve())
    from open_scientisttwo.runner import execute
    cfg=read(checked(ARCHIVE/"config.json",read(ARCHIVE/"receipt.json")["config.json"]))
    require(cfg["engine"]==REV and cfg["gpu"]==torch.cuda.get_device_name()
            and cfg["torch"]==str(torch.__version__) and not cfg["test_used"],"Environment")
    require(cfg["code"]=={f:checksum(HERE/f) for f in SOURCES},"Training source mismatch")
    cfg["code"]["train_f_debias.py"]=checksum(Path(__file__))
    cfg.update(seed=seed,arms=list(ARMS),archive=str(ARCHIVE),mirror_probability=.5,
               frozen_F0=seed==2026,secondary_epoch=10)
    out=OUTPUT/datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    write_json(out/"config.json",cfg)
    print(out,flush=True)
    execute([sys.executable,"-B","-u",str(HERE/"train_f_debias.py"),"--worker",str(out)],HERE,timeout=14400)
    print("Training done",out,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,default=2026)
    p.add_argument("--worker",type=Path,help=argparse.SUPPRESS)
    args=p.parse_args()
    if args.worker:
        worker(args.worker)
    else:
        launch(args.seed)
