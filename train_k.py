"""Seed 2026. Fit new reliability gates, then jointly fit J3 gates and decay."""
import sys
import time
from pathlib import Path
from datetime import datetime
import torch
import train_f_debias as t
from train_fusion_j_seeds import REFERENCE,reference
from train_fusion_j import Memory, equal, ReferenceGCNTCN, corrupt
from repeat_f_debias import FIRST
from evaluate_f_debias import validate

MAP={"K0":"F0","K1":"F2","K2":"F1","K3":"F3"}


def parents():
    cfg=reference()
    _,models,_=validate(FIRST.parent)
    t.require(models["F0"]["sha"]==cfg["weight_sha"],"Different F0")
    cfg["parents"]={k:models[v] for k,v in MAP.items()}
    cfg["code"]["train_k.py"]=t.checksum(Path(__file__))
    cfg["code"]["train_f_debias.py"]=t.checksum(t.HERE/"train_f_debias.py")
    return cfg


def train(root,cfg,arrays,arm,stage):
    folder=root/arm/stage
    folder.mkdir(parents=True)
    t.setup_run(cfg)
    src=cfg["parents"][arm]
    state=torch.load(t.checked(src["weights"],src["sha"]),map_location="cpu",weights_only=True)
    t.require(state["windows_sha256"]==cfg["windows_sha256"] and state["epoch"]==src["epoch"],"Base")
    base=ReferenceGCNTCN()
    base.load_state_dict(state["state_dict"])
    gate=stage=="gate"
    if gate:
        from ost_fusion_i.model import Gated
        net=Gated(base)
        parent=src["sha"]
    else:
        gatefile=root/arm/"gate"/"best.pth"
        parent=t.checksum(gatefile)
        net=Memory(base,torch.load(gatefile,map_location="cpu",weights_only=True)["gate"],"J3")
    net.cuda()
    count=sum(p.numel() for p in net.parameters() if p.requires_grad)
    t.require(count==(418 if gate else 563),"Unfrozen backbone")
    x,m,y=t.tensor_data(arrays["train"])
    m=t.features(m,MAP[arm])
    vx,vm,vy=t.tensor_data(arrays["validation"])
    val=vx,t.features(vm,MAP[arm]),vy
    data=torch.empty_like(x),torch.empty_like(m),y
    criterion,_=t.criterion_for(arrays["train"]["y"],"cuda")
    step=t.TrainingStep(net,data,criterion,cfg)
    loader=torch.utils.data.DataLoader(range(len(y)),batch_size=len(y),shuffle=True,
                                      generator=torch.Generator().manual_seed(cfg["seed"]))
    logs=[]; masks=[]; best=(-1.,-float("inf"))
    start=time.perf_counter()
    archive=[]
    if cfg["seed"]==2026:
        old=Path(cfg["gate"]).parent if gate else REFERENCE
        archive=t.rows(old/"training_masks.csv")
    for epoch in range(1,(100 if gate else 12)+1):
        order=list(loader)[0]
        i=epoch+(0 if gate else cfg["mask_offset"])
        z,b,info=corrupt(x,m,i,cfg["seed"])
        trace=dict(epoch=epoch,order_sha256=t.digest(order),**info)
        if epoch<=len(archive):
            t.require(all(str(v)==archive[epoch-1][k] for k,v in trace.items()),"Mask mismatch")
        if arm in ("K1","K3"):
            flip=torch.rand(len(y),generator=torch.Generator().manual_seed(8000000+cfg["seed"]+i))<.5
            trace["mirror"]=t.digest(flip)
            flip=flip.cuda()
            a,v=t.reflect(z,b)
            data[0].copy_(torch.where(flip[:,None,None,None],a,z))
            data[1].copy_(torch.where(flip[:,None,None],v,b))
            del a,v
        else:
            data[0].copy_(z); data[1].copy_(b)
        del z,b
        masks.append(trace)
        loss=step.epoch(order.cuda())
        vl,s=t.validation(net,val,criterion,32)
        key=s["macro_f1"],-vl
        if key>best:
            best=key; selected=epoch; score=s
            weights=dict(gate=net.gate.state_dict()) if gate else net.adapter()
            torch.save(dict(arm=arm,epoch=epoch,parent=parent,base=src["sha"],**weights),folder/"best.pth")
        logs.append(dict(epoch=epoch,loss=loss,val_loss=vl,macro_f1=key[0]))
        t.write_rows(folder/"history.csv",logs)
        t.write_rows(folder/"masks.csv",masks)
        with (root/"progress.log").open("a") as f:
            print(arm,stage,epoch,round(key[0],6),"best",selected,"elapsed",round(time.perf_counter()-start,1),file=f)
        if gate and epoch-selected>=15:
            break
    t.require(equal(base,state["state_dict"]),"Backbone drift")
    t.write_json(folder/"metrics.json",dict(best_epoch=selected,validation=score,epochs=len(logs),trainable=count,
                sha=t.checksum(folder/"best.pth"),test_used=False))


def worker(root):
    cfg=parents()
    t.require(cfg==t.read(root/"config.json"),"Configuration")
    torch.set_num_threads(1)
    arrays=t.load_fusion(cfg["data"])
    for arm in ("K1","K2","K3"):
        for stage in ("gate","memory"):
            with torch.cuda.stream(torch.cuda.Stream()):
                train(root,cfg,arrays,arm,stage)
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    t.write_json(root/"receipt.json",{p.relative_to(root).as_posix():t.checksum(p)
                 for p in root.rglob("*") if p.is_file()})


if __name__=="__main__":
    if len(sys.argv)>1:
        worker(Path(sys.argv[1]))
    else:
        t.engine(t.OST.resolve())
        from open_scientisttwo.runner import execute
        root=t.RESULTS/"fusion_k"/datetime.now().strftime("run_%Y%m%d_%H%M%S")
        t.write_json(root/"config.json",parents())
        print(root,flush=True)
        execute([sys.executable,"-B","-u",str(Path(__file__).resolve()),str(root)],t.HERE,timeout=14400)
        print("Training complete",root)
