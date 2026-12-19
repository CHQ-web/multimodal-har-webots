"""Train only the I reliability gate via the local Open-ScientistTwo runner."""
import argparse
import hashlib
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from load_fusion_v2 import load_fusion
from masked_gcn_tcn import ReferenceGCNTCN
from ost_fusion_i.model import Gated
from real_data import BASE, checksum, write_json, CLASSES
from replay_ost_safer import engine, OST, REV, HERE
from safer_quality import read, require
from train_fusion_v2 import FILES, TrainingStep, validation, tensor_data
from train_gcn_tcn import save_plots
from train_safer_gcn_tcn import setup_run, criterion_for, write_rows

PRIOR = BASE/"results/fusion_efgh_v2/20261218_191712_345961"
SOURCES = (*FILES,"ost_fusion_gh/model.py","ost_fusion_i/model.py","train_fusion_i.py")
KINDS = ("clean","random","pose","upper","lower","box","both")


def corrupt(x,m,epoch,seed):
    """Sample a different input failure for each training window. Never pass its type to the gate."""
    rng = torch.Generator().manual_seed(4000000+seed+epoch)
    n = len(x)
    kind = torch.randint(len(KINDS),(n,),generator=rng)
    length = torch.randint(1,21,(n,),generator=rng)
    start = (torch.rand(n,generator=rng)*(32-length)).long()
    tail = torch.rand(n,generator=rng)<1/3
    start[tail] = 32-length[tail]
    t = torch.arange(32)[None,:]
    block = (t>=start[:,None]) & (t<(start+length)[:,None])
    rate = torch.rand((n,1,1),generator=rng)*.5
    mask = (torch.rand((n,32,17),generator=rng)<rate) & (kind==1)[:,None,None]
    mask[:,:,:11] |= (block & ((kind==2)|(kind==3)|(kind==6))[:,None])[...,None]
    mask[:,:,11:] |= (block & ((kind==2)|(kind==4)|(kind==6))[:,None])[...,None]
    box = (kind==5)|(kind==6)
    lost = block & box[:,None]
    boundary = (t==(start+length)[:,None]) & box[:,None]
    digest = hashlib.sha256()
    for v in (mask,lost,boundary):
        digest.update(v.contiguous().numpy())
    z = x.masked_fill(mask.to(x.device).unsqueeze(-1),0)
    b = m.masked_fill(lost.to(m.device).unsqueeze(-1),0)
    b[:,:,:2].masked_fill_(boundary.to(m.device).unsqueeze(-1),0)
    counts = dict(zip(KINDS,torch.bincount(kind,minlength=len(KINDS)).tolist()))
    return z,b,dict(mask_sha256=digest.hexdigest(),**counts)


def train(out,cfg,arrays):
    setup_run(cfg)
    torch.cuda.reset_peak_memory_stats()
    state = torch.load(cfg["weights"],map_location="cpu",weights_only=True)
    require(state["model"]=="reference" and state["classes"]==list(CLASSES)
            and state["windows_sha256"]==cfg["windows_sha256"] and state["epoch"]==cfg["base_epoch"],
            "Wrong F model")
    base = ReferenceGCNTCN()
    base.load_state_dict(state["state_dict"],strict=True)
    model = Gated(base).cuda()
    n_gate = sum(p.numel() for p in model.parameters() if p.requires_grad)
    require(n_gate==418 and not any(p.requires_grad for p in base.parameters()),"Unexpected training set")
    x,m,y = tensor_data(arrays["train"])
    val = tensor_data(arrays["validation"])
    data = (torch.empty_like(x),torch.empty_like(m),y)
    criterion,weights = criterion_for(arrays["train"]["y"],"cuda")
    step = TrainingStep(model,data,criterion,cfg)
    loader = torch.utils.data.DataLoader(range(len(y)),batch_size=len(y),shuffle=True,
                generator=torch.Generator().manual_seed(cfg["seed"]))
    log, masks, best, selected = [],[],(-1.,-float("inf")),0
    start = time.perf_counter()
    for epoch in range(1,cfg["epochs"]+1):
        order = list(loader)[0]
        z,b,details = corrupt(x,m,epoch,cfg["seed"])
        data[0].copy_(z)
        data[1].copy_(b)
        del z,b
        train_loss = step.epoch(order.cuda())
        loss,score = validation(model,val,criterion,cfg["batch_size"])
        key = score["macro_f1"], -loss
        log.append(dict(epoch=epoch,train_loss=train_loss,validation_loss=loss,
                        validation_accuracy=score["accuracy"],validation_macro_f1=key[0]))
        masks.append(dict(epoch=epoch,order_sha256=hashlib.sha256(order.numpy()).hexdigest(),**details))
        if key>best:
            best,selected = key,epoch
            torch.save(dict(gate=model.gate.state_dict(),epoch=epoch,classes=list(CLASSES),
                       base=cfg["weight_sha"],windows=cfg["windows_sha256"]),out/"best.tmp")
            (out/"best.tmp").replace(out/"best.pth")
        write_rows(out/"history.csv",log)
        write_rows(out/"training_masks.csv",masks)
        with (out/"progress.log").open("a",encoding="utf8") as f:
            print(f"I epoch {epoch} train={train_loss:.5f} val={loss:.5f} acc={score['accuracy']:.5f} "
                  f"macro_f1={key[0]:.5f} best={selected} elapsed={time.perf_counter()-start:.1f}s",file=f)
        if epoch-selected>=cfg["patience"]:
            break
    elapsed = time.perf_counter()-start
    require(all(torch.equal(v.cpu(),state["state_dict"][k]) for k,v in base.state_dict().items()),
            "Frozen base changed")
    saved = torch.load(out/"best.pth",map_location="cpu",weights_only=True)
    model.gate.load_state_dict(saved["gate"],strict=True)
    loss,score = validation(model,val,criterion,cfg["batch_size"])
    require(selected==saved["epoch"] and score["macro_f1"]==best[0],"Clean replay mismatch")
    with torch.inference_mode():
        labels = torch.cat([model(a,b).argmax(1) for a,b in zip(val[0].split(32),val[1].split(32))])
    pred = labels.cpu().numpy().astype("<i8")
    np.save(out/"validation_predictions.npy",pred,allow_pickle=False)
    result = dict(best_epoch=selected,epochs_run=len(log),optimizer_steps=step.steps,
             training_seconds=elapsed,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
             trainable_parameters=n_gate,base_unchanged=True,validation=score,validation_loss=loss,
             test_used=False,checkpoint_sha256=checksum(out/"best.pth"),
             prediction_sha256=hashlib.sha256(pred).hexdigest())
    write_json(out/"metrics.json",result)
    save_plots(out,log,result)


def worker(out):
    cfg = read(out/"config.json")
    require(cfg["code"]=={f:checksum(HERE/f) for f in SOURCES} and not cfg["test_used"],
            "Changed training snapshot")
    data = Path(cfg["data"])
    require(checksum(data/"windows.json")==cfg["windows_sha256"] and
            checksum(Path(cfg["weights"]))==cfg["weight_sha"],"Changed weights or data")
    arrays = load_fusion(data)
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(out,cfg,arrays)
    write_json(out/"receipt.json",{p.name:checksum(p) for p in out.iterdir() if p.is_file()})


def launch(eager):
    engine(OST.resolve())
    from open_scientisttwo.runner import execute
    proof = read(PRIOR/"verification.json")
    require(proof["status"]=="PASS" and not proof["test_used"] and proof["engine"]==REV
            and proof["files"]["claims.json"]==checksum(PRIOR/"claims.json"),"Missing EFGH reference")
    snapshot = PRIOR/"snapshots/H_outage"
    claim = next(c for c in read(PRIOR/"claims.json") if c["label"]=="H_outage")
    for f,h in claim["files"].items():
        require(checksum(snapshot/f)==h,"Changed H snapshot")
    old = read(snapshot/"config.json")
    require(old["backbone"]=="F" and old["weight_sha"]==checksum(Path(old["weights"]))
            and checksum(HERE/"ost_fusion_gh/model.py")==claim["files"]["model.py"],"Mismatch with F/G")
    for f in ("baseline_model.py","masked_gcn_tcn.py","train_gcn_tcn.py"):
        require(checksum(HERE/f)==claim["files"][f],"Changed backbone or metric")
    out = BASE/"results/fusion_i_v2"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    cfg = dict(model="I",prior=str(PRIOR),data=str(Path(old["manifest"]).parent),
            windows_sha256=old["windows"],weights=old["weights"],weight_sha=old["weight_sha"],
            base_epoch=old["epoch"],backbone="F",engine=REV,seed=2026,epochs=100,patience=15,
            lr=.001,weight_decay=.0001,batch_size=32,deterministic_cudnn=False,cuda_graph=not eager,
            selection="clean validation macro F1, then lower weighted loss",test_used=False,
            gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),optimizer="AdamW",
            corruption=dict(equiprobable=list(KINDS),length=[1,20],tail=1/3,random_limit=.5),
            code={f:checksum(HERE/f) for f in SOURCES})
    write_json(out/"config.json",cfg)
    print("Output",out,flush=True)
    execute([sys.executable,"-B","-u",str(Path(__file__).resolve()),"--worker",str(out)],HERE,timeout=14400)
    print(read(out/"metrics.json"),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker",type=Path,help=argparse.SUPPRESS)
    p.add_argument("--eager",action="store_true")
    args=p.parse_args()
    if args.worker:
        worker(args.worker)
    else:
        launch(args.eager)
