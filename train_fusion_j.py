"""Matched continuation from I. Run with the PyCharm CUDA environment."""
import argparse
import hashlib
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from evaluate_fusion_i import check_training
from load_fusion_v2 import load_fusion
from masked_gcn_tcn import ReferenceGCNTCN
from ost_fusion_j.model import COUNTS, Memory
from real_data import BASE, checksum, write_json
from replay_ost_safer import HERE, OST, REV, engine
from safer_quality import read, require
from train_fusion_i import SOURCES, corrupt
from train_fusion_v2 import TrainingStep, tensor_data, validation
from train_gcn_tcn import save_plots
from train_safer_gcn_tcn import criterion_for, setup_run, write_rows

PRIOR = BASE/"results/fusion_efghi_v2/20261218_195021_931906"
FILES = (*SOURCES, "ost_fusion_j/model.py", "train_fusion_j.py", "evaluate_fusion_i.py")


def verify_parent():
    proof = read(PRIOR/"verification.json")
    require(proof["status"]=="PASS" and proof["engine"]==REV and not proof["test_used"]
            and proof["verified_claims"]==2, "Unverified I")
    for f,h in proof["files"].items():
        require(checksum(PRIOR/f)==h, "Changed I results "+f)
    old = read(PRIOR/"config.json")
    folder = Path(old["training"])
    require(checksum(folder/"receipt.json")==old["training_receipt"], "Changed receipt")
    cfg, met = check_training(folder)
    require(all(checksum(HERE/f)==h for f,h in cfg["code"].items()), "I source changed")
    return cfg, folder/"best.pth", met


def equal(module, original):
    return all(torch.equal(v.cpu(),original[k]) for k,v in module.state_dict().items())


def train(out, cfg):
    torch.set_num_threads(1)
    setup_run(cfg)
    arrays = load_fusion(cfg["data"])
    torch.cuda.reset_peak_memory_stats()
    load = lambda k: torch.load(cfg[k], map_location="cpu", weights_only=True)
    backbone = load("weights")["state_dict"]
    gate = load("gate")["gate"]
    x,m,y = tensor_data(arrays["train"])
    val = tensor_data(arrays["validation"])
    data = (torch.empty_like(x), torch.empty_like(m), y)
    criterion,_ = criterion_for(arrays["train"]["y"], "cuda")
    models, steps, logs, best, masks = {}, {}, {}, {}, []
    for arm, count in COUNTS.items():
        (out/arm).mkdir()
        setup_run(cfg)
        base = ReferenceGCNTCN()
        base.load_state_dict(backbone)
        net = models[arm] = Memory(base, gate, arm).cuda()
        require(sum(p.numel() for p in net.parameters() if p.requires_grad)==count, "Parameters")
        if count:
            steps[arm] = TrainingStep(net, data, criterion, cfg)
        logs[arm], best[arm] = [], (-1.,-float("inf"))
    require(equal(models["J2"].decay,
                  {k:v.cpu() for k,v in models["J3"].decay.state_dict().items()}), "Initial mismatch")
    loader = torch.utils.data.DataLoader(range(len(y)), batch_size=len(y), shuffle=True,
                 generator=torch.Generator().manual_seed(cfg["seed"]))
    start = time.perf_counter()

    def validate(arm, epoch, loss):
        folder, net = out/arm, models[arm]
        val_loss, score = validation(net, val, criterion, cfg["batch_size"])
        key = score["macro_f1"], -val_loss
        logs[arm].append(dict(epoch=epoch, train_loss=loss, validation_loss=val_loss,
                             validation_accuracy=score["accuracy"], validation_macro_f1=key[0]))
        if key > best[arm]:
            best[arm] = key
            torch.save(dict(arm=arm, epoch=epoch, parent=cfg["gate_sha"], **net.adapter()),folder/"best.tmp")
            (folder/"best.tmp").replace(folder/"best.pth")
        write_rows(folder/"history.csv", logs[arm])
        with (out/"progress.log").open("a",encoding="utf8") as fp:
            print(f"{arm} epoch {epoch} F1={key[0]:.6f} best={best[arm][0]:.6f} "
                  f"elapsed={time.perf_counter()-start:.1f}s",file=fp)

    validate("J1",0,None)
    for epoch in range(1,cfg["epochs"]+1):
        order = list(loader)[0]
        z,b,info = corrupt(x,m,epoch+cfg["mask_offset"],cfg["seed"])
        data[0].copy_(z)
        data[1].copy_(b)
        del z,b
        masks.append(dict(epoch=epoch,order_sha256=hashlib.sha256(order.numpy()).hexdigest(),**info))
        write_rows(out/"training_masks.csv", masks)
        ids = order.cuda()
        for arm,step in steps.items():
            validate(arm,epoch,step.epoch(ids))
    seconds = time.perf_counter()-start
    for arm,net in models.items():
        folder = out/arm
        require(equal(net.encoder.base,backbone),"Frozen F changed")
        selected = torch.load(folder/"best.pth",map_location="cpu",weights_only=True)
        net.restore(selected)
        same = equal(net.encoder.gate,gate)
        require(same==(arm in ("J1","J2")), "Gate did not follow protocol")
        loss,score = validation(net,val,criterion,cfg["batch_size"])
        require(score["macro_f1"]==best[arm][0], "Clean replay mismatch")
        with torch.inference_mode():
            pred = torch.cat([net(a,b).argmax(1) for a,b in zip(val[0].split(32),val[1].split(32))])
        pred = pred.cpu().numpy().astype("<i8")
        np.save(folder/"validation_predictions.npy",pred,allow_pickle=False)
        result = dict(arm=arm,best_epoch=selected["epoch"],epochs_run=cfg["epochs"] if arm in steps else 0,
               optimizer_steps=steps[arm].steps if arm in steps else 0, trainable_parameters=COUNTS[arm],
               validation=score,validation_loss=loss,base_unchanged=True,gate_unchanged=same,test_used=False,
               checkpoint_sha256=checksum(folder/"best.pth"),prediction_sha256=hashlib.sha256(pred).hexdigest())
        write_json(folder/"metrics.json",result)
        if arm in steps:
            save_plots(folder,logs[arm],result)
    write_json(out/"runtime.json",dict(shared_training_seconds=seconds,
               peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
               train=len(y),validation=len(val[2]),test_used=False))


def main(args):
    if args.worker:
        out = args.worker
        cfg = read(out/"config.json")
        require(cfg["code"]=={f:checksum(HERE/f) for f in FILES} and not cfg["test_used"]
                and checksum(Path(cfg["weights"]))==cfg["weight_sha"]
                and checksum(Path(cfg["gate"]))==cfg["gate_sha"]
                and checksum(Path(cfg["data"])/"windows.json")==cfg["windows_sha256"],"Input changed")
        with torch.cuda.stream(torch.cuda.Stream()):
            train(out,cfg)
        write_json(out/"receipt.json",{p.relative_to(out).as_posix():checksum(p)
                   for p in out.rglob("*") if p.is_file()})
        return
    engine(OST.resolve())
    from open_scientisttwo.runner import execute
    parent, gate, met = verify_parent()
    out = BASE/"results/fusion_j_v2"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    cfg = dict(parent,model="Iplus_J1_J2_J3",prior=str(PRIOR),gate=str(gate),gate_sha=met["checkpoint_sha256"],
               seed=2026,mask_offset=100,epochs=12,patience=None,cuda_graph=not args.eager,
               counts=COUNTS,half_life=8,gpu=torch.cuda.get_device_name(),code={f:checksum(HERE/f) for f in FILES})
    write_json(out/"config.json",cfg)
    print("Output",out,flush=True)
    execute([sys.executable,"-B","-u",str(Path(__file__).resolve()),"--worker",str(out)],HERE,timeout=14400)
    print(read(out/"runtime.json"))
    for arm in COUNTS:
        print(arm,read(out/arm/"metrics.json")["validation"]["macro_f1"])


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker",type=Path,help=argparse.SUPPRESS)
    p.add_argument("--eager",action="store_true")
    main(p.parse_args())
