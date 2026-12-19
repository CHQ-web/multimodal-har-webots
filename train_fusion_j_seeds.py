"""Vary only the continuation seed. Preserve the signed single-run training protocol."""
import argparse
from datetime import datetime
from pathlib import Path
import sys

import torch

from real_data import BASE, checksum, write_json
from replay_ost_safer import HERE, OST, REV, engine
from safer_quality import read, require
from train_fusion_j import FILES, train, verify_parent

REFERENCE = BASE/"results/fusion_j_v2/20261218_220801_049837"
EVALUATION = BASE/"results/fusion_ij_v2/20261218_221032_639094"
# corrupt() seeds by adding the epoch. Do not reuse the same masks one epoch later.
SEEDS = (2026,3026,4026,5026,6026)
MODELS = ("Iplus","J2","J3")


def reference():
    _,gate,_ = verify_parent()
    proof = read(EVALUATION/"verification.json")
    link = read(EVALUATION/"config.json")
    require(proof["status"]=="PASS" and proof["passes"]==2 and proof["engine"]==REV
            and not proof["test_used"] and Path(link["training"])==REFERENCE
            and link["receipt"]==checksum(REFERENCE/"receipt.json"),"Invalid seed 2026")
    for f,h in proof["files"].items():
        require(checksum(EVALUATION/f)==h, "Changed evaluation "+f)
    cfg = read(REFERENCE/"config.json")
    require(cfg["seed"]==SEEDS[0] and cfg["epochs"]==12 and not cfg["test_used"]
            and cfg["gate_sha"]==checksum(gate) and cfg["code"]=={f:checksum(HERE/f) for f in FILES}
            and cfg["torch"]==str(torch.__version__) and cfg["gpu"]==torch.cuda.get_device_name(),
            "Training reference mismatch")
    return cfg


def plan(cfg):
    return dict(seeds=list(SEEDS),reference=str(REFERENCE),validation=str(EVALUATION),models=list(MODELS),
                driver=checksum(Path(__file__)),engine=REV,config=cfg,test_used=False,
                primary="30 matched outage conditions, equal-weight Macro-F1, paired by training seed",
                secondary=["random_mean","clean","worst","both_tail_16","both_tail_24","extended_mean"],
                contrasts=["J3-Iplus","J3-J2"],unit="training seed, shared F and I checkpoints")


def worker(root):
    cfg = reference()
    require(read(root/"plan.json")==plan(cfg),"Changed plan")
    for seed in SEEDS[1:]:
        folder = root/str(seed)
        if (folder/"receipt.json").exists():
            require(read(folder/"config.json")==dict(cfg,seed=seed),"Seed mismatch")
            for key,h in read(folder/"receipt.json").items():
                require(checksum(folder/key)==h,"Changed completed training")
            continue
        folder.mkdir()
        settings = dict(cfg,seed=seed)
        write_json(folder/"config.json",settings)
        with torch.cuda.stream(torch.cuda.Stream()):
            train(folder,settings)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        write_json(folder/"receipt.json",{p.relative_to(folder).as_posix():checksum(p)
                   for p in folder.rglob("*") if p.is_file()})
        print(seed,read(folder/"runtime.json"),flush=True)


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker",type=Path,help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
        return
    engine(OST.resolve())
    from open_scientisttwo.runner import execute
    out = BASE/"results/fusion_j_seeds_v2"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    cfg = reference()
    out.mkdir(parents=True)
    write_json(out/"plan.json",plan(cfg))
    print("Output",out,flush=True)
    print(execute([sys.executable,"-B","-u",str(Path(__file__).resolve()),"--worker",str(out)],HERE,timeout=14400))
    print("Training complete",out)


if __name__=="__main__":
    run()
