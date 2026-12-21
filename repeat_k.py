"""Repeat the complete K pipeline with the matching F backbone for each seed."""
import sys
from datetime import datetime
from pathlib import Path
import torch
from train_k import t, reference, train, MAP
from repeat_f_debias import SEEDS, ROOT
from evaluate_f_debias import validate

ARMS=("K0","K1","K3")
FROOT=ROOT/"run_20261221_181043"
FIRST_K=t.RESULTS/"fusion_k/run_20261221_183757/eval_20261221_184331"


def source(seed):
    src=t.read(FROOT/"stability.json")
    t.require(src["status"]=="PASS" and not src["test_used"] and seed in SEEDS,"Unverified source")
    base=src["sources"][str(seed)]
    folder=Path(base["path"])
    proof=t.read(t.checked(folder/"verification.json",base["verification"]))
    t.require(proof["status"]=="PASS" and proof["seed"]==seed and not proof["test_used"],"Wrong F seed")
    return folder


def settings(seed):
    cfg=reference()
    folder=source(seed)
    parent,models,_=validate(folder.parent)
    t.require(seed in SEEDS[1:] and parent["seed"]==seed and parent["windows_sha256"]==cfg["windows_sha256"],"Seed")
    cfg.update(seed=seed,parents={a:models[MAP[a]] for a in ARMS},source=str(folder),
               model="K0_K1_K3",arms=list(ARMS))
    for key in ("weights","weight_sha","base_epoch","gate","gate_sha","backbone"):
        cfg.pop(key,None)
    for name in ("repeat_k.py","train_k.py","train_f_debias.py"):
        cfg["code"][name]=t.checksum(t.HERE/name)
    return cfg


def worker(folder):
    cfg=settings(int(folder.name))
    t.require(cfg==t.read(folder/"config.json"),"Training plan changed")
    torch.set_num_threads(1)
    data=t.load_fusion(cfg["data"])
    for arm in ARMS:
        for stage in ("gate","memory"):
            with torch.cuda.stream(torch.cuda.Stream()):
                train(folder,cfg,data,arm,stage)
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    t.write_json(folder/"receipt.json",{p.relative_to(folder).as_posix():t.checksum(p)
                for p in folder.rglob("*") if p.is_file()})


def launch(root):
    t.engine(t.OST.resolve())
    from open_scientisttwo.runner import execute
    print(root,flush=True)
    for seed in SEEDS[1:]:
        folder=root/str(seed)
        cfg=settings(seed)
        if not (folder/"receipt.json").exists():
            folder.mkdir(parents=True)
            t.write_json(folder/"config.json",cfg)
            print("Training",seed,flush=True)
            execute([sys.executable,"-B","-u",str(Path(__file__).resolve()),"--worker",str(folder)],
                    t.HERE,timeout=14400)
        t.require(t.read(folder/"config.json")==cfg,"Settings changed")
        if not any(folder.glob("eval_*/verification.json")):
            try:
                print(execute([sys.executable,"-B","-u",str(t.HERE/"evaluate_k.py"),str(folder)],
                              t.HERE,timeout=5400),flush=True)
            except RuntimeError as e:
                print("Evaluation pending",seed,e,flush=True)
    t.require(all(any((root/str(s)).glob("eval_*/verification.json")) for s in SEEDS[1:]),"Pending validation")
    print("PASS",root,flush=True)


if __name__=="__main__":
    if sys.argv[1:2]==["--worker"]:
        worker(Path(sys.argv[2]))
    else:
        launch(Path(sys.argv[1]).resolve() if len(sys.argv)>1 else
               t.RESULTS/"fusion_k_stability"/datetime.now().strftime("run_%Y%m%d_%H%M%S"))
