"""Run paired F0/F2/F3 on four new seeds, reusing the audited 2026 experiment."""
import sys
from pathlib import Path
from datetime import datetime
import torch
import train_f_debias as t

ARMS=("F0","F2","F3")
SEEDS=(2026,3026,4026,5026,6026)
BASE=t.OUTPUT/"run_20261221_174033_755749"
FIRST=BASE/"evaluation_20261221_174900_412162"
ROOT=t.RESULTS/"fusion_f_stability"


def worker(folder):
    cfg=t.read(folder/"config.json")
    for name,h in cfg["code"].items():
        t.checked(t.HERE/name,h)
    t.require(cfg["seed"] in SEEDS[1:] and cfg["arms"]==list(ARMS) and
              not cfg["test_used"] and cfg["temporal"]==t.POLICY,"Config")
    t.checked(Path(cfg["data"])/"windows.json",cfg["windows_sha256"])
    data=t.load_fusion(cfg["data"])
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        for arm in ARMS:
            t.train(folder,arm,cfg,data,[])
    t.write_json(folder/"receipt.json",{str(p.relative_to(folder)):t.checksum(p)
                  for p in folder.rglob("*") if p.is_file()})


def run(root):
    t.engine(t.OST.resolve())
    from open_scientisttwo.runner import execute
    cfg=t.read(t.checked(BASE/"config.json",t.read(BASE/"receipt.json")["config.json"]))
    t.require(cfg["seed"]==2026 and cfg["engine"]==t.REV and cfg["gpu"]==torch.cuda.get_device_name()
              and str(torch.__version__)==cfg["torch"] and not cfg["test_used"],"Environment")
    for name,h in cfg["code"].items():
        t.checked(t.HERE/name,h)
    cfg["code"]["repeat_f_debias.py"]=t.checksum(Path(__file__))
    root.mkdir(parents=True,exist_ok=True)
    print(root,flush=True)
    for seed in SEEDS[1:]:
        folder=root/str(seed)
        plan=dict(cfg,seed=seed,arms=list(ARMS),frozen_F0=False)
        if not (folder/"receipt.json").exists():
            folder.mkdir()
            t.write_json(folder/"config.json",plan)
            print("Training",seed,flush=True)
            execute([sys.executable,"-B","-u",str(Path(__file__).resolve()),"--worker",str(folder)],
                    t.HERE,timeout=14400)
        t.require(t.read(folder/"config.json")==plan,"Different protocol")
        if not any(folder.glob("evaluation_*/verification.json")):
            print("Validation",seed,flush=True)
            try:
                print(execute([sys.executable,"-B","-u",str(t.HERE/"evaluate_f_debias.py"),str(folder)],
                              t.HERE,timeout=5400),flush=True)
            except RuntimeError as err:
                print("Evaluation pending",seed,err,flush=True)
    if not all(any((root/str(s)).glob("evaluation_*/verification.json")) for s in SEEDS[1:]):
        raise RuntimeError("Check pending evaluations and rerun with the same directory")
    print("Completed",root,flush=True)


if __name__=="__main__":
    if sys.argv[1:2]==["--worker"]:
        worker(Path(sys.argv[2]))
    else:
        run(Path(sys.argv[1]).resolve() if len(sys.argv)>1 else ROOT/datetime.now().strftime("run_%Y%m%d_%H%M%S"))
