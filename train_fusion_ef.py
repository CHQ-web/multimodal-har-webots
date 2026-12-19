"""Paired temporal and joint+temporal augmentation on the verified round-two cohort."""
import argparse
import hashlib
import sys
from datetime import datetime
from pathlib import Path

import torch

from train_fusion_v2 import FILES, fit, load_fusion, write_rows
from real_data import BASE, checksum, write_json
from replay_ost_safer import engine, HERE, REV, OST
from safer_quality import read, require

AB = BASE / "results/fusion_training_v2/20261218_140812_579127"
CD = BASE / "results/fusion_training_v2/20261218_141739_670634"
OUTPUT = BASE / "results/fusion_ef_v2"
SOURCES = (*FILES, "train_fusion_ef.py")
POLICY = dict(lengths=[4,16], tail_probability=1/3,
              E=dict(block=.64, max_random=0.), F=dict(block=.32, max_random=2/9))


def temporal_masks(order, visible, cfg, epoch, arm):
    """E and F share block proposals. F draws extra joints outside the block."""
    p = cfg["temporal"]
    a = p[arm]
    n, frames, joints = visible.shape
    require((frames,joints)==(32,17) and len(order)==n, "Unexpected pose layout")
    rng = torch.Generator().manual_seed(2000000 + cfg["seed"] + epoch)
    length = torch.randint(p["lengths"][0], p["lengths"][1]+1, (n,), generator=rng)
    start = (torch.rand(n,generator=rng)*(frames-length)).long()
    tail = torch.rand(n,generator=rng) < p["tail_probability"]
    start[tail] = frames-length[tail]
    u = torch.rand(n,generator=rng)
    active = u < a["block"]
    offset = torch.arange(frames)[None,:] - start[:,None]
    block = (offset>=0) & (offset<length[:,None]) & active[:,None]
    by_row = torch.empty_like(block).index_copy_(0,order,block)
    missing = visible & by_row.unsqueeze(2)
    count = int(missing.numpy().sum())
    spec = torch.stack((length,start,u),1)
    info = dict(proposal_sha256=hashlib.sha256(spec.numpy()).hexdigest(),
                block_windows=int(active.sum()), tail_windows=int((active & tail).sum()),
                block_frames=int(block.sum()), block_joints=count)
    if a["max_random"]:
        rng = torch.Generator().manual_seed(3000000 + cfg["seed"] + epoch)
        rates = torch.rand((n,1,1),generator=rng)*a["max_random"]
        draws = torch.rand(visible.shape,generator=rng) < rates
        missing.logical_or_(draws & visible)
    return missing,info


def worker(out):
    cfg = read(out/"config.json")
    require(cfg["test_used"] is False and cfg["temporal"]==POLICY
            and cfg["code"] == {f:checksum(HERE/f) for f in SOURCES},"Changed protocol")
    data = Path(cfg["data"])
    require(checksum(data/"windows.json")==cfg["windows_sha256"],"Changed data")
    arrays = load_fusion(data)
    torch.set_num_threads(1)
    results = []
    with torch.cuda.stream(torch.cuda.Stream()):
        for arm in ("E","F"):
            result = fit(out,"reference",arrays,cfg,arm=arm,mask_fn=temporal_masks)
            results.append(dict(arm=arm,**result))
    write_rows(out/"comparison.csv",results)
    write_json(out/"receipt.json",{str(p.relative_to(out)):checksum(p)
               for p in sorted(out.rglob("*")) if p.is_file()})


def launch():
    from evaluate_fusion_abcd import training_pair
    engine(OST.resolve())
    from open_scientisttwo.runner import execute
    training_pair(AB, CD)
    cfg = read(AB/"config.json")
    require(torch.cuda.is_available() and torch.cuda.get_device_name()==cfg["gpu"]
            and str(torch.__version__)==cfg["torch"] and cfg["engine"]==REV,"Device mismatch")
    code = {f:checksum(HERE/f) for f in SOURCES}
    for f,digest in cfg["code"].items():
        if f!="train_fusion_v2.py":
            require(code[f]==digest,"Changed common code "+f)
    cfg.update(models=["reference"], arms=["E","F"], temporal=POLICY,
               code=code, ab=str(AB),cd=str(CD))
    out = OUTPUT / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    write_json(out/"config.json",cfg)
    print("Output",out,flush=True)
    execute([sys.executable,"-B","-u",str(Path(__file__).resolve()),"--worker",str(out)],
            HERE,timeout=14400)
    print((out/"comparison.csv").read_text(encoding="utf-8-sig"),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker",type=Path,help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
    else:
        launch()
