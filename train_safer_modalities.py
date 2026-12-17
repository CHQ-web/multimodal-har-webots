"""Fit the two single-input controls using the original C training procedure."""
import argparse
from datetime import datetime
from pathlib import Path
import shutil
import time

import torch

import train_safer_gcn_tcn as training
from real_data import BASE, checksum, write_json, table
from safer_quality import audit, require, read
from safer_modalities import SINGLE
from train_safer_gcn_tcn import MODELS, fit, write_rows

HERE = Path(__file__).resolve().parent
ARCHIVE = "results/safer_abcd_v2/20261216_170454_626623"


def retry_table(path, rows, fields):
    # On Windows a viewer can temporarily block an atomic replacement.
    for attempt in range(12):
        try:
            return table(path, rows, fields)
        except PermissionError:
            if attempt == 11:
                raise
            time.sleep(.5)


def reuse_skeleton(source, out, cfg, arrays, device):
    prev = read(source/"config.json")
    require({k:v for k,v in prev.items() if k!="code"} == {k:v for k,v in cfg.items() if k!="code"}
            and all(prev["code"][k] == v for k,v in cfg["code"].items() if k!="train_safer_modalities.py"),
            "Incompatible previous run")
    folder = source/"skeleton_only"
    info = read(folder/"metrics.json")
    require(checksum(folder/"best.pth") == info["checkpoint_sha256"] and not info["test_used"]
            and (info["epochs_run"] == cfg["epochs"] or
                 info["epochs_run"]-info["best_epoch"]==cfg["patience"]), "Incomplete skeleton fit")
    epoch, val, _, _, _ = training.score_saved(folder, "skeleton_only",arrays,cfg,device)
    require(epoch==info["best_epoch"] and val["confusion_matrix"]==info["validation"]["confusion_matrix"],
            "Cannot reproduce previous skeleton result")
    dest = out/"skeleton_only"
    dest.mkdir()
    for name in ("best.pth","metrics.json","history.csv","per_subject.csv","validation_predictions.csv",
                 "loss_curve.png","macro_f1_curve.png","validation_confusion_matrix.png"):
        shutil.copyfile(folder/name,dest/name)
    write_json(out/"reuse.json",dict(source=str(source),trainer=prev["code"]["train_safer_modalities.py"],
                                     model="skeleton_only",epoch=epoch))
    print("Verified skeleton_only:",epoch,val["macro_f1"],flush=True)
    return dict(model="skeleton_only",best_epoch=epoch,epochs_run=info["epochs_run"],accuracy=val["accuracy"],
                macro_f1=val["macro_f1"],mean_subject_accuracy=val["mean_subject_accuracy"],
                **{c+"_f1":v["f1"] for c,v in val["per_class"].items()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=BASE)
    p.add_argument("--output", type=Path)
    p.add_argument("--reuse-skeleton", type=Path, help="Reuse a completed skeleton arm from an interrupted run")
    a = p.parse_args()
    root = a.root.resolve()
    history = read(root/ARCHIVE/"config.json")
    source = root/"results/safer_training_v2"/Path(history["augmented"]).name
    cfg = read(source/"config.json")
    require(checksum(source/"config.json") == read(source/"receipt.json")["config.json"]
            and checksum(source/"reference/best.pth") == history["weights"]["C"]
            and cfg["mode"] == "development" and not cfg["test_used"]
            and cfg["joint_dropout"] == .4 and cfg["seed"] == 2026, "Unexpected reference C")
    for f, digest in cfg["code"].items():
        require(checksum(HERE/f) == digest, "Training source changed: "+f)
    quality, arrays, _, _ = audit(root)
    require(quality["windows_sha256"] == cfg["windows_sha256"] == history["windows"]
            and not quality["test_used"], "Incorrect data split")
    device = torch.device(cfg["device"])
    cfg.update(models=list(SINGLE), gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
               reference_c_sha256=history["weights"]["C"], input_ablation=True)
    for f in ("train_safer_modalities.py", "safer_modalities.py"):
        cfg["code"][f] = checksum(HERE/f)
    out = (a.output or root/"results/safer_modalities_v1")/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    print("Training:", out, flush=True)
    write_json(out/"config.json", cfg)
    # The original trainer also uses this registry when reloading its selected checkpoint.
    MODELS.update(SINGLE)
    training.table = retry_table
    try:
        rows = [reuse_skeleton(a.reuse_skeleton, out, cfg, arrays, device)
                if name=="skeleton_only" and a.reuse_skeleton else fit(out, name, arrays, cfg, device)
                for name in SINGLE]
    finally:
        training.table = table
        for name in SINGLE:
            MODELS.pop(name)
    write_rows(out/"single_inputs.csv", rows)
    write_json(out/"receipt.json", {f.relative_to(out).as_posix(): checksum(f)
                                    for f in out.rglob("*") if f.is_file()})
    print("Completed:", out)


if __name__ == "__main__":
    main()
