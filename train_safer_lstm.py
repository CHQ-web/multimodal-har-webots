"""Train the GCN-LSTM control with the hyperparameters of the frozen C run."""
import argparse
from datetime import datetime
from pathlib import Path

import torch
import train_safer_gcn_tcn as training
from real_data import BASE, checksum, write_json
from safer_lstm import GraphLSTM
from safer_quality import audit, read, require
from train_safer_modalities import ARCHIVE, HERE, retry_table


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=BASE)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    root = args.root.resolve()
    history = read(root/ARCHIVE/"config.json")
    source = root/"results/safer_training_v2"/Path(history["augmented"]).name
    cfg = read(source/"config.json")
    require(checksum(source/"config.json") == read(source/"receipt.json")["config.json"]
            and checksum(source/"reference/best.pth") == history["weights"]["C"]
            and not cfg["test_used"] and cfg["mode"] == "development" and cfg["joint_dropout"] == .4
            and cfg["seed"] == 2026, "Wrong C reference")
    for f, digest in cfg["code"].items():
        require(checksum(HERE/f) == digest, "Training source changed: " + f)
    quality, arrays, _, _ = audit(root)
    require(quality["windows_sha256"] == cfg["windows_sha256"] == history["windows"]
            and not quality["test_used"], "Wrong data split")
    device = torch.device(cfg["device"])
    cfg.update(models=["gcn_lstm"], gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
               reference_c_sha256=history["weights"]["C"], hidden_size=95)
    for f in ("train_safer_lstm.py", "safer_lstm.py", "train_safer_modalities.py"):
        cfg["code"][f] = checksum(HERE/f)
    out = (args.output or root/"results/safer_lstm_v1")/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    write_json(out/"config.json",cfg)
    print("Training:", out, flush=True)
    old_table = training.table
    training.MODELS["gcn_lstm"] = GraphLSTM
    training.table = retry_table
    try:
        result = training.fit(out,"gcn_lstm",arrays,cfg,device)
    finally:
        training.table = old_table
        training.MODELS.pop("gcn_lstm")
    write_json(out/"receipt.json", {f.relative_to(out).as_posix():checksum(f)
                                    for f in out.rglob("*") if f.is_file()})
    print("Completed:",out,result)


if __name__ == "__main__":
    main()
