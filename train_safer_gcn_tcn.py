"""Compare the existing reference and mask-aware GCN-TCNs on SAFER development data."""
import argparse
import csv
from datetime import datetime
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from masked_gcn_tcn import MaskedGCNTCN, ReferenceGCNTCN
from real_data import BASE, CLASSES, checksum, table, write_json
from safer_quality import audit, read, require, save
from train_gcn_tcn import classification_metrics, evaluate, save_plots, set_seed, train_epoch


MODELS = {"reference": ReferenceGCNTCN, "masked": MaskedGCNTCN}
HERE = Path(__file__).resolve().parent


def loaders(arrays, batch, seed):
    # Each model gets its own generator from the same seed, independent of initialization.
    result = {}
    for split, d in arrays.items():
        dataset = TensorDataset(*(torch.from_numpy(d[k]) for k in ("X", "motion", "y")))
        result[split] = DataLoader(dataset, batch_size=batch, shuffle=split=="train",
                                   generator=torch.Generator().manual_seed(seed), num_workers=0)
    return result


def subject_scores(y, pred, subjects):
    rows = []
    for pid in sorted(set(subjects)):
        use = subjects == pid
        result = classification_metrics(y[use], pred[use])
        valid = [s["f1"] for s in result["per_class"].values() if s["support"]]
        row = dict(subject=str(pid), windows=int(use.sum()), accuracy=result["accuracy"],
                   macro_f1_present_classes=float(np.mean(valid)))
        for label, values in result["per_class"].items():
            row[label+"_n"] = values["support"]
            row[label+"_f1"] = values["f1"] if values["support"] else ""
            row[label+"_recall"] = values["recall"] if values["support"] else ""
        rows.append(row)
    return rows


def criterion_for(y, device):
    counts = np.bincount(y, minlength=3)
    require(len(counts)==3 and counts.min()>0, "Insufficient training labels")
    weights = torch.tensor(len(y)/(3*counts), dtype=torch.float32, device=device)
    return torch.nn.CrossEntropyLoss(weight=weights), weights


def write_rows(path, rows):
    table(path, rows, list(rows[0]))


def setup_run(cfg):
    set_seed(cfg["seed"])
    # The shared Webots helper enables a very slow dilated convolution on this GPU.
    # Keep the original setting accessible without changing any Webots code.
    torch.backends.cudnn.deterministic = cfg.get("deterministic_cudnn", True)


def comparison_plot(out, cfg):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for name in cfg["models"]:
        with (out/name/"history.csv").open(encoding="utf-8-sig") as fp:
            rows = list(csv.DictReader(fp))
        epochs = [int(r["epoch"]) for r in rows]
        best = read(out/name/"metrics.json")["best_epoch"]
        label, color = (("GCN-TCN", "#22557e") if name=="reference" else
                        ("Masked GCN-TCN", "#b45122"))
        for ax, field, title in zip(axes, ("validation_accuracy", "validation_macro_f1"),
                                   ("Validation accuracy", "Validation Macro-F1")):
            values = [float(r[field]) for r in rows]
            ax.plot(epochs, values, color=color, label=label, linewidth=2)
            ax.scatter([best], [values[best-1]], color=color, zorder=3)
            ax.set(title=title, xlabel="Epoch", ylim=(0,1.02))
            if len(epochs) < 10:
                ax.set_xticks(epochs)
            ax.grid(alpha=.2)
    fig.suptitle("SAFER   /   " + ("Pipeline check" if cfg["mode"]=="smoke" else "Development split") +
                 "   /   Dots indicate selected epochs")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0,.08,1,.98))
    fig.savefig(out/"validation_curves.png", dpi=150)
    plt.close(fig)


def score_saved(folder, name, arrays, cfg, device):
    checkpoint = torch.load(folder/"best.pth", map_location=device, weights_only=True)
    require(checkpoint["model"] == name and checkpoint["windows_sha256"] == cfg["windows_sha256"]
            and checkpoint["classes"] == list(CLASSES), "Checkpoint incompatible with batch")
    model = MODELS[name]().to(device)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    criterion, weights = criterion_for(arrays["train"]["y"], device)
    loader = loaders(arrays, cfg["batch_size"], cfg["seed"])["validation"]
    metrics, pred, probs = evaluate(model, loader, criterion, weights, device)
    require(np.isfinite(probs).all() and math.isfinite(metrics["loss"]), "Unstable validation")
    d = arrays["validation"]
    per_person = subject_scores(d["y"], pred, d["subject"])
    metrics["mean_subject_accuracy"] = float(np.mean([r["accuracy"] for r in per_person]))
    return checkpoint["epoch"], metrics, pred, probs, per_person


def augmented_batches(loader, limit, seed, epoch):
    rng = torch.Generator().manual_seed(1000000 + seed + epoch)
    for x, motion, y in loader:
        rate = torch.rand((len(x), 1, 1), generator=rng) * limit
        drop = (torch.rand(x.shape[:-1], generator=rng) < rate) & (x[..., 3] > .5)
        yield x.masked_fill(drop.unsqueeze(-1), 0), motion, y


def fit(out, name, arrays, cfg, device):
    folder = out/name
    folder.mkdir()
    setup_run(cfg)
    data = loaders(arrays, cfg["batch_size"], cfg["seed"])
    criterion, weights = criterion_for(arrays["train"]["y"], device)
    model = MODELS[name]().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    history, best, best_epoch = [], (-1., -math.inf), 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for epoch in range(1, cfg["epochs"]+1):
        batches = data["train"]
        if cfg.get("joint_dropout"):
            batches = augmented_batches(batches, cfg["joint_dropout"], cfg["seed"], epoch)
        loss = train_epoch(model, batches, optimizer, criterion, weights, device)
        metrics, _, probabilities = evaluate(model, data["validation"], criterion, weights, device)
        require(math.isfinite(loss) and math.isfinite(metrics["loss"]) and np.isfinite(probabilities).all(),
                "Nonfinite loss or validation output")
        score = metrics["macro_f1"], -metrics["loss"]
        history.append(dict(epoch=epoch, train_loss=loss, validation_loss=metrics["loss"],
                            validation_accuracy=metrics["accuracy"], validation_macro_f1=score[0]))
        if score > best:
            best, best_epoch = score, epoch
            tmp = folder/"best.tmp"
            torch.save(dict(model=name, state_dict=model.state_dict(), epoch=epoch, classes=list(CLASSES),
                            windows_sha256=cfg["windows_sha256"]), tmp)
            tmp.replace(folder/"best.pth")
        write_rows(folder/"history.csv", history)
        print(f"{name} {epoch:3d}/{cfg['epochs']} train_loss={loss:.4f} val_loss={metrics['loss']:.4f} "
              f"acc={metrics['accuracy']:.4f} macro_f1={score[0]:.4f} best={best_epoch}", flush=True)
        if epoch-best_epoch >= cfg["patience"]:
            break
    elapsed = time.perf_counter()-start
    peak = torch.cuda.max_memory_allocated()/2**20 if device.type == "cuda" else None
    epoch, validation, pred, probs, people = score_saved(folder, name, arrays, cfg, device)
    require(epoch == best_epoch and abs(validation["macro_f1"]-best[0]) < 1e-9,
            "Selected checkpoint did not reproduce")
    write_rows(folder/"per_subject.csv", people)
    d = arrays["validation"]
    rows = [dict(index=i, subject=d["subject"][i], scene=d["scene"][i], track=d["track"][i],
                 end_25hz=d["end"][i], label=CLASSES[d["y"][i]], prediction=CLASSES[pred[i]],
                 **{f"p_{k}":float(p) for k,p in zip(CLASSES, probs[i])}) for i in range(len(pred))]
    write_rows(folder/"validation_predictions.csv", rows)
    result = dict(model=name, best_epoch=epoch, epochs_run=len(history), validation=validation,
                  training_seconds=elapsed, peak_allocated_mib=peak, class_weights=weights.cpu().tolist(),
                  parameters=sum(p.numel() for p in model.parameters()), test_used=False,
                  mode=cfg["mode"], checkpoint_sha256=checksum(folder/"best.pth"))
    write_json(folder/"metrics.json", result)
    save_plots(folder, history, result)
    return dict(model=name, best_epoch=epoch, epochs_run=len(history), accuracy=validation["accuracy"],
                macro_f1=validation["macro_f1"], mean_subject_accuracy=validation["mean_subject_accuracy"],
                **{c+"_f1":validation["per_class"][c]["f1"] for c in CLASSES})


def verify_run(out, arrays, quality, device):
    cfg = read(out/"config.json")
    require(cfg["windows_sha256"] == quality["windows_sha256"] and not cfg["test_used"],
            "Different training data")
    for name, digest in read(out/"receipt.json").items():
        require(checksum(out/name) == digest, "Changed file: "+name)
    for name in cfg["models"]:
        setup_run(cfg)
        previous = read(out/name/"metrics.json")
        epoch, metrics, _, _, _ = score_saved(out/name, name, arrays, cfg, device)
        require(epoch == previous["best_epoch"] and
                metrics["confusion_matrix"] == previous["validation"]["confusion_matrix"],
                "Validation replay mismatch")
        print("PASS", name, "best_epoch", epoch, "validation Macro-F1", metrics["macro_f1"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=BASE)
    p.add_argument("--output", type=Path, help="Parent directory for new timestamped runs")
    p.add_argument("--device", choices=("cuda","cpu"), default="cuda")
    p.add_argument("--model", choices=("both", *MODELS), default="both")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--joint-dropout", type=float, default=0.)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=.001)
    p.add_argument("--weight-decay", type=float, default=.0001)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--deterministic", action="store_true",
                   help="Restrict cuDNN to deterministic algorithms (can be much slower)")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="Two epochs on the development batch only")
    mode.add_argument("--verify", type=Path, metavar="RUN", help="Reload saved models without optimization")
    args = p.parse_args()
    if (min(args.epochs,args.batch_size,args.patience) < 1 or not math.isfinite(args.lr)
            or not math.isfinite(args.weight_decay) or args.lr <= 0 or args.weight_decay < 0):
        p.error("Invalid training parameters")
    if not 0 <= args.joint_dropout <= 1:
        p.error("Invalid joint dropout")
    device = torch.device(args.device)
    require(device.type != "cuda" or torch.cuda.is_available(), "CUDA unavailable")
    quality, arrays, _, tables = audit(args.root)
    if args.verify:
        verify_run(args.verify, arrays, quality, device)
        return
    models = list(MODELS) if args.model == "both" else [args.model]
    files = [Path(__file__), HERE/"safer_quality.py", HERE/"masked_gcn_tcn.py", HERE/"baseline_model.py",
             HERE/"train_gcn_tcn.py", HERE/"real_data.py"]
    cfg = dict(mode="smoke" if args.smoke else "development", models=models, seed=args.seed,
               device=str(device), gpu=torch.cuda.get_device_name() if device.type=="cuda" else None,
               torch=str(torch.__version__), epochs=2 if args.smoke else args.epochs,
               deterministic_cudnn=args.deterministic, joint_dropout=args.joint_dropout,
               batch_size=args.batch_size, patience=args.patience, lr=args.lr, weight_decay=args.weight_decay,
               optimizer="AdamW", criterion="train-frequency weighted cross entropy", test_used=False,
               selection="highest validation macro F1, then lowest validation loss",
               windows_sha256=quality["windows_sha256"], code={f.name:checksum(f) for f in files})
    parent = args.output or args.root/"results/safer_training_v1"
    out = parent/(cfg["mode"]+"_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir(parents=True)
    write_json(out/"config.json", cfg)
    save(out/"quality", quality, tables)
    print("Output:", out, flush=True)
    results = [fit(out, name, arrays, cfg, device) for name in models]
    write_rows(out/"comparison.csv", results)
    write_json(out/"comparison.json", results)
    comparison_plot(out, cfg)
    write_json(out/"receipt.json", {str(f.relative_to(out)):checksum(f)
                                    for f in sorted(out.rglob("*")) if f.is_file()})
    print("Completed", cfg["mode"], out, flush=True)


if __name__ == "__main__":
    main()
