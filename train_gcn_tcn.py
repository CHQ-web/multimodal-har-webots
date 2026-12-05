"""Train the Baseline A GCN-TCN on labelled Webots train/validation windows only."""

import argparse
import csv
import hashlib
import json
import random
from datetime import datetime
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from baseline_model import GCN_TCN


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
CLASSES = ("Walking", "Standing", "Sitting")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def load_split(dataset_dir, split, summary):
    path = dataset_dir / f"{split}_dataset.npz"
    expected_hash = summary["splits"][split]["sha256"]
    if sha256(path) != expected_hash:
        raise RuntimeError(f"Dataset checksum mismatch: {path}")
    with np.load(path, allow_pickle=False) as file:
        data = {name: file[name] for name in file.files}
    x, motion, y = data["X"], data["motion"], data["y"]
    if x.shape != (len(y), 32, 17, 4) or motion.shape != (len(y), 32, 4) or y.ndim != 1:
        raise RuntimeError(f"Unexpected input shape in {split}")
    if set(y.tolist()) != {0, 1, 2} or not np.isfinite(x).all() or not np.isfinite(motion).all():
        raise RuntimeError(f"Missing class or invalid data in {split}")
    if not np.isin(x[..., 3], [0.0, 1.0]).all():
        raise RuntimeError(f"Invalid missing-joint mask in {split}")
    if not all(str(scene).startswith(f"webots_{split}_") for scene in data["scene_ids"]):
        raise RuntimeError(f"Unexpected scene IDs in {split}; test and pilot are excluded")
    dataset = TensorDataset(torch.from_numpy(x.astype(np.float32, copy=False)),
                            torch.from_numpy(motion.astype(np.float32, copy=False)),
                            torch.from_numpy(y.astype(np.int64, copy=False)))
    return data, dataset


def classification_metrics(true, predicted):
    true = np.asarray(true, dtype=np.int64)
    predicted = np.asarray(predicted, dtype=np.int64)
    cm = np.zeros((3, 3), dtype=np.int64)
    np.add.at(cm, (true, predicted), 1)
    tp = np.diag(cm).astype(float)
    support, predicted_count = cm.sum(axis=1), cm.sum(axis=0)
    precision = np.divide(tp, predicted_count, out=np.zeros(3), where=predicted_count > 0)
    recall = np.divide(tp, support, out=np.zeros(3), where=support > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(3), where=(precision + recall) > 0)
    return {"accuracy": float(tp.sum() / max(len(true), 1)), "macro_f1": float(f1.mean()),
            "confusion_matrix": cm.tolist(),
            "per_class": {name: {"precision": float(precision[i]), "recall": float(recall[i]),
                                  "f1": float(f1[i]), "support": int(support[i])}
                          for i, name in enumerate(CLASSES)}}


def train_epoch(model, loader, optimizer, criterion, class_weights, device):
    model.train()
    numerator, denominator = 0.0, 0.0
    for x, motion, label in loader:
        x, motion, label = x.to(device), motion.to(device), label.to(device)
        optimizer.zero_grad(set_to_none=True)
        output = model(x, motion)
        loss = criterion(output, label)
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss")
        loss.backward()
        optimizer.step()
        weight_sum = float(class_weights[label].sum().item())
        numerator += float(loss.item()) * weight_sum
        denominator += weight_sum
    return numerator / max(denominator, 1e-8)


def evaluate(model, loader, criterion, class_weights, device):
    model.eval()
    true, predicted, probabilities = [], [], []
    numerator, denominator = 0.0, 0.0
    with torch.no_grad():
        for x, motion, label in loader:
            x, motion, label = x.to(device), motion.to(device), label.to(device)
            output = model(x, motion)
            loss = criterion(output, label)
            weight_sum = float(class_weights[label].sum().item())
            numerator += float(loss.item()) * weight_sum
            denominator += weight_sum
            true.extend(label.cpu().tolist())
            predicted.extend(output.argmax(dim=1).cpu().tolist())
            probabilities.extend(output.softmax(dim=1).cpu().tolist())
    metrics = classification_metrics(true, predicted)
    metrics["loss"] = numerator / max(denominator, 1e-8)
    return metrics, np.asarray(predicted), np.asarray(probabilities)


def save_plots(out, history, metrics):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [row["epoch"] for row in history]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(epochs, [row["train_loss"] for row in history], label="Training", color="#285A91", linewidth=2)
    ax.plot(epochs, [row["validation_loss"] for row in history], label="Validation", color="#BA603B", linewidth=2)
    ax.set(xlabel="Epoch", ylabel="Weighted cross-entropy", title="GCN-TCN learning curves")
    ax.grid(alpha=0.22); ax.legend()
    fig.tight_layout(); fig.savefig(out / "loss_curve.png", dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(epochs, [row["validation_macro_f1"] for row in history], color="#285A91", linewidth=2)
    ax.axvline(metrics["best_epoch"], linestyle="--", color="#BA603B", label="Selected epoch")
    ax.set(xlabel="Epoch", ylabel="Validation Macro-F1", ylim=(0, 1.05), title="Validation Macro-F1")
    ax.grid(alpha=0.22); ax.legend()
    fig.tight_layout(); fig.savefig(out / "macro_f1_curve.png", dpi=180); plt.close(fig)

    cm = np.asarray(metrics["validation"]["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(6, 5))
    plot = ax.imshow(cm, cmap="Blues", vmin=0)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "#172C40")
    ax.set(xticks=range(3), yticks=range(3), xticklabels=CLASSES, yticklabels=CLASSES,
           xlabel="Predicted class", ylabel="True class", title="Validation window confusion matrix")
    fig.colorbar(plot, ax=ax, label="Window count")
    fig.tight_layout(); fig.savefig(out / "validation_confusion_matrix.png", dpi=180); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=RESULTS / "training_dataset")
    parser.add_argument("--output-dir", type=Path, help="Dedicated new run directory under experiments/results/training")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--smoke-test", action="store_true", help="One real forward/backward optimizer step; no saved model or full training.")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.patience) < 1 or args.lr <= 0 or args.weight_decay < 0:
        parser.error("Invalid training hyperparameters")

    set_seed(args.seed)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    dataset_dir = args.dataset_dir.resolve()
    summary = json.loads((dataset_dir / "dataset_summary.json").read_text(encoding="utf-8"))
    if not summary.get("test_untouched"):
        raise RuntimeError("Expected a train/validation-only dataset")
    train_data, train_set = load_split(dataset_dir, "train", summary)
    val_data, val_set = load_split(dataset_dir, "validation", summary)
    if set(train_data["scene_ids"]) & set(val_data["scene_ids"]):
        raise RuntimeError("Train/validation scene overlap")

    train_labels = train_data["y"]
    counts = np.bincount(train_labels, minlength=3)
    weights = len(train_labels) / (len(CLASSES) * counts)
    class_weights = torch.tensor(weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, generator=generator, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=0)
    model = GCN_TCN(num_classes=3).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    params = sum(p.numel() for p in model.parameters())
    print(f"Device: {device} | train windows: {len(train_set)} | validation windows: {len(val_set)} | parameters: {params}", flush=True)
    print(f"Training class counts: {dict(zip(CLASSES, counts.tolist()))}", flush=True)
    print(f"Class weights (train only): {dict(zip(CLASSES, weights.tolist()))}", flush=True)

    if args.smoke_test:
        x, motion, label = next(iter(train_loader))
        x, motion, label = x.to(device), motion.to(device), label.to(device)
        optimizer.zero_grad(set_to_none=True)
        output = model(x, motion)
        loss = criterion(output, label)
        loss.backward()
        optimizer.step()
        if output.shape != (len(label), 3) or not torch.isfinite(loss):
            raise RuntimeError("Failed training shape/gradient smoke test")
        print(f"Smoke test: {tuple(output.shape)}, finite loss={loss.item():.6f}, optimizer step OK; no checkpoint saved.")
        return

    run_id = datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    training_root = RESULTS / "training"
    out = (args.output_dir or training_root / run_id).resolve()
    if not out.is_relative_to(training_root.resolve()) or out == training_root.resolve():
        parser.error("Output must be a dedicated run directory under experiments/results/training")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite previous training run: {out}")
    out.mkdir(parents=True, exist_ok=True)

    config = {
        "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr, "weight_decay": args.weight_decay,
        "early_stop_patience": args.patience, "seed": args.seed, "model": "GCN_TCN", "parameters": params,
        "class_labels": dict(enumerate(CLASSES)), "train_class_counts": counts.tolist(), "class_weights": weights.tolist(),
        "selection_metric": "validation_macro_f1_then_weighted_loss", "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "torch_version": str(torch.__version__), "model_source_sha256": sha256(ROOT / "baseline_model.py"),
        "training_source_sha256": sha256(Path(__file__)), "dataset_dir": str(dataset_dir),
        "dataset_sha256": {s: summary["splits"][s]["sha256"] for s in ("train", "validation")},
        "test_untouched": True,
        "evaluation_scope": "quality-filtered validation windows, not person-frame end-to-end results",
    }
    (out / "training_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    history = []
    best_f1, best_loss, best_epoch, stale = -1.0, float("inf"), 0, 0
    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with (out / "training_history.csv").open("w", newline="", encoding="utf-8") as file:
        fields = ["epoch", "train_loss", "validation_loss", "validation_accuracy", "validation_macro_f1"]
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            training_loss = train_epoch(model, train_loader, optimizer, criterion, class_weights, device)
            val_metrics, _, _ = evaluate(model, val_loader, criterion, class_weights, device)
            row = {"epoch": epoch, "train_loss": training_loss, "validation_loss": val_metrics["loss"],
                   "validation_accuracy": val_metrics["accuracy"], "validation_macro_f1": val_metrics["macro_f1"]}
            history.append(row)
            writer.writerow(row); file.flush()
            f1, loss = val_metrics["macro_f1"], val_metrics["loss"]
            better = f1 > best_f1 + 1e-8 or (abs(f1 - best_f1) <= 1e-8 and loss < best_loss - 1e-6)
            if better:
                best_f1, best_loss, best_epoch, stale = f1, loss, epoch, 0
                torch.save({"model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                            "epoch": epoch, "validation_macro_f1": f1, "config": config}, out / "best_model.pth")
            else:
                stale += 1
            print(f"Epoch {epoch:02d}/{args.epochs} | loss {training_loss:.4f} | val loss {loss:.4f} | "
                  f"val acc {val_metrics['accuracy']:.2%} | macro-F1 {f1:.4f}{' | best' if better else ''}", flush=True)
            if stale >= args.patience:
                print(f"Early stopping after {epoch} epochs", flush=True)
                break

    checkpoint = torch.load(out / "best_model.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    metrics, predicted, probabilities = evaluate(model, val_loader, criterion, class_weights, device)
    with (out / "validation_predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["scene_id", "track_id", "start_frame", "end_frame", "true_label", "predicted_label",
                         "p_walking", "p_standing", "p_sitting"])
        for i, label in enumerate(val_data["y"]):
            writer.writerow([val_data["scene_ids"][i], val_data["track_ids"][i], val_data["start_frames"][i],
                             val_data["end_frames"][i], int(label), int(predicted[i]), *probabilities[i]])
    report = {"status": "completed_train_validation_only", "best_epoch": best_epoch, "epochs_run": len(history),
              "validation": metrics, "training_elapsed_seconds": time.perf_counter() - started,
              "peak_training_torch_memory_mib": torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else None,
              "test_untouched": True, "checkpoint_sha256": sha256(out / "best_model.pth")}
    (out / "training_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    save_plots(out, history, report)
    print(json.dumps(report, indent=2))
    print(f"Training complete: {out}")


if __name__ == "__main__":
    main()
