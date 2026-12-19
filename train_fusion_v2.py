"""Second-round real data training. Use the local Open-ScientistTwo runner and replay."""
import argparse
import hashlib
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from load_fusion_v2 import load_fusion
from real_data import BASE, CLASSES, checksum, write_json
from replay_ost_safer import engine, HERE, REV, OST
from safer_quality import read, require
from train_gcn_tcn import classification_metrics, save_plots
from train_safer_gcn_tcn import MODELS, setup_run, score_saved, criterion_for, write_rows

DATA = BASE / "processed/safer_upfall_v2/20261218_120925_053245"
PARENT = BASE / "results/fusion_training_v2"
FILES = ("train_fusion_v2.py", "load_fusion_v2.py", "train_safer_gcn_tcn.py",
         "train_gcn_tcn.py", "baseline_model.py", "masked_gcn_tcn.py", "real_data.py",
         "safer_quality.py", "replay_ost_safer.py")


def tensor_data(d):
    return tuple(torch.from_numpy(d[k]).cuda() for k in ("X", "motion", "y"))


def epoch_dropout(order, visible, cfg, epoch):
    """Use the SAFER batch RNG sequence, returning a mask in dataset order."""
    rng = torch.Generator().manual_seed(1000000 + cfg["seed"] + epoch)
    drop = torch.zeros_like(visible)
    for ids in order.split(cfg["batch_size"]):
        rate = torch.rand((len(ids), 1, 1), generator=rng) * cfg["joint_dropout"]
        draws = torch.rand((len(ids), *visible.shape[1:]), generator=rng)
        drop.index_copy_(0, ids, draws < rate)
    return drop.logical_and_(visible)


class TrainingStep:
    """Capture a fixed-size batch on CUDA. Only real batches advance AdamW."""
    def __init__(self, model, train, criterion, cfg):
        self.model, self.train, self.loss = model, train, criterion
        self.opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"],
                                     capturable=True, foreach=True)
        self.ids = torch.empty(cfg["batch_size"], dtype=torch.long, device="cuda")
        self.total = torch.zeros((), device="cuda", dtype=torch.float64)
        self.graph = None
        self.capture = cfg["cuda_graph"]
        self.steps = 0

    def update(self, ids):
        x, m, y = (t.index_select(0, ids) for t in self.train)
        self.opt.zero_grad(set_to_none=False)
        loss = self.loss(self.model(x, m), y)
        loss.backward()
        self.opt.step()
        self.total.add_(loss.detach().double() * self.loss.weight[y].sum())

    def epoch(self, order):
        self.model.train()
        self.total.zero_()
        for ids in order.split(len(self.ids)):
            if not self.capture or self.steps < 8 or len(ids) != len(self.ids):
                self.update(ids)
            else:
                self.ids.copy_(ids)
                if self.graph is None:
                    self.graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
                        self.update(self.ids)
                self.graph.replay()
            self.steps += 1
        first = next(iter(self.model.parameters()))
        require(self.opt.state[first]["step"].item() == self.steps, "AdamW update count")
        value = (self.total / self.loss.weight[self.train[2]].double().sum()).item()
        require(math.isfinite(value), "Nonfinite training loss")
        return value


@torch.no_grad()
def validation(model, val, criterion, batch_size):
    model.eval()
    x, m, y = val
    logits = torch.cat([model(a, b) for a, b in zip(x.split(batch_size), m.split(batch_size))])
    loss = criterion(logits, y).item()
    require(math.isfinite(loss), "Nonfinite validation")
    scores = classification_metrics(y.cpu().numpy(), logits.argmax(1).cpu().numpy())
    return loss, scores


def fit(out, name, arrays, cfg, *, arm=None, mask_fn=None):
    tag = arm or name
    folder = out / tag
    folder.mkdir()
    setup_run(cfg)
    torch.cuda.reset_peak_memory_stats()
    device = torch.device("cuda")
    train, val = (tensor_data(arrays[s]) for s in ("train", "validation"))
    criterion, weights = criterion_for(arrays["train"]["y"], device)
    model = MODELS[name]().cuda()
    step = TrainingStep(model, train, criterion, cfg)
    augment = mask_fn is not None or cfg["joint_dropout"] > 0
    if augment:
        original = train[0].clone()
        visible = torch.from_numpy(arrays["train"]["X"][..., 3]) > .5
        n_visible = int(visible.numpy().sum())
        masks = []
    # Match the shuffled DataLoader's generator consumption, including its iterator seed.
    order_loader = torch.utils.data.DataLoader(range(len(train[2])), batch_size=len(train[2]),
                     shuffle=True, generator=torch.Generator().manual_seed(cfg["seed"]))
    history, best, selected = [], (-1., -math.inf), 0
    start = time.perf_counter()
    for epoch in range(1, cfg["epochs"] + 1):
        order = list(order_loader)[0]
        if augment:
            if mask_fn is None:
                drop, details = epoch_dropout(order, visible, cfg, epoch), {}
            else:
                drop, details = mask_fn(order, visible, cfg, epoch, tag)
            # Keep the captured input address stable, always restore the clean data first.
            train[0].copy_(original).masked_fill_(drop.cuda().unsqueeze(-1), 0)
            count = int(drop.numpy().sum())
            require(int(torch.count_nonzero(train[0][..., 3])) == n_visible-count,
                    "Unexpected augmented visibility")
            masks.append(dict(epoch=epoch, visible=n_visible, dropped=count,
                         order_sha256=hashlib.sha256(order.numpy()).hexdigest(),
                         mask_sha256=hashlib.sha256(drop.numpy()).hexdigest(), **details))
            write_rows(folder / "training_masks.csv", masks)
        train_loss = step.epoch(order.cuda())
        loss, metrics = validation(model, val, criterion, cfg["batch_size"])
        score = metrics["macro_f1"], -loss
        history.append(dict(epoch=epoch, train_loss=train_loss, validation_loss=loss,
                            validation_accuracy=metrics["accuracy"], validation_macro_f1=score[0]))
        if score > best:
            best, selected = score, epoch
            tmp = folder / "best.tmp"
            torch.save(dict(model=name, state_dict=model.state_dict(), epoch=epoch, classes=list(CLASSES),
                            windows_sha256=cfg["windows_sha256"]), tmp)
            tmp.replace(folder / "best.pth")
        write_rows(folder / "history.csv", history)
        msg = (f"{tag} epoch {epoch}/{cfg['epochs']} train={train_loss:.5f} val={loss:.5f} "
               f"accuracy={metrics['accuracy']:.5f} macro_f1={score[0]:.5f} best={selected} "
               f"elapsed={time.perf_counter()-start:.1f}s")
        with (out / "progress.log").open("a", encoding="utf8") as log:
            print(msg, file=log)
        if epoch - selected >= cfg["patience"]:
            break
    elapsed = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated() / 2**20
    epoch, scores, pred, probs, people = score_saved(folder, name, arrays, cfg, device)
    require(epoch == selected and abs(scores["macro_f1"] - best[0]) < 1e-10, "Checkpoint replay")
    d = arrays["validation"]
    write_rows(folder / "per_subject.csv", people)
    write_rows(folder / "validation_predictions.csv", [
        dict(index=i, domain=d["domain"][i], subject=d["subject"][i], scene=d["scene"][i],
             track=d["track"][i], end_25hz=d["end"][i], label=CLASSES[d["y"][i]],
             prediction=CLASSES[pred[i]], **{"p_"+k: float(v) for k, v in zip(CLASSES, probs[i])})
        for i in range(len(pred))])
    domains = {}
    for domain in ("SAFER", "UP-Fall"):
        take = d["domain"] == domain
        domains[domain] = classification_metrics(d["y"][take], pred[take])
    result = dict(model=name, best_epoch=epoch, epochs_run=len(history), validation=scores,
                  by_domain=domains, training_seconds=elapsed, peak_allocated_mib=peak,
                  parameters=sum(p.numel() for p in model.parameters()), test_used=False,
                  class_weights=weights.cpu().tolist(), optimizer_steps=step.steps,
                  checkpoint_sha256=checksum(folder / "best.pth"))
    write_json(folder / "metrics.json", result)
    save_plots(folder, history, result)
    return dict(model=name, best_epoch=epoch, epochs_run=len(history), accuracy=scores["accuracy"],
                macro_f1=scores["macro_f1"], mean_subject_accuracy=scores["mean_subject_accuracy"],
                **{k+"_f1": scores["per_class"][k]["f1"] for k in CLASSES},
                **{k+"_macro_f1": v["macro_f1"] for k, v in domains.items()})


def worker(out):
    cfg = read(out / "config.json")
    require(not cfg["test_used"] and cfg["models"] == list(MODELS), "Wrong training config")
    require(cfg["code"] == {f:checksum(HERE / f) for f in FILES}, "Changed training code")
    folder = Path(cfg["data"])
    require(checksum(folder / "windows.json") == cfg["windows_sha256"], "Changed manifest")
    arrays = load_fusion(folder)
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        results = [fit(out, name, arrays, cfg) for name in cfg["models"]]
    write_rows(out / "comparison.csv", results)
    write_json(out / "comparison.json", results)
    write_json(out / "receipt.json", {str(f.relative_to(out)): checksum(f)
               for f in sorted(out.rglob("*")) if f.is_file()})


def launch(args):
    engine(OST.resolve())
    from open_scientisttwo.runner import execute
    require(torch.cuda.is_available(), "CUDA unavailable")
    folder = args.data.resolve()
    manifest = checksum(folder / "windows.json")
    receipt = read(folder / "verification.json")
    require(receipt["manifest"] == manifest and receipt["status"] == "PASS"
            and receipt["test_used"] is False, "Expected verified fusion data")
    out = PARENT / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    cfg = dict(mode="development", models=list(MODELS), seed=2026, epochs=100, batch_size=32,
               patience=15, lr=.001, weight_decay=.0001, optimizer="AdamW capturable foreach",
               criterion="train-frequency weighted cross entropy", joint_dropout=args.joint_dropout,
               selection="highest combined validation macro F1, then lowest validation loss",
               gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), device="cuda",
               cuda_graph=not args.eager, deterministic_cudnn=False, test_used=False, engine=REV,
               windows_sha256=manifest, data=str(folder), code={f:checksum(HERE / f) for f in FILES})
    write_json(out / "config.json", cfg)
    print("Output", out, flush=True)
    print("Monitor", out / "progress.log", flush=True)
    execute([sys.executable, "-B", "-u", str(HERE / "train_fusion_v2.py"), "--worker", str(out)],
            HERE, timeout=14400)
    print(read(out / "comparison.json"), flush=True)
    execute([sys.executable, "-B", str(HERE / "verify_fusion_training.py"), str(out)], HERE, timeout=1800)
    print("Verified", out / "verification.json", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--joint-dropout", type=float, choices=(0., .4), default=0.,
                        help="Per-window maximum additional joint dropout for C/D")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--eager", action="store_true", help="Disable graph replay")
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
    else:
        launch(args)
