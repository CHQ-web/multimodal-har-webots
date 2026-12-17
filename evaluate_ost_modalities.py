"""Paired Open-ScientistTwo evaluation of independently fitted arms and frozen-C interventions."""
import argparse
import csv
from datetime import datetime
from pathlib import Path
import shutil

from real_data import BASE, checksum, table, write_json
from safer_quality import read, require
from replay_ost_safer import ARCHIVE, HERE, LEVELS, MEASURES, OST, REV, TASK, engine, summarize

SPEC = HERE/"ost_modalities"
ARMS = {"E1": "reference", "E2": "skeleton_only", "E3": "motion_only",
        "C_no_box": "reference", "C_no_pose": "reference"}


def validate_training(folder, h, single):
    receipt = {k.replace("\\", "/"): v for k,v in read(folder/"receipt.json").items()}
    names = ["skeleton_only", "motion_only"] if single else ["reference"]
    files = ["config.json"] + [f"{name}/{f}" for name in names
                              for f in ("metrics.json","best.pth","validation_predictions.csv")]
    for f in files:
        require(checksum(folder/f) == receipt[f], "Changed training artifact "+f)
    cfg = read(folder/"config.json")
    require(cfg["windows_sha256"] == h["windows"] and not cfg["test_used"] and
            cfg["mode"] == "development" and cfg["joint_dropout"] == .4 and cfg["batch_size"] == 32,
            "Unexpected validation protocol")
    if single:
        require(cfg["input_ablation"] and cfg["reference_c_sha256"] == h["weights"]["C"],
                "Different reference C")
    else:
        require(checksum(folder/"reference/best.pth") == h["weights"]["C"], "Not original C")
    return cfg


def make_snapshot(dest, root, arm, folder, cfg, device):
    dest.mkdir(parents=True)
    for f in ("model.py", "baseline_paper.md", "task_spec.json"):
        shutil.copyfile(SPEC/f, dest/f)
    for f in ("data.py","eval.py"):
        shutil.copyfile(TASK/f, dest/f)
    shutil.copyfile(TASK/"model.py", dest/"prediction.py")
    for f in ("baseline_model.py","masked_gcn_tcn.py","safer_modalities.py","train_gcn_tcn.py"):
        require(checksum(HERE/f) == cfg["code"][f], "Changed model or metric source: "+f)
        shutil.copyfile(HERE/f, dest/f)
    info = read(folder/"metrics.json")
    require(info["model"] == ARMS[arm] and info["checkpoint_sha256"] == checksum(folder/"best.pth")
            and not info["test_used"], "Unexpected training metadata")
    write_json(dest/"config.json", dict(group=arm, epoch=info["best_epoch"],
               manifest=str(root/"processed/safer_cuda/497ada303735dea1/windows.json"),
               windows=cfg["windows_sha256"], weights=str(folder/"best.pth"),
               weight_sha=info["checkpoint_sha256"], device=device))
    return {f.name:checksum(f) for f in dest.iterdir()}, info


def check_arm(arm, rows, info, reference):
    keys = {(p,s) for p in LEVELS for s in range(2026,2031 if p else 2027)}
    require(len(rows) == 26 and {(r["extra_pct"],r["seed"]) for r in rows} == keys
            and all(r["model"] == arm for r in rows), "Incomplete arm")
    base = next(r for r in rows if not r["extra_pct"])
    if arm in ("E1","E2","E3"):
        for key in ("macro_f1","accuracy"):
            require(abs(base[key]-info["validation"][key]) <= 1e-12, "Training score mismatch")
    if arm == "E1":
        require(set(reference) == keys, "Invalid C archive")
        for row in rows:
            old = reference[row["extra_pct"],row["seed"]]
            for k in MEASURES:
                require(abs(row[k]-float(old[k])) <= 1e-12, "C replay mismatch: "+k)
    if arm in ("E3","C_no_pose"):
        require(all(r[k] == base[k] for r in rows for k in MEASURES if k!="total_missing_pct"),
                "Motion-only result changed under pose dropout")


def paired_clean(original, singles, summary):
    """Compare saved clean window predictions for the three trained models."""
    predictions = {}
    for arm in ("E1","E2","E3"):
        folder = original if arm=="E1" else singles
        with (folder/ARMS[arm]/"validation_predictions.csv").open(encoding="utf-8-sig",newline="") as f:
            rows = list(csv.DictReader(f))
        key = ("index","subject","scene","track","end_25hz","label")
        d = {tuple(r[k] for k in key): int(r["prediction"]==r["label"]) for r in rows}
        clean = next(r for r in summary if r["model"]==arm and r["extra_pct"]==0)
        require(len(rows)==len(d)==1070 and abs(sum(d.values())/len(d)-clean["accuracy"]) < 1e-12,
                "Wrong validation predictions")
        predictions[arm] = d
    both = predictions["E1"]
    for arm in ("E2","E3"):
        single = predictions[arm]
        require(single.keys()==both.keys(), "Unpaired validation windows")
        people = {k[1] for k in both}
        gains = [sum(both[k]-single[k] for k in both if k[1]==pid) for pid in people]
        yield dict(comparison="E1 vs "+arm, both_correct=sum(both[k]*single[k] for k in both),
                   only_E1_correct=sum(both[k]>single[k] for k in both),
                   only_single_correct=sum(both[k]<single[k] for k in both),
                   both_wrong=sum(not (both[k] or single[k]) for k in both),
                   people_E1_wins=sum(g>0 for g in gains), people_tied=gains.count(0),
                   people_single_wins=sum(g<0 for g in gains))


def plot(out, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    palette = ["#15675f","#355da0","#b65621"]
    fig, (a,b) = plt.subplots(1,2, figsize=(12,5))
    fig.subplots_adjust(left=.075,right=.98,top=.79,bottom=.23,wspace=.24)
    fig.text(.075,.91,"What do pose and box features contribute?",fontsize=18,weight="bold",color="#182f40")
    fig.text(.075,.85,"SAFER validation    /    1,070 windows    /    6 subjects    /    32 frames per window",
             fontsize=10,color="#486173")
    for ax, title, labels, ids in (
            (a,"Separate training",["Both (C)","Skeleton only","Box only"],["E1","E2","E3"]),
            (b,"Frozen C at inference",["Both (C)","Box disabled","Pose disabled"],["E1","C_no_box","C_no_pose"])):
        for i,(label,arm) in enumerate(zip(labels,ids)):
            rr = [r for r in summary if r["model"]==arm]
            y = 100*np.array([r["macro_f1"] for r in rr])
            sd = 100*np.array([r["macro_f1_sd"] for r in rr])
            ax.errorbar(list(LEVELS),y,yerr=sd,color=palette[i],label=label,marker="os^"[i],
                        markersize=5,linewidth=2, capsize=3)
        ax.set_title(title,loc="left",pad=8,weight="bold",fontsize=12)
        ax.set(ylim=(0,101),xticks=list(LEVELS),xlabel="Additional visible joints removed (%)",
               ylabel="Macro-F1 (%)")
        ax.grid(axis="y",alpha=.21)
        ax.spines[["top","right"]].set_visible(False)
        ax.legend(loc="upper center",bbox_to_anchor=(.5,-.2),frameon=False,ncol=3,fontsize=9)
    fig.text(.075,.018,"Error bars show one SD over five paired masks per nonzero level. Training seeds were not repeated.",
             fontsize=9,color="#486173")
    fig.savefig(out/"modalities.png",dpi=180)
    fig.savefig(out/"modalities.pdf")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--training", required=True, type=Path, help="Finished train_safer_modalities run")
    p.add_argument("--root", type=Path, default=BASE)
    p.add_argument("--ost", type=Path, default=OST)
    p.add_argument("--device", choices=("cpu","cuda"), default="cuda")
    p.add_argument("--output", type=Path, default=HERE/"results/ost_modalities")
    a = p.parse_args()
    audits = engine(a.ost.resolve())
    root, singles = a.root.resolve(), a.training.resolve()
    h = read(root/ARCHIVE/"config.json")
    require(h["split"] == "validation" and h["windows_count"] == 1070, "Not validation")
    original = root/"results/safer_training_v2"/Path(h["augmented"]).name
    cfg = validate_training(singles, h, True)
    old = validate_training(original, h, False)
    for k in ("seed","lr","patience","weight_decay","epochs","optimizer","criterion","selection","deterministic_cudnn"):
        require(cfg[k] == old[k], "Unmatched training option: "+k)
    require(all(cfg["code"][k] == v for k,v in old["code"].items()), "Unmatched training source")
    with (root/ARCHIVE/"runs.csv").open(encoding="utf-8-sig",newline="") as f:
        reference = {(int(r["extra_pct"]),int(r["seed"])):r for r in csv.DictReader(f) if r["model"]=="C"}
    out = a.output.resolve()/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    print("Output:", out, flush=True)
    metric = audits.load_spec(SPEC)["primary_metric"]
    rows, claims, masks = [], [], set()
    report = ["# SAFER validation", "", "Equal mean across six joint dropout levels.",
              "E1 uses the original C weights. E2 and E3 were trained separately.",
              "C_no_box and C_no_pose disable one input at inference only.", "",
              "| Experiment | Mean Macro-F1 |","| --- | ---: |"]
    for arm, name in ARMS.items():
        dest = out/"snapshots"/arm
        folder = (original if name=="reference" else singles)/name
        files, info = make_snapshot(dest, root, arm, folder, cfg, a.device)
        lock = audits.hashes(dest)
        result = audits.evaluate(dest, mode="full", split="validation")
        audits.protect(dest, lock)
        masks.add(result["mask_sha256"])
        require(len(masks)==1, "Unpaired masks")
        check_arm(arm, result["rows"], info, reference)
        rows.extend(result["rows"])
        write_json(out/(arm+"_metrics.json"),result)
        claims.append(dict(label=arm, snapshot="snapshots/"+arm, files=files, model_sha256=files["model.py"],
                           mode="full", split="validation", extra=False, metric=metric, value=result[metric]))
        report.append(f"| {arm} | {result[metric]:.9f} |")
        print(f"{arm} epoch {info['best_epoch']} mean Macro-F1 {result[metric]:.6f}", flush=True)
    summary = summarize(rows, ARMS)
    pairs = list(paired_clean(original, singles, summary))
    for filename, values in [("runs.csv",rows),("summary.csv",summary),("paired_clean.csv",pairs)]:
        table(out/filename, values, list(values[0]))
    write_json(out/"claims.json",claims)
    (out/"report.md").write_text("\n".join(report)+"\n",encoding="ascii")
    print("Open-ScientistTwo verifying five snapshots ...",flush=True)
    n = audits.verify_claims(out,out/"claims.json",out/"report.md")
    require(n==len(ARMS),"Incomplete claim verification")
    plot(out,summary)
    write_json(out/"verification.json",dict(status="PASS",engine_commit=REV,mask_sha256=masks.pop(),
               verified_claims=n, split="validation", test_used=False, rows=len(rows),
               original_C_matched=26, training=str(singles), device=result["device"],
               adapter=checksum(Path(__file__)),summary_sha256=checksum(out/"summary.csv"),
               runs_sha256=checksum(out/"runs.csv")))
    print("PASS",out)


if __name__ == "__main__":
    main()
