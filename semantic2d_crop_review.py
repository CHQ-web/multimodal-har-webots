"""Plot fixed-denominator coverage and select paired, same-frame inspection images."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from extract_semantic2d import BASE, checksum, decode, index, read, write_json
from tracking_video import BG, WHITE, text
from visualize_mot_abc import Replay


def chart(dest, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, ax = plt.subplots(figsize=(11.6, 5.6))
    fig.subplots_adjust(left=.07, bottom=.22, right=.98, top=.76)
    fig.text(.07, .9, "Skeleton coverage by tracked box height", color="#193348",
             fontsize=19, weight="bold")
    fig.text(.07, .835, "Semantic2D lobby   /   Same tracks and frames   /   At least 6 valid joints per box",
             color="#465d71", fontsize=11)
    groups = [("A", "Full frame", "#708da9"), ("B", "Crop fallback", "#038176"),
              ("C", "Crop + spatial checks", "#b45b20")]
    table = {(r["subset"], r["group"]): r for r in rows}
    pairs = [("all", "All boxes"), ("lt64", "< 64 px"), ("64_127", "64 to < 128 px"),
             ("ge128", "≥ 128 px")]
    selected = [(key, name) for key, name in pairs if (key, "A") in table]
    x = np.arange(len(selected))
    for i, (g, label, c) in enumerate(groups):
        rates = [table[key, g]["coverage_pct"] for key, _ in selected]
        bars = ax.bar(x+.26*(i-1), rates, width=.236, label=f"{g}   {label}", color=c)
        ax.bar_label(bars, labels=[f"{rate:.2f}" if rate < 1 else f"{rate:.1f}" for rate in rates],
                     padding=3, fontsize=10, color="#193348")
    ax.set_xticks(x, [f"{name}\nn = {table[key, 'A']['track_rows']:,}" for key, name in selected])
    ax.set_ylim(0, 107)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.yaxis.set_major_formatter(PercentFormatter(100))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e0e8ef")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0, pad=7, colors="#34485b")
    fig.legend(loc="lower left", bbox_to_anchor=(.06, .018), ncol=3, frameon=False, fontsize=11)
    fig.savefig(dest, dpi=150)
    plt.close(fig)


def select_examples(rows):
    choices = {}
    for r in rows:
        label = r["decision"]
        if label == "recovered":
            if r["size"] != "lt64" or int(r["C_near_duplicate"]):
                continue
            label = "small"
        elif label not in ("filtered", "alternative"):
            continue
        score = (int(r["B_near_duplicate"]), int(r["B"]), float(r["height"]))
        if label not in choices or score > choices[label][0]:
            choices[label] = (score, r)
    return {name: v[1] for name, v in choices.items()}


def render(root, folder):
    summary = read(folder/"summary.json")
    for name, h in summary["sha256"].items():
        if checksum(folder/name) != h:
            raise ValueError("Changed ablation output " + name)
    chart(folder/"comparison.png", read(folder/"comparison.json"))
    archive, meta, frames, fps = index(root)
    baseline = root/"processed/semantic2d_visual_v1/poses.jsonl"
    cfg = read(folder/"cache_config.json")
    if cfg["source"] != meta or checksum(baseline) != cfg["baseline"]["poses.jsonl"]:
        raise ValueError("Changed baseline")
    with (folder/"frame_audit.csv").open(encoding="utf8") as fp:
        examples = select_examples(csv.DictReader(fp))
    needed = {int(r["frame"]) for r in examples.values()}
    data = []
    for path in [baseline, folder/"poses_B.jsonl", folder/"poses_C.jsonl"]:
        with path.open(encoding="utf8") as fp:
            data.append({i:json.loads(line) for i, line in enumerate(fp) if i in needed})
    stats = {r["group"]: r["adequate"] for r in summary["groups"]}
    stats["track_rows"] = summary["groups"][0]["track_rows"]
    info = dict(name="Semantic2D   /   Lobby", frames=summary["frames"], fps=fps, stats=stats)
    files = ["comparison.png"]
    with archive.open("rb") as stream:
        for label, r in examples.items():
            i, tid = int(r["frame"]), int(r["track_id"])
            recs = [seq[i] for seq in data]
            if any(f["rgb_ns"] != int(frames[i]["rgb_ns"]) for f in recs):
                raise ValueError("Misaligned preview")
            group = [{t["track_id"]:t for t in f["tracks"]} for f in recs]
            canvas, _, _ = Replay(info).draw(i, decode(stream, frames[i]), group, tid)
            # Replace the MOT constant-rate footer with the actual ROS timestamp.
            canvas[1002:1052, 810:] = BG
            note = f"RGB index {i}     Source time {recs[0]['timestamp_s']:.3f} s"
            text(canvas, note, 1890, 1033, 23, WHITE, "mono", True)
            name = f"example_{label}.png"
            if not cv2.imwrite(str(folder/name), canvas):
                raise OSError("Cannot write example")
            files.append(name)
            print(name, "frame", i, "track", tid)
    write_json(folder/"review.json", dict(examples=examples, scores_sha256=checksum(folder/"summary.json"),
                                          sha256={n: checksum(folder/n) for n in files}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=BASE)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    render(args.root, args.output or args.root/"results/semantic2d_crop_ablation_v1")
