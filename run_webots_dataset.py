"""Run generated Webots worlds and maintain a manifest of completed captures."""

import argparse
import json
import os
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parent
WEBOTS = ROOT / "webots"
DEFAULT_EXECUTABLE = Path(r"D:\Program Files\Webots\msys64\mingw64\bin\webots.exe")


def build_manifest():
    entries = []
    for config in sorted((WEBOTS / "scenarios").glob("*.json")):
        spec = json.loads(config.read_text(encoding="utf-8"))
        folder = ROOT / "data/simulation" / spec["scene"]
        summary = folder / "capture_summary.json"
        qa = folder / "qa_report.json"
        state = ("structural_QA_pass" if summary.exists() and qa.exists() else
                 ("captured_requires_QA" if summary.exists() else ("partial_capture" if folder.exists() else "planned")))
        entries.append({
            "scene": spec["scene"], "case": spec["case"], "split": spec["split"], "seed": spec["seed"],
            "motion_family": spec["motion_family"], "frames": spec["frames"],
            "actor_count": len(spec["actors"]), "state": state,
            "config": str(config.relative_to(ROOT)), "data": str(folder.relative_to(ROOT)),
            "summary": json.loads(summary.read_text(encoding="utf-8")) if summary.exists() else None,
            "qa": json.loads(qa.read_text(encoding="utf-8")) if qa.exists() else None,
        })
    path = ROOT / "data/simulation/dataset_manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"schema_version": 1, "sequences": entries}, indent=2), encoding="utf-8")
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="pilot", choices=("pilot", "train", "validation", "test"))
    parser.add_argument("--scene", action="append")
    parser.add_argument("--webots", type=Path, default=DEFAULT_EXECUTABLE)
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()

    env = os.environ.copy()
    env["PATH"] = str(ROOT / ".venv/Scripts") + os.pathsep + env["PATH"]
    for path in sorted((WEBOTS / "scenarios").glob("*.json")):
        spec = json.loads(path.read_text(encoding="utf-8"))
        if args.scene and spec["scene"] not in args.scene:
            continue
        if not args.scene and spec["split"] != args.split:
            continue
        folder = ROOT / "data/simulation" / spec["scene"]
        if (folder / "capture_summary.json").exists():
            print(f'Skip completed capture: {spec["scene"]}', flush=True)
            continue
        if folder.exists():
            print(f'Skip existing incomplete capture (preserved): {spec["scene"]}', flush=True)
            continue
        world = WEBOTS / "worlds" / f'{spec["scene"]}.wbt'
        print(f"Starting {world.name}", flush=True)
        subprocess.run([
            str(args.webots), "--mode=fast", "--no-rendering", "--batch", "--minimize",
            "--stdout", "--stderr", "--port=1248", str(world),
        ], env=env, cwd=ROOT, check=True, timeout=args.timeout)
        if not (folder / "capture_summary.json").exists():
            raise RuntimeError(f"Capture did not finish: {folder}")
        build_manifest()

    entries = build_manifest()
    print(f"Manifest: {len(entries)} configured sequences, "
          f"{sum(e['state'] in ('captured_requires_QA', 'structural_QA_pass') for e in entries)} captured", flush=True)


if __name__ == "__main__":
    main()
