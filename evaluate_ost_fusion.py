"""Replay SAFER + UP-Fall data construction using the local Open-ScientistTwo checkout."""
import argparse
from datetime import datetime
from pathlib import Path
import shutil

from replay_ost_safer import engine, OST, REV, HERE
from real_data import checksum, write_json
from safer_quality import read, require


def run(folder):
    folder = folder.resolve()
    manifest = folder / "windows.json"
    digest = checksum(manifest)
    for name, expected in read(manifest)["code"].items():
        require(checksum(HERE / name) == expected, "Changed builder " + name)
    audits = engine(OST.resolve())
    audit = folder / "audit" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    dst = audit / "snapshot"
    dst.mkdir(parents=True)
    for name in ("model.py", "data.py", "eval.py", "task_spec.json"):
        shutil.copyfile(HERE / "ost_fusion" / name, dst / name)
    for name in ("causal_occlusion_recovery.py", "webots_pose_association.py"):
        shutil.copyfile(HERE / name, dst / name)
    shutil.copyfile(HERE / "ost_upfall/model.py", dst / "screening.py")
    write_json(dst / "config.json", dict(folder=str(folder), manifest=digest))
    lock = audits.hashes(dst)
    hashes = {p.name: checksum(p) for p in dst.iterdir() if p.is_file()}
    print("Open-ScientistTwo replay", audit, flush=True)
    result = audits.evaluate(dst, mode="full", split="validation")
    audits.protect(dst, lock)
    write_json(audit / "audit.json", result)
    print(result, flush=True)
    value = result["leakage_checks_failed"]
    claims = [dict(label="split_audit", snapshot="snapshot", files=hashes,
                   model_sha256=hashes["model.py"], mode="full", split="validation",
                   extra=False, metric="leakage_checks_failed", value=value)]
    write_json(audit / "claims.json", claims)
    report = audit / "report.md"
    report.write_text("# Development data replay\n\n| Experiment | Failed checks |\n"
                      f"| --- | ---: |\n| split_audit | {value:.9f} |\n", encoding="ascii")
    n = audits.verify_claims(audit, audit / "claims.json", report)
    audits.protect(dst, lock)
    require(n == 1 and value == 0 and checksum(manifest) == digest,
            "Audit failed. See " + str(audit))
    write_json(folder / "verification.json", dict(status="PASS", engine=REV, test_used=False,
               verified_claims=n, audit=str(audit.relative_to(folder)), manifest=digest,
               audit_sha256=checksum(audit / "audit.json"), **result))
    print("Verified", folder / "verification.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    run(parser.parse_args().folder)
