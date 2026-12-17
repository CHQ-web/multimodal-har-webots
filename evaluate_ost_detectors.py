"""Score local detector caches and replay unchanged ByteTrack using Open-ScientistTwo."""
import argparse
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
import shutil
import time

import numpy as np

from collect_mot_detectors import ARMS, OUT, WEIGHTS
from extract_mot import SEQUENCES
from real_data import BASE, checksum, table, write_json
from replay_ost_safer import HERE, OST, REV, engine
from safer_quality import read, require


def snapshot(dest,root,cache,name,size):
    pilot = root/"processed/jrdb_alternative_pilot_v1"
    manifest = read(pilot/"manifest.json")["tracking"]
    dest.mkdir(parents=True)
    for f in ("eval.py","model.py","data.py","task_spec.json"):
        shutil.copyfile(HERE/"ost_detectors"/f,dest/f)
    sequences, times = {}, []
    for seq in SEQUENCES:
        spec = manifest[seq]
        record = read(cache/(seq+".json"))
        c = record["config"]
        original = read(root/"processed/mot_visual_v1"/seq/"config.json")
        require(c["archive"]==original["archive_sha256"] and c["index"]==original["index_sha256"]
                and c["frames"]==len(record["ms"])==len(record["counts"])==spec["frames"]
                and c["threshold"]==.1 and c["weights"]==WEIGHTS[name] and c["side"]==size
                and c["name"]==name and c["sequence"]==seq,"Prediction metadata mismatch")
        labels = pilot/seq/"gt_only.csv"
        sequences[seq] = dict(frames=c["frames"],fps=spec["fps"],positives=spec["target_boxes"],
                              gt=str(labels),gt_sha=checksum(labels),csv=str(cache/(seq+".csv")),
                              csv_sha=record["csv"],counts=record["counts"],inference=c)
        times.extend(record["ms"])
    write_json(dest/"config.json",dict(sequences=sequences,trackers=version("trackers"),
                                      supervision=version("supervision")))
    return float(np.median(times)),float(np.percentile(times,95))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=BASE)
    p.add_argument("--ost",type=Path,default=OST)
    p.add_argument("--cache",type=Path,default=OUT)
    p.add_argument("--output",type=Path,default=HERE/"results/ost_detectors")
    p.add_argument("--wait",type=int,default=0,help="Max seconds to wait for in-progress caches")
    a = p.parse_args()
    audits = engine(a.ost.resolve())
    out = a.output.resolve()/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    print("Output:",out,flush=True)
    report=["# MOT validation", "", "Person F1, IoU 0.50, confidence 0.50.",
            "", "| Experiment | Person F1 |", "| --- | ---: |"]
    rows, sweep, claims = [], [], []
    until = time.monotonic()+a.wait
    for name,size in ARMS:
        label=f"{name}_{size}"
        cache=a.cache.resolve()/label
        while not all((cache/(s+".json")).is_file() for s in SEQUENCES):
            if time.monotonic()>=until:
                raise RuntimeError("Incomplete detector cache for "+label)
            time.sleep(4)
        dest = out/"snapshots"/label
        med,p95 = snapshot(dest,a.root.resolve(),cache,name,size)
        lock = audits.hashes(dest)
        result = audits.evaluate(dest,mode="full",split="validation")
        audits.protect(dest,lock)
        require(result["scores"]["ALL"]["high"]["gt"]==47887,"Unexpected GT count")
        write_json(out/(label+".json"),result)
        for seq,measures in result["scores"].items():
            for stage,s in measures.items():
                rows.append(dict(detector=name,size=size,sequence=seq,stage=stage,**s,
                                 median_ms=med if seq=="ALL" else "",p95_ms=p95 if seq=="ALL" else ""))
        sweep.extend(dict(detector=name,size=size,**s) for s in result["sweep"])
        files={f.name:checksum(f) for f in dest.iterdir() if f.is_file()}
        claims.append(dict(label=label,snapshot="snapshots/"+label,files=files,model_sha256=files["model.py"],
                           mode="full",split="validation",extra=False,metric="person_f1",value=result["person_f1"]))
        report.append(f"| {label} | {result['person_f1']:.9f} |")
        print(label,"F1",result["person_f1"],"tracked",result["scores"]["ALL"]["tracked"]["f1"],flush=True)
        table(out/"scores.csv",rows,list(rows[0]))
        table(out/"thresholds.csv",sweep,list(sweep[0]))
    write_json(out/"claims.json",claims)
    (out/"report.md").write_text("\n".join(report)+"\n",encoding="ascii")
    print("Open-ScientistTwo verifying cached detector scores ...",flush=True)
    n = audits.verify_claims(out,out/"claims.json",out/"report.md")
    require(n==len(ARMS),"Incomplete verification")
    write_json(out/"verification.json",dict(status="PASS",engine_commit=REV,verified_claims=n,
               split="development",test_used=False,frames=1929,gt=47887,
               files={f.name:checksum(f) for f in out.iterdir() if f.is_file()}))
    print("PASS",out)


if __name__=="__main__":
    main()
