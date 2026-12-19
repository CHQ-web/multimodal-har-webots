"""Check both development sources before creating the 25 Hz classifier dataset."""
import csv
from pathlib import Path

from real_data import BASE, CLASSES, checksum, write_json
from safer_quality import audit, read, require
from upfall_pose import OUT, INDEX, DEST, SPLITS, REV

HERE = Path(__file__).resolve().parent
CACHE = HERE/"results/fusion_v2_sources.json"
UP = BASE/"processed/upfall_identity_v1/20261218_112758_857274"


def prepare():
    print("Verifying SAFER development videos, split lists, labels and windows",flush=True)
    report,_,scenes,_ = audit(BASE,verify_videos=True)
    folder = Path(report["folder"])
    sha = {i["rfilename"]:i["lfs"]["sha256"] for i in
           read(BASE/"manifests/safer_public_metadata.json")["siblings"] if i.get("lfs")}
    safer = {name:dict(subject=v["subject"],recording=v["recording"],camera=str(v["camera"]),
                       sha256=sha[v["video"]],split=v["split"],intervals=v["intervals"])
             for name,v in scenes.items()}
    print("Verifying UP-Fall grouping and identity-filtered outputs",flush=True)
    cfg=read(OUT/"config.json")
    receipt=read(UP/"verification.json")
    require(receipt["status"]=="PASS" and receipt["test_used"] is False
            and receipt["verified_exports"]==251 and cfg["revision"]==REV
            and cfg["test_used"] is False and checksum(INDEX)==cfg["index"],"Invalid UP-Fall provenance")
    require(checksum(UP/"clips.csv")==receipt["files"]["clips.csv"],"Modified identity manifest")
    with (UP/"clips.csv").open(encoding="utf-8-sig") as f:
        clips={r["clip"]:r for r in csv.DictReader(f)}
    up={}
    for partition,(people,count,total) in SPLITS.items():
        split="validation" if partition=="val" else partition
        path=DEST/f"{partition}_inventory.csv"
        require(checksum(path)==cfg["inputs"][partition],"Modified UP-Fall inventory")
        with path.open(encoding="utf-8-sig") as f:
            inventory=list(csv.DictReader(f))
        require(len(inventory)==count and sum(int(r["expected_frames"]) for r in inventory)==total,
                "Wrong UP-Fall counts")
        for r in inventory:
            key=r["relative_dir"].replace("/","_")
            c=clips[key]
            action=f"Activity{6+CLASSES.index(c['label'])}"
            group="/".join([c["subject"],action,r["trial"]])
            require(c["subject"] in {f"Subject{i}" for i in people} and c["split"]==split
                    and r["split"]==partition and r["label"]==c["label"]
                    and group+"/"+c["camera"]==r["relative_dir"]
                    and c["frames"]==r["expected_frames"] and key not in up
                    and checksum(UP/"filtered"/split/(key+".npz"))==c["sha256"],key)
            up[key]=dict(subject=c["subject"],recording=group,camera=c["camera"],split=split,
                         label=CLASSES.index(c["label"]),frames=int(c["frames"]),sha256=c["sha256"])
    require(len(up)==len(clips)==251,"Incomplete clip list")
    data=dict(safer=safer,up=up,safer_root=str(folder),up_root=str(UP/"filtered"),
              safer_hashes={p:d["sha256"] for p,d in report["splits"].items()},
              jpeg_index=str(INDEX),index_hash=cfg["index"],safer_pilot=report["manifest_sha256"],
              up_receipt=checksum(UP/"verification.json"),classes=list(CLASSES),verified_video_hashes=True,
              code=checksum(Path(__file__)),test_used=False)
    write_json(CACHE,data)
    print("Verified",len(safer),len(up),CACHE)


if __name__=="__main__":
    prepare()
