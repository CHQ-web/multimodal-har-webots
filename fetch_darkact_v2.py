"""Download pinned DarkAct archive, validate and index the three RGB categories."""
from pathlib import Path
import csv
import hashlib
import time
import zipfile
import requests
import cv2

BASE = Path("D:/HAR_Research/datasets/DarkAct")
REV = "a4883ae0e104080bcb5adbb6441e1dfad6899c04"
URL = f"https://huggingface.co/datasets/SheFeelsLonely/DarkAct/resolve/{REV}/darkact_datasets.zip"
SIZE = 621280386
SHA = "e943bfeee11943eedb225a79e9dc9c86c8504078625895e31bfefd916a837f8d"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(1048576), b""):
            h.update(buf)
    return h.hexdigest()


def fetch():
    BASE.mkdir(exist_ok=True, parents=True)
    dst = BASE / "darkact_datasets.zip"
    tmp = dst.with_suffix(".zip.part")
    if dst.exists():
        if digest(dst) != SHA:
            raise ValueError("Existing archive has different hash")
        return dst
    for i in range(10):
        pos = tmp.stat().st_size if tmp.exists() else 0
        if pos == SIZE:
            break
        try:
            with requests.get(URL, headers={"Range": f"bytes={pos}-"}, stream=True, timeout=(30,90)) as r:
                r.raise_for_status()
                if r.status_code == 206 and not r.headers["Content-Range"].startswith(f"bytes {pos}-"):
                    raise ValueError("Invalid range")
                with tmp.open("ab" if r.status_code == 206 else "wb") as f:
                    for chunk in r.iter_content(1024*1024):
                        f.write(chunk)
                        if f.tell()//1048576 % 64 == 0:
                            print(f.tell(), "/", SIZE, flush=True)
        except requests.RequestException as e:
            print(type(e).__name__, flush=True)
            time.sleep(4+i)
    if tmp.stat().st_size != SIZE or digest(tmp) != SHA:
        raise ValueError("Incomplete or invalid download")
    tmp.rename(dst)
    return dst


def main():
    with zipfile.ZipFile(fetch()) as z:
        for member in z.infolist():
            target = (BASE/member.filename).resolve()
            if not target.is_relative_to(BASE.resolve()) or not member.filename.startswith("ARIM_v1/"):
                raise ValueError(member.filename)
        if z.testzip() is not None:
            raise ValueError("ZIP CRC error")
        z.extractall(BASE)
    print("SHA256 and ZIP CRC passed", flush=True)
    root = BASE / "ARIM_v1"
    labels = {"walk":"Walking","stand":"Standing","sit":"Sitting"}
    seen = set()
    for split, expected in [("train",1358),("test",586)]:
        rows = []
        for line in (root/"annotations"/f"_rgb_{split}_annotations.txt").read_text().splitlines():
            name = line.split()[0]
            action = name.split("/")[1]
            if action not in labels:
                continue
            file = root/"videos"/name
            if name in seen or not file.is_file():
                raise ValueError(name)
            seen.add(name)
            rows.append([split,labels[action],file.relative_to(BASE).as_posix()])
        if len(rows)!=expected:
            raise ValueError("Unexpected label counts")
        if split=="train":
            for row in rows:
                cap = cv2.VideoCapture(str(BASE/row[2]))
                fps = cap.get(cv2.CAP_PROP_FPS)
                count = 0
                while cap.grab():
                    count += 1
                cap.release()
                row.extend([fps,count,max(0,(int(count*25/fps)-32)//8+1) if fps>0 else 0])
        with (BASE/f"rgb_{split}.csv").open("w",newline="",encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["split","label","path"]+(["fps","frames","candidate_windows_25fps"] if split=="train" else []))
            w.writerows(rows)
        print(split,len(rows),sum(r[-1] for r in rows) if split=="train" else "held out",flush=True)


if __name__=="__main__":
    main()
