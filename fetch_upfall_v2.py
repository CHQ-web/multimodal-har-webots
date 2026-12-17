"""Materialize the fixed UP-Fall revision from Git LFS, train categories first."""
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
from datetime import datetime

ROOT = Path("D:/HAR_Research")
REPO = ROOT/"datasets/UP-Fall"
DEST = ROOT/"manifests/round2_upfall"
REV = "840cc48eed1503982f64f77ffb023853a06d9058"
REMOTE = "https://huggingface.co/datasets/hanhutdev/UP_fall_dataset"
INDEX = DEST/"pointers.tsv"
ENV = dict(os.environ, GIT_TERMINAL_PROMPT="0", GIT_LFS_SKIP_SMUDGE="1")


def git(*args):
    return subprocess.check_output(["git",*args], cwd=REPO, env=ENV)


def save(path, data):
    tmp = path.with_suffix(path.suffix+".part")
    tmp.write_bytes(data)
    tmp.replace(path)


def build_index():
    if INDEX.exists():
        return
    entries = [r.split(b"\t") for r in git("ls-tree","-r",REV).splitlines()]
    print("Indexing", len(entries), "Git objects", flush=True)
    with tempfile.TemporaryFile(dir=DEST) as ids, INDEX.with_suffix(".tmp").open("w",encoding="ascii") as output:
        for head,_ in entries:
            ids.write(head.split()[-1]+b"\n")
        ids.seek(0)
        with subprocess.Popen(["git","cat-file","--batch"], stdin=ids, stdout=subprocess.PIPE,
                              cwd=REPO,env=ENV) as reader:
            for head,raw in entries:
                sha,kind,length = reader.stdout.readline().split()
                if sha!=head.split()[-1] or kind!=b"blob" or int(length)>100000:
                    raise ValueError("Unexpected git object")
                data = reader.stdout.read(int(length))
                if reader.stdout.read(1)!=b"\n":
                    raise ValueError("Truncated git blob")
                path = raw.decode("ascii")
                if path==".gitattributes" or re.fullmatch(r"Subject\d+/Activity\d+/Trial\d+/metadata\.csv",path):
                    target = REPO/path
                    target.parent.mkdir(exist_ok=True,parents=True)
                    if target.exists() and target.read_bytes()!=data:
                        raise ValueError("Existing metadata differs")
                    save(target,data)
                    continue
                if not re.fullmatch(r"Subject\d+/Activity\d+/Trial\d+/Camera\d+/frame_\d+\.jpg",path):
                    raise ValueError(path)
                oid = re.search(rb"oid sha256:([0-9a-f]{64})",data)[1].decode()
                size = int(re.search(rb"size (\d+)",data)[1])
                output.write(f"{path}\t{oid}\t{size}\n")
            if reader.wait():
                raise RuntimeError("cat-file failed")
    INDEX.with_suffix(".tmp").replace(INDEX)


def process():
    if git("rev-parse","HEAD").decode().strip()!=REV or git("remote","get-url","origin").decode().strip()!=REMOTE:
        raise ValueError("Unexpected checkout or remote")
    build_index()
    groups = {}
    with INDEX.open(encoding="ascii") as f:
        for path,oid,size in csv.reader(f,delimiter="\t"):
            sub,action,*_ = path.split("/")
            subject = int(sub[7:])
            phase = 0 if subject<=12 and action in ("Activity6","Activity7","Activity8") else 1
            groups.setdefault((phase,subject),[]).append((path,oid,int(size)))
    total = sum(map(len,groups.values()))
    if total!=564782:
        raise ValueError("Incomplete pointer index")
    priority = sum(len(g) for (phase,_),g in groups.items() if phase==0)
    done = verified_bytes = 0
    started = time.monotonic()

    def update(state, group=""):
        report = dict(state=state,group=group,updated=datetime.now().isoformat(timespec="seconds"),
                      verified_frames=done,total_frames=total,percent=round(done/total*100,3),
                      priority_frames=priority,verified_bytes=verified_bytes,
                      seconds=round(time.monotonic()-started),pid=os.getpid(),revision=REV)
        save(DEST/"progress.json",json.dumps(report,indent=2).encode())
        print(report["updated"],state,group,done,total,flush=True)

    update("downloading")
    for (phase,subject),files in sorted(groups.items()):
        group = f"{'train678' if not phase else 'remaining'}-S{subject}"
        match = (",".join(f"Subject{subject}/Activity{a}/**" for a in (6,7,8)) if not phase
                 else f"Subject{subject}/**")
        for folder in {p.rsplit("/",1)[0] for p,_,_ in files}:
            (REPO/folder).mkdir(exist_ok=True,parents=True)

        def verify_pending(files,check_existing):
            nonlocal done,verified_bytes
            pending = []
            for path,oid,size in files:
                dst = REPO/path
                src = REPO/".git/lfs/objects"/oid[:2]/oid[2:4]/oid
                existing = check_existing and dst.exists()
                try:
                    data = (dst if existing else src).read_bytes()
                except PermissionError:
                    # Git LFS may still have an exclusive Windows handle on the object.
                    # Keep it pending and verify its SHA-256 on the next pass.
                    if existing:
                        raise
                    pending.append((path,oid,size))
                    continue
                except FileNotFoundError:
                    pending.append((path,oid,size))
                    continue
                if len(data)!=size or hashlib.sha256(data).hexdigest()!=oid:
                    raise ValueError("Hash failure: "+path)
                if not existing:
                    save(dst,data)
                done += 1
                verified_bytes += size
            return pending

        pending = verify_pending(files,True)
        update("downloading",group)
        for attempt in range(8):
            if not pending:
                break
            cmd = ["git","-c","credential.helper=","-c","lfs.concurrenttransfers=32",
                   "-c","lfs.transfer.maxretries=5","lfs","fetch","--include="+match,"origin","HEAD"]
            with subprocess.Popen(cmd,cwd=REPO,env=ENV,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE) as proc:
                while True:
                    try:
                        _,err = proc.communicate(timeout=25)
                        break
                    except subprocess.TimeoutExpired:
                        pending = verify_pending(pending,False)
                        update("downloading",group)
                if proc.returncode:
                    print("Git LFS error",proc.returncode,re.findall(rb"\b(?:403|429|5\d\d)\b",err)[:3],flush=True)
            pending = verify_pending(pending,False)
            if pending:
                update("retrying",group)
                time.sleep(min(60*2**attempt,1800))
        if pending:
            update("incomplete",group)
            raise RuntimeError(group+" incomplete, rerun to resume")
        if done==priority:
            update("priority_verified",group)
    if done!=total:
        raise RuntimeError("Frame count mismatch")
    update("completed")


if __name__=="__main__":
    DEST.mkdir(parents=True,exist_ok=True)
    import msvcrt
    with (DEST/"task.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        process()
