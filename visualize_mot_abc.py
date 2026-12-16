"""Side-by-side replay of the three MOT pose-recovery conditions, using one decoded frame."""
import argparse
import csv
import json
from pathlib import Path
from collections import Counter
import tempfile

import av
import cv2
import numpy as np

from extract_mot import SEQUENCES, decode, inspect_inputs, lock
from real_data import BASE, checksum, write_json
from tracking_video import BG, PANEL, STROKE, WHITE, MUTED, MINT, GOLD, ROSE, LINKS, text, line, dot, clock


BLUE = (253, 193, 108)
X = (24, 656, 1288)
W, H = 608, 342
DETAIL = 380
TITLES = ("Full frame", "Crop fallback", "Crop + spatial checks")
COLORS = (BLUE, GOLD, MINT)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def load_sequence(root, results, name):
    archive, index, frames, fps = inspect_inputs(root, name)
    src = root / "processed/mot_visual_v1" / name
    folder = results / name
    summary = read(folder / "summary.json")
    meta, cfg = read(src/"summary.json"), read(src/"config.json")
    if (checksum(archive) != cfg["archive_sha256"] or checksum(index) != cfg["index_sha256"] or
            meta["sha256"] != read(folder/"cache_config.json")["baseline"] or
            summary["frames"] != len(frames) or fps != meta["fps"] or fps != int(fps)):
        raise ValueError(f"{name}: inconsistent sources")
    paths = [src/"poses.jsonl", folder/"poses_B.jsonl",folder/"poses_C.jsonl"]
    digests = [checksum(p) for p in paths]
    expected = [meta["sha256"]["poses.jsonl"]]+[summary["sha256"][p.name] for p in paths[1:]]
    if digests != expected:
        raise ValueError("Changed pose file")
    data = []
    stats = Counter()
    for gi, path in enumerate(paths):
        stream = []
        with path.open(encoding="utf8") as f:
            for i, line_in in enumerate(f):
                row = json.loads(line_in)
                if row["frame"]!=i or abs(row["timestamp_s"]-i/fps)>1e-7:
                    raise ValueError(f"Time mismatch in {path} frame {i}")
                tracks = {t["track_id"]:t for t in row["tracks"]}
                if len(tracks)!=len(row["tracks"]) or (gi and tracks.keys()!=data[0][i].keys()):
                    raise ValueError(f"Track ID mismatch at {i}")
                for tid,t in tracks.items():
                    if gi and t["box"]!=data[0][i][tid]["box"]:
                        raise ValueError(f"Track box mismatch at {i} / {tid}")
                    if len(t["mask"])!=17 or sum(t["mask"])!=t["valid_joints"]:
                        raise ValueError(f"Bad joint mask at {i} / {tid}")
                    stats["ABC"[gi]]+=int(t["valid_joints"]>=6)
                    if not gi:
                        stats["track_rows"]+=1
                stream.append(tracks)
        if len(stream)!=len(frames):
            raise ValueError("Wrong sequence length")
        data.append(stream)
    for row in summary["groups"]:
        if row["adequate"]!=stats[row["group"]] or row["track_rows"]!=stats["track_rows"]:
            raise ValueError("Counts do not reproduce ablation totals")
    info=dict(name=name, fps=int(fps), frames=len(frames), stats=dict(stats), pose_sha256=digests,
              archive_sha256=cfg["archive_sha256"], index_sha256=cfg["index_sha256"],
              renderer_sha256=checksum(Path(__file__)), drawing_sha256=checksum(Path(__file__).with_name("tracking_video.py")))
    return archive,frames,list(zip(*data,strict=True)),info


def decision(group, tid):
    a,b,c = (g[tid] for g in group)
    if b!=c:
        return "alternative" if c["source"]=="crop" else "filtered"
    if b["source"]=="crop":
        return "recovered"
    return "full" if a["valid_joints"]>=6 else "insufficient"


def focus_path(data, fps):
    """Offline camera direction only. Never edits a pose or the evaluated assignments."""
    previous = {None:0.}
    parents = []
    for group in data:
        best = max(previous,key=previous.get)
        scores, back = {},{}
        for tid in sorted(group[0]) or [None]:
            reward = 0.
            if tid is not None:
                t=group[0][tid]
                state=decision(group,tid)
                reward = dict(filtered=14.,alternative=14.,recovered=2.4,full=.25,insufficient=0.)[state]
                reward += min(1.,(t["box"][3]-t["box"][1])/310)*.5
                reward += group[1][tid]["valid_joints"]*.025
            switch=previous[best]-fps*1.45
            stay=previous.get(tid,float("-inf"))
            scores[tid]=max(switch,stay)+reward
            back[tid]=tid if stay>=switch else best
        previous=scores
        parents.append(back)
    current=max(previous,key=previous.get)
    path=[]
    for back in reversed(parents):
        path.append(current)
        current=back[current]
    return path[::-1]


def color(t):
    if t["valid_joints"]<6:
        return ROSE
    return GOLD if t["source"]=="crop" else MINT


def skeleton(img, t, scale, origin=(0,0), large=False, focus=False):
    c = color(t)
    x,y,r,s = np.rint((np.asarray(t["box"]).reshape(2,2)-origin)*scale).astype(int).ravel().tolist()
    cv2.rectangle(img,(x,y),(r,s),c,2 if large else 1,cv2.LINE_AA)
    if focus:
        for a,b,u,v in ((x,y,1,1),(r,y,-1,1),(x,s,1,-1),(r,s,-1,-1)):
            d=14 if large else 6
            line(img,(a,b),(a+u*d,b),WHITE,3 if large else 2)
            line(img,(a,b),(a,b+v*d),WHITE,3 if large else 2)
    pts=np.rint((np.asarray(t["keypoints"])-origin)*scale).astype(int).tolist()
    mask=t["mask"]
    for ink,lw in ((BG,5 if large else 2),(WHITE,3 if large else 1)):
        for a,b in LINKS:
            if mask[a] and mask[b]:
                line(img,tuple(pts[a]),tuple(pts[b]),ink,lw)
        if mask[0] and mask[5] and mask[6]:
            line(img,tuple(pts[0]),tuple((a+b)//2 for a,b in zip(pts[5],pts[6])),ink,lw)
    for i,xy in enumerate(pts):
        if mask[i]:
            radius=(4 if i<5 else 5) if large else 2
            if large:
                dot(img,tuple(xy),radius+1,BG)
            dot(img,tuple(xy),radius,c)
    if not large:
        label=str(t["track_id"])
        width=len(label)*9+8
        top=min(H-18,max(0,y-18))
        left=min(W-width,max(0,x))
        img[top:top+18,left:left+width]=WHITE if focus else BG
        cv2.putText(img,label,(left+3,top+14),cv2.FONT_HERSHEY_SIMPLEX,.44,
                    BG if focus else c,1,cv2.LINE_AA)


def base(info):
    img=np.full((1080,1920,3),BG,dtype=np.uint8)
    text(img,"POSE RECOVERY",24,53,34)
    line(img,(323,24),(323,56),STROKE,2)
    text(img,info["name"],351,53,34,MINT)
    text(img,"RF-DETR Nano    /    ByteTrack    /    RTMO-s",1894,50,23,MUTED,right=True)
    for i,x in enumerate(X):
        img[81:148,x:x+W]=PANEL
        img[94:135,x+13:x+54]=COLORS[i]
        text(img,"ABC"[i],x+24,125,28,BG)
        text(img,TITLES[i],x+70,124,27)
        img[502:561,x:x+W]=PANEL
        text(img,"FRAME",x+14,538,18,MUTED)
        text(img,"SEQUENCE",x+368,538,18,MUTED)
        text(img,f"{info['stats']['ABC'[i]]/info['stats']['track_rows']:.1%}",
             x+W-14,540,26,COLORS[i],"mono",True)
    for x,c,s in ((31,MINT,"Full-frame pose"),(277,GOLD,"Recovered pose"),(536,ROSE,"Fewer than 6 joints")):
        dot(img,(x,1025),6,c)
        text(img,s,x+17,1033,21)
    text(img,f"{info['fps']} FPS",1894,1033,22,MUTED,"mono",True)
    line(img,(24,1056),(1895,1056),STROKE,4)
    return img


class Replay:
    def __init__(self,info):
        self.info=info
        self.static=base(info)
        self.last=None
        self.window=None

    def draw(self, i, image, group, focus):
        out=self.static.copy()
        h,w=image.shape[:2]
        small=cv2.resize(image,(W,H),interpolation=cv2.INTER_LINEAR)
        n=len(group[0])
        state=decision(group,focus) if focus is not None else "none"
        detail=None
        if focus is not None:
            l,t,r,b=group[0][focus]["box"]
            desired=np.array([(l+r)/2,(t+b)/2,max((b-t)*1.24,(r-l)*DETAIL/W*1.24,136.)])
            if self.last==focus:
                desired=self.window*.52+desired*.48
            self.window=desired
            cx,cy,dh=desired
            dh=round(min(max(dh, (b-t)*1.10), h, w*DETAIL/W))
            dw=round(dh*W/DETAIL)
            left=int(np.clip(round(cx-dw/2),0,w-dw))
            top=int(np.clip(round(cy-dh/2),0,h-dh))
            detail=cv2.resize(image[top:top+dh,left:left+dw],(W,DETAIL),interpolation=cv2.INTER_LINEAR)
        self.last=focus
        counts=[]
        for gi,x in enumerate(X):
            tracks=group[gi]
            count=sum(t["valid_joints"]>=6 for t in tracks.values())
            counts.append(count)
            text(out,f"{count} / {n} poses" if n else "No tracks",x+W-14,123,20,MUTED,"mono",True)
            view=out[152:152+H,x:x+W]
            view[:]=small
            for tid in sorted(tracks,key=lambda k:k==focus):
                skeleton(view,tracks[tid],(W/w,H/h),focus=tid==focus)
            text(out,f"{count/n:.1%}" if n else "—",x+94,540,26,WHITE,"mono")
            if n:
                out[526:534,x+202:x+340]=STROKE
                out[526:534,x+202:x+202+round(138*count/n)]=COLORS[gi]
            if focus is None:
                text(out,"Waiting for confirmed tracks",x+105,825,26,MUTED)
                continue
            item=tracks[focus]
            text(out,f"ID {focus}",x+2,603,24,WHITE,"mono")
            msg="Full frame" if item["valid_joints"]>=6 else "Insufficient"
            if item["source"]=="crop":
                msg="Recovered"
            if gi==2 and state in ("alternative","filtered"):
                msg="Other candidate" if state=="alternative" else "Crop rejected"
            text(out,msg,x+135,603,24,color(item))
            text(out,f"{item['valid_joints']} / 17 joints",x+W-2,603,22,WHITE,"mono",True)
            section=out[619:619+DETAIL,x:x+W]
            section[:]=detail
            skeleton(section,item,(W/dw,DETAIL/dh),(left,top),large=True,focus=True)
        fps=self.info["fps"]
        total=self.info["frames"]
        text(out,f"FRAME {i+1:04d} / {total:04d}     {clock(i/fps)}",1740,1033,23,WHITE,"mono",True)
        line(out,(24,1056),(24+round(1871*(i+1)/total),1056),MINT,4)
        return out, counts, state


def render(root,results,out,name,redraw):
    archive,frames,data,info=load_sequence(root,results,name)
    stem=name+"_ABC"
    summary=out/(stem+".json")
    if summary.exists() and not redraw:
        old=read(summary)
        if old["input"]==info and all((out/f).is_file() and checksum(out/f)==digest
                                       for f,digest in old["outputs"].items()):
            print("Verified, skipping",stem,flush=True)
            return
    path=focus_path(data,info["fps"])
    painter=Replay(info)
    stats=Counter()
    best=None
    entries=[]
    print("Rendering",stem,flush=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        tmp=Path(tmp)
        video=tmp/(stem+".mp4")
        with archive.open("rb") as f,av.open(str(video),"w",options={"movflags":"+faststart"}) as dest:
            codec=dest.add_stream("libx264", rate=info["fps"])
            codec.width,codec.height,codec.pix_fmt=1920,1080,"yuv420p"
            codec.thread_count=5
            codec.options={"preset":"veryfast","crf":"17","g":str(info["fps"])}
            for i,(row,group,focus) in enumerate(zip(frames,data,path,strict=True)):
                image=decode(f,row)
                canvas,counts,state=painter.draw(i,image,group,focus)
                differences=[k for k in group[0] if group[1][k]!=group[2][k]]
                stats["bc_frames"]+=bool(differences)
                stats["bc_tracks"]+=len(differences)
                stats["bc_focus_frames"]+=int(focus in differences)
                joints=[g[focus]["valid_joints"] for g in group] if focus is not None else [""]*3
                entries.append([i,i+1,i/info["fps"],len(group[0]),*counts,focus,*joints,state,
                                " ".join(map(str,differences))])
                if focus is not None:
                    box=group[0][focus]["box"]
                    score=(state=="filtered",joints[1],min(box[3]-box[1],480),sum(counts))
                    if best is None or score>best[0]:
                        best=(score,i,canvas)
                frame=av.VideoFrame.from_ndarray(canvas,format="bgr24")
                frame.pts=i
                for packet in codec.encode(frame):
                    dest.mux(packet)
                if i==0 or (i+1)%50==0 or i+1==len(frames):
                    write_json(out/(stem+".progress.json"),dict(frames=i+1,total=len(frames)))
                    print(name,i+1,"/",len(frames),flush=True)
            for packet in codec.encode():
                dest.mux(packet)
        if best is None or not cv2.imwrite(str(tmp/(stem+".png")),best[2]):
            raise ValueError("Unable to generate a preview")
        with (tmp/(stem+".csv")).open("w",newline="",encoding="utf8") as handle:
            writer=csv.writer(handle)
            writer.writerow(["index_0","frame_1","time_s","tracks","A","B","C","focus_id",
                             "joints_A","joints_B","joints_C","focus_decision","different_BC_ids"])
            writer.writerows(entries)
        with av.open(str(video)) as check:
            stream=check.streams.video[0]
            if stream.frames!=len(frames) or stream.average_rate!=info["fps"]:
                raise ValueError("Incomplete export")
        outputs={}
        for file in tmp.iterdir():
            outputs[file.name]=checksum(file)
            file.replace(out/file.name)
        write_json(summary,dict(input=info,outputs=outputs,preview_frame_1=best[1]+1,**stats))
        (out/(stem+".progress.json")).unlink(missing_ok=True)
    print("Done",stem,dict(stats),flush=True)


def verify(root,results,out,name):
    _,_,data,info=load_sequence(root,results,name)
    stem=name+"_ABC"
    saved=read(out/(stem+".json"))
    if saved["input"]!=info or any(checksum(out/n)!=h for n,h in saved["outputs"].items()):
        raise ValueError("Source or output changed")
    with av.open(str(out/(stem+".mp4"))) as src,(out/(stem+".csv")).open(encoding="utf8") as handle:
        stream=src.streams.video[0]
        if (stream.width,stream.height,stream.average_rate,stream.codec_context.name)!=(1920,1080,info["fps"],"h264"):
            raise ValueError("Unexpected video format")
        for i,(fr,row,group,focus) in enumerate(zip(src.decode(stream),csv.DictReader(handle),
                                                  data,focus_path(data,info["fps"]),strict=True)):
            if fr.pts*fr.time_base*info["fps"]!=i or int(row["index_0"])!=i or int(row["frame_1"])!=i+1:
                raise ValueError("Clock mismatch")
            if row["focus_id"]!=("" if focus is None else str(focus)):
                raise ValueError("Wrong detail ID")
            for key,g in zip("ABC",group):
                if int(row[key])!=sum(t["valid_joints"]>=6 for t in g.values()):
                    raise ValueError("Pose count mismatch")
                if focus is not None and int(row["joints_"+key])!=g[focus]["valid_joints"]:
                    raise ValueError("Joint count mismatch")
    print("PASS",name,len(data),"frames",info["fps"],"fps",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=BASE)
    parser.add_argument("--results",type=Path,help="Input folder generated by mot_crop_ablation.py")
    parser.add_argument("--output",type=Path)
    parser.add_argument("--sequences",nargs="+",choices=SEQUENCES,default=SEQUENCES)
    mode=parser.add_mutually_exclusive_group()
    for opt in ("redraw","status","verify"):
        mode.add_argument("--"+opt,action="store_true")
    args=parser.parse_args()
    out=args.output or args.root/"results/mot_abc_videos"
    results=args.results or args.root/"results/mot_crop_ablation_v1"
    print("Output",out,flush=True)
    if args.status or args.verify:
        for name in args.sequences:
            if args.verify:
                verify(args.root,results,out,name)
            else:
                progress=out/(name+"_ABC.progress.json")
                if progress.exists():
                    marker=read(progress)
                    print(name,marker["frames"],"/",marker["total"],"last update")
                else:
                    print(name,"rendered" if (out/(name+"_ABC.json")).is_file() else "pending")
        return
    with lock(out):
        for name in args.sequences:
            render(args.root,results,out,name,args.redraw)


if __name__=="__main__":
    main()
