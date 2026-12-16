"""Shared full-HD compositor and H.264 exporter. No model or label fitting."""
from collections import Counter, defaultdict, deque
from functools import lru_cache
import json
import os
from pathlib import Path

import av
import cv2
import numpy as np
from PIL import ImageFont, ImageDraw, Image

from real_data import checksum, write_json


# All colors in OpenCV BGR order.
BG, PANEL, STROKE = (27, 20, 15), (41, 31, 24), (75, 59, 45)
WHITE, MUTED = (251, 248, 242), (199, 181, 161)
MINT, GOLD, ROSE = (185, 239, 92), (82, 197, 255), (161, 137, 255)
PALETTE = (MINT, (255, 180, 87), (216, 151, 255), (92, 194, 254),
           (235, 246, 107), (142, 251, 180), (255, 166, 180), (116, 146, 255))
FACES = {"reg": "segoeui.ttf", "bold": "seguisb.ttf", "mono": "consola.ttf"}
LINKS = [(0,1),(0,2),(1,3),(2,4),(5,6),(5,7),(7,9),(6,8),(8,10),
         (5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16)]
JOINT_NAMES = ("Nose","Eyes","Ears","Shoulders","Elbows","Wrists","Hips","Knees","Ankles")


@lru_cache(maxsize=40)
def font(size, face):
    path = Path(os.getenv("WINDIR", "C:/Windows"))/"Fonts"/FACES[face]
    return ImageFont.truetype(str(path) if path.is_file() else "DejaVuSans.ttf", size)


@lru_cache(maxsize=640)
def glyphs(s, size, face):
    f = font(size, face)
    x1,y1,x2,y2 = f.getbbox(s,anchor="ls")
    mask = Image.new("L",(max(1,x2-x1),max(1,y2-y1)))
    ImageDraw.Draw(mask).text((-x1,-y1),s,fill=255,font=f,anchor="ls")
    return np.array(mask, dtype=np.float32)[:,:,None]/255, y1


def text(canvas, s, x, baseline, size, color=WHITE, face="bold", right=False):
    alpha, offset = glyphs(str(s), size, face)
    h,w = alpha.shape[:2]
    x, y = int(x)-(w if right else 0), int(baseline)+offset
    if x < 0 or y < 0 or x+w > canvas.shape[1] or y+h > canvas.shape[0]:
        return
    roi = canvas[y:y+h,x:x+w]
    roi[:] = roi*(1-alpha)+np.asarray(color,np.float32)*alpha


def line(im, a, b, c=STROKE, t=1):
    cv2.line(im, a, b, c, t, cv2.LINE_AA)


def dot(im, p, r, color):
    cv2.circle(im,p,r,color,-1,cv2.LINE_AA)


def clock(t):
    return f"{int(t//60):02d}:{int(t%60):02d}.{int(round(t*100))%100:02d}"


def track_color(tid):
    return PALETTE[(tid-1)%len(PALETTE)]


def base_frame(job):
    im = np.full((1080,1920,3),BG,np.uint8)
    safer = job["dataset"]=="safer"
    im[106:970,1574:1894]=PANEL
    nodes=[(32,64),(45,43),(63,60),(77,35)]
    for a,b in zip(nodes,nodes[1:]):
        line(im,a,b,MINT,3)
    for pt in nodes:
        dot(im,pt,5,MINT)
    text(im,"TRACK + POSE",104,64,34)
    line(im,(378,31),(378,72),STROKE,2)
    if safer:
        _,kind,number=job["name"].split("_")
        title=f"SAFER-Activities    /    {kind}   {number}"
    else:
        title={"MOT17-02":"MOT17-02    /    Public square", "MOT17-11":"MOT17-11    /    Shopping mall",
               "MOT20-01":"MOT20-01    /    Train station"}[job["name"]]
    text(im,title,406,63,31,MINT)
    text(im,"RF-DETR Nano    /    ByteTrack    /    RTMO-s",1888,61,25,MUTED,right=True)
    text(im,"GROUND TRUTH" if safer else "SOURCE",1596,147,19,MUTED)
    if not safer:
        text(im,"Visual baseline",1596,200,34)
    line(im,(1597,229),(1870,229))
    for x,s in ((1596,"TRACKS"),(1748,"POSES*")):
        text(im,s,x,269,19,MUTED)
    text(im,"* 6+ valid joints",1596,362,21,MUTED,"reg")
    line(im,(1597,390),(1870,390))
    if safer:
        text(im,"JOINT CONFIDENCE",1596,431,18,MUTED)
        text(im,"L",1736,472,18,MUTED)
        text(im,"R",1827,472,18,MUTED)
        for i,s in enumerate(JOINT_NAMES):
            text(im,s,1596,504+i*36,20,WHITE,"reg")
    else:
        text(im,"TRACK ID",1596,431,18,MUTED)
        text(im,"JOINTS",1870,431,18,MUTED,right=True)
    line(im,(1597,824),(1870,824))
    for i,(color,label) in enumerate(((MINT,"Joint score ≥ 0.50"),(GOLD,"0.30 to < 0.50"),(ROSE,"Below 6 valid joints"))):
        y=860+i*39
        dot(im,(1604,y-7),6,color)
        text(im,label,1625,y,20,WHITE,"reg")
    text(im,f"{job['fps']} FPS",1890,1026,22,MUTED,"mono",True)
    line(im,(26,1050),(1893,1050),STROKE,4)
    return im


class Compositor:
    def __init__(self,job):
        self.job=job
        self.base=base_frame(job)
        self.trails=defaultdict(lambda:deque(maxlen=job["fps"]))

    def overlay(self, image, tracks, coordinates, frame):
        h,w=image.shape[:2]
        factor=np.array([w/coordinates[0],h/coordinates[1]])
        keep=set()
        tags=[]
        for t in tracks:
            tid=t["track_id"]
            keep.add(tid)
            c=track_color(tid)
            b=np.rint(np.asarray(t["box"]).reshape(2,2)*factor).astype(int)
            (x,y),(r,s)=np.clip(b,[0,0],[w-1,h-1]).tolist()
            if r<=x or s<=y:
                continue
            cv2.rectangle(image,(x,y),(r,s),c,1,cv2.LINE_AA)
            arm=min(18,max(4,(r-x)//5))
            for u,v,dx,dy in ((x,y,1,1),(r,y,-1,1),(x,s,1,-1),(r,s,-1,-1)):
                line(image,(u,v),(u+arm*dx,v),c,3)
                line(image,(u,v),(u,v+arm*dy),c,3)
            self.trails[tid].append(((x+r)//2,s))
            tail=list(self.trails[tid])
            if len(tail)>1:
                cv2.polylines(image,[np.array(tail,np.int32)],False,BG,4,cv2.LINE_AA)
                cv2.polylines(image,[np.array(tail,np.int32)],False,c,2,cv2.LINE_AA)
            points=np.rint(np.asarray(t["keypoints"])*factor).astype(int).tolist()
            valid=t["mask"]
            scores=t["scores"]
            thickness=3 if s-y>210 else 2
            for col,width in ((BG,thickness+2),(WHITE,thickness)):
                for i,j in LINKS:
                    if valid[i] and valid[j]:
                        line(image,tuple(points[i]),tuple(points[j]),col,width)
                if valid[0] and valid[5] and valid[6]:
                    neck=tuple((a+b)//2 for a,b in zip(points[5],points[6]))
                    line(image,tuple(points[0]),neck,col,width)
            for j,point in enumerate(points):
                if valid[j]:
                    radius=thickness+(2 if j>=5 else 0)
                    dot(image,tuple(point),radius+1,BG)
                    dot(image,tuple(point),radius,MINT if scores[j]>=.5 else GOLD)
            tags.append((x,y,r,s,tid,c,t["valid_joints"]))
        for tid in list(self.trails):
            if tid not in keep:
                del self.trails[tid]
        occupied=[]
        for x,y,r,s,tid,c,valid in sorted(tags,key=lambda p:(p[1],p[0])):
            name=f"#{tid}"
            width=glyphs(name,19,"mono")[0].shape[1]+26
            a=max(0,min(x,w-width))
            candidates=[max(0,min(h-28,v)) for v in (y-28,y,s-27,y+28,y-56)]
            top=next((v for v in candidates if all(a+width<=l or a>=rr or v+27<=u or v>=u+27
                                                   for l,u,rr in occupied)),candidates[0])
            occupied.append((a,top,a+width))
            image[top:top+27,a:a+width]=BG
            image[top:top+27,a:a+4]=c
            text(image,name,a+8,top+20,19,WHITE,"mono")
            dot(image,(a+width-9,top+13),4,MINT if valid>=6 else ROSE)

    def panel(self,im,tracks,label):
        n=sum(t["valid_joints"]>=6 for t in tracks)
        text(im,str(len(tracks)),1596,330,51)
        text(im,str(n),1748,330,51,MINT)
        order=sorted(tracks,key=lambda t:(-t["valid_joints"],t["track_id"]))
        if self.job["dataset"]=="safer":
            text(im,label,1596,202,39,MINT)
            track=order[0] if order else None
            if track:
                text(im,f"#{track['track_id']}",1872,431,18,track_color(track["track_id"]),"mono",True)
            for j in range(17):
                y=504+((j+1)//2)*36
                x=1775 if j==0 else (1730 if j%2 else 1820)
                s=track["scores"][j] if track is not None and track["mask"][j] else None
                text(im,f"{s:.2f}" if s is not None else "--",x,y,19,
                     (MINT if s>=.5 else GOLD) if s is not None else MUTED,"mono")
        else:
            for i,t in enumerate(order[:7]):
                tid,nj=t["track_id"],t["valid_joints"]
                y=475+i*46
                im[y-16:y+2,1597:1603]=track_color(tid)
                text(im,f"#{tid}",1614,y,21,WHITE,"mono")
                im[y-11:y-4,1686:1788]=STROKE
                im[y-11:y-4,1686:1686+6*nj]=MINT if nj>=6 else ROSE
                text(im,f"{nj:2}/17",1871,y,20,WHITE,"mono",True)
            if len(tracks)>7:
                text(im,f"+ {len(tracks)-7} other tracks",1596,803,19,MUTED,"reg")

    def draw(self,i,bgr,row,coordinates):
        canvas=self.base.copy()
        height,width=bgr.shape[:2]
        ratio=min(1536/width,864/height)
        w,h=round(width*ratio),round(height*ratio)
        x,y=26+(1536-w)//2,106+(864-h)//2
        frame=canvas[y:y+h,x:x+w]
        cv2.resize(bgr,(w,h),dst=frame,interpolation=cv2.INTER_LINEAR)
        self.overlay(frame,row["tracks"],coordinates,i)
        self.panel(canvas,row["tracks"],row.get("label"))
        fps=self.job["fps"]
        text(canvas,"FRAME",27,1025,20,MUTED)
        text(canvas,f"{i+1:04d} / {self.job['frames']:04d}",120,1026,24,WHITE,"mono")
        text(canvas,"SOURCE TIME",376,1025,20,MUTED)
        text(canvas,clock(row["frame"]/fps),550,1026,24,WHITE,"mono")
        note="COCO-17   /   " + ("Full frame + crop recovery" if self.job["dataset"]=="safer" else "Full frame")
        text(canvas,note,1560,1026,21,MUTED,"reg",True)
        line(canvas,(26,1050),(26+round(1867*(i+1)/self.job["frames"]),1050),MINT,4)
        return canvas


def render(out,job,pose_path,stream,redraw):
    name=job["name"]
    video=out/(name+".mp4")
    summary=out/(name+".json")
    thumb=out/(name+".png")
    info=dict(name=name, fps=job["fps"],frames=job["frames"],start=job["start"],
              pose_sha256=checksum(pose_path),renderer=checksum(Path(__file__)))
    if not redraw and summary.is_file() and video.is_file() and thumb.is_file():
        prev=json.loads(summary.read_text(encoding="utf8"))
        if prev["input"]==info and prev["video_sha256"]==checksum(video) and prev["png_sha256"]==checksum(thumb):
            print("Verified, skipping",name,flush=True)
            return
    tmp=out/(name+".tmp.mp4")
    painter=Compositor(job)
    stats=Counter()
    best=None
    print("Rendering",name,flush=True)
    with av.open(str(tmp),"w",options={"movflags":"+faststart"}) as dest:
        codec=dest.add_stream("libx264",rate=job["fps"])
        codec.width,codec.height,codec.pix_fmt=1920,1080,"yuv420p"
        codec.thread_count=4
        codec.options={"preset":"veryfast","crf":"18"}
        for i,(bgr,row,coordinates) in enumerate(stream):
            if i+job["start"] != row["frame"]:
                raise ValueError("Wrong clip clock")
            tracks=row["tracks"]
            n=sum(t["valid_joints"]>=6 for t in tracks)
            stats["frames"]+=1
            stats["tracks"]+=len(tracks)
            stats["with_pose"]+=n
            stats["frames_with_pose"]+=int(n>0)
            stats["crop"]+=sum(t["source"]=="crop" for t in tracks)
            canvas=painter.draw(i,bgr,row,coordinates)
            score=(n,sum(t["valid_joints"] for t in tracks),-abs(i-job["frames"]//2))
            if best is None or score>best[0]:
                best=score,i,canvas
            fr=av.VideoFrame.from_ndarray(canvas,format="bgr24")
            fr.pts=i
            for pkt in codec.encode(fr):
                dest.mux(pkt)
            if (i+1)%150==0:
                print(name,i+1,"/",job["frames"],flush=True)
        for pkt in codec.encode():
            dest.mux(pkt)
    if stats["frames"]!=job["frames"]:
        raise ValueError("Incomplete video")
    with av.open(str(tmp)) as check:
        track=check.streams.video[0]
        if track.frames!=job["frames"] or track.average_rate!=job["fps"]:
            raise ValueError("Unexpected H.264 clock")
    tmp.replace(video)
    if not cv2.imwrite(str(thumb),best[2]):
        raise OSError("Could not save preview")
    write_json(summary,dict(input=info, stats=dict(stats), preview_frame=best[1],
                            video_sha256=checksum(video),png_sha256=checksum(thumb)))
    print("Done",name,dict(stats),flush=True)


def verify(out,job):
    name=job["name"]
    summary=json.loads((out/(name+".json")).read_text(encoding="utf8"))
    video=out/(name+".mp4")
    if checksum(video)!=summary["video_sha256"] or checksum(out/(name+".png"))!=summary["png_sha256"]:
        raise ValueError("Output hash mismatch: "+name)
    with av.open(str(video)) as src:
        track=src.streams.video[0]
        if (track.width,track.height,track.average_rate,track.codec_context.name)!=(1920,1080,job["fps"],"h264"):
            raise ValueError("Invalid format")
        count=0
        for frame in src.decode(track):
            if frame.pts * frame.time_base * job["fps"] != count:
                raise ValueError("Invalid presentation timestamp")
            count+=1
        if count!=job["frames"]:
            raise ValueError("Truncated output")
    print("PASS",name,count,flush=True)
