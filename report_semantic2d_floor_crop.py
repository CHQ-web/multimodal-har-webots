"""Paired ID 41 audit. Keep missing track frames separate from failed pose observations."""
import csv
import json
from collections import Counter
from fractions import Fraction
from itertools import groupby
from contextlib import ExitStack

import av
import cv2
import numpy as np
from run_semantic2d_floor_crop import DATA, RESULTS, VIS, FLOORS, CROP, read, checksum, write_json
from ost_semantic_windows.model import grids, pose_quality, LIMIT, longest_missing
from mot_crop_ablation import export
from tracking_video import text, LINKS, BG, WHITE, MUTED, MINT, GOLD, ROSE

NAME = FLOORS[8][0]
ROOT = DATA/NAME
OUT = RESULTS/NAME/CROP
FOCUS = OUT/'id41'
GROUPS = 'ABC'


def check(no):
    name, n = FLOORS[no]
    folder = RESULTS/name/CROP
    proof = read(folder/'verification.json')
    if (proof['status']!='PASS' or proof['summary']!=checksum(folder/'summary.json')
            or proof['baseline']['poses.jsonl']!=checksum(DATA/name/VIS/'poses.jsonl')):
        raise ValueError('Unverified result')
    summary=read(folder/'summary.json')
    for fn,h in summary['sha256'].items():
        if checksum(folder/fn)!=h:
            raise ValueError(fn)
    return summary


def records():
    paths = [ROOT/VIS/'poses.jsonl',OUT/'poses_B.jsonl',OUT/'poses_C.jsonl']
    with (OUT/'frame_audit.csv').open(encoding='utf8') as fp:
        audit = {int(r['frame']):r for r in csv.DictReader(fp) if int(r['track_id'])==41}
    data=[]
    with ExitStack() as ctx:
        streams=[ctx.enter_context(p.open(encoding='utf8')) for p in paths]
        for i,lines in enumerate(zip(*streams,strict=True)):
            if not min(audit)<=i<=max(audit):
                continue
            frames=list(map(json.loads,lines))
            base=frames[0]
            if not all(f['frame']==i and (f['rgb_ns'],f['scan_index'])==(base['rgb_ns'],base['scan_index']) for f in frames):
                raise ValueError('Different frame or time')
            track=[next((t for t in f['tracks'] if t['track_id']==41),None) for f in frames]
            if any((t is None)!=(i not in audit) for t in track) or track[1]!=track[2]:
                raise ValueError('Recheck B/C equivalence or track presence')
            if any(t and t['valid_joints']!=int(audit[i][g]) for g,t in zip(GROUPS,track)):
                raise ValueError('Inconsistent audit')
            data.append((base,track,audit.get(i)))
    return data


def count_gap(frames,ts,ok):
    runs=[]
    for good,indices in groupby(range(len(ok)),key=lambda i:bool(ok[i])):
        part=list(indices)
        if not good:
            a,b=part[0],part[-1]
            runs.append(dict(first=int(frames[a]),last=int(frames[b]),count=len(part),
                             span_s=round((int(ts[b])-int(ts[a]))/1e9,4)))
    return max(runs,key=lambda r:r['count']) if runs else None


def analyze(data):
    rows=[]
    for f,tracks,r in data:
        row=dict(frame=f['frame'],rgb_ns=f['rgb_ns'],seconds=f['timestamp_s'],track_present=int(r is not None),
                 other_tracks=len(f['tracks'])-int(r is not None),scan_index=f['scan_index'],
                 crop_status=r['crop_status'] if r else 'no_track',decision=r['decision'] if r else 'no_track')
        for g,t in zip(GROUPS,tracks):
            row[g]=t['valid_joints'] if t else ''
            row[g+'_lower']=sum(t['mask'][11:]) if t else ''
            row[g+'_mask']=''.join(map(str,t['mask'])) if t else ''
        # Post-hoc visual review cue only. This never gates a crop or a window.
        c=tracks[2]
        row['new_ankle_distance_px']=row['new_ankle_distance_over_height']=''
        if c and c['source']=='crop' and all(c['mask'][15:]):
            left,right=np.array(c['keypoints'][15:])
            distance=float(np.linalg.norm(left-right))
            row['new_ankle_distance_px']=distance
            row['new_ankle_distance_over_height']=distance/(c['box'][3]-c['box'][1])
        rows.append(row)
    live=[r for r in rows if r['track_present']]
    frames=np.array([r['frame'] for r in live])
    ts=np.array([r['rgb_ns'] for r in live],dtype=np.int64)
    metrics={}
    windows=[]
    for g in GROUPS:
        visible=np.array([list(map(int,r[g+'_mask'])) for r in live])
        ok=visible.sum(axis=1)>=6
        filled=np.array([r['track_present'] and r[g]>=6 for r in rows],bool)
        pose=np.zeros((len(ts),17,4))
        pose[:,:,3]=visible
        strict_count=0
        recent=0
        for j,(clock,idx,age) in enumerate(grids(ts)):
            basic,strict=pose_quality(pose[idx])
            time_ok=bool(max(age)<=LIMIT)
            strict_count+=int(time_ok and strict)
            recent+=int(time_ok)
            windows.append(dict(group=g,window=j,first=int(frames[idx[0]]),last=int(frames[idx[-1]]),
                                unique_frames=len(np.unique(idx)),max_age_ms=max(age)/1e6,
                                timing_ok=int(time_ok),adequate_points=basic,longest_gap=longest_missing(ok[idx]),
                                pose_ok=int(strict),joint_pass=int(strict and time_ok)))
        metrics[g]=dict(adequate=int(ok.sum()),hip_knee_ankle_all=int((visible[:,11:].sum(1)==6).sum()),
                        knees_ankles_all=int((visible[:,13:].sum(1)==4).sum()),
                        at_least_one_leg=int(np.any(visible[:,11:].reshape(-1,3,2).all(1),axis=1).sum()),
                        per_joint=visible.sum(0).tolist(),longest_missing_in_span=count_gap(
                        [r['frame'] for r in rows],[r['rgb_ns'] for r in rows],filled),
                        longest_good_run=max((len(list(indices)) for flag,indices in groupby(filled) if flag),default=0),
                        strict_windows=strict_count)
    report=dict(observations=len(live),range_frames=len(rows),missing_track=[r['frame'] for r in rows if not r['track_present']],
                thresholds=dict(joint=.30,count=6),overlap=sum(int(r['overlaps']) for _,_,r in data if r),
                other_track_frames=sum(r['other_tracks']>0 for r in live),
                inferred=sum(float(r['inference_ms'])>0 for _,_,r in data if r),
                crop_status=dict(Counter(r['crop_status'] for r in live)),
                windows=len(windows)//3,windows_time_ok=recent,metrics=metrics,
                new_frames=[r['frame'] for r in live if r['A']<6<=r['C']],
                failed_frames=[r['frame'] for r in live if r['C']<6])
    distances=[r['new_ankle_distance_over_height'] for r in live if r['new_ankle_distance_over_height']!='']
    report['posthoc_ankle_review']=dict(both_ankles=len(distances),under_5pct_height=sum(v<.05 for v in distances))
    return report,rows,windows

def draw(img, f, tracks, rows):
    canvas=np.full((720,1280,3),BG,np.uint8)
    i=f['frame']
    text(canvas,'Semantic2D   /   Floor 8   /   ID 41',24,45,27)
    text(canvas,f"Frame {i}    {f['timestamp_s']:.3f} s",1252,43,23,MUTED,'mono',True)
    base=tracks[0]
    if base:
        x,y,u,v=base['box']
        side=min(360,max(224,int(1.26*max(u-x,v-y))))
        x0=int(np.clip((x+u-side)/2,0,640-side))
        y0=int(np.clip((y+v-side)/2,0,360-side))
        im=cv2.resize(img[y0:y0+side,x0:x0+side],(400,400),interpolation=cv2.INTER_CUBIC)
        def pt(xy):
            return tuple(np.rint((np.array(xy)-[x0,y0])*400/side).astype(int))
        cv2.rectangle(im,pt([x,y]),pt([u,v]),(230,184,81),2,cv2.LINE_AA)
    else:
        im=np.full((400,400,3),BG,np.uint8)
        im[87:312]=cv2.resize(img,(400,225))
    for j,(title,t,col) in enumerate(zip(['A   Full frame','B   Crop','C   Crop + spatial checks'],tracks,[MUTED,GOLD,MINT])):
        left=24+j*416
        card=im.copy()
        text(canvas,title,left,88,22,col)
        if t is not None:
            valid=t['mask']
            coords=[pt(p) for p in t['keypoints']]
            for c,width in [(BG,5),(WHITE,2)]:
                for a,b in LINKS:
                    if valid[a] and valid[b]:
                        cv2.line(card,coords[a],coords[b],c,width,cv2.LINE_AA)
            for k,p in enumerate(coords):
                if valid[k]:
                    cv2.circle(card,p,6,BG,-1,cv2.LINE_AA)
                    cv2.circle(card,p,4,GOLD if k>=11 else MINT,-1,cv2.LINE_AA)
            line=f"{sum(valid):2d}/17 joints     {sum(valid[11:])}/6 lower body"
            text(canvas,line,left,538,21,WHITE if sum(valid)>=6 else ROSE,'mono')
        else:
            text(canvas,'Track absent',left,538,21,ROSE)
        canvas[104:504,left:left+400]=card
    text(canvas,'Joint coverage',24,578,18)
    text(canvas,'6+ joints',690,578,17,MINT)
    text(canvas,'Under 6',810,578,17,ROSE)
    text(canvas,'No track',922,578,17,MUTED)
    text(canvas,'Frames 5514-5723',1253,578,16,MUTED,'reg',True)
    for k,g in enumerate(GROUPS):
        y=596+28*k
        text(canvas,g,26,y+16,16)
        for h,r in enumerate(rows):
            col=MUTED if not r['track_present'] else MINT if r[g]>=6 else ROSE
            canvas[y:y+15,56+1198*h//len(rows):56+1198*(h+1)//len(rows)-1]=col
    x=56+round(1198*(i-rows[0]['frame']+.5)/len(rows))
    cv2.line(canvas,(x,586),(x,678),WHITE,2)
    text(canvas,'Same RGB, boxes and timestamps    /    Gold points mark hips, knees and ankles    /    Confidence threshold 0.30',24,705,17,MUTED,'reg')
    return canvas


def video(data,rows):
    path=FOCUS/'id41_abc.mp4'
    times=[]
    start=rows[0]['rgb_ns']
    with av.open(str(path),mode='w',options={'movflags':'+faststart'}) as mux:
        stream=mux.add_stream('libx264',rate=15)
        stream.width,stream.height,stream.pix_fmt=1280,720,'yuv420p'
        stream.codec_context.time_base=stream.time_base=Fraction(1,1000000)
        stream.options={'crf':'17','preset':'veryfast','bf':'0'}
        stream.thread_count=4
        for f,tracks,r in data:
            i=f['frame']
            img=cv2.imread(str(ROOT/'semantic2d'/'rgb'/f'{i:06d}.jpg'))
            canvas=draw(img,f,tracks,rows)
            if i in (5518,5604,5630,5672,5700,5721):
                if not cv2.imwrite(str(FOCUS/f'frame_{i}.jpg'),canvas,[cv2.IMWRITE_JPEG_QUALITY,96]):
                    raise OSError('Image write failed')
            frame=av.VideoFrame.from_ndarray(canvas,format='bgr24')
            frame.time_base=Fraction(1,1000000)
            frame.pts=round((f['rgb_ns']-start)/1000)
            times.append(frame.pts)
            for packet in stream.encode(frame):
                mux.mux(packet)
        for packet in stream.encode():
            mux.mux(packet)
    with av.open(str(path)) as test:
        for frame,expected in zip(test.decode(video=0),times,strict=True):
            if abs(float(frame.time_base*frame.pts)*1e6-expected)>1:
                raise ValueError('Video timeline mismatch')


def main():
    tables=[]
    for no in (4,8):
        s=check(no)
        tables.extend(dict(floor=no,**r) for r in s['groups'])
    export(RESULTS/'floor_crop_abc.csv',tables)
    data=records()
    report,rows,windows=analyze(data)
    FOCUS.mkdir(exist_ok=True)
    export(FOCUS/'timeline.csv',rows)
    export(FOCUS/'windows.csv',windows)
    video(data,rows)
    report['products']={p.name:checksum(p) for p in FOCUS.iterdir() if p.suffix in ('.csv','.jpg','.mp4')}
    write_json(FOCUS/'id41.json',report)
    print('Verified',len(rows),'frames,',report['observations'],'observations, output:',FOCUS)


if __name__=='__main__':
    main()
