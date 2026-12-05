"""Development-only detector-ROI RTMO fallback for D-v2 tracked observations.

The same track rectangles and image frames are used for raw and relinked IDs.
No GT or virtual joint coordinates are used to generate or fill keypoints.
"""
import json
from collections import defaultdict

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from rtmlib import Body
from challenge_round2_common import ROOT,entries,protocol,visual_folder,verify_visual,scene_dir,rows,read_json,write_json,sha256
from webots_pose_association import skeleton_box,compute_iou,IOU_THRESHOLD,KEYPOINT_THRESHOLD

V2=ROOT/'results/challenge_history_v2'; OUT=ROOT/'results/occlusion_recovery'; GROUP='V2_1080'


def full_matches(track_boxes,pose):
    kp=np.asarray(pose['keypoints'],dtype=float).reshape(-1,17,2); sc=np.asarray(pose['scores'],dtype=float).reshape(-1,17)
    pb=[skeleton_box(k,s) for k,s in zip(kp,sc)]; costs=np.full((len(track_boxes),len(pb)),1e6)
    for i,b in enumerate(track_boxes):
        for j,p in enumerate(pb):
            if p is not None and (ov:=compute_iou(b,p))>=IOU_THRESHOLD: costs[i,j]=1-ov
    rr,cc=linear_sum_assignment(costs)
    return {int(i):(kp[j].copy(),sc[j].copy()) for i,j in zip(rr,cc) if costs[i,j]<1e6}


def valid_count(kp,sc): return int(((sc>=KEYPOINT_THRESHOLD)&np.isfinite(kp).all(axis=1)).sum())


def crop_candidate(body,image,box,other_boxes,existing):
    b=np.asarray(box,dtype=float); w,h=b[2]-b[0],b[3]-b[1]
    if w<18 or h<38: return None,'small_roi'
    x1,y1,x2,y2=map(int,[max(0,b[0]-.12*w),max(0,b[1]-.12*h),min(image.shape[1],b[2]+.12*w),min(image.shape[0],b[3]+.12*h)])
    if x2<=x1 or y2<=y1: return None,'invalid_roi'
    kp,sc=body(image[y1:y2,x1:x2].copy()); kp=np.asarray(kp,dtype=float).reshape(-1,17,2); sc=np.asarray(sc,dtype=float).reshape(-1,17)
    candidates=[]
    for k,s in zip(kp,sc):
        k=k+np.array([x1,y1]); s=s.copy()
        # Do not emit predicted joints beyond the observed person rectangle.
        inside=(k[:,0]>=b[0])&(k[:,0]<=b[2])&(k[:,1]>=b[1])&(k[:,1]<=b[3])
        valid=(s>=KEYPOINT_THRESHOLD)&np.isfinite(k).all(axis=1)
        if valid.sum()<6 or (valid&inside).sum()<.75*valid.sum(): continue
        s[~inside|~np.isfinite(k).all(axis=1)]=0.
        if valid_count(k,s)<6: continue
        pb=skeleton_box(k,s)
        if pb is None or (overlap:=compute_iou(b,pb))<.15: continue
        # Avoid another already assigned person or an ambiguous competing box.
        if any(compute_iou(q,pb)>overlap+.10 for q in other_boxes): continue
        if any(compute_iou(q,pb)>.55 for q in existing if q is not None): continue
        candidates.append((overlap,valid_count(k,s),k,s))
    if not candidates: return None,'no_reliable_crop_pose'
    _,_,k,s=max(candidates,key=lambda a:(a[0],a[1])); return (k,s),'recovered'


def main():
    p,_=protocol(); sel=read_json(V2/'train_selection.json'); replay=read_json(V2/'replay_receipts.json')
    if replay['selection_sha256']!=sha256(V2/'train_selection.json'): raise RuntimeError('D-v2 receipt mismatch')
    for name,digest in sel['sources'].items():
        if sha256(ROOT/name)!=digest: raise RuntimeError('D-v2 source changed')
    models=p['runtime']['models']['pose']; model_path=__import__('pathlib').Path(models['path'])
    if sha256(model_path)!=models['sha256']: raise RuntimeError('RTMO weights changed')
    body=None; scene_summary=[]
    for family,variants in entries().items():
        e=variants[360]; name=e['scene']; verify_visual(e,'pose')
        raw=V2/'replay'/GROUP/name/'trajectories.csv'; expected=replay['output_sha256'][str(raw.relative_to(V2))]
        if sha256(raw)!=expected: raise RuntimeError('D-v2 tracks changed')
        dst=OUT/'pose'/name; dst.mkdir(parents=True,exist_ok=True); receipt=dst/'receipt.json'
        if receipt.exists():
            r=read_json(receipt)
            if r['track_sha256']!=expected or r['source_sha256']!=sha256(ROOT/'recover_occluded_pose.py') or sha256(dst/'poses.jsonl')!=r['output_sha256']: raise RuntimeError('Pose recovery receipt changed')
            scene_summary.append(r); print('SKIP',name,flush=True); continue
        if body is None:
            body=Body(pose='rtmo',mode='lightweight',to_openpose=False,backend='onnxruntime',device='cpu'); body.pose_model.score_thr=.5
        track=defaultdict(list)
        for r in rows(raw): track[int(r['frame'])].append((int(r['track_id']),np.array([float(r[k]) for k in ('x1','y1','x2','y2')])) )
        pose={r['frame']:r for r in map(json.loads,(visual_folder(family)/'pose_raw.jsonl').read_text(encoding='utf-8').splitlines())}
        counts=defaultdict(int); tmp=dst/'poses.jsonl.tmp'
        with tmp.open('w',encoding='utf-8') as file:
            for f,people in sorted(track.items()):
                boxes=[b for _,b in people]; originals=full_matches(boxes,pose[f]); final=dict(originals); provenance={i:'full' for i in originals}
                adequate={i for i,(k,s) in originals.items() if valid_count(k,s)>=6}; counts['track_records']+=len(people); counts['full_pose_adequate']+=len(adequate)
                missing=[i for i in range(len(people)) if i not in adequate]
                if missing:
                    image=cv2.imread(str(scene_dir(e)/'rgb'/f'{f:04d}.png'))
                    if image is None: raise RuntimeError('Missing original RGB')
                for i in sorted(missing,key=lambda j:-np.prod(boxes[j][2:]-boxes[j][:2])):
                    other=[b for j,b in enumerate(boxes) if j!=i]; already=[skeleton_box(k,s) for j,(k,s) in final.items() if j!=i and valid_count(k,s)>=6]
                    candidate,reason=crop_candidate(body,image,boxes[i],other,already)
                    counts[reason]+=1
                    if candidate is not None: final[i]=candidate; provenance[i]='crop'
                for i,(tid,b) in enumerate(people):
                    record={'frame':f,'raw_track_id':tid,'box':b.tolist()}
                    for tag,m in [('full',originals),('recovered',final)]:
                        k,s=m.get(i,(np.zeros((17,2)),np.zeros(17))); k=np.where(np.isfinite(k),k,0); s=np.where(np.isfinite(s),s,0)
                        record[tag]={'keypoints':k.tolist(),'scores':s.tolist(),'valid_joints':valid_count(k,s)}
                    record['source']=provenance.get(i,'missing'); counts['recovered_pose_adequate']+=record['recovered']['valid_joints']>=6
                    file.write(json.dumps(record,allow_nan=False)+'\n')
        tmp.replace(dst/'poses.jsonl')
        r={'scene':name,'split':e['split'],'track_sha256':expected,'source_sha256':sha256(ROOT/'recover_occluded_pose.py'),'model_sha256':models['sha256'],'output_sha256':sha256(dst/'poses.jsonl'),'roi_score_threshold':.5,'stats':dict(counts)}
        write_json(receipt,r); scene_summary.append(r); print(name,dict(counts),flush=True)
    write_json(OUT/'pose_recovery_summary.json',{'scope':'Development-only; D-v2 1080 tracks; GT not used; crop pose predictions may still be inaccurate under severe occlusion','scenes':scene_summary})


if __name__=='__main__': main()
