"""Build a new train/validation-only dataset from original + challenge A tracks.

32 consecutive predicted frames, identity-consistent supervision and the
original pose quality rules. Challenge resolution siblings share images, so
only the 360-beam representative is used. GT supplies labels, never features.
"""
import argparse
import csv
import json
from collections import Counter,defaultdict
from pathlib import Path

import numpy as np
import build_webots_training_dataset as base
from challenge_round2_common import ROOT,DATA as CHALLENGE,OUT as ROUND2,entries,protocol,verify_file,verify_visual,sha256,rows,write_json
from evaluate_challenge_round2 import verify_replay

RESULTS=ROOT/'results'; ORIGINAL=ROOT/'data/simulation'
DEFAULT=RESULTS/'training_dataset_expanded_v2'
TRAIN_STRIDE=8; VAL_STRIDE=16


def process_challenge(entry,stride):
    scene=entry['scene']; data=CHALLENGE/scene; out=ROUND2/'replay/A'/scene
    meta=json.loads(verify_file(entry,'metadata.json').read_text(encoding='utf-8'))
    width,height,fps=int(meta['width']),int(meta['height']),float(meta['fps'])
    if (width,height,fps)!=(1280,720,25.): raise RuntimeError('Unexpected capture geometry')
    gt_file=verify_file(entry,'ground_truth.csv')
    gt=defaultdict(list); timestamps={}
    for r in rows(gt_file):
        f=int(r['frame']); ts=float(r['timestamp']); label=int(r['label'])
        if f in timestamps and timestamps[f]!=ts: raise RuntimeError('Inconsistent timestamp')
        timestamps[f]=ts
        if not 0<=label<3 or r['activity']!=base.CLASSES[label]: raise RuntimeError('Invalid class')
        if r['visible']=='1': gt[f].append((r['person_id'],label,base.box(r)))
    track_boxes=defaultdict(dict); tracks_by_frame=defaultdict(list)
    tpath=out/'tracking/trajectories.csv'; kpath=out/'association/keypoints.csv'
    for r in rows(tpath):
        f,tid=int(r['frame']),int(r['track_id']); b=base.box(r)
        if f not in timestamps or f in track_boxes[tid]: raise RuntimeError('Invalid track frame')
        track_boxes[tid][f]=b; tracks_by_frame[f].append((tid,b))
    joints={tid:{f:np.zeros((17,4),dtype=np.float32) for f in fs} for tid,fs in track_boxes.items()}; seen=set()
    for r in rows(kpath):
        f,tid,j=int(r['frame']),int(r['track_id']),int(r['joint_id']); key=(tid,f,j)
        if key in seen or not 0<=j<17 or f not in track_boxes.get(tid,{}): raise RuntimeError('Invalid joint slot')
        seen.add(key)
        if r['valid']!='1': continue
        b=track_boxes[tid][f]; cx,cy=(b[0]+b[2])/2,(b[1]+b[3])/2; scale=max(b[3]-b[1],1.)
        x,y,c=float(r['x']),float(r['y']),float(r['confidence'])
        if not np.isfinite([x,y,c]).all(): raise RuntimeError('Nonfinite joint')
        joints[tid][f][j]=[(x-cx)/scale,(y-cy)/scale,c,1.]
    if seen!={(tid,f,j) for tid,fs in track_boxes.items() for f in fs for j in range(17)}: raise RuntimeError('Missing joint slots')
    labels=base.associate_labels(tracks_by_frame,gt); samples=[]; audit=[]
    for tid,fs in sorted(track_boxes.items()):
        for start in range(min(fs),max(fs)-base.WINDOW+2,stride):
            stop=start+base.WINDOW-1; ids=list(range(start,stop+1))
            log={'split':entry['split'],'scene_id':scene,'track_id':tid,'start_frame':start,'end_frame':stop,'end_timestamp':timestamps[stop],
                 'valid_pose_frames':0,'matched_label_frames':0,'gt_person_id':'','label':'','activity':'','mean_label_iou':'','accepted':0,'reason':''}
            if not all(f in fs for f in ids): log['reason']='track_gap'; audit.append(log); continue
            window=np.stack([joints[tid][f] for f in ids]); valid=int((window[:,:,3].sum(axis=1)>=base.MIN_VALID_JOINTS).sum()); log['valid_pose_frames']=valid
            matches=[labels[tid,f] for f in ids if (tid,f) in labels]; log['matched_label_frames']=len(matches)
            if valid<base.MIN_POSE_FRAMES: log['reason']='pose_coverage'
            elif len(matches)<base.MIN_LABEL_FRAMES or (tid,stop) not in labels: log['reason']='label_coverage'
            elif len({(g,y) for g,y,_ in matches})!=1: log['reason']='identity_or_label_change'
            else:
                gid,label,_=matches[0]; b=np.array([fs[f] for f in ids],dtype=np.float32); cx,cy=(b[:,0]+b[:,2])/2,(b[:,1]+b[:,3])/2
                motion=np.stack([np.diff(cx,prepend=cx[0])/width,np.diff(cy,prepend=cy[0])/height,(b[:,2]-b[:,0])/width,(b[:,3]-b[:,1])/height],axis=1).astype(np.float32)
                log.update(gt_person_id=gid,label=label,activity=base.CLASSES[label],mean_label_iou=float(np.mean([x[2] for x in matches])),accepted=1,reason='accepted')
                samples.append((window.astype(np.float32),motion,label,log.copy()))
            audit.append(log)
    return samples,audit,{str(p.relative_to(ROOT)):sha256(p) for p in (gt_file,data/'metadata.json',tpath,kpath)}


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--output-dir',type=Path,default=DEFAULT); a=p.parse_args(); out=a.output_dir.resolve()
    if not out.is_relative_to(RESULTS) or out==RESULTS: raise RuntimeError('Output must be a dedicated results subdirectory')
    if out.exists(): raise FileExistsError(f'Refusing to overwrite existing dataset: {out}')
    protocol(); verify_replay(require_pose=True)
    original=json.loads((ORIGINAL/'dataset_manifest.json').read_text(encoding='utf-8'))['sequences']
    es=[('original',e) for e in original if e['split'] in ('train','validation')]+[('challenge',v[360]) for v in entries().values()]
    all_samples=defaultdict(list); audit=[]; sources={}; by_domain=defaultdict(Counter); rejections=defaultdict(Counter)
    for domain,e in sorted(es,key=lambda x:(x[1]['split'],x[0],x[1]['scene'])):
        if e['split'] not in ('train','validation') or e['state']!='structural_QA_pass': raise RuntimeError('Unexpected dataset entry')
        stride=TRAIN_STRIDE if e['split']=='train' else VAL_STRIDE
        if domain=='original':
            # Scoped adapter of the original builder, without altering frozen source.
            base.STRIDE=stride; s,logs,hashes=base.process_scene(e)
        else:
            verify_visual(e,'pose'); s,logs,hashes=process_challenge(e,stride)
        all_samples[e['split']].extend(s); sources[e['scene']]=hashes
        for l in logs: l['source_domain']=domain
        audit.extend(logs); by_domain[(e['split'],domain)].update(base.CLASSES[x[2]] for x in s); rejections[(e['split'],domain)].update(l['reason'] for l in logs)
        print(f'{e["scene"]}: {len(s)}/{len(logs)} accepted',flush=True)
    if {x[3]['scene_id'] for x in all_samples['train']}&{x[3]['scene_id'] for x in all_samples['validation']}: raise RuntimeError('Cross-split leakage')
    out.mkdir(parents=True)
    report={'class_labels':dict(enumerate(base.CLASSES)),'parameters':{'window_frames':base.WINDOW,'stride_train':TRAIN_STRIDE,'stride_validation':VAL_STRIDE,'fps':25,'minimum_valid_joints':base.MIN_VALID_JOINTS,'minimum_pose_frames':base.MIN_POSE_FRAMES,'minimum_label_frames':base.MIN_LABEL_FRAMES,'label_iou_threshold':base.GT_IOU_THRESHOLD,'require_current_frame_label':True,'reject_mixed_identities_or_labels':True},'splits':{},'sources':sources,'original_manifest_sha256':sha256(ORIGINAL/'dataset_manifest.json'),'challenge_manifest_sha256':sha256(CHALLENGE/'challenge_manifest.json'),'challenge_replay_sha256':sha256(ROUND2/'replay_pose.json'),'builder_sha256':sha256(Path(__file__)),'test_untouched':True,'note':'Stricter quality-filtered prediction windows; stride 8 increases overlapping train windows, not independent scenes. Challenge siblings deduplicated. No new test data.'}
    for split in ('train','validation'):
        report['splits'][split]=base.save_split(out,split,all_samples[split]); report['splits'][split]['domains']={d:{'samples':sum(by_domain[split,d].values()),'class_counts':{k:by_domain[split,d][k] for k in base.CLASSES},'audit_counts':dict(rejections[split,d])} for d in ('original','challenge')}
    with (out/'window_audit.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(audit[0])); w.writeheader(); w.writerows(audit)
    write_json(out/'dataset_summary.json',report)
    print(json.dumps(report['splits'],indent=2),flush=True); print('Dataset:',out,flush=True)


if __name__=='__main__': main()
