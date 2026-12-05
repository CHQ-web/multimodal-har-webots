"""Paired development-only A/B/C1-C3/D1-D3 replay and pose association."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from time import perf_counter

import numpy as np
import supervision as sv
from scipy.optimize import linear_sum_assignment
from challenge_round2_common import ROOT, DATA, OUT, GROUPS, RESOLUTIONS, entries, protocol, verify_visual, verify_file, visual_folder, sha256, read_json, write_json, rows, BASE_PROTOCOL, BCD_PROTOCOL
from association_variants import make_tracker, cluster_sequence, run_tracker
from diagnose_second_pass import AuditMetric, matches_from_score
from webots_pose_association import compute_iou, skeleton_box, IOU_THRESHOLD, KEYPOINT_THRESHOLD

TRACK_FIELDS=('frame','track_id','x1','y1','x2','y2')
AUDIT_FIELDS=('frame','candidate_track_index','low_detection_index','confidence','visual_iou','points','camera_residual_m','track_distance_m','support','agreement','temporal_consistency','reliability','effective_weight_factor','combined_similarity')


def write_rows(path,fields,records):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(fields); w.writerows(records)


def group_config(group,bcd):
    if group=='A': return 'A',0.,0.,.8,None
    if group=='B': return 'B',bcd['configs']['B']['alpha'],0.,.8,None
    method=group[0]; c=bcd['configs'][method]
    return method,c['alpha'],c['weight'],c['gate'],RESOLUTIONS[int(group[1])-1]


def read_detections(family):
    det=defaultdict(list)
    for r in rows(visual_folder(family)/'detections.csv'):
        det[int(r['frame'])].append(tuple(float(r[k]) for k in ('confidence','x1','y1','x2','y2')))
    return det


def instrumented_replay(data,method,alpha,weight,gate):
    meta,ds,clusters=data
    metric=AuditMetric(method,alpha,weight,gate,meta,clusters)
    tracker=make_tracker(float(meta['fps']),metric)
    records=[]; frames=[]; counts=Counter(); durations=[]
    for frame in range(1,int(meta['frames'])+1):
        d=ds.get(frame,[]); boxes=np.array([r[1:] for r in d],dtype=np.float32).reshape(-1,4); conf=np.array([r[0] for r in d],dtype=np.float32)
        det=sv.Detections(xyxy=boxes,confidence=conf,class_id=np.zeros(len(conf),dtype=int),data={'source_index':np.arange(len(conf),dtype=int)})
        low=np.flatnonzero(conf<.5); high=len(conf)-len(low); audit_start=len(metric.audit)
        metric.begin(frame,det); t=perf_counter(); tracked=tracker.update(det); durations.append((perf_counter()-t)*1000)
        assigned={int(idx):int(tid) for idx,tid in zip(tracked.data.get('source_index',[]),tracked.tracker_id) if tid>=0}
        records.extend((frame,int(tid),*map(int,box)) for box,tid in zip(tracked.xyxy,tracked.tracker_id) if tid>=0)
        before=metric.first; second=metric.second
        if second is None:
            if metric.calls!=0: raise RuntimeError('Unexpected ByteTrack call order')
            first_n=0; remaining=0; base=score=np.empty((0,len(low)))
        else:
            tr,lo,base,score=second; first_n=len(before[0]); remaining=len(tr)
            np.testing.assert_array_equal(lo,boxes[low])
        matches=matches_from_score(score,tracker.minimum_iou_threshold)
        actual={j for j,i in enumerate(low) if int(i) in assigned}
        if set(matches)!=actual: raise RuntimeError('Instrumented assignment audit disagrees with tracker output')
        visual=base.astype(float)-alpha*(1-conf[low][None,:]/.5) if base.size else base
        visual_matches=matches_from_score(visual,tracker.minimum_iou_threshold)
        by_pair={(int(r[1]),int(r[2])):r for r in metric.audit[audit_start:]}
        costs={(i,j):float(visual[i,j]-score[i,j]) for i,j in by_pair}
        applied=sum(v>1e-9 for v in costs.values())
        selected_nonzero=sum(costs.get((i,j),0)>1e-9 for j,i in matches.items())
        changed=method in ('C','D') and matches!=visual_matches
        counts.update({'frames':1,'detections':len(conf),'low_detections':len(low),'low_detection_frames':int(len(low)>0),
            'second_pass_frames':int(base.size>0),'second_pass_pairs':int(base.size),'second_pass_frames_multiple_remaining_tracks':int(base.size>0 and remaining>1),
            'active_low_detections':len(low) if remaining else 0,'low_without_remaining_track':len(low) if not remaining else 0,
            'low_with_visual_candidate':int(np.count_nonzero(np.any(base>=tracker.minimum_iou_threshold,axis=0))) if base.size else 0,
            'matched_low_detections':len(matches),'nonzero_lidar_cost_pairs':applied,'matched_low_with_nonzero_lidar_cost':selected_nonzero,
            'counterfactual_visual_assignment_changed_frames':int(changed),
            'counterfactual_visual_assignment_changed_pairs':len(set(matches.items())^set(visual_matches.items())) if changed else 0})
        frames.append([frame,high,len(low),first_n,remaining,int(base.size),len(matches),applied,selected_nonzero,int(changed),len(visual_matches)])
    expected,_,_=run_tracker(data,method,alpha,weight,gate)
    if records!=expected: raise RuntimeError('Instrumentation changed tracking output')
    stats=dict(counts); stats['eligible_lidar_detections']=metric.stats.get('eligible_lidar_detections',0); stats['lidar_pairs']=metric.stats.get('lidar_pairs',0)
    stats['median_instrumented_update_ms']=float(np.median(durations[3:] or durations)); stats['timing_scope']='instrumented tracker update only; excludes clustering, inference, IO; not end-to-end latency'
    return records,frames,metric.audit,stats


def associate_poses(records,pose_records,out):
    tracks=defaultdict(list)
    for f,tid,*b in records: tracks[f].append((tid,b))
    joints=[]; pairs=[]
    for f,people in sorted(tracks.items()):
        pose=pose_records[f]; kp=np.asarray(pose['keypoints'],dtype=float).reshape(-1,17,2); conf=np.asarray(pose['scores'],dtype=float).reshape(-1,17)
        pose_boxes=[skeleton_box(k,s) for k,s in zip(kp,conf)]; cost=np.full((len(people),len(pose_boxes)),1e6)
        for i,(_,b) in enumerate(people):
            for j,pb in enumerate(pose_boxes):
                if pb is not None:
                    iou=compute_iou(b,pb)
                    if iou>=IOU_THRESHOLD: cost[i,j]=1-iou
        rr,cc=linear_sum_assignment(cost); match={i:j for i,j in zip(rr,cc) if cost[i,j]<1e6}
        for i,(tid,_) in enumerate(people):
            j=match.get(i); pairs.append([f,pose['timestamp'],tid,j if j is not None else '',1-cost[i,j] if j is not None else '',int(j is not None)])
            for k in range(17):
                x,y,c=(*kp[j,k],conf[j,k]) if j is not None else (np.nan,np.nan,0.)
                valid=int(np.isfinite([x,y,c]).all() and c>=KEYPOINT_THRESHOLD)
                joints.append([f,tid,k,x if valid else '',y if valid else '',c if np.isfinite(c) else 0,valid])
    write_rows(out/'association/keypoints.csv',['frame','track_id','joint_id','x','y','confidence','valid'],joints)
    write_rows(out/'association/associations.csv',['frame','timestamp','track_id','pose_index','iou','matched'],pairs)
    return {'track_records':len(records),'matched_pose_records':sum(r[-1] for r in pairs),'valid_joints':sum(r[-1] for r in joints)}


def replay_tracking():
    _,bcd=protocol(); results=[]
    for family,variants in entries().items():
        e=variants[360]; receipt=verify_visual(e,'detection'); ds=read_detections(family)
        meta=read_json(verify_file(e,'metadata.json')); by_res={}
        for resolution in RESOLUTIONS:
            er=variants[resolution]; mr=read_json(verify_file(er,'metadata.json'))
            by_res[resolution]=(mr,ds,cluster_sequence(rows(verify_file(er,'lidar.csv')),mr))
        baseline_b=None
        for group in GROUPS:
            method,alpha,weight,gate,res=group_config(group,bcd); data=(meta,ds,{}) if res is None else by_res[res]
            rec,fr,audit,stats=instrumented_replay(data,method,alpha,weight,gate)
            if group=='B': baseline_b=rec
            out=OUT/'replay'/group/e['scene']; out.mkdir(parents=True,exist_ok=True)
            write_rows(out/'tracking/trajectories.csv',TRACK_FIELDS,rec)
            write_rows(out/'tracking/frame_diagnostics.csv',['frame','high_detections','low_detections','initial_tracks','remaining_tracks','candidate_pairs','matched_low','nonzero_lidar_pairs','selected_nonzero_lidar_pairs','counterfactual_assignment_changed','visual_only_matches'],fr)
            write_rows(out/'tracking/lidar_pair_audit.csv',AUDIT_FIELDS,audit)
            result={'family':family,'scene':e['scene'],'split':e['split'],'case':e['case'],'group':group,'resolution':res,'alpha':alpha,'weight':weight,'gate':gate,
                    'records':len(rec),'track_records_symmetric_difference_vs_B':len(set(rec)^set(baseline_b)) if baseline_b is not None else None,**stats}
            results.append(result)
            print(f'{family} {group}: low={stats["low_detections"]} active_frames={stats["second_pass_frames"]} multi={stats["second_pass_frames_multiple_remaining_tracks"]} eligible={stats["eligible_lidar_detections"]} changed={stats["counterfactual_visual_assignment_changed_frames"]}',flush=True)
    paths={str(p.relative_to(OUT)):sha256(p) for p in (OUT/'replay').glob('*/*/tracking/*.csv')}
    write_json(OUT/'replay_tracking.json',{'status':'development_only','source_sha256':sha256(ROOT/'challenge_replay.py'),'base_protocol_sha256':sha256(BASE_PROTOCOL),'bcd_protocol_sha256':sha256(BCD_PROTOCOL),'groups':list(GROUPS),'entries':results,'output_sha256':paths})


def replay_pose():
    report=read_json(OUT/'replay_tracking.json'); protocol()
    if report['source_sha256']!=sha256(ROOT/'challenge_replay.py'): raise RuntimeError('Replay script changed')
    for p,h in report['output_sha256'].items():
        if sha256(OUT/p)!=h: raise RuntimeError('Tracking output changed')
    summary=[]
    for family,variants in entries().items():
        e=variants[360]; verify_visual(e,'pose')
        poses={r['frame']:r for r in map(json.loads,(visual_folder(family)/'pose_raw.jsonl').read_text(encoding='utf-8').splitlines())}
        if set(poses)!=set(range(1,e['frames']+1)): raise RuntimeError('Incomplete pose records')
        for group in GROUPS:
            out=OUT/'replay'/group/e['scene']; rec=[tuple(int(r[k]) for k in TRACK_FIELDS) for r in rows(out/'tracking/trajectories.csv')]
            summary.append({'family':family,'scene':e['scene'],'split':e['split'],'group':group,**associate_poses(rec,poses,out)})
        print('PASS pose association',family,flush=True)
    write_json(OUT/'replay_pose.json',{'status':'development_only','tracking_report_sha256':sha256(OUT/'replay_tracking.json'),'entries':summary,'output_sha256':{str(p.relative_to(OUT)):sha256(p) for p in (OUT/'replay').glob('*/*/association/*.csv')}})


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('stage',choices=('tracking','pose')); a=p.parse_args()
    if a.stage=='tracking': replay_tracking()
    else: replay_pose()


if __name__=='__main__': main()
