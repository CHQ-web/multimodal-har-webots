"""Paired replays on the existing 16 development scenes; never read test observations."""
import argparse
from collections import defaultdict
from time import perf_counter

import numpy as np

from challenge_round2_common import ROOT, entries, protocol, verify_visual, visual_folder, verify_file, rows, read_json, write_json, sha256
from prepare_masked_recovery import extension, OUT as RECOVERY
from masked_recovery_windows import development

OUT = ROOT / 'results/dual_pass_ablation'
HISTORY = ROOT / 'results/challenge_history_v2'
GROUPS = ('A','H','D-v2','H-dual','D-v3-history','D-v3')


def load_scene(e, paired):
    from association_variants import cluster_sequence
    if paired:
        verify_visual(e,'detection')
        path = visual_folder(e['resolution_family']) / 'detections.csv'
    else:
        path = RECOVERY/e['scene']/'detections.csv'
        receipt = read_json(path.parent/'detection_receipt.json')
        if sha256(path) != receipt['output_sha256'] or sha256(verify_file(e,'video.mp4')) != receipt['inputs']['input_sha256']:
            raise ValueError('Detection receipt mismatch')
    d = defaultdict(list)
    for row in rows(path):
        d[int(row['frame'])].append(tuple(float(row[k]) for k in ('confidence','x1','y1','x2','y2')))
    v = paired[1080] if paired else e
    meta = read_json(verify_file(v,'metadata.json'))
    clusters = cluster_sequence(rows(verify_file(v,'lidar.csv')),meta)
    return (meta,d,clusters),sha256(path),v['summary']['sha256']['lidar.csv']


def tracking():
    from association_variants import run_tracker
    from history_lidar_association import replay
    from dual_pass_association import replay_dual
    from challenge_replay import write_rows, TRACK_FIELDS
    protocol()
    s=read_json(HISTORY/'train_selection.json')
    for name,hsh in s['sources'].items():
        if sha256(ROOT/name)!=hsh:
            raise ValueError('D-v2 source changed')
    alpha,h,l,gate=(s[k] for k in ('alpha','history_weight','lidar_weight','gate'))
    configs={'H':(0,0,0),'D-v2':(l,0,0),'H-dual':(0,h,0),
             'D-v3-history':(l,h,0),'D-v3':(l,h,l)}
    by=entries()
    scenes=development()
    stats=[]
    for e in scenes:
        scene=e['scene']; paired=by.get(e['resolution_family'])
        data,det_hash,scan_hash=load_scene(e,paired)
        for g in GROUPS:
            start=perf_counter()
            if g=='A':
                rec,st,_=run_tracker(data,'A')
            else:
                low,hh,hl=configs[g]
                rec,st=replay_dual(data,alpha,h,low,gate,hh,hl)
            elapsed=perf_counter()-start
            if g in ('H','D-v2'):
                reference,_,_,_=replay(data,alpha,h,configs[g][0],gate)
                if rec!=reference:
                    raise ValueError('Low-only ablation must reproduce D-v2 hook')
            dst=OUT/'replay'/g/scene/'trajectories.csv'
            write_rows(dst,TRACK_FIELDS,rec)
            stats.append(dict(scene=scene,split=e['split'],group=g,frames=e['frames'],records=len(rec),
                              track_sha256=sha256(dst),detection_sha256=det_hash,scan_sha256=scan_hash,
                              tracking_ms_per_frame=elapsed*1000/e['frames'],**st))
        print('Replayed',scene,flush=True)
    write_json(OUT/'replay.json',dict(scope='train and validation only; no tuning',groups=GROUPS,
               prior_selection_sha256=sha256(HISTORY/'train_selection.json'),configs=configs,
               tracking_source_sha256=sha256(ROOT/'dual_pass_association.py'),scenes=stats))


def evaluate():
    import csv
    from trackeval.metrics import HOTA, Identity, CLEAR
    from evaluate_baseline_tracking import extract
    from baseline_eval_common import iou_matrix
    from challenge_round2_common import gt_records
    p,_=protocol()
    report=read_json(OUT/'replay.json')
    if report['tracking_source_sha256']!=sha256(ROOT/'dual_pass_association.py'):
        raise ValueError('Tracking source changed')
    es={e['scene']:e for e in development()}
    summaries=[]
    for g in GROUPS:
        models=(HOTA(),Identity({'THRESHOLD':p['tracking_iou'],'PRINT_CONFIG':False}),
                CLEAR({'THRESHOLD':p['tracking_iou'],'PRINT_CONFIG':False}))
        scores=[{} for _ in models]
        selected=[r for r in report['scenes'] if r['group']==g]
        for r in selected:
            e=es[r['scene']]; gt=gt_records(e); tr=defaultdict(list)
            path=OUT/'replay'/g/e['scene']/'trajectories.csv'
            if sha256(path)!=r['track_sha256']:
                raise ValueError('Trajectory hash mismatch')
            for t in rows(path):
                tr[int(t['frame'])].append((int(t['track_id']),[float(t[k]) for k in ('x1','y1','x2','y2')]))
            gm={k:i for i,k in enumerate(sorted({x['person_id'] for people in gt.values() for x in people}))}
            tm={k:i for i,k in enumerate(sorted({x[0] for people in tr.values() for x in people}))}
            gf,tf,sim=[],[],[]
            for f in range(1,e['frames']+1):
                a,b=gt.get(f,[]),tr.get(f,[])
                gf.append(np.array([gm[x['person_id']] for x in a],dtype=int))
                tf.append(np.array([tm[x[0]] for x in b],dtype=int))
                sim.append(iou_matrix([x['box'] for x in a],[x[1] for x in b]))
            d=dict(num_timesteps=e['frames'],num_gt_ids=len(gm),num_tracker_ids=len(tm),
                   num_gt_dets=sum(map(len,gf)),num_tracker_dets=sum(map(len,tf)),
                   gt_ids=gf,tracker_ids=tf,similarity_scores=sim)
            for model,score in zip(models,scores):
                score[e['scene']]=model.eval_sequence(d)
        for split in ('train','validation'):
            for domain in ('combined','challenge','partial_sitting'):
                sub=[r for r in selected if r['split']==split and (domain=='combined' or
                    (r['scene'].startswith('challenge_') if domain=='challenge' else r['scene'].startswith('recovery_')))]
                values=extract(*(m.combine_sequences({r['scene']:s[r['scene']] for r in sub}) for m,s in zip(models,scores)))
                summaries.append(dict(group=g,split=split,domain=domain,**values,
                    high_changes=sum(r.get('high_changed_vs_iou_frames',0) for r in sub),
                    high_lidar_changes=sum(r.get('high_changed_vs_history_frames',0) for r in sub),
                    high_lidar_selected=sum(r.get('high_selected_lidar_matches',0) for r in sub),
                    low_lidar_changes=sum(r.get('changed_vs_history_frames',0) for r in sub),
                    tracking_ms_per_frame=sum(r['tracking_ms_per_frame']*r['frames'] for r in sub)/sum(r['frames'] for r in sub)))
    write_json(OUT/'metrics.json',{'scope':report['scope'],'rows':summaries})
    with (OUT/'comparison.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(summaries[0])); w.writeheader(); w.writerows(summaries)
    for r in summaries:
        if r['split']=='validation' and r['domain']=='combined':
            print(r['group'], 'HOTA',round(r['HOTA']*100,2),'IDF1',round(r['IDF1']*100,2),'IDSW',r['IDSW'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('tracking','evaluate'))
    {'tracking':tracking,'evaluate':evaluate}[p.parse_args().stage]()
