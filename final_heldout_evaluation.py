"""Run the locked six-group test protocol. Scoring opens labels only after prediction."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from final_heldout_protocol import LOCK, OUT, test_entries, validate_lock, scene_dir, verify_file, rgb_hash
from challenge_round2_common import read_json, write_json, sha256, rows, protocol

GROUPS = ('A','H','D-v2','H-dual','D-v3-history','D-v3')
DOMAINS = ('combined','challenge','partial_sitting')


def visual_path(e):
    return OUT/'visual'/e['scene']


def replay_path(e,group):
    return OUT/'replay'/group/e['scene']


def domain(e):
    return 'challenge' if e['scene'].startswith('challenge_') else 'partial_sitting'


def verify_receipt(folder, stage, expected, outputs):
    path=folder/f'{stage}_receipt.json'
    if not path.exists():
        return False
    receipt=read_json(path)
    if receipt['inputs']!=expected or receipt['outputs']!={n:sha256(folder/n) for n in outputs}:
        raise ValueError(f'Changed {stage} artifact at {folder}')
    return True


def finish(folder, stage, inputs, files, metrics=None):
    write_json(folder/f'{stage}_receipt.json',dict(inputs=inputs,
               outputs={n:sha256(folder/n) for n in files},metrics=metrics))


def visual(e,stage,model,locked):
    import challenge_visual as cv
    folder=visual_path(e); folder.mkdir(parents=True,exist_ok=True)
    name='detections.csv' if stage=='detection' else 'pose_raw.jsonl'
    key='tracking' if stage=='detection' else 'pose'
    source=sha256(verify_file(e,'video.mp4')) if stage=='detection' else rgb_hash(e)
    inputs=dict(protocol_sha256=sha256(LOCK),input_sha256=source,
                model_sha256=locked['predictor_sha256'][key])
    if not verify_receipt(folder,stage,inputs,[name]):
        with patch.object(cv,'verify_file',verify_file),patch.object(cv,'scene_dir',scene_dir),patch.object(cv,'rgb_sequence_hash',rgb_hash):
            metrics,observed,_=(cv.detection if stage=='detection' else cv.pose)(e,model,folder)
        if observed!=source:
            raise ValueError('Visual source mismatch')
        finish(folder,stage,inputs,[name],metrics)
    return folder/name


def detection():
    from challenge_visual import setup_detector
    locked=validate_lock(); es=test_entries(); model=setup_detector()
    for e in es:
        visual(e,'detection',model,locked)
        print('Detection',e['scene'],flush=True)


def visual_checked(e,stage,locked):
    folder=visual_path(e); name='detections.csv' if stage=='detection' else 'pose_raw.jsonl'
    key='tracking' if stage=='detection' else 'pose'
    source=e['summary']['sha256']['video.mp4'] if stage=='detection' else e['rgb_sha256']
    expected=dict(protocol_sha256=sha256(LOCK),input_sha256=source,model_sha256=locked['predictor_sha256'][key])
    if not verify_receipt(folder,stage,expected,[name]):
        raise ValueError('Visual receipt absent')
    return folder/name


def tracking():
    from association_variants import cluster_sequence, run_tracker
    from dual_pass_association import replay_dual
    from challenge_replay import write_rows,TRACK_FIELDS
    locked=validate_lock(); es=test_entries(); p=locked['parameters']; stats=[]
    for e in es:
        file=visual_checked(e,'detection',locked)
        d=defaultdict(list)
        for r in rows(file):
            d[int(r['frame'])].append(tuple(float(r[k]) for k in ('confidence','x1','y1','x2','y2')))
        meta=read_json(verify_file(e,'metadata.json'))
        if meta['lidar_resolution']!=p['beams']:
            raise ValueError('Wrong scan resolution')
        clusters=cluster_sequence(rows(verify_file(e,'lidar.csv')),meta)
        data=(meta,d,clusters)
        for g in GROUPS:
            folder=replay_path(e,g); folder.mkdir(parents=True,exist_ok=True)
            inputs=dict(protocol_sha256=sha256(LOCK),det_sha256=sha256(file),
                        lidar_sha256=e['summary']['sha256']['lidar.csv'],group=g)
            if not verify_receipt(folder,'tracking',inputs,['trajectories.csv']):
                start=perf_counter()
                if g=='A':
                    rec,s,_=run_tracker(data,'A')
                else:
                    low,hh,hl=locked['association_configs'][g]
                    rec,s=replay_dual(data,p['alpha'],p['history_weight'],low,p['gate_m'],hh,hl)
                elapsed=perf_counter()-start
                write_rows(folder/'trajectories.csv',TRACK_FIELDS,rec)
                finish(folder,'tracking',inputs,['trajectories.csv'],dict(records=len(rec),tracking_ms_per_frame=elapsed*1000/e['frames'],**s))
            stats.append(dict(scene=e['scene'],group=g,**read_json(folder/'tracking_receipt.json')['metrics']))
        print('Tracking',e['scene'],flush=True)
    write_json(OUT/'tracking_replay.json',dict(protocol_sha256=sha256(LOCK),scenes=stats))


def tracking_checked(e,g,locked):
    folder=replay_path(e,g)
    det=visual_checked(e,'detection',locked)
    inputs=dict(protocol_sha256=sha256(LOCK),det_sha256=sha256(det),
                lidar_sha256=e['summary']['sha256']['lidar.csv'],group=g)
    if not verify_receipt(folder,'tracking',inputs,['trajectories.csv']):
        raise ValueError('Tracking receipt absent')
    return folder/'trajectories.csv'


def pose():
    from challenge_visual import setup_pose
    import prepare_masked_recovery as recovery
    from evaluate_dual_pass_action import CachedPose
    locked=validate_lock(); es=test_entries(); model=setup_pose()
    for e in es:
        model.pose_model.score_thr=.7
        raw=visual(e,'pose',model,locked)
        model.pose_model.score_thr=.5
        cached=CachedPose(model); previous={}
        for g in GROUPS:
            folder=replay_path(e,g); tracks=tracking_checked(e,g,locked)
            key=sha256(tracks); dst=folder/'poses.jsonl'
            inputs=dict(protocol_sha256=sha256(LOCK),track_sha256=key,raw_sha256=sha256(raw),
                        model_sha256=locked['predictor_sha256']['pose'])
            if not verify_receipt(folder,'recovery',inputs,['poses.jsonl']):
                if key in previous:
                    dst.write_bytes(previous[key].read_bytes())
                else:
                    with patch.object(recovery,'scene_dir',scene_dir):
                        recovery.recover(e,raw,tracks,dst,cached)
                finish(folder,'recovery',inputs,['poses.jsonl'])
            previous[key]=dst
            # Reuse the checked input adapter from the development comparison.
            write_json(folder/'pose_receipt.json',dict(track_sha256=key,pose_sha256=sha256(dst)))
            print('Pose',e['scene'],g,flush=True)


def poses_checked(e,g,locked):
    f=replay_path(e,g); t=tracking_checked(e,g,locked); raw=visual_checked(e,'pose',locked)
    inputs=dict(protocol_sha256=sha256(LOCK),track_sha256=sha256(t),raw_sha256=sha256(raw),
                model_sha256=locked['predictor_sha256']['pose'])
    if not verify_receipt(f,'recovery',inputs,['poses.jsonl']):
        raise ValueError('Recovery receipt absent')
    return f/'poses.jsonl'


def predict():
    import torch
    import evaluate_dual_pass_action as adapter
    import evaluate_masked_recovery as inference
    from masked_gcn_tcn import ReferenceGCNTCN
    from challenge_round2_common import ROOT
    locked=validate_lock(); es=test_entries()
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=ReferenceGCNTCN().to(device)
    model.load_state_dict(torch.load(ROOT/locked['checkpoint'],map_location=device,weights_only=True)['state_dict'])
    model.eval()
    with patch.object(adapter,'OUT',OUT),patch.object(inference,'inputs',adapter.inputs):
        for e in es:
            for g in GROUPS:
                f=replay_path(e,g); path=poses_checked(e,g,locked)
                inputs=dict(protocol_sha256=sha256(LOCK),pose_sha256=sha256(path),checkpoint_sha256=locked['checkpoint_sha256'])
                if not verify_receipt(f,'action',inputs,['action_predictions.json']):
                    _,pred,abst=inference.predict(e,g,{'reference':model},device)
                    write_json(f/'action_predictions.json',dict(
                        predictions=[dict(frame=k[0],track_id=k[1],label=v['label']) for k,v in pred['reference'].items()],
                        abstentions=[dict(frame=k[0],track_id=k[1],reason=v) for k,v in abst.items()]))
                    finish(f,'action',inputs,['action_predictions.json'])
            print('Predictions',e['scene'],flush=True)
    verify_all_predictions(locked,es)


def verify_all_predictions(locked,es):
    for e in es:
        for g in GROUPS:
            f=replay_path(e,g); path=poses_checked(e,g,locked)
            inputs=dict(protocol_sha256=sha256(LOCK),pose_sha256=sha256(path),checkpoint_sha256=locked['checkpoint_sha256'])
            if not verify_receipt(f,'action',inputs,['action_predictions.json']):
                raise ValueError('All test forecasts must exist before scoring')


def ground_truth(e):
    result=defaultdict(list)
    for r in rows(verify_file(e,'ground_truth.csv')):
        if r['visible']=='1':
            result[int(r['frame'])].append(dict(person_id=r['person_id'],label=int(r['label']),
                box=np.array([float(r[k]) for k in ('x1','y1','x2','y2')])))
    return result


def tracks_by_frame(e,g):
    result=defaultdict(list)
    for r in rows(replay_path(e,g)/'trajectories.csv'):
        result[int(r['frame'])].append(dict(track_id=int(r['track_id']),
            box=np.array([float(r[k]) for k in ('x1','y1','x2','y2')])))
    return result


def score_tracking():
    from trackeval.metrics import HOTA,Identity,CLEAR
    from evaluate_baseline_tracking import extract
    from baseline_eval_common import iou_matrix
    locked=validate_lock(); es=test_entries(); verify_all_predictions(locked,es)
    table=[]; per_scene=[]
    for g in GROUPS:
        th=locked['parameters']['minimum_label_iou']
        models=(HOTA(),Identity({'THRESHOLD':th,'PRINT_CONFIG':False}),CLEAR({'THRESHOLD':th,'PRINT_CONFIG':False}))
        stores=[{} for _ in models]
        for e in es:
            gt=ground_truth(e); tr=tracks_by_frame(e,g)
            gm={k:i for i,k in enumerate(sorted({x['person_id'] for a in gt.values() for x in a}))}
            tm={k:i for i,k in enumerate(sorted({x['track_id'] for a in tr.values() for x in a}))}
            gf,tf,sim=[],[],[]
            for f in range(1,e['frames']+1):
                a,b=gt[f],tr[f]
                gf.append(np.array([gm[x['person_id']] for x in a],int))
                tf.append(np.array([tm[x['track_id']] for x in b],int))
                sim.append(iou_matrix([x['box'] for x in a],[x['box'] for x in b]))
            data=dict(num_timesteps=e['frames'],num_gt_ids=len(gm),num_tracker_ids=len(tm),
                      num_gt_dets=sum(map(len,gf)),num_tracker_dets=sum(map(len,tf)),gt_ids=gf,tracker_ids=tf,similarity_scores=sim)
            for m,s in zip(models,stores):
                s[e['scene']]=m.eval_sequence(data)
            per_scene.append(dict(group=g,scene=e['scene'],**extract(*(s[e['scene']] for s in stores))))
        for name in DOMAINS:
            sub=[e for e in es if name=='combined' or domain(e)==name]
            metrics=extract(*(m.combine_sequences({e['scene']:s[e['scene']] for e in sub}) for m,s in zip(models,stores)))
            table.append(dict(group=g,domain=name,**metrics))
    write_json(OUT/'tracking_metrics.json',dict(protocol_sha256=sha256(LOCK),rows=table,per_scene=per_scene))
    for r in table:
        if r['domain']=='combined':
            print(r['group'],'IDF1',r['IDF1'],'IDSW',r['IDSW'],flush=True)


def score_action():
    import evaluate_baseline_action as evaluator
    locked=validate_lock(); es=test_entries(); verify_all_predictions(locked,es); base,_=protocol()
    results=[]
    for g in GROUPS:
        pooled=defaultdict(list); unmatched=defaultdict(list)
        for e in es:
            folder=replay_path(e,g); saved=read_json(folder/'action_predictions.json')
            pred={(r['frame'],r['track_id']):{'label':r['label']} for r in saved['predictions']}
            abst={(r['frame'],r['track_id']):r['reason'] for r in saved['abstentions']}
            with patch.object(evaluator,'read_gt',return_value=ground_truth(e)):
                audit,extra=evaluator.evaluate_scene(e['scene'],e['frames'],tracks_by_frame(e,g),pred,abst,base)
            write_csv(folder/'action_audit.csv',audit)
            for name in ('combined',domain(e)):
                pooled[name].extend(audit); unmatched[name].extend(extra)
        for name in DOMAINS:
            results.append(dict(group=g,domain=name,**evaluator.summarize(pooled[name],unmatched[name])))
    write_json(OUT/'action_metrics.json',dict(protocol_sha256=sha256(LOCK),rows=results))
    for r in results:
        if r['domain']=='combined':
            print(r['group'],'identity+action',r['identity_consistent_correct_rate_all_eligible'],flush=True)


def write_csv(path,records):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0])); w.writeheader(); w.writerows(records)


def report():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    locked=validate_lock(); es=test_entries()
    t=read_json(OUT/'tracking_metrics.json'); a=read_json(OUT/'action_metrics.json')
    if t['protocol_sha256']!=sha256(LOCK) or a['protocol_sha256']!=sha256(LOCK):
        raise ValueError('Scoring protocol mismatch')
    af={(r['group'],r['domain']):r for r in a['rows']}; out=[]
    for r in t['rows']:
        s=af[r['group'],r['domain']]
        out.append(dict(group=r['group'],domain=r['domain'],HOTA=r['HOTA'],IDF1=r['IDF1'],IDSW=r['IDSW'],
                        coverage=s['action_coverage'],macro_f1=s['coverage_aware_macro_f1'],
                        joint_correct=s['identity_consistent_correct_rate_all_eligible'],
                        wrong_person=s['wrong_person_attribution_rate'],sitting_recall=s['coverage_aware_per_class']['Sitting']['recall'],
                        eligible=s['eligible_person_frames']))
    write_csv(OUT/'comparison.csv',out)
    v=[r for r in out if r['domain']=='combined']; x=np.arange(len(v))
    fig,axs=plt.subplots(3,1,figsize=(10,9),sharex=True)
    for ax,keys in zip(axs,(('HOTA','IDF1'),('IDSW',),('macro_f1','joint_correct'))):
        for i,k in enumerate(keys):
            vals=[r[k]*(1 if k=='IDSW' else 100) for r in v]
            bars=ax.bar(x+(i-(len(keys)-1)/2)*.34,vals,.34,label=k)
            ax.bar_label(bars,fmt='%d' if k=='IDSW' else '%.1f',padding=3,fontsize=8)
        ax.set_ylim(0,None if 'IDSW' in keys else 100)
        ax.legend(); ax.grid(axis='y',alpha=.2)
    axs[-1].set_xticks(x,[r['group'] for r in v])
    fig.suptitle('Frozen independent test | Six scene families')
    fig.tight_layout(); fig.savefig(OUT/'final_test_comparison.png',dpi=180,bbox_inches='tight'); plt.close(fig)
    write_json(OUT/'completed.json',dict(protocol_sha256=sha256(LOCK),scenes=[e['scene'] for e in es],
               comparison_sha256=sha256(OUT/'comparison.csv'),tracking_sha256=sha256(OUT/'tracking_metrics.json'),
               action_sha256=sha256(OUT/'action_metrics.json')))


if __name__=='__main__':
    stages={'detection':detection,'tracking':tracking,'pose':pose,'predict':predict,
            'score_tracking':score_tracking,'score_action':score_action,'report':report}
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=tuple(stages))
    stages[p.parse_args().stage]()
