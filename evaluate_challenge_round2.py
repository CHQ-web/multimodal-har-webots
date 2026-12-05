"""Evaluate eight development configurations with the original metric definitions."""
import argparse
import csv
import json
from collections import Counter,defaultdict
from pathlib import Path

import numpy as np
from challenge_round2_common import ROOT, DATA, OUT, GROUPS, entries, protocol, gt_records, read_json, write_json, sha256, rows, BASE_PROTOCOL, BCD_PROTOCOL, verify_visual
from baseline_eval_common import read_tracks,iou_matrix


def verify_replay(require_pose=False):
    p,_=protocol(); t=read_json(OUT/'replay_tracking.json')
    if t['base_protocol_sha256']!=sha256(BASE_PROTOCOL) or t['bcd_protocol_sha256']!=sha256(BCD_PROTOCOL) or t['source_sha256']!=sha256(ROOT/'challenge_replay.py'): raise RuntimeError('Replay protocol changed')
    expected={(g,v[360]['scene']) for v in entries().values() for g in GROUPS}
    if {(r['group'],r['scene']) for r in t['entries']}!=expected or len(t['entries'])!=len(expected): raise RuntimeError('Unexpected replay set')
    for name,digest in t['output_sha256'].items():
        if sha256(OUT/name)!=digest: raise RuntimeError('Changed tracking output')
    if require_pose:
        a=read_json(OUT/'replay_pose.json')
        if a['tracking_report_sha256']!=sha256(OUT/'replay_tracking.json'): raise RuntimeError('Pose association input mismatch')
        if {(r['group'],r['scene']) for r in a['entries']}!=expected: raise RuntimeError('Missing pose association')
        for name,digest in a['output_sha256'].items():
            if sha256(OUT/name)!=digest: raise RuntimeError('Changed pose association')
    return p,t


def trackeval_data(e,group):
    gt=gt_records(e); tracks=read_tracks(e['scene'],OUT/'replay'/group)
    gids=sorted({r['person_id'] for z in gt.values() for r in z}); tids=sorted({r['track_id'] for z in tracks.values() for r in z})
    gm,tm={v:i for i,v in enumerate(gids)},{v:i for i,v in enumerate(tids)}
    gf,tf,sim=[],[],[]
    for f in range(1,e['frames']+1):
        g=gt.get(f,[]); t=tracks.get(f,[])
        gf.append(np.array([gm[r['person_id']] for r in g],dtype=int)); tf.append(np.array([tm[r['track_id']] for r in t],dtype=int)); sim.append(iou_matrix([r['box'] for r in g],[r['box'] for r in t]))
    return {'num_timesteps':e['frames'],'num_gt_ids':len(gids),'num_tracker_ids':len(tids),'num_gt_dets':sum(map(len,gf)),'num_tracker_dets':sum(map(len,tf)),'gt_ids':gf,'tracker_ids':tf,'similarity_scores':sim}


def subsets(es):
    return {'development':es,'train':[e for e in es if e['split']=='train'],'validation':[e for e in es if e['split']=='validation']}


def tracking():
    from trackeval.metrics import HOTA,Identity,CLEAR
    from evaluate_baseline_tracking import extract
    p,t=verify_replay(); es=[v[360] for v in entries().values()]; output={}
    for group in GROUPS:
        metrics=(HOTA(),Identity({'THRESHOLD':p['tracking_iou'],'PRINT_CONFIG':False}),CLEAR({'THRESHOLD':p['tracking_iou'],'PRINT_CONFIG':False})); stores=[{} for _ in metrics]; per=[]
        for e in es:
            s=e['scene']; d=trackeval_data(e,group)
            for m,st in zip(metrics,stores): st[s]=m.eval_sequence(d)
            per.append({'scene':s,'split':e['split'],'case':e['case'],**extract(*(st[s] for st in stores))})
        agg={name:extract(*(m.combine_sequences({e['scene']:st[e['scene']] for e in sub}) for m,st in zip(metrics,stores))) for name,sub in subsets(es).items()}
        output[group]={'aggregate':agg,'per_scene':per}
        tr=agg['development']; val=agg['validation']; print(f'{group} dev HOTA={tr["HOTA"]:.4f} IDF1={tr["IDF1"]:.4f} IDSW={tr["IDSW"]} | val IDF1={val["IDF1"]:.4f}',flush=True)
    write_json(OUT/'tracking_metrics.json',{'scope':'development_only; TrackEval HOTA, CLEAR, Identity; no test','replay_sha256':sha256(OUT/'replay_tracking.json'),'groups':output})


def action():
    import torch
    from baseline_model import GCN_TCN
    import evaluate_baseline_action as original
    p,t=verify_replay(require_pose=True); es=[v[360] for v in entries().values()]; lookup={e['scene']:e for e in es}
    # Adapter local to this process: reuse the frozen evaluator verbatim with the
    # independent challenge data source. Original frozen source is untouched.
    original.DATA=DATA; original.read_gt=lambda s:gt_records(lookup[s])
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint=torch.load(Path(p['checkpoint']),map_location='cpu',weights_only=True)
    if checkpoint['epoch']!=p['best_epoch']: raise RuntimeError('Wrong checkpoint')
    model=GCN_TCN(num_classes=3).to(device); model.load_state_dict(checkpoint['model_state_dict']); model.eval()
    output={}
    for group in GROUPS:
        audits={}; unmatched={}; per=[]; predictions=[]
        for e in es:
            s=e['scene']; tracks,pred,abst=original.infer_scene(s,e['frames'],model,p,device,OUT/'replay'/group)
            a,u=original.evaluate_scene(s,e['frames'],tracks,pred,abst,p); audits[s]=a; unmatched[s]=u
            per.append({'scene':s,'split':e['split'],'case':e['case'],**original.summarize(a,u)})
            for (f,tid),v in sorted(pred.items()): predictions.append({'scene':s,'frame':f,'track_id':tid,'predicted_label':v['label'],**{f'p_{k.lower()}':q for k,q in zip(original.CLASSES,v['probabilities'])}})
        agg={name:original.summarize([r for e in sub for r in audits[e['scene']]],[r for e in sub for r in unmatched[e['scene']]]) for name,sub in subsets(es).items()}
        gfolder=OUT/'replay'/group
        write_table(gfolder/'action_predictions.csv',predictions,['scene','frame','track_id','predicted_label','p_walking','p_standing','p_sitting'])
        combined=[r for z in audits.values() for r in z]; write_table(gfolder/'person_frame_audit.csv',combined,list(combined[0]))
        output[group]={'aggregate':agg,'per_scene':per}; a=agg['development']; print(f'{group} coverage={a["action_coverage"]:.4f} F1={a["coverage_aware_macro_f1"]:.4f} wrong_owner={a["wrong_person_attribution_rate"]}',flush=True)
    write_json(OUT/'action_metrics.json',{'scope':'development_only; shared frozen epoch-17 classifier; no new training','checkpoint_sha256':p['checkpoint_sha256'],'pose_replay_sha256':sha256(OUT/'replay_pose.json'),'response_delay':None,'groups':output})


def write_table(path,data,fields=None):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields or list(data[0])); w.writeheader(); w.writerows(data)


def compare():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    p,replay=verify_replay(require_pose=True)
    t=read_json(OUT/'tracking_metrics.json'); a=read_json(OUT/'action_metrics.json')
    if t['replay_sha256']!=sha256(OUT/'replay_tracking.json') or a['pose_replay_sha256']!=sha256(OUT/'replay_pose.json'): raise RuntimeError('Evaluation receipt mismatch')
    table=[]
    stats_fields=('frames','detections','low_detections','low_detection_frames','second_pass_frames','second_pass_pairs','second_pass_frames_multiple_remaining_tracks','active_low_detections','low_with_visual_candidate','eligible_lidar_detections','nonzero_lidar_cost_pairs','matched_low_detections','matched_low_with_nonzero_lidar_cost','counterfactual_visual_assignment_changed_frames','counterfactual_visual_assignment_changed_pairs')
    for split in ('development','train','validation'):
        for g in GROUPS:
            tr=t['groups'][g]['aggregate'][split]; ac=a['groups'][g]['aggregate'][split]; stat=Counter()
            for r in replay['entries']:
                if r['group']==g and (split=='development' or r['split']==split): stat.update({k:r[k] for k in stats_fields})
            table.append({'split':split,'group':g,**{k:tr[k] for k in ('HOTA','IDF1','MOTA','AssA','IDSW','Frag')},
                          'action_accuracy':ac['matched_prediction_classification']['accuracy'],'action_macro_f1':ac['matched_prediction_classification']['macro_f1'],'coverage_aware_macro_f1':ac['coverage_aware_macro_f1'],'action_coverage':ac['action_coverage'],'wrong_person_rate':ac['wrong_person_attribution_rate'],'identity_consistent_correct_rate':ac['identity_consistent_correct_rate_all_eligible'],**{k:stat[k] for k in stats_fields}})
    write_table(OUT/'comparison.csv',table)
    write_json(OUT/'comparison.json',{'scope':'Exploratory development result; frozen prior model and costs; no new held-out inference or tuning','rows':table})
    dev=[r for r in table if r['split']=='development']; x=np.arange(len(dev)); labels=[r['group'] for r in dev]
    fig,axes=plt.subplots(2,1,figsize=(12,8)); w=.24
    for j,(metric,color) in enumerate((('HOTA','#4B7AA1'),('IDF1','#339684'),('coverage_aware_macro_f1','#D99D5B'))):
        bars=axes[0].bar(x+(j-1)*w,[100*r[metric] for r in dev],w,label=metric.replace('_',' '),color=color); axes[0].bar_label(bars,fmt='%.1f',fontsize=7,padding=2)
    axes[0].set_ylim(0,108); axes[0].set_ylabel('Percent'); axes[0].legend(ncol=3,fontsize=9)
    for j,(metric,color) in enumerate((('eligible_lidar_detections','#6A90A9'),('matched_low_with_nonzero_lidar_cost','#339684'),('counterfactual_visual_assignment_changed_frames','#B45E45'))):
        bars=axes[1].bar(x+(j-1)*w,[r[metric] for r in dev],w,label=metric.replace('_',' '),color=color); axes[1].bar_label(bars,fontsize=7,padding=2)
    axes[1].set_ylabel('Count (900 frames)'); axes[1].legend(fontsize=8)
    for ax in axes: ax.set(xticks=x,xticklabels=labels)
    fig.suptitle('Challenge development comparison: eight frozen association configurations'); fig.tight_layout(); fig.savefig(OUT/'round2_comparison.png',dpi=180,bbox_inches='tight'); plt.close(fig)
    print(json.dumps(dev,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('stage',choices=('tracking','action','compare')); a=p.parse_args()
    {'tracking':tracking,'action':action,'compare':compare}[a.stage]()


if __name__=='__main__': main()
