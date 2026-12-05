"""Official TrackEval comparison of the train-selected D-v2 development runs."""
import csv
from collections import Counter,defaultdict

import numpy as np
from trackeval.metrics import HOTA,Identity,CLEAR
from evaluate_baseline_tracking import extract
from baseline_eval_common import iou_matrix
from challenge_round2_common import ROOT,OUT as ROUND2,entries,protocol,gt_records,read_json,write_json,rows,sha256

OUT=ROOT/'results/challenge_history_v2'
GROUPS=('H','V2_360','V2_720','V2_1080')


def verify():
    p,_=protocol(); s=read_json(OUT/'train_selection.json'); r=read_json(OUT/'replay_receipts.json')
    if r['selection_sha256']!=sha256(OUT/'train_selection.json') or s['round2_replay_sha256']!=sha256(ROUND2/'replay_tracking.json'): raise RuntimeError('Selection/replay hash mismatch')
    for name,h in s['sources'].items():
        if sha256(ROOT/name)!=h: raise RuntimeError(f'Selected source changed: {name}')
    for name,h in r['output_sha256'].items():
        if sha256(OUT/name)!=h: raise RuntimeError(f'Replay artifact changed: {name}')
    es=[v[360] for v in entries().values()]; expected={(e['scene'],g) for e in es for g in GROUPS}
    if len(r['entries'])!=len(expected) or {(x['scene'],x['group']) for x in r['entries']}!=expected: raise RuntimeError('Unexpected replay set')
    return p,s,r,es


def data(e,g):
    gt=gt_records(e); tr=defaultdict(list)
    for r in rows(OUT/'replay'/g/e['scene']/'trajectories.csv'):
        tr[int(r['frame'])].append((int(r['track_id']),[float(r[k]) for k in ('x1','y1','x2','y2')]))
    gs=sorted({x['person_id'] for v in gt.values() for x in v}); ts=sorted({x[0] for v in tr.values() for x in v}); gm={k:i for i,k in enumerate(gs)}; tm={k:i for i,k in enumerate(ts)}
    gf,tf,sim=[],[],[]
    for f in range(1,e['frames']+1):
        a,b=gt.get(f,[]),tr.get(f,[]); gf.append(np.array([gm[x['person_id']] for x in a],dtype=int)); tf.append(np.array([tm[x[0]] for x in b],dtype=int)); sim.append(iou_matrix([x['box'] for x in a],[x[1] for x in b]))
    return {'num_timesteps':e['frames'],'num_gt_ids':len(gs),'num_tracker_ids':len(ts),'num_gt_dets':sum(map(len,gf)),'num_tracker_dets':sum(map(len,tf)),'gt_ids':gf,'tracker_ids':tf,'similarity_scores':sim}


def main():
    p,s,r,es=verify(); prior=read_json(ROUND2/'tracking_metrics.json'); results={}
    for g in GROUPS:
        m=(HOTA(),Identity({'THRESHOLD':p['tracking_iou'],'PRINT_CONFIG':False}),CLEAR({'THRESHOLD':p['tracking_iou'],'PRINT_CONFIG':False})); stores=[{} for _ in m]; per=[]
        for e in es:
            sc=e['scene']; d=data(e,g)
            for met,store in zip(m,stores): store[sc]=met.eval_sequence(d)
            per.append({'scene':sc,'split':e['split'],'case':e['case'],**extract(*(a[sc] for a in stores))})
        agg={}
        for sp in ('train','validation','development'):
            sub=[e['scene'] for e in es if sp=='development' or e['split']==sp]
            agg[sp]=extract(*(met.combine_sequences({x:store[x] for x in sub}) for met,store in zip(m,stores)))
        results[g]={'aggregate':agg,'per_scene':per}
    fields=('history_supported_tracks','history_lidar_matched_tracks','nonzero_lidar_pairs','selected_low_matches','selected_matches_with_lidar','changed_vs_B_frames','changed_vs_history_frames')
    table=[]
    for sp in ('train','validation','development'):
        for g in ('A','B','C3','D3',*GROUPS):
            metrics=(results if g in GROUPS else prior['groups'])[g]['aggregate'][sp]
            stat=Counter()
            for x in r['entries']:
                if x['group']==g and (sp=='development' or x['split']==sp): stat.update({k:x.get(k,0) for k in fields})
            table.append({'split':sp,'group':g,**{k:metrics[k] for k in ('HOTA','IDF1','IDSW','MOTA','AssA','Frag')},**{k:stat[k] if g in GROUPS else None for k in fields}})
    with (OUT/'comparison.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(table[0])); w.writeheader(); w.writerows(table)
    write_json(OUT/'metrics.json',{'scope':'Train-only selection; validation and development evaluation; no new held-out test inference','selection_sha256':sha256(OUT/'train_selection.json'),'results':results,'comparison':table})
    for row in table:
        if row['split']=='validation': print(row['group'],f'HOTA={row["HOTA"]:.4f} IDF1={row["IDF1"]:.4f} IDSW={row["IDSW"]}',flush=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    val=[r for r in table if r['split']=='validation']; x=np.arange(len(val)); fig,axes=plt.subplots(2,1,figsize=(11,7)); width=.34
    for j,(metric,color) in enumerate((('HOTA','#3977A0'),('IDF1','#31947E'))):
        b=axes[0].bar(x+(j-.5)*width,[r[metric]*100 for r in val],width,color=color,label=metric); axes[0].bar_label(b,fmt='%.1f',fontsize=8,padding=2)
    axes[0].set_ylim(0,100); axes[0].set_ylabel('Percent'); axes[0].legend()
    b=axes[1].bar(x,[r['IDSW'] for r in val],color='#C28350'); axes[1].bar_label(b,padding=3); axes[1].set_ylabel('ID switches')
    for ax in axes: ax.set(xticks=x,xticklabels=[r['group'] for r in val])
    fig.suptitle('Track history and uncertainty-aware LiDAR: validation-only comparison'); fig.tight_layout(); fig.savefig(OUT/'validation_comparison.png',dpi=180,bbox_inches='tight'); plt.close(fig)


if __name__=='__main__': main()
