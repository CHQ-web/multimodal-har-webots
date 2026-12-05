"""Develop D-v2 using train-only selection and validation-only evaluation.

Prior frozen B/C/D and all test observations remain unchanged. The positive
weight grid is predeclared; even if no candidate beats B, record the result.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from challenge_round2_common import ROOT,OUT as ROUND2,RESOLUTIONS,entries,protocol,gt_records,verify_visual,verify_file,read_json,write_json,rows,sha256,BASE_PROTOCOL,BCD_PROTOCOL
from challenge_replay import read_detections,write_rows,TRACK_FIELDS
from association_variants import cluster_sequence
from run_association_variants import id_counts
from history_lidar_association import replay

OUT=ROOT/'results/challenge_history_v2'
H_GRID=(.05,.15,.30,.60)
L_GRID=(.05,.15,.30,.60)
GROUPS=('H','V2_360','V2_720','V2_1080')


def load_data(families):
    cache={}; truth={}
    for family,variants in families.items():
        e=variants[360]; verify_visual(e,'detection'); ds=read_detections(family)
        truth[family]=gt_records(e); cache[family]={}
        for res in RESOLUTIONS:
            v=variants[res]; meta=read_json(verify_file(v,'metadata.json')); scans=cluster_sequence(rows(verify_file(v,'lidar.csv')),meta)
            cache[family][res]=(meta,ds,scans)
    return cache,truth


def score(cache,truth,sel,alpha,h,l,gate,res):
    tp=den=0; details=[]
    for family in sel:
        rec,stats,_,_=replay(cache[family][res],alpha,h,l,gate)
        a,b=id_counts(truth[family],rec); tp+=a; den+=b
        details.append({'family':family,'IDF1':2*a/max(b,1),**stats})
    return {'history_weight':h,'lidar_weight':l,'resolution':res,'train_IDF1':2*tp/max(den,1),'per_family':details}


def replay_selected(families,cache,alpha,h,l,gate):
    report=[]; hashes={}
    for family,variants in families.items():
        e=variants[360]; b=[tuple(int(r[k]) for k in TRACK_FIELDS) for r in rows(ROUND2/'replay/B'/e['scene']/'tracking/trajectories.csv')]
        # With no added terms, the hook must be identical to frozen B.
        zero,_,_,_=replay(cache[family][360],alpha,0.,0.,gate)
        if zero!=b: raise RuntimeError(f'Zero-weight mismatch against B: {family}')
        for g in GROUPS:
            res=360 if g=='H' else int(g.split('_')[1]); lw=0. if g=='H' else l
            rec,stats,audit,frame_audit=replay(cache[family][res],alpha,h,lw,gate)
            dst=OUT/'replay'/g/e['scene']; dst.mkdir(parents=True,exist_ok=True)
            write_rows(dst/'trajectories.csv',TRACK_FIELDS,rec)
            for name,records in (('pair_audit.jsonl',audit),('frame_audit.jsonl',frame_audit)):
                with (dst/name).open('w',encoding='utf-8') as f:
                    for r in records: f.write(json.dumps(r,allow_nan=False)+'\n')
            report.append({'family':family,'scene':e['scene'],'split':e['split'],'case':e['case'],'group':g,'resolution':None if g=='H' else res,'history_weight':h,'lidar_weight':lw,'records':len(rec),'difference_vs_B':len(set(rec)^set(b)),**stats})
            for name in ('trajectories.csv','pair_audit.jsonl','frame_audit.jsonl'): hashes[str((dst/name).relative_to(OUT))]=sha256(dst/name)
            print(f'{e["split"]} {family} {g} history={stats.get("history_supported_tracks",0)} LiDAR={stats.get("history_lidar_matched_tracks",0)} changed vs history={stats.get("changed_vs_history_frames",0)}',flush=True)
    return report,hashes


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('phase',choices=('develop','replay')); a=p.parse_args()
    _,bcd=protocol(); alpha=bcd['configs']['B']['alpha']; gate=bcd['configs']['D']['gate']
    families=entries(); train_families={f:v for f,v in families.items() if v[360]['split']=='train'}; train=list(train_families)
    cache,truth=load_data(train_families)
    selection=OUT/'train_selection.json'; sources=('history_lidar_association.py','run_history_lidar_v2.py','challenge_round2_common.py','challenge_replay.py','association_variants.py','webots_lidar_geometry.py')
    hashes={s:sha256(ROOT/s) for s in sources}
    if a.phase=='develop':
        if selection.exists(): raise RuntimeError('Selection already exists; use replay, do not retune')
        hist=[]
        for h in H_GRID:
            c=score(cache,truth,train,alpha,h,0.,gate,1080); hist.append(c); print('TRAIN H',h,c['train_IDF1'],flush=True)
        best_h=max(hist,key=lambda c:c['train_IDF1'])['history_weight']
        lidar=[]
        for l in L_GRID:
            c=score(cache,truth,train,alpha,best_h,l,gate,1080); lidar.append(c); print('TRAIN V2',best_h,l,c['train_IDF1'],flush=True)
        best_l=max(lidar,key=lambda c:c['train_IDF1'])['lidar_weight']
        cfg={'scope':'Train-only selection, validation-only reporting, no challenge test inference','training_families':train,'selection_rule':'max pooled train IoU-0.5 IDF1, first (smaller weight) tie wins; positive weights; 1080 beam selection','history_grid':list(H_GRID),'lidar_grid':list(L_GRID),'history_weight':best_h,'lidar_weight':best_l,'alpha':alpha,'gate':gate,'history_candidates':hist,'lidar_candidates':lidar,'sources':hashes,'baseline_protocol_sha256':sha256(BASE_PROTOCOL),'bcd_protocol_sha256':sha256(BCD_PROTOCOL),'round2_replay_sha256':sha256(ROUND2/'replay_tracking.json')}
        write_json(selection,cfg)
    else:
        cfg=read_json(selection)
        if cfg['sources']!=hashes or cfg['baseline_protocol_sha256']!=sha256(BASE_PROTOCOL) or cfg['bcd_protocol_sha256']!=sha256(BCD_PROTOCOL) or cfg['round2_replay_sha256']!=sha256(ROUND2/'replay_tracking.json'): raise RuntimeError('Selection input/source changed')
    h,l=cfg['history_weight'],cfg['lidar_weight']; print('Selected train weights',h,l,flush=True)
    # Load validation observations only after selection is written and immutable.
    validation_cache,_=load_data({f:v for f,v in families.items() if v[360]['split']=='validation'}); cache.update(validation_cache)
    report,outputs=replay_selected(families,cache,alpha,h,l,gate)
    write_json(OUT/'replay_receipts.json',{'selection_sha256':sha256(selection),'entries':report,'output_sha256':outputs})


if __name__=='__main__': main()
