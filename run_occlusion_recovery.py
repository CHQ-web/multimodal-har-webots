"""Development-only occlusion recovery comparison: re-link, crop pose, gap masks."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from challenge_round2_common import ROOT,DATA,entries,protocol,gt_records,rows,read_json,write_json,sha256
from causal_occlusion_recovery import stitch_tracks,normalize_pose,make_window
from run_association_variants import id_counts

V2=ROOT/'results/challenge_history_v2'; OUT=ROOT/'results/occlusion_recovery'; GROUP='V2_1080'
FIELDS=('frame','track_id','x1','y1','x2','y2'); GRID=(0,4,8,12)
CHECKPOINT=ROOT/'results/training/expanded_v2_20261205_231522_562283'
VARIANTS={'raw_strict':('raw','full',0,0,24),'link_strict':('link','full',0,0,24),
          'link_roi_strict':('link','recovered',0,0,24),'link_roi_gap24':('link','recovered',3,6,24),
          'link_roi_gap16':('link','recovered',3,6,16)}


def track_source(e):
    p=V2/'replay'/GROUP/e['scene']/'trajectories.csv'; r=read_json(V2/'replay_receipts.json')
    if sha256(p)!=r['output_sha256'][str(p.relative_to(V2))]: raise RuntimeError('Source trajectories changed')
    return [tuple(int(x[k]) for k in FIELDS) for x in rows(p)]


def write_table(path,fields,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(fields); w.writerows(data)


def link():
    protocol(); es=[v[360] for v in entries().values()]; records={e['scene']:track_source(e) for e in es}; train=[e for e in es if e['split']=='train']; truth={e['scene']:gt_records(e) for e in train}
    output=OUT/'link_selection.json'
    if output.exists(): raise RuntimeError('Link selection already recorded; do not retune')
    grid=[]
    for gap in GRID:
        tp=den=total_links=0
        for e in train:
            r,p,s=stitch_tracks(records[e['scene']],gap); a,b=id_counts(truth[e['scene']],r); tp+=a; den+=b; total_links+=s['links']
        grid.append({'max_gap':gap,'train_idf1':2*tp/max(den,1),'links':total_links}); print('train gap',gap,grid[-1],flush=True)
    selected=max(grid,key=lambda x:x['train_idf1'])['max_gap']
    # Even if no-stitch wins, retain the best positive ablation as a measured
    # alternative, not the selected tracker. This lets the user see risks.
    positive=max(grid[1:],key=lambda x:x['train_idf1'])['max_gap']; tested=selected or positive
    cfg={'selection':'max train IDF1, smaller gap tie break; if zero wins, test best positive as exploratory ablation','selected_max_gap':selected,'evaluated_link_gap':tested,'grid':grid,'train_scenes':[e['scene'] for e in train],
         'source_sha256':sha256(ROOT/'causal_occlusion_recovery.py'),'runner_sha256':sha256(ROOT/'run_occlusion_recovery.py'),'v2_replay_sha256':sha256(V2/'replay_receipts.json'),'scope':'train/validation only'}
    write_json(output,cfg); result=[]; hashes={}
    for e in es:
        name=e['scene']; raw=records[name]; r,p,s=stitch_tracks(raw,tested)
        # No predicted boxes or deleted detection records in MOT evaluation.
        if sorted((f,*b) for f,tid,*b in raw)!=sorted((f,*b) for f,tid,*b in r): raise RuntimeError('Observation change in link replay')
        dst=OUT/'link'/name; write_table(dst/'trajectories.csv',FIELDS,r); write_table(dst/'identity_map.csv',('frame','raw_track_id','track_id'),p)
        for n in ('trajectories.csv','identity_map.csv'): hashes[str((dst/n).relative_to(OUT))]=sha256(dst/n)
        result.append({'scene':name,'split':e['split'],**s}); print(name,s,flush=True)
    write_json(OUT/'link_receipts.json',{'selection_sha256':sha256(output),'entries':result,'output_sha256':hashes})


def build_inputs(e,identity,pose_mode):
    scene=e['scene']; pose_path=OUT/'pose'/scene/'poses.jsonl'; receipt=read_json(pose_path.parent/'receipt.json')
    if sha256(pose_path)!=receipt['output_sha256'] or receipt['source_sha256']!=sha256(ROOT/'recover_occluded_pose.py'): raise RuntimeError('Pose recovery file mismatch')
    mapping={(int(r['frame']),int(r['raw_track_id'])):int(r['track_id']) for r in rows(OUT/'link'/scene/'identity_map.csv')} if identity=='link' else None
    tracks=defaultdict(list); boxes=defaultdict(dict); joints=defaultdict(dict)
    for record in map(json.loads,pose_path.read_text(encoding='utf-8').splitlines()):
        f,raw=record['frame'],record['raw_track_id']; tid=mapping[f,raw] if mapping is not None else raw; b=np.array(record['box'],dtype=float)
        if f in boxes[tid]: raise RuntimeError('Duplicate canonical ID in frame')
        boxes[tid][f]=b; joints[tid][f]=normalize_pose(b,record,pose_mode); tracks[f].append({'track_id':tid,'box':b})
    return tracks,boxes,joints


def infer(e,model,device,variant):
    import torch
    identity,pose_mode,max_gap,max_missing,min_pose=VARIANTS[variant]; tr,boxes,joints=build_inputs(e,identity,pose_mode)
    keys=[]; xs=[]; ms=[]; abst={}; gap_windows=0
    for tid,bs in boxes.items():
        for f in sorted(bs):
            if f<32: continue
            result,err=make_window(bs,joints[tid],f,max_gap,max_missing,min_pose)
            if err is not None: abst[f,tid]=err; continue
            x,m,gap=result; keys.append((f,tid)); xs.append(x); ms.append(m); gap_windows+=int(gap>0)
    pred={}
    with torch.no_grad():
        for i in range(0,len(keys),64):
            p=model(torch.from_numpy(np.stack(xs[i:i+64])).to(device),torch.from_numpy(np.stack(ms[i:i+64])).to(device)).softmax(dim=1).cpu().numpy()
            for key,prob in zip(keys[i:i+64],p): pred[key]={'label':int(prob.argmax()),'probabilities':[float(t) for t in prob]}
    return tr,pred,abst,gap_windows


def action():
    import torch
    from baseline_model import GCN_TCN
    import evaluate_baseline_action as original
    base,_=protocol(); es=[v[360] for v in entries().values()]; lookup={e['scene']:e for e in es}
    lr=read_json(OUT/'link_receipts.json'); ps=read_json(OUT/'pose_recovery_summary.json')
    if lr['selection_sha256']!=sha256(OUT/'link_selection.json'): raise RuntimeError('Link selection changed')
    for p,h in lr['output_sha256'].items():
        if sha256(OUT/p)!=h: raise RuntimeError('Link output changed')
    if {r['scene'] for r in ps['scenes']}!=set(lookup): raise RuntimeError('Pose cache incomplete')
    ck=CHECKPOINT/'best_model.pth'; m=read_json(CHECKPOINT/'training_metrics.json')
    if sha256(ck)!=m['checkpoint_sha256']: raise RuntimeError('New model changed')
    original.DATA=DATA; original.read_gt=lambda s:gt_records(lookup[s]); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=GCN_TCN(num_classes=3).to(device); model.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True)['model_state_dict']); model.eval()
    results={}
    for variant in VARIANTS:
        aa={}; uu={}; gaps={}; per=[]
        for e in es:
            s=e['scene']; tr,p,abst,gap=infer(e,model,device,variant); a,u=original.evaluate_scene(s,e['frames'],tr,p,abst,base)
            aa[s]=a; uu[s]=u; gaps[s]=gap; per.append({'scene':s,'split':e['split'],'gap_windows':gap,**original.summarize(a,u)})
        agg={}
        for sp in ('train','validation','development'):
            sub=[e['scene'] for e in es if sp=='development' or e['split']==sp]
            agg[sp]={'gap_windows':sum(gaps[s] for s in sub),**original.summarize([r for s in sub for r in aa[s]],[r for s in sub for r in uu[s]])}
        results[variant]={'aggregate':agg,'per_scene':per}; v=agg['validation']; print(variant,'validation coverage',v['action_coverage'],'F1',v['coverage_aware_macro_f1'],'wrong person',v['wrong_person_attribution_rate'],flush=True)
    write_json(OUT/'action_metrics.json',{'scope':'development-only; same expanded epoch-18 classifier; gap16 is exploratory sensitivity, not validated training distribution','checkpoint_sha256':m['checkpoint_sha256'],'variants':VARIANTS,'groups':results})


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('phase',choices=('link','action')); a=p.parse_args(); {'link':link,'action':action}[a.phase]()


if __name__=='__main__': main()
