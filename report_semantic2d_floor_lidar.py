"""Score only after frozen prediction. An object category is not a track identity."""
import csv
from collections import Counter
from pathlib import Path

import numpy as np
from run_semantic2d_floor_lidar import ROOT, DATA, RESULTS, CROP, FLOORS, read, checksum, write_json
from align_floor_lidar_labels import CLASSES
from ost_semantic2d.model import Geometry, project, HEIGHT
from ost_semantic_windows.model import grids, pose_quality, LIMIT
from real_data import table
import json

GROUPS=['L1','L2','L3','L4','L5']
DEST=ROOT/'report'
FURNITURE=('Table','Chair')


def loadrows(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def load(no):
    name=FLOORS[no][0]
    proof=read(ROOT/name/'latest.json')
    task=Path(proof['run'])
    out=task/'pass1'
    cfg=read(task/'snapshot/config.json')
    src=RESULTS/name/'point_labels'
    receipt=read(src/'receipt.json')
    if (proof['status']!='PASS' or checksum(out/'summary.json')!=proof['summary'] or
        checksum(task/'snapshot/config.json')!=proof['snapshot']['config.json'] or
        receipt['scans_sha256']!=cfg['files']['scans']['sha'] or
        receipt['sha256']!=checksum(src/'reference.npz') or receipt['sequence']!=name):
        raise ValueError('Unverified data')
    stats=read(out/'summary.json')
    for key,v in cfg['files'].items():
        if checksum(Path(v['path']))!=v['sha']:
            raise ValueError(key)
    for fn,h in stats['products'].items():
        if checksum(out/fn)!=h or checksum(task/'pass2'/fn)!=h:
            raise ValueError(fn)
    with np.load(src/'reference.npz') as a:
        labels,ids=a['labels'],a['source_index']
    dec=loadrows(out/'decisions.csv')
    cand=loadrows(out/'id41_candidates.csv') if no==8 else []
    for row in dec+cand:
        j=int(row['scan'])
        ok=j>=0 and ids[j]>=0
        row['reference']=int(ids[j]) if ok else ''
        row['category']=''
        if ok and row['beam']:
            k=int(row['beam'])
            row['category']=CLASSES[labels[j,k]]
            block=labels[j,int(row['start_beam']):int(row['end_beam'])+1]
            row['person_beams']=int(sum(block==4))
            row['cluster_beams']=len(block)
            row['cluster_categories']='|'.join(CLASSES[i] for i in np.unique(block))
    return cfg,stats,labels,dec,cand


def dump(name,rows):
    table(DEST/name,rows,list(dict.fromkeys(k for r in rows for k in r)))


def quant(rows,key):
    vals=[float(r[key]) for r in rows if r.get(key,'')!='']
    return round(float(np.median(vals)),4) if vals else None


def scores(subset,rows):
    ret=[]
    for prefix in ('','A_'):
        for g in GROUPS:
            hits=[r for r in rows if r[prefix+g]=='accept']
            ref=[r for r in hits if r['category']]
            labels=Counter(r['category'] for r in ref)
            observed=[r for r in hits if r['shank_px'] and r['source']=='crop'] if not prefix else []
            ret.append(dict(subset=subset,pose='A' if prefix else 'C',group=g,tracks=len(rows),
                     accepted=len(hits),coverage_pct=round(100*len(hits)/len(rows),3),
                     labeled=len(ref),unlabeled=len(hits)-len(ref),
                     person=labels['Person'],chair=labels['Chair'],table=labels['Table'],
                     other=len(ref)-sum(labels[k] for k in ('Person','Chair','Table')),
                     person_share_pct=round(100*labels['Person']/len(ref),3) if ref else None,
                     cluster_has_person=sum(r['person_beams']>0 for r in ref),
                     recovered_leg_pairs=len(observed) if not prefix else None,
                     recovered_leg_ref=sum(bool(r['category']) for r in observed) if not prefix else None,
                     knee_median_px=quant(observed,'knee_px'),ankle_median_px=quant(observed,'ankle_px'),
                     shank_median_px=quant(observed,'shank_px'),floor_ankle_median_px=quant(observed,'floor_ankle_px')))
    return ret


def focus(cfg,labels,dec,candidates):
    p=cfg['files']
    geom=Geometry(read(Path(p['model']['path'])))
    with np.load(p['scans']['path']) as a:
        raw,valid=a['raw'],a['valid']
    with Path(p['pose']['path']).open(encoding='utf8') as f:
        people={obj['frame']:person for obj in map(json.loads,f) for person in obj['tracks'] if person['track_id']==41}
    sub=[r for r in dec if r['track_id']=='41']
    if len(sub)!=207 or len(people)!=len(sub):
        raise ValueError('ID 41 count mismatch')
    mask=[]
    for r in sub:
        j=int(r['scan'])
        person=people[int(r['frame'])]
        mask.append(person['mask'])
        if r['reference']=='':
            continue
        use=np.flatnonzero(valid[j])
        xyz=np.column_stack([geom.cs[use]*raw[j,use,None],np.zeros(len(use))])
        uv=project(xyz,*geom.params)+[0,cfg['shift']]
        box=np.array(person['box'])
        inside=((uv>=box[:2])&(uv<=box[2:])).all(1)
        y=labels[j,use[inside]]
        for k in [4,1,7]:
            r[CLASSES[k]+'_inside']=int((y==k).sum())
        r['all_inside']=int(inside.sum())
    dump('id41_observations.csv',sub)
    dump('id41_candidates.csv',candidates)
    ref=[r for r in sub if r['reference']!='']
    known=[r for r in candidates if r['category']]
    leg=[r for r in sub if r['source']=='crop' and r['L5']=='accept' and r['shank_px']]
    result=dict(frames=len(sub),reference_frames=len(ref),status=Counter(r['status'] for r in sub),
                raw_in_box={k:dict(points=sum(r[k] for r in ref),frames=sum(r[k]>0 for r in ref))
                            for k in ['Person_inside','Chair_inside','Table_inside','all_inside']},
                candidate_count=len(candidates),known_candidates=len(known),
                candidate_categories=Counter(r['category'] for r in known),
                clusters_with_person=sum(r['person_beams']>0 for r in known),
                accepted_l5_recovered=len(leg),l5_shank_le_5px=sum(float(r['shank_px'])<=5 for r in leg),
                l5_close_categories=Counter(r['category'] or 'no_label' for r in leg if float(r['shank_px'])<=5),
                newly_accepted_l5=Counter(r['category'] or 'no_label' for r in sub
                                          if r['L5']=='accept' and r['A_L5']!='accept'),
                lost_l5=sum(r['L5']!='accept' and r['A_L5']=='accept' for r in sub))
    times=np.array([int(r['rgb_ns']) for r in sub],np.int64)
    pose=np.zeros((len(sub),17,4))
    pose[:,:,3]=mask
    windows=[]
    for num,(_,idx,age) in enumerate(grids(times)):
        n,passed=pose_quality(pose[idx])
        row=dict(window=num,first=sub[idx[0]]['frame'],last=sub[idx[-1]]['frame'],
                 time_ok=int(age.max()<=LIMIT),pose_ok=int(passed),valid_pose_points=n)
        for g in GROUPS:
            row[g]=sum(sub[i][g]=='accept' for i in idx)
        hits=[sub[i] for i in np.unique(idx) if sub[i]['L5']=='accept']
        row.update(unique_l5=len(hits),unique_labeled=sum(bool(r['category']) for r in hits),
                   unique_person=sum(r['category']=='Person' for r in hits),
                   unique_furniture=sum(r['category'] in FURNITURE for r in hits))
        windows.append(row)
    dump('id41_windows.csv',windows)
    write_json(DEST/'id41.json',result)
    return sub


def main():
    DEST.mkdir(exist_ok=True,parents=True)
    totals=[]
    allrows=[]
    sources={}
    for no in (4,8):
        cfg,stats,labels,dec,cand=load(no)
        sources[no]=read(ROOT/FLOORS[no][0]/'latest.json')['run']
        totals.extend(scores(f'F{no}',dec))
        allrows.extend(dec)
        if no==8:
            sub=focus(cfg,labels,dec,cand)
            totals.extend(scores('F8_ID41',sub))
        dump(f'floor{no}_reference.csv',dec)
    totals.extend(scores('Combined',allrows))
    dump('ablation.csv',totals)
    write_json(DEST/'sources.json',dict(runs=sources,script=checksum(Path(__file__)),scope='semantic proxy only'))
    print(read(DEST/'id41.json'))
    for t in totals:
        if t['subset']=='F8_ID41' and t['group']=='L5':
            print(t)
    print([w for w in loadrows(DEST/'id41_windows.csv') if w['time_ok']==w['pose_ok']=='1'])


if __name__=='__main__':
    main()
