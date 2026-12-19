"""Offline pairing and beam-level semantic diagnostics after both L9 passes."""
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from run_semantic2d_floor_l9 import ROOT, FLOORS, RESULTS, read, checksum, write_json
from report_semantic2d_floor_furniture import (verified, loadrows, table, FURNITURE, pct,
                                                grids, LIMIT, pose_quality)
from align_floor_lidar_labels import CLASSES

DEST=ROOT/'report'
GROUPS=('L6','L7','L8','L9','L9_old_beam')


def dump(name,rows):
    table(DEST/name,rows,list(dict.fromkeys(k for r in rows for k in r)))


def joined(no):
    name=FLOORS[no][0]
    rec=read(ROOT/name/'latest.json')
    task=Path(rec['run'])
    snap=task/'snapshot'
    cfg=read(snap/'config.json')
    if (rec['status']!='PASS' or rec['passes']!=2 or read(task/'verification.json')!=rec or
            cfg['floor']!=no or any(checksum(snap/k)!=h for k,h in rec['snapshot'].items()) or
            any(checksum(Path(v['path']))!=v['sha'] for v in cfg['files'].values())):
        raise ValueError('Snapshot or inputs changed')
    for key in ['pass1','pass2']:
        out=task/key
        if (checksum(out/'summary.json')!=rec['summary'] or
                any(checksum(out/k)!=h for k,h in read(out/'summary.json')['products'].items())):
            raise ValueError('L9 replay mismatch')
    obs,poses,_,src=verified(no)
    if Path(cfg['files']['gates']['path'])!=Path(src['run'])/'pass1/decisions.csv':
        raise ValueError('Different L8 inputs')
    with np.load(RESULTS/name/'point_labels/reference.npz') as z:
        labels,ref=z['labels'],z['source_index']
    with np.load(out/'features.npz') as z:
        keys,radar=z['keys'],z['radar_wx_wy_wr_w']
        if not np.array_equal(poses,z['pose_xycm']):
            raise ValueError('Visual features changed')
    children=loadrows(out/'children.csv')
    groups=defaultdict(list)
    for c in children:
        groups[c['frame'],c['track_id']].append(c)
    used=set()
    for r,d,key,feat in zip(obs,loadrows(out/'decisions.csv'),keys,radar,strict=True):
        if (any(r[k]!=d[k] for k in set(r)&set(d)) or
                list(key)!=[int(r[k]) for k in ('frame','track_id','rgb_ns')]):
            raise ValueError('Pairing failure')
        r.update(d,category9='',person_beam_ids='',child_person='',child_labels='')
        j=int(r['scan'])
        tagged=j>=0 and ref[j]>=0
        accepted=r['L9']=='accept'
        parts=groups.pop((r['frame'],r['track_id']),[])
        if (len(parts)>0)!=(int(d['parts'])>1) or (parts and len(parts)!=int(d['parts'])):
            raise ValueError('Missing child records')
        if r['L5']=='accept':
            a,b,k=(int(r[t]) for t in ['start_beam','end_beam','beam'])
            if tagged:
                if CLASSES[labels[j,k]]!=r['category']:
                    raise ValueError('Stale baseline label')
                r['person_beam_ids']='|'.join(str(i) for i in range(a,b+1) if labels[j,i]==4)
            if parts:
                bounds=[(int(c['start']),int(c['end'])) for c in parts]
                if [i for l,h in bounds for i in range(l,h+1)]!=list(range(a,b+1)):
                    raise ValueError('Partition overlap or gap')
                if [c['beam'] for c in parts if c['chosen']=='1']!=([d['new_beam']] if accepted else []):
                    raise ValueError('Bad child choice')
                for c,(l,h) in zip(parts,bounds):
                    c['person_count']=int((labels[j,l:h+1]==4).sum()) if tagged else ''
                    c['candidate_label']=CLASSES[labels[j,int(c['beam'])]] if tagged and c.get('beam') else ''
        if not accepted:
            if d['new_beam'] or feat.any():
                raise ValueError('Rejected return leaked')
            continue
        if r['L5']!='accept':
            raise ValueError('No parent')
        l,h,t=map(int,[d['new_start'],d['new_end'],d['new_beam']])
        w=float(d['w9'])
        if (not a<=l<=t<=h<=b or (r['frame'],t) in used or
                (k!=t)!=(d['changed']=='1') or not 0<=float(d['age9_ms'])<=50 or
                not np.allclose(feat,[w*float(d[x]) for x in ('x9','y9','distance9')]+[w])):
            raise ValueError('Beam or feature error')
        used.add((r['frame'],t))
        if tagged:
            r['category9']=CLASSES[labels[j,t]]
            r['child_person']=int((labels[j,l:h+1]==4).sum())
            r['child_labels']='|'.join(CLASSES[x] for x in np.unique(labels[j,l:h+1]))
    if groups:
        raise ValueError('Orphan child')
    dump(f'floor{no}_joined.csv',obs)
    dump(f'floor{no}_children.csv',children)
    return obs,poses,dict(l8=src,l9=str(task),summary=rec['summary'],model=rec['snapshot']['splitter.py'])


def result(r,g):
    if r[g[:2]]!='accept':
        return 'reject'
    return r['category9' if g=='L9' else 'category'] or 'unknown'


def summary(scope,obs,g):
    c=Counter(result(r,g) for r in obs)
    n=len(obs)-c['reject']
    known=n-c['unknown']
    f=c['Chair']+c['Table']
    return dict(scope=scope,group=g,total=len(obs),accepted=n,coverage_pct=pct(n,len(obs)),
                labeled=known,unknown=c['unknown'],person=c['Person'],furniture=f,chair=c['Chair'],
                table=c['Table'],other=known-f-c['Person'],person_pct=pct(c['Person'],known),
                furniture_pct=pct(f,known))


def windows(sub,pose):
    rows=[]
    for i,(_,idx,age) in enumerate(grids(np.array([int(r['rgb_ns']) for r in sub]))):
        valid,ok=pose_quality(pose[idx])
        for g in GROUPS[:4]:
            c=Counter(result(sub[k],g) for k in np.unique(idx))
            n=sum(sub[k][g]=='accept' for k in idx)
            rows.append(dict(window=i,first=sub[idx[0]]['frame'],last=sub[idx[-1]]['frame'],group=g,
                       visual_ok=int(ok and age.max()<=LIMIT),valid_pose=valid,radar_samples=n,
                       radar_ge16=int(n>=16),unique_person=c['Person'],unique_unknown=c['unknown'],
                       unique_furniture=c['Chair']+c['Table']))
    return rows


def main():
    DEST.mkdir(exist_ok=True,parents=True)
    runs={}
    scopes={}
    for no in [4,8]:
        data,pose,runs[no]=joined(no)
        scopes[f'F{no}']=data
    if runs[4]['model']!=runs[8]['model']:
        raise ValueError('Two different rules')
    sub=[r for r in data if r['track_id']=='41']
    if len(sub)!=207:
        raise ValueError('Wrong ID 41 set')
    win=windows(sub,pose[[r['track_id']=='41' for r in data]])
    dump('id41_windows.csv',win)
    dump('id41_trace.csv',sub)
    allrows=scopes['Combined']=scopes['F4']+scopes['F8']
    scopes['F8_ID41']=sub
    scopes['F8_ID41_crop']=[r for r in sub if r['source']=='crop']
    scopes['Changed']=[r for r in allrows if r['changed']=='1']
    scopes['Mixed_person']=[r for r in allrows if r['L5']=='accept' and
                         r.get('person_beams',0)>0 and r['person_beams']<r['cluster_beams']]
    scores=[]
    transitions=[]
    cases=[]
    for scope,rows in scopes.items():
        scores.extend(summary(scope,rows,g) for g in GROUPS)
        for base in ('L8','L9_old_beam'):
            count=Counter((result(r,base),result(r,'L9')) for r in rows if r['L5']=='accept')
            transitions.extend(dict(scope=scope,baseline=base,before=b,after=a,count=n)
                               for (b,a),n in sorted(count.items()))
        eligible=[r for r in rows if r['L5']=='accept']
        cases.append(dict(scope=scope,parents=len(eligible),split=sum(int(r['parts'])>1 for r in eligible),
                       split_accepted=sum(int(r['parts'])>1 and r['L9']=='accept' for r in eligible),
                       changed=sum(int(r['changed']) for r in eligible),
                       new_accept=sum(r['L8']!='accept' and r['L9']=='accept' for r in eligible),
                       dropped=sum(r['L8']=='accept' and r['L9']!='accept' for r in eligible),
                       **Counter(r['L9'] for r in eligible)))
    dump('ablation.csv',scores)
    dump('transitions.csv',transitions)
    dump('splits.csv',cases)
    write_json(DEST/'sources.json',dict(runs=runs,script=checksum(Path(__file__)),development_only=True,
               products={p.name:checksum(p) for p in sorted(DEST.glob('*.csv'))}))
    for r in scores:
        if r['scope'] in ['Combined','F8_ID41','Changed','Mixed_person']:
            print(*(r[k] for k in ['scope','group','accepted','labeled','person','chair','table','other','person_pct']))
    for r in cases[2:4]:
        print(r)
    for r in sub:
        if r['person_beam_ids'] or r['L9']=='accept' or r['L8']=='accept':
            print(*(r[k] for k in ['frame','beam','category','L8','parts','L9','new_beam','category9','person_beam_ids']))
    print([r for r in win if r['visual_ok'] and r['group']=='L9'])


if __name__=='__main__':
    main()
