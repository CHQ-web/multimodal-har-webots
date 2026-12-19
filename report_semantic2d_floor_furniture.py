"""Post-hoc comparison of frozen L1-L8 decisions on the same track observations."""
from pathlib import Path
from collections import Counter
import numpy as np
from run_semantic2d_floor_furniture import ROOT, PRIOR, FLOORS, checksum, read, write_json, RESULTS
from report_semantic2d_floor_lidar import load,loadrows,table,FURNITURE
from ost_semantic_windows.model import grids, LIMIT, pose_quality

DEST=ROOT/'report'
GROUPS=[f'L{i}' for i in range(1,9)]


def dump(name,rows):
    table(DEST/name,rows,list(dict.fromkeys(k for r in rows for k in r)))


def verified(no):
    name=FLOORS[no][0]
    proof=read(ROOT/name/'latest.json')
    task=Path(proof['run'])
    snap=task/'snapshot'
    if (proof['status']!='PASS' or proof['passes']!=2 or read(task/'verification.json')!=proof or
            any(checksum(snap/f)!=h for f,h in proof['snapshot'].items())):
        raise ValueError('Invalid snapshot')
    cfg=read(snap/'config.json')
    prior=Path(read(PRIOR/name/'latest.json')['run'])/'pass1/decisions.csv'
    if (cfg['floor']!=no or Path(cfg['files']['prior']['path'])!=prior or
            any(checksum(Path(v['path']))!=v['sha'] for v in cfg['files'].values())):
        raise ValueError('Wrong source')
    for stage in ['pass1','pass2']:
        out=task/stage
        if (checksum(out/'summary.json')!=proof['summary'] or
                any(checksum(out/f)!=h for f,h in read(out/'summary.json')['products'].items())):
            raise ValueError('Output changed')
    updates=loadrows(out/'decisions.csv')
    with np.load(out/'features.npz') as a:
        keys,radar,poses=a['keys'],a['radar_wx_wy_wr_w'],a['pose_xycm']
    if (poses.shape!=(len(updates),17,4) or radar.shape!=(len(updates),4) or
            not np.isfinite(poses).all() or not np.isfinite(radar).all()):
        raise ValueError('Invalid features')
    _,_,_,obs,candidates=load(no)
    for r,d,key,rad,p in zip(obs,updates,keys,radar,poses,strict=True):
        if (any(r[k]!=d[k] for k in set(d)&set(r)) or
                list(key)!=[int(r[k]) for k in ('frame','track_id','rgb_ns')] or
                sum(p[:,3])!=int(r['joints'])):
            raise ValueError('Unpaired decisions')
        if d['L5']!='accept' and any(d[g]=='accept' for g in GROUPS[-3:]):
            raise ValueError('Proposal changed')
        w=float(d['weight'])
        exp=[w*float(r[k]) for k in ('laser_x','laser_y','range_m')]+[w] if w else [0]*4
        if ((w>0)!=(d['L8']=='accept') or not 0<=w<=1 or not np.allclose(exp,rad)):
            raise ValueError('Bad gated features')
        r.update(d,floor=no)
    return obs,poses,candidates,dict(run=str(task),prior=str(prior),summary=proof['summary'],
             labels=checksum(RESULTS/name/'point_labels/reference.npz'),model=proof['snapshot']['model.py'])


def pct(x,n):
    return round(100*x/n,3) if n else None


def compare(scope,obs):
    rows=[]
    for g in GROUPS:
        hits=[r for r in obs if r[g]=='accept']
        c=Counter(r['category'] for r in hits)
        n=len(hits)-c['']
        furn=c['Chair']+c['Table']
        rows.append(dict(scope=scope,group=g,total=len(obs),accepted=len(hits),coverage_pct=pct(len(hits),len(obs)),
                 labeled=n,unknown=c[''],person=c['Person'],chair=c['Chair'],table=c['Table'],furniture=furn,
                 other=n-c['Person']-furn,person_share_pct=pct(c['Person'],n),furniture_share_pct=pct(furn,n),
                 labeled_observations=sum(r['reference']!='' for r in obs),
                 mixed_person=sum(r.get('person_beams',0)>0 and r['category']!='Person' for r in hits)))
    ref=rows[4]
    for row in rows[5:]:
        row.update(person_retained_pct=pct(row['person'],ref['person']),
                   furniture_removed_pct=pct(ref['furniture']-row['furniture'],ref['furniture']),
                   labeled_retained_pct=pct(row['labeled'],ref['labeled']),
                   furniture_if_random=round(ref['furniture']*row['labeled']/ref['labeled'],2) if ref['labeled'] else None)
    return rows


def windows(obs,pose):
    rows=[]
    for i,(_,idx,age) in enumerate(grids(np.array([int(r['rgb_ns']) for r in obs]))):
        valid,ok=pose_quality(pose[idx])
        for g in GROUPS:
            unique=[obs[k] for k in np.unique(idx) if obs[k][g]=='accept']
            n=sum(obs[k][g]=='accept' for k in idx)
            rows.append(dict(window=i,first=obs[idx[0]]['frame'],last=obs[idx[-1]]['frame'],group=g,
                      visual_ok=int(ok and age.max()<=LIMIT),valid_pose_samples=valid,
                      radar_samples=n,radar_ge16=int(n>=16),unique_accepted=len(unique),
                      unique_labeled=sum(bool(r['category']) for r in unique),
                      person=sum(r['category']=='Person' for r in unique),
                      furniture=sum(r['category'] in FURNITURE for r in unique)))
    return rows


def budget_check(scopes):
    # Offline diagnostic only. Match the accepted total per floor before reading
    # any class. L5 confidence is ranked across observations, not across beams.
    out=[]
    for g in GROUPS[-3:]:
        pooled={'L5_top':[],g:[]}
        for scope in ['F4','F8']:
            rank=sorted((r for r in scopes[scope] if r['L5']=='accept'),
                        key=lambda r:(-float(r['L5_score']),int(r['frame']),int(r['track_id'])))
            actual=[r for r in rank if r[g]=='accept']
            for method,rows in [('L5_top',rank[:len(actual)]),(g,actual)]:
                pooled[method].extend(rows)
                out.append(budget_row(scope,g,method,rows))
        for method,rows in pooled.items():
            out.append(budget_row('Combined',g,method,rows))
    return out


def budget_row(scope,g,method,rows):
    c=Counter(r['category'] for r in rows)
    n=len(rows)-c['']
    furn=c['Table']+c['Chair']
    return dict(scope=scope,budget=g,method=method,accepted=len(rows),labeled=n,
                unknown=c[''],person=c['Person'],furniture=furn,person_share_pct=pct(c['Person'],n),
                furniture_share_pct=pct(furn,n))


def main():
    DEST.mkdir(parents=True,exist_ok=True)
    scopes={}
    runs={}
    for no in [4,8]:
        obs,pose,candidates,runs[no]=verified(no)
        scopes['F'+str(no)]=obs
        dump(f'floor{no}_joined.csv',obs)
        if no==8:
            keep=np.array([r['track_id']=='41' for r in obs])
            sub=[r for r in obs if r['track_id']=='41']
            if len(sub)!=207:
                raise ValueError('Unexpected track')
            dump('id41_trace.csv',sub)
            win=windows(sub,pose[keep])
            dump('id41_windows.csv',win)
            print('ID41 proposals',Counter(r['category'] for r in candidates if r['category']))
            print('Windows',[(r['first'],r['group'],r['radar_samples'],r['furniture']) for r in win if r['visual_ok']])
    if runs[4]['model']!=runs[8]['model']:
        raise ValueError('Different rules')
    scopes['Combined']=scopes['F4']+scopes['F8']
    scopes['F8_ID41']=sub
    scopes['F8_ID41_crop']=[r for r in sub if r['source']=='crop']
    for no,tid,start,end in [(4,0,1,255),(4,1,1,255),(8,11,1395,1627)]:
        scopes[f'F{no}_ID{tid}']=[r for r in scopes[f'F{no}'] if int(r['track_id'])==tid and start<=int(r['frame'])<=end]
    scores=[]
    reasons=[]
    for scope,data in scopes.items():
        counts=compare(scope,data)
        scores.extend(counts)
        print(scope,[(t['group'],t['accepted'],t['labeled'],t['person'],t['chair'],t['table']) for t in counts if t['group']>='L5'])
        for g in GROUPS[-3:]:
            c=Counter((r[g],r['category'] or 'unknown') for r in data if r['L5']=='accept')
            reasons.extend(dict(scope=scope,group=g,decision=d,category=k,count=v) for (d,k),v in sorted(c.items()))
    dump('ablation.csv',scores)
    dump('equal_budget.csv',budget_check(scopes))
    dump('reasons.csv',reasons)
    write_json(DEST/'sources.json',dict(script=checksum(Path(__file__)),runs=runs,development_only=True,
                outputs={p.name:checksum(p) for p in sorted(DEST.glob('*.csv'))}))


if __name__=='__main__':
    main()
