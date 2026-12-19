"""Pair frozen results. No semantic input enters OST."""
from collections import Counter
from pathlib import Path
import numpy as np
from run_semantic2d_floor_l11 import ROOT,PRIOR,FLOORS,RESULTS,checksum,read,write_json
from report_semantic2d_floor_furniture import loadrows,table,FURNITURE,pct,grids,LIMIT,pose_quality
from align_floor_lidar_labels import CLASSES
from ost_floor_l11.uncertainty import SIZES

DEST=ROOT/'report'
GROUPS=('L8','L10-D',*SIZES)


def dump(name,rows):
    table(DEST/name,rows,list(dict.fromkeys(k for r in rows for k in r)))


def outcome(r,g):
    if r[g]!='accept':
        return 'reject'
    col={'L8':'category','L10-D':'L10-D_category'}.get(g,g+'_category')
    return r[col] or 'unknown'


def score(scope,rows,g):
    counts=Counter(outcome(r,g) for r in rows)
    n=len(rows)-counts['reject']
    known=n-counts['unknown']
    furn=counts['Chair']+counts['Table']
    old=[r for r in rows if r[g]=='accept']
    oc=Counter(r['category'] for r in old)
    return dict(scope=scope,group=g,observations=len(rows),accepted=n,coverage_pct=pct(n,len(rows)),
                labeled=known,unknown=counts['unknown'],person=counts['Person'],chair=counts['Chair'],
                table=counts['Table'],furniture=furn,other=known-counts['Person']-furn,
                person_pct=pct(counts['Person'],known),furniture_pct=pct(furn,known),
                same_rows_old_person=oc['Person'],same_rows_old_furniture=oc['Chair']+oc['Table'],
                new_person=sum(r['category']!='Person' and outcome(r,g)=='Person' for r in old),
                lost_person=sum(r['category']=='Person' and outcome(r,g)!='Person' for r in old))


def verify(no):
    name=FLOORS[no][0]
    info=read(ROOT/name/'latest.json')
    task=Path(info['run'])
    snap=task/'snapshot'
    cfg=read(snap/'config.json')
    if (info['status']!='PASS' or info['passes']!=2 or info!=read(task/'verification.json') or
            cfg['floor']!=no or any(checksum(snap/f)!=h for f,h in info['snapshot'].items()) or
            any(checksum(Path(v['path']))!=v['sha'] for v in cfg['files'].values())):
        raise ValueError('Invalid L11 proof')
    for stage in ('pass1','pass2'):
        out=task/stage
        if (checksum(out/'summary.json')!=info['summary'] or
                any(checksum(out/k)!=h for k,h in read(out/'summary.json')['products'].items())):
            raise ValueError('Invalid L11 outputs')
    src=read(PRIOR/'report/sources.json')
    parent=src['runs'][str(no)]
    baseline=PRIOR/'report'/f'floor{no}_joined.csv'
    reference=RESULTS/name/'point_labels/reference.npz'
    if (checksum(baseline)!=src['products'][baseline.name] or checksum(reference)!=parent['labels'] or
            Path(cfg['files']['l10']['path'])!=Path(parent['run'])/'pass1/decisions.csv' or
            checksum(Path(parent['run'])/'pass1/summary.json')!=parent['summary']):
        raise ValueError('Different comparison set')
    obs=loadrows(baseline)
    pred=loadrows(out/'decisions.csv')
    with np.load(reference) as z:
        labels,ref=z['labels'],z['source_index']
    with np.load(cfg['files']['scans']['path']) as z:
        raw,valid,st,arrival=z['raw'],z['valid'],z['stamp_ns'],z['arrival_ns']
    with np.load(out/'features.npz') as z,np.load(Path(parent['run'])/'pass1/features.npz') as old:
        pose,radar,keys=z['pose_xycm'],z['radar_wx_wy_wr_w'],z['keys']
        filled,ages=z['recovered_xycm'],z['age_s']
        changed=filled[:,:,3]!=pose[:,:,3]
        if (np.any(changed[:,:13]) or not np.array_equal(changed[:,13:],ages>0) or
                not np.array_equal(filled[~changed],pose[~changed]) or not np.isfinite(filled).all() or
                np.any(ages>.25) or np.any(ages<0)):
            raise ValueError('Invalid recovery')
        if (not np.array_equal(old['pose_xycm'],pose) or not np.array_equal(old['keys'],keys)
                or list(z['groups'])!=list(SIZES) or not np.isfinite(radar).all()):
            raise ValueError('Feature mismatch')
    with np.load(out/'evidence.npz') as z:
        ev=dict(z)
    used=set()
    offset=0
    audit=[]
    for i,(r,d,key,feat) in enumerate(zip(obs,pred,keys,radar,strict=True)):
        if any(r[k]!=d[k] for k in set(r)&set(d)) or list(key)!=[int(r[k]) for k in ('frame','track_id','rgb_ns')]:
            raise ValueError('Unpaired')
        r.update(d)
        j=int(r['scan'])
        tagged=j>=0 and ref[j]>=0
        if tagged!=bool(r['reference']):
            raise ValueError('Changed reference')
        parent_ok=r['L5']=='accept'
        if int(r['filled'])!=changed[i].sum():
            raise ValueError('Incorrect recovery count')
        if parent_ok:
            a,b,k=[int(r[t]) for t in ('start_beam','end_beam','beam')]
            end=offset+b-a+1
            part=slice(offset,end)
            if (not np.all(ev['row'][part]==i) or not np.array_equal(ev['beam'][part],np.arange(a,b+1))
                    or (tagged and r['category']!=CLASSES[labels[j,k]])):
                raise ValueError('Evidence mismatch')
            if r['L10-D']=='accept':
                t0=int(r['L10-D_beam'])
                if (CLASSES[labels[j,t0]] if tagged else '')!=r['L10-D_category']:
                    raise ValueError('Wrong L10-D class')
            for hist in (ev['aligned'][part],ev['guided'][part].reshape(-1,10)):
                u,t=np.nonzero(hist>=0)
                if (np.any(j<t) or np.any(arrival[j-t]>arrival[j]) or
                        not valid[j-t,hist[u,t]].all() or np.any(st[j-t]>st[j])):
                    raise ValueError('History leakage')
        for q,(g,n) in enumerate(SIZES.items()):
            r[g+'_category']=''
            accept=r[g]=='accept'
            if accept:
                t=int(r[g+'_beam'])
                if not parent_ok or not a<=t<=b or (g,r['frame'],t) in used:
                    raise ValueError('Beam conflict')
                used.add((g,r['frame'],t))
                weight=float(r[g+'_weight'])
                count,support,score9=ev['metrics'][offset+t-a,q]
                if (not np.isclose(weight,score9) or count<np.ceil(.6*n) or
                        not 0<=float(r[g+'_age'])<=50 or not np.allclose(feat[q],
                        [weight*float(r[g+'_x']),weight*float(r[g+'_y']),weight*raw[j,t],weight])):
                    raise ValueError('Bad radar data')
                r[g+'_category']=CLASSES[labels[j,t]] if tagged else ''
            elif feat[q].any() or r[g+'_beam']:
                raise ValueError('Rejected beam leaked')
            if parent_ok and no==8 and r['track_id']=='41':
                for loc in range(offset,end):
                    beam=int(ev['beam'][loc])
                    category=CLASSES[labels[j,beam]] if tagged else ''
                    selected=accept and t==beam
                    if not selected and category!='Person':
                        continue
                    near=ev['guided'][loc,q,:n]
                    h=Counter(CLASSES[labels[j-lag,num]] if ref[j-lag]>=0 else 'unknown'
                              for lag,num in enumerate(near) if lag>0 and num>=0)
                    count,support,value=ev['metrics'][loc,q]
                    reason=('selected' if selected else 'time' if not ev['time_ok'][loc] else
                            'leg_projection' if ev['leg'][loc,q]<=0 else 'sparse' if count<np.ceil(.6*n)
                            else 'low_score' if value<.55 else 'other_won' if accept else r[g])
                    audit.append(dict(frame=r['frame'],scan=j,group=g,beam=beam,category=category or 'unknown',
                            selected=int(selected),reason=reason,pairs=r['pairs'],pairs_after=r['pairs_after'],gap_ms=r['max_gap_ms'],point_static=float(ev['point_static'][loc]),frame_decision=r[g],leg=float(ev['leg'][loc,q]),
                            scans=int(count),raw_near=int(np.sum(ev['aligned'][loc,:n]>=0)),
                            support=float(support),score=float(value),past_person=h['Person'],
                            past_furniture=h['Chair']+h['Table'],past_unknown=h['unknown']))
        if parent_ok:
            offset=end
    if offset!=len(ev['row']):
        raise ValueError('Unconsumed beams')
    dump(f'floor{no}_joined.csv',obs)
    if no==8:
        dump('id41_beams.csv',audit)
    return obs,pose,dict(run=str(task),l10=parent['run'],summary=info['summary'],model=info['snapshot']['uncertainty.py'],
                         labels=parent['labels'],baseline=src['products'][baseline.name])


def windows(sub,pose):
    rows=[]
    for i,(_,idx,age) in enumerate(grids(np.array([int(r['rgb_ns']) for r in sub]))):
        valid,ok=pose_quality(pose[idx])
        for g in GROUPS:
            c=Counter(outcome(sub[k],g) for k in np.unique(idx))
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
        rows,pose,runs[no]=verify(no)
        scopes['F'+str(no)]=rows
    if runs[4]['model']!=runs[8]['model']:
        raise ValueError('Different model')
    allrows=scopes['Combined']=scopes['F4']+scopes['F8']
    sub=scopes['F8_ID41']=[r for r in rows if r['track_id']=='41']
    scopes['F8_ID41_crop']=[r for r in sub if r['source']=='crop']
    scopes['Mixed_person']=[r for r in allrows if r['L5']=='accept' and r['person_beams']
                             and 0<int(r['person_beams'])<int(r['cluster_beams'])]
    scopes['Sparse_person']=[r for r in scopes['Mixed_person'] if int(r['person_beams'])<=2]
    if len(sub)!=207 or len(allrows)!=8704 or len(scopes['Mixed_person'])!=345:
        raise ValueError('Changed scope')
    dump('id41_trace.csv',sub)
    win=windows(sub,pose[[r['track_id']=='41' for r in rows]])
    dump('id41_windows.csv',win)
    recovery=[]
    for scope,data in scopes.items():
        subset=[r for r in data if r['L5']=='accept']
        restored=[r for r in subset if r['pairs']=='0' and int(r['pairs_after'])>0]
        for g in GROUPS:
            c=Counter(outcome(r,g) for r in restored)
            recovery.append(dict(scope=scope,group=g,rows_with_fill=sum(int(r['filled'])>0 for r in data),
                           parent_rows=len(subset),no_pair=sum(r['pairs']=='0' for r in subset),
                           pair_restored=len(restored),accepted=len(restored)-c['reject'],
                           person=c['Person'],furniture=c['Table']+c['Chair'],unknown=c['unknown']))
    dump('recovery.csv',recovery)
    scores=[]
    changes=[]
    reasons=[]
    for scope,data in scopes.items():
        for g in GROUPS:
            scores.append(score(scope,data,g))
            if g not in SIZES:
                continue
            counts=Counter(r[g] for r in data if r['L5']=='accept')
            reasons.append(dict(scope=scope,group=g,**counts))
            for base in ('L8','L10-D'):
                counts=Counter((outcome(r,base),outcome(r,g)) for r in data if r['L5']=='accept')
                changes.extend(dict(scope=scope,base=base,group=g,before=x,after=y,count=n)
                               for (x,y),n in sorted(counts.items()))
    dump('ablation.csv',scores)
    dump('changes.csv',changes)
    dump('reasons.csv',reasons)
    write_json(DEST/'sources.json',dict(runs=runs,script=checksum(Path(__file__)),development_only=True,
        products={p.name:checksum(p) for p in sorted(DEST.glob('*.csv'))}))
    for s in scores:
        if s['scope'] not in ('Combined','F8_ID41','Sparse_person'):
            continue
        print(*(s[k] for k in ['scope','group','observations','accepted','labeled','person','furniture','other','person_pct']))
    print([(r['first'],r['group'],r['radar_samples']) for r in win if r['visual_ok']])


if __name__=='__main__':
    main()
