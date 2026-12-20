"""Post-hoc scoring of frozen, out-of-floor predictions. Never fit on these summaries."""
from pathlib import Path
import numpy as np
from prepare_floor_l13 import FEATURES,OUT,read,checksum,verified
from run_semantic2d_floor_l12 import FLOORS_ROOT
from run_sitting_observability import OUT as OBS
from report_semantic2d_floor_l12 import FOCUS,REVIEW,rows,selected,summarize,FURNITURE
from real_data import write_json,table

BASE = ('L8','L11-D','L12-D')
GROUPS = ('L13-A','L13-B','L13-C','L13-D')
ALL = BASE+GROUPS


def point_metrics(y,s,cut):
    # Average precision grouped at distinct scores so changes in tie order have no effect.
    pred = s>=cut
    tp = int((y&pred).sum())
    pos = int(y.sum())
    taken = int(pred.sum())
    ap = None
    if pos:
        ix = np.argsort(-s)
        ends = np.r_[np.flatnonzero(np.diff(s[ix])),len(ix)-1]
        hit = np.cumsum(y[ix])[ends]
        ap = float(np.sum(np.diff(np.r_[0,hit])*hit/(ends+1))/pos)
    return dict(points=len(y),positive=pos,predicted=taken,tp=tp,threshold=cut,
                precision=tp/taken if taken else None,recall=tp/pos if pos else None,
                f1=2*tp/(pos+taken) if pos+taken else None,ap=ap)


def inspect_floor(job,features,prev):
    n = job['floor']
    task = Path(read(OUT/f'eval{n}'/'latest.json')['run'])
    fold = verified(task)
    if fold['source']!=12-n or fold['target']!=n or set(fold['files'])!={'source','target','source_labels'}:
        raise ValueError('Fold isolation failed')
    refs = read(FLOORS_ROOT/'report/sources.json')['runs']
    if fold['files']['source_labels']['sha']!=refs[str(12-n)]['labels']:
        raise ValueError('Source annotation mismatch')
    for part in ('source','target'):
        file = features/f"pass1/floor{fold[part]}.npz"
        if checksum(file)!=fold['files'][part]['sha']:
            raise ValueError('Changed features')
    label = FLOORS_ROOT.parent/job['sequence']/'point_labels/reference.npz'
    if checksum(label)!=refs[str(n)]['labels']:
        raise ValueError('Reference changed')
    with np.load(label) as z:
        lab,idx = z['labels'],z['source_index']
    with np.load(task/'pass1/scores.npz') as z:
        keys,pts,sel,prob,scores = (z[k] for k in ('keys','points','selected','prob','scores'))
        if tuple(z['groups'])!=GROUPS:
            raise ValueError('Group order changed')
    with np.load(features/f'pass1/floor{n}.npz') as z:
        if not np.array_equal(keys,z['keys']) or not np.array_equal(pts,z['points']):
            raise ValueError('Point index changed')
        x = z['x']
    if not (np.isfinite(prob).all() and ((prob>=0)&(prob<=1)).all() and
            np.array_equal(x[:,-3:],scores[:,:3]) and np.array_equal(scores[:,3]>=0,prob>=.80)):
        raise ValueError('Inconsistent beam scores')
    raw = [r for r in prev if int(r['floor'])==n]
    point_row,beam,start,rank = pts.T
    scans = keys[point_row,2]
    valid = idx[scans]>=0
    actual = np.where(valid,lab[scans,beam],-1)
    if (scans<0).any() or (actual[valid]<0).any():
        raise ValueError('Invalid scan reference')
    used = set()
    diag = []
    for i,(k,prior) in enumerate(zip(keys,raw,strict=True)):
        f,t,j,stamp = map(int,k)
        if (f,t,j,stamp)!=tuple(int(prior[name]) for name in ('frame','track_id','scan','rgb_ns')):
            raise ValueError('Not a paired comparison')
        known = j>=0 and idx[j]>=0
        rr = dict(floor=n,frame=f,track_id=t,scan=j,rgb_ns=stamp,known=int(known),
                  sitting=int(prior['sitting']),approved=int(prior['approved']),
                  strict=set(map(int,prior['strict'].split())))
        for g in BASE:
            rr[g] = int(prior[g])
            rr[g+'_label'] = selected(rr[g],lab[j] if known else None,known)
            if rr[g+'_label']!=prior[g+'_label']:
                raise ValueError('Baseline mismatch')
        for col,g in enumerate(GROUPS):
            p = int(sel[i,col])
            b = -1
            if p>=0:
                key = (f,col,int(start[p]))
                if (point_row[p]!=i or key in used or scores[p,col]<.55-1e-6
                        or (col==3 and prob[p]<.8)):
                    raise ValueError('Incorrect point assignment')
                used.add(key)
                b = int(beam[p])
            rr[g] = b
            rr[g+'_rank'] = int(rank[p]) if p>=0 else 0
            rr[g+'_score'] = float(scores[p,col]) if p>=0 else 0.
            rr[g+'_label'] = selected(b,lab[j] if known else None,known)
        rr['D_prob'] = float(prob[sel[i,3]]) if sel[i,3]>=0 else None
        diag.append(rr)
    # Diagnostic candidate table. Cohort selection is applied only after prediction.
    flags = np.array([r['sitting'] for r in diag],bool)[point_row]
    approved = np.array([r['approved'] for r in diag],bool)[point_row]
    detail = []
    for p in np.flatnonzero(flags):
        r = diag[point_row[p]]
        detail.append(dict(floor=n,track=r['track_id'],frame=r['frame'],scan=r['scan'],beam=int(beam[p]),
                 cluster_start=start[p],rank=rank[p],strict=int(beam[p] in r['strict']),
                 reference=selected(int(beam[p]),lab[r['scan']],r['known']),A=scores[p,0],B=scores[p,1],
                 C=scores[p,2],D_probability=prob[p],D_eligible=int(prob[p]>=.8),
                 chosen=' '.join(g for g in GROUPS if r[g]==beam[p])))
    return diag,detail,np.c_[np.full(len(beam),n),flags,approved,actual,scores[:,:3],prob],str(task)


def run():
    features = Path(read(FEATURES/'latest.json')['run'])
    cfg = verified(features)
    old = Path(cfg['prior'])
    verified(old)
    proof = read(old/'report/receipt.json')
    if proof['proof']!=checksum(old/'verification.json'):
        raise ValueError('Unverified baseline')
    for k,v in proof['products'].items():
        if checksum(old/'report'/(k+'.csv'))!=v:
            raise ValueError('Changed L12 report')
    prev = rows(old/'report/observations.csv')
    obs = Path(read(OBS/'latest.json')['run'])
    joint = Path(verified(obs)['joint'])
    manifest = joint/('reviewed_'+REVIEW)/'manifest.csv'
    if (checksum(manifest)!=read(obs/('report_'+REVIEW)/'receipt.json')['manifest'] or
            checksum(joint/'pass1/windows.npz')!=read(manifest.parent/'audit.json')['window_sha']):
        raise ValueError('Wrong grid')
    allrows,detail,points,tasks = [],[],[],[]
    for job in cfg['jobs']:
        rr,dd,pp,task = inspect_floor(job,features,prev)
        allrows.extend(rr)
        detail.extend(dd)
        points.append(pp)
        tasks.append(task)
    a = np.concatenate(points)
    metrics = []
    for floor in (0,4,8):
        for key,col in [('all',0),('sitting',1),('approved',2)]:
            sub = a[(a[:,3]>=0)&((a[:,0]==floor) if floor else True)&(a[:,col]>0)]
            for i,g in enumerate(GROUPS):
                metrics.append(dict(floor=floor,scope=key,group=g,
                               **point_metrics(sub[:,3]==4,sub[:,4+i],.8 if i==3 else .55)))
    sitting = [r for r in allrows if r['sitting']]
    approved = [r for r in sitting if r['approved']]
    scopes = dict(all=allrows,sitting=sitting,approved=approved,strict_candidates=[r for r in sitting if r['strict']])
    for n in (4,8):
        scopes[f'F{n}'] = [r for r in allrows if r['floor']==n]
        scopes[f'F{n}_sitting'] = [r for r in sitting if r['floor']==n]
    for n,tid in FOCUS:
        for s in ('all','sitting','approved'):
            scopes[f'F{n}_{tid}_{s}'] = [r for r in scopes[s] if (r['floor'],r['track_id'])==(n,tid)]
    if tuple(map(len,list(scopes.values())[:4]))!=(8704,998,482,31):
        raise ValueError('Changed cohorts')
    summary = [summarize(k,rs,g) for k,rs in scopes.items() for g in ALL]
    reference = {(r['scope'],r['group']):r for r in rows(old/'report/summary.csv')}
    for r in summary:
        k = r['scope'],r['group']
        if k in reference and any(str(r[s])!=reference[k][s] for s in ('observations','accepted','person','furniture','unknown')):
            raise ValueError('Different baseline')
    data = {(r['floor'],r['track_id'],r['frame']):r for r in allrows}
    windows = []
    with np.load(joint/'pass1/windows.npz') as z:
        ids,frames,scans = z['window_id'],z['frame'],z['scan']
    for r in rows(manifest):
        if r['scene']=='Lobby' or r['identity']!='Same' or r['action']!='Sitting':
            continue
        i,n,t = int(r['array_index']),int(r['scene'][1:]),int(r['track_id'])
        seq = [data[n,t,int(f)] for f in frames[i]]
        if ids[i]!=r['window_id'] or not np.array_equal(scans[i],[p['scan'] for p in seq]):
            raise ValueError('Window mismatch')
        unique = list({p['frame']:p for p in seq}.values())
        for g in ALL:
            steps = sum(p[g]>=0 for p in seq)
            windows.append(dict(summarize(r['window_id'],unique,g),floor=n,track=t,start=r['start_frame'],
                                end=r['end_frame'],split=r['split'],steps=steps,half=int(steps>=16)))
    if len(windows)!=52*len(ALL):
        raise ValueError('Wrong sitting window count')
    changes = []
    for scope,rr in scopes.items():
        for before,after in [(k,g) for k in BASE for g in GROUPS]+list(zip(GROUPS,GROUPS[1:])):
            x,y = before+'_label',after+'_label'
            changes.append(dict(scope=scope,baseline=before,group=after,
                gained_person=sum(r[x]!='Person' and r[y]=='Person' for r in rr),
                lost_person=sum(r[x]=='Person' and r[y]!='Person' for r in rr),
                gained_furniture=sum(r[x] not in FURNITURE and r[y] in FURNITURE for r in rr),
                removed_furniture=sum(r[x] in FURNITURE and r[y] not in FURNITURE for r in rr)))
    for r in allrows:
        r['strict'] = ' '.join(map(str,sorted(r['strict'])))
    dest = OUT/features.name/'report'
    dest.mkdir(parents=True,exist_ok=True)
    tabs = dict(summary=summary,observations=allrows,point_metrics=metrics,windows=windows,
                sitting_points=detail,paired_changes=changes,
                focus=[r for r in sitting if (r['floor'],r['track_id']) in FOCUS])
    for k,items in tabs.items():
        table(dest/(k+'.csv'),items,list(items[0]))
    write_json(dest/'receipt.json',dict(folds=tasks,features=str(features),script=checksum(Path(__file__)),
                manifest=checksum(manifest),products={k:checksum(dest/(k+'.csv')) for k in tabs}))
    print(dest)
    for r in summary:
        if r['scope'] in ('all','sitting','approved'):
            print(*(r[k] for k in ('scope','group','accepted','labeled','person','furniture','strict_hits')))


if __name__=='__main__':
    run()
