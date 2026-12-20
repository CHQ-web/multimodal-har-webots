"""Match frozen L12 outputs to exact Semantic2D scan references, never to nearby labels."""
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
from run_semantic2d_floor_l12 import OUT,FLOORS_ROOT,verified,checksum,read
from report_sitting_observability import rows,selected,FURNITURE
from run_sitting_observability import OUT as OBS
from ost_floor_l12.candidates import GROUPS
from real_data import table,write_json

ALL = ('L8','L11-D',*GROUPS)
FOCUS = [(4,3),(8,41),(8,57)]
REVIEW = 'd5d4bda80c64af06'


def summarize(scope,items,g):
    counts = Counter(r[g+'_label'] for r in items)
    n = len(items)
    taken = n-counts['reject']
    known = taken-counts['unknown']
    person = counts['Person']
    furniture = sum(counts[s] for s in FURNITURE)
    return dict(scope=scope,group=g,observations=n,reference=sum(r['known'] for r in items),
                accepted=taken,rejected=n-taken,coverage_pct=round(100*taken/n,3) if n else None,
                unknown=counts['unknown'],labeled=known,person=person,sofa=counts['Sofa'],
                chair=counts['Chair'],table=counts['Table'],furniture=furniture,other=known-person-furniture,
                person_pct=round(100*person/known,3) if known else None,
                strict_hits=sum(r[g] in r['strict'] for r in items),
                nonfirst_person=sum(r[g+'_label']=='Person' and int(r.get(g+'_rank',0))>1 for r in items))


def analyze(task):
    cfg = verified(task)
    root = Path(read(OBS/'latest.json')['run'])
    ocfg = verified(root)
    joint = Path(ocfg['joint'])
    report = root/('report_'+REVIEW)
    proof = read(report/'receipt.json')
    manifest = joint/('reviewed_'+REVIEW)/'manifest.csv'
    if (checksum(root/'verification.json')!=proof['verification'] or
            checksum(report/'observations.csv')!=proof['products']['observations.csv'] or
            checksum(manifest)!=proof['manifest'] or
            checksum(joint/'pass1/windows.npz')!=read(manifest.parent/'audit.json')['window_sha']):
        raise ValueError('Changed annotation input')
    oracle = {(int(r['floor']),int(r['track']),int(r['frame'])): r
              for r in rows(report/'observations.csv') if r['mode']=='online'}
    data = {}
    for job in cfg['jobs']:
        n = job['floor']
        old = next(x for x in ocfg['jobs'] if x['floor']==n)
        if any(job['files'][k]['sha']!=old['files'][k]['sha'] for k in ('pose','scans','model','sensors')) or (
                job['files']['reference']['sha']!=old['files']['decisions']['sha']):
            raise ValueError('Different base data')
        src = FLOORS_ROOT.parent/job['sequence']/'point_labels/reference.npz'
        if checksum(src)!=proof['labels'][str(n)]:
            raise ValueError('Changed labels')
        with np.load(src) as z:
            labels,idx = z['labels'],z['source_index']
        with np.load(job['files']['scans']['path']) as z:
            valid = z['valid']
        multi = defaultdict(list)
        for a in rows(task/f'pass1/proposals{n}.csv'):
            multi[int(a['track_id']),int(a['frame'])].append(a)
        seen = set()
        for r in rows(task/f'pass1/decisions{n}.csv'):
            f,t,j = (int(r[k]) for k in ('frame','track_id','scan'))
            key = (n,t,f)
            ref = oracle.get(key)
            if key in data or (ref and (int(ref['scan'])!=j or ref['rgb_ns']!=r['rgb_ns'])):
                raise ValueError('Duplicate or unpaired')
            known = int(j>=0 and idx[j]>=0)
            strict = set(map(int,ref['leg_person_ids'].split())) if ref else set()
            q = multi[t,f]
            if not (len(q)==int(r['proposals'])<=3):
                raise ValueError('Wrong proposal count')
            ranks = [int(a['rank']) for a in q if any(int(a['start'])<=b<=int(a['end']) for b in strict)]
            r.update(floor=n,track_id=t,frame=f,scan=j,known=known,strict=strict,strict_rank=min(ranks,default=0),
                     sitting=int(ref['sitting']) if ref else 0,approved=int(ref['approved']) if ref else 0)
            for g in ALL:
                b = int(r[g])
                if b>=0:
                    if j<0 or not valid[j,b] or (f,g,b) in seen:
                        raise ValueError('Invalid or shared selection')
                    seen.add((f,g,b))
                r[g] = b
                r[g+'_label'] = selected(b,labels[j] if known else None,known)
                if ref and g in ALL[:2] and (int(ref[g])!=b or ref[g+'_label']!=r[g+'_label']):
                    raise ValueError('Baseline drift')
                if b>=0 and g in GROUPS:
                    option = q[int(r[g+'_rank'])-1]
                    if not int(option['start'])<=b<=int(option['end']):
                        raise ValueError('Wrong cluster')
            if r['L12-D'] not in (-1,r['L12-C']):
                raise ValueError('D changed the selected beam')
            data[key] = r
    all_rows = list(data.values())
    sitting = [r for r in all_rows if r['sitting']]
    accepted = [r for r in sitting if r['approved']]
    scopes = {'all':all_rows,'sitting':sitting,'approved':accepted,
              'strict_candidates':[r for r in sitting if r['strict']]}
    for n in (4,8):
        scopes[f'F{n}'] = [r for r in all_rows if r['floor']==n]
    for n,t in FOCUS:
        for key,rr in [('all',all_rows),('sitting',sitting),('approved',accepted)]:
            scopes[f'F{n}_{t}_{key}'] = [r for r in rr if (r['floor'],r['track_id'])==(n,t)]
    summary = [summarize(k,items,g) for k,items in scopes.items() for g in ALL]
    windows = []
    with np.load(joint/'pass1/windows.npz') as z:
        ids,frames,scans = z['window_id'],z['frame'],z['scan']
    used = set()
    for r in rows(manifest):
        if r['scene']=='Lobby' or r['identity']!='Same' or r['action']!='Sitting':
            continue
        i,n,t = int(r['array_index']),int(r['scene'][1:]),int(r['track_id'])
        points = [data[n,t,int(f)] for f in frames[i]]
        if ids[i]!=r['window_id'] or not np.array_equal(scans[i],[p['scan'] for p in points]):
            raise ValueError('Grid mismatch')
        keys = list(dict.fromkeys((n,t,int(f)) for f in frames[i]))
        used.update(keys)
        for g in ALL:
            steps = sum(p[g]>=0 for p in points)
            if g in ALL[:2] and steps!=int(r[g+'_steps']):
                raise ValueError('Coverage drift')
            windows.append(dict(summarize(r['window_id'],[data[k] for k in keys],g),floor=n,track=t,
                     start=r['start_frame'],end=r['end_frame'],split=r['split'],steps=steps,half=int(steps>=16)))
    if used!={k for k,v in data.items() if v['sitting']} or len(windows)!=52*len(ALL):
        raise ValueError('Different sitting cohort')
    dest = task/'report'
    dest.mkdir(exist_ok=True)
    changes = []
    for scope,rr in scopes.items():
        for old,new in [('L8','L11-D'),('L12-A','L12-B'),('L12-B','L12-C'),('L12-C','L12-D')]+[
                (b,g) for b in ALL[:2] for g in GROUPS]:
            a,b = old+'_label',new+'_label'
            changes.append(dict(scope=scope,baseline=old,group=new,
                new_person=sum(r[a]!='Person' and r[b]=='Person' for r in rr),
                lost_person=sum(r[a]=='Person' and r[b]!='Person' for r in rr),
                new_furniture=sum(r[a] not in FURNITURE and r[b] in FURNITURE for r in rr),
                removed_furniture=sum(r[a] in FURNITURE and r[b] not in FURNITURE for r in rr),
                changed=sum(r[old]!=r[new] for r in rr)))
    for r in all_rows:
        r['strict'] = ' '.join(map(str,sorted(r['strict'])))
    tables = dict(summary=summary,paired_changes=changes,windows=windows,observations=all_rows,
                  focus=[r for r in sitting if (r['floor'],r['track_id']) in FOCUS])
    for k,items in tables.items():
        table(dest/(k+'.csv'),items,list(items[0]))
    write_json(dest/'receipt.json',dict(evaluation_only=True,code=checksum(Path(__file__)),
                proof=checksum(task/'verification.json'),reference=checksum(report/'receipt.json'),
                products={k:checksum(dest/(k+'.csv')) for k in tables}))
    print(dest)
    for r in summary:
        if r['scope'] in ('all','sitting','approved'):
            print(*(r[k] for k in ('scope','group','accepted','labeled','person','furniture','strict_hits')))


if __name__=='__main__':
    analyze(Path(read(OUT/'latest.json')['run']))
