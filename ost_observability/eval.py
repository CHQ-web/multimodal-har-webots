"""No class labels, action labels or future scan features in the online replay."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from geometry import Geometry, HEIGHT, project
from splitter import leg_metrics
from real_data import checksum, table, write_json


def contains(uv, box, pad=0):
    x,y,X,Y = box
    return ((uv[:,0]>=x-pad)&(uv[:,0]<=X+pad)&(uv[:,1]>=y-pad)&(uv[:,1]<=Y+pad))


def masks(uv, foot, p, others):
    inside = contains(uv,p['box'])
    exclusive = inside.copy()
    for other in others:
        exclusive &= ~contains(uv,other['box'])
    legs = leg_metrics(uv,foot,p)
    strict = np.zeros(len(uv),bool)
    loose = strict.copy()
    h = p['box'][3]-p['box'][1]
    for _,ds,da,score in legs:
        strict |= score>=0
        loose |= (ds<=.08*h+13)&(da<=.14*h+15)
    expanded = contains(uv,p['box'],10)
    return dict(box=inside, expanded=expanded, leg=inside&strict, exclusive=exclusive&strict,
                relaxed=expanded&loose), len(legs)


def nearest(times, t):
    k = int(np.searchsorted(times,t))
    return min((i for i in (k-1,k) if 0<=i<len(times)), key=lambda i:abs(int(times[i])-t))


def process(job, out):
    files = {k:Path(d['path']) for k,d in job['files'].items()}
    for k,p in files.items():
        if checksum(p)!=job['files'][k]['sha']:
            raise ValueError('Source changed: '+k)
    meta = json.loads(files['sensors'].read_text(encoding='utf8'))
    s = meta['scan']
    geom = Geometry(json.loads(files['model'].read_text(encoding='utf8')))
    angle = s['angle_min']+np.arange(s['beams'])*s['angle_increment']
    if meta['sequence']!=job['sequence'] or not np.allclose(geom.cs,np.c_[np.cos(angle),np.sin(angle)]):
        raise ValueError('Wrong sensor geometry')
    with np.load(files['scans']) as z:
        raw,valid,st,arr = (z[k] for k in ('raw','valid','stamp_ns','arrival_ns'))
    duration = round((s['beams']-1)*s['time_increment']*1e9)
    mid = st+duration//2
    if not np.all(np.diff(st)>0):
        raise ValueError('Nonmonotone scan times')
    def index(k):
        with files[k].open(encoding='utf-8-sig') as f:
            return {(int(r['frame']),int(r['track_id'])):r for r in csv.DictReader(f)}
    prior, dec = index('prior'), index('decisions')
    tracks = {i:[] for i in job['ids']}
    with files['pose'].open(encoding='utf8') as f:
        for frame in map(json.loads,f):
            for person in frame['tracks']:
                if person['track_id'] in tracks:
                    tracks[person['track_id']].append((frame,person))
    rows, beams = [], []
    for tid, obs in tracks.items():
        times = np.array([fr['rgb_ns'] for fr,_ in obs],np.int64)
        if not len(times) or not np.all(np.diff(times)>0):
            raise ValueError('Check track clock')
        # Offline sensitivity only. Never replace a frozen causal association.
        work = [('online',i,fr['scan_index']) for i,(fr,_) in enumerate(obs)]
        if len({j for _,_,j in work if j>=0}) != sum(j>=0 for _,_,j in work):
            raise ValueError('Duplicate paired scan')
        for j in np.flatnonzero((mid>=times[0])&(mid<=times[-1])):
            i = nearest(times,int(mid[j]))
            if abs(mid[j]-times[i])<=40_000_000:
                work.append(('offline',i,int(j)))
        for mode,i,j in work:
            fr,p = obs[i]
            t,f = fr['rgb_ns'],fr['frame']
            d,r = dec[f,tid],prior[f,tid]
            online = mode=='online'
            if any(int(a['rgb_ns'])!=t or int(a['scan'])!=fr['scan_index'] for a in (d,r)):
                raise ValueError('Track timing mismatch')
            if online and j>=0 and (st[j]+duration>t or arr[j]>fr['arrival_ns']):
                raise ValueError('Future scan')
            ids = np.flatnonzero(valid[j]&np.isfinite(raw[j])&(raw[j]>0)) if j>=0 else np.array([],int)
            xyz = np.c_[geom.cs[ids]*raw[j,ids,None],np.zeros(len(ids))] if j>=0 else np.empty((0,3))
            uv = project(xyz,*geom.params)+[0,job['shift']]
            foot = project(xyz-[0,0,HEIGHT],*geom.params)+[0,job['shift']]
            roi,pairs = masks(uv,foot,p,[o for o in fr['tracks'] if o['track_id']!=tid])
            parent = online and r['L5']=='accept'
            roi['parent'] = ((ids>=int(r['start_beam']))&(ids<=int(r['end_beam']))
                             if parent else np.zeros(len(ids),bool))
            selected = {}
            for g,key in [('L8','beam'),('L11-D','L11-D_beam')]:
                k = int(d[key]) if online and d[g]=='accept' else -1
                if k>=0 and not np.any((ids==k)&roi['parent']):
                    raise ValueError('Missing selected beam')
                selected[g] = k
            flags = np.zeros((len(geom.cs),7),bool)
            flags[ids,0] = True
            for col,key in enumerate(('box','expanded','leg','exclusive','relaxed','parent'),1):
                flags[ids,col] = roi[key]
            beams.append(np.packbits(flags,axis=0))
            rows.append(dict(floor=job['floor'],track=tid,mode=mode,frame=f,scan=j,rgb_ns=t,
                             mid_ns=int(mid[j]) if j>=0 else -1,pairs=pairs,valid=len(ids),
                             L5=r['L5'] if online else '',**selected))
    if sum(x['mode']=='online' for x in rows)!=sum(tid in tracks for f,tid in dec):
        raise ValueError('Lost track observations')
    np.savez_compressed(out/f"masks{job['floor']}.npz",bits=np.stack(beams),width=len(geom.cs),
                        fields=['valid','box','expanded','leg','exclusive','relaxed','parent'])
    table(out/f"observations{job['floor']}.csv",rows,list(rows[0]))
    return sum(x['mode']=='online' for x in rows)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode',choices=['full'],required=True)
    parser.add_argument('--split',choices=['validation'],required=True)
    parser.parse_args()
    root = Path.cwd().parent
    out = root/('pass2' if (root/'pass1').exists() else 'pass1')
    out.mkdir()
    cfg = json.loads(Path('config.json').read_text(encoding='utf8'))
    n = sum(process(job,out) for job in cfg['jobs'])
    summary = dict(online_observations=n,status='development_only',height_m=HEIGHT,
                   products={p.name:checksum(p) for p in sorted(out.iterdir())})
    write_json(out/'summary.json',summary)
    print(json.dumps(summary))
