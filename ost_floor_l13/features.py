"""Frozen L12 candidates to causal per-beam features. No reference labels."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import numpy as np
from real_data import checksum,write_json
from geometry import Geometry,HEIGHT,project
from semantic2d_calibration import transform_to_root
from splitter import leg_metrics
from model import Background

FIELDS = ['geo','leg','pair','width','fraction','range','left1','right1','left3','right3',
          'left5','right5','bend','compact','change100','change250','change500','change1500',
          'change3000','past_fraction','local_score','leg_score','temporal_score']


def local_features(raw,valid,ids):
    center = raw[ids].astype(float)
    offsets = np.array([-1,1,-3,3,-5,5])
    k = ids[:,None]+offsets
    safe = k.clip(0,len(raw)-1)
    delta = np.where((k==safe)&valid[safe],raw[safe]-center[:,None],0.)
    delta = np.clip(delta,-.3,.3)
    # Normalized second difference at three angular scales. Positive is a nearer arc.
    bend = (delta[:,::2]+delta[:,1::2]).mean(1)
    return delta,bend


def changes(bg,j,ids):
    # Use odometry at or before scan start. A missing lag has neutral evidence.
    d = np.full((len(ids),5),.04)
    seen = 0
    if bg.ok[j]:
        world = bg.xy(j,ids)@bg.rot[j].T+bg.offset[j]
        for k,lag in enumerate((100,250,500,1500,3000)):
            target = int(bg.st[j])-lag*1_000_000
            h = int(bg.st.searchsorted(target,side='right'))-1
            if (h<0 or h>=j or target-bg.st[h]>50_000_000 or not bg.ok[h]
                    or bg.sa[h]>bg.sa[j] or not bg.valid[h].any()):
                continue
            d[:,k] = np.minimum(bg.tree(h).query(world)[0],.30)
            seen += 1
    return d,seen/5


def compute(bg,j,geom,shift,dt,t,p,options):
    start,end,rank,ids = np.concatenate([
        np.column_stack([np.full(b-a+1,a),np.full(b-a+1,b),np.full(b-a+1,q),np.arange(a,b+1)])
        for a,b,q in options]).T
    if not bg.valid[j,ids].all() or len(np.unique(ids))!=len(ids):
        raise ValueError('Bad cluster membership')
    xy = bg.xy(j,ids)
    xyz = np.c_[xy,np.zeros(len(ids))]
    uv = project(xyz,*geom.params)+[0,shift]
    foot = project(xyz-[0,0,HEIGHT],*geom.params)+[0,shift]
    x,y,X,Y = p['box']
    height = Y-y
    dx = np.abs(foot[:,0]-(x+X)/2)/(.5*(X-x)+5)
    dy = np.abs(foot[:,1]-Y)/(.12*height+7)
    age = t-int(bg.st[j])-np.rint(dt*1e9*ids)
    mask = ((age>=0)&(age<=50_000_000)&(dx<=1)&(dy<=1)&
            (uv[:,0]>=x)&(uv[:,0]<=X)&(uv[:,1]>=y)&(uv[:,1]<=Y))
    if len(set(rank[mask]))!=len(options):
        raise ValueError('Eligible cluster lost')
    leg = np.zeros(len(ids))
    pairs = leg_metrics(uv,foot,p)
    for k,ds,da,_ in pairs:
        conf = min(1.,p['scores'][k],p['scores'][k+2])
        leg = np.fmax(leg,conf*np.exp(-.5*((ds/(.08*height+3))**2+(da/(.14*height+5))**2)))
    start,end,rank,ids,leg = [v[mask] for v in (start,end,rank,ids,leg)]
    geo = 1-.55*dx[mask]-.45*dy[mask]
    delta,bend = local_features(bg.raw[j],bg.valid[j],ids)
    width = np.linalg.norm(bg.xy(j,start)-bg.xy(j,end),axis=1)
    fraction = (ids-start)/np.maximum(1,end-start)
    compact = np.exp(-.5*((width-.135)/.085)**2)
    change,seen = changes(bg,j,ids)
    curved = .5+.5*np.tanh(bend/.035)
    smooth = np.exp(-np.abs(delta[:,:2]).mean(1)/.07)
    a = .45*geo+.35*curved+.20*smooth
    b = .45*a+.35*leg+.20*compact
    moving = np.clip(change/.08,0.,1.).mean(1)
    c = .70*b+.30*moving
    values = np.column_stack([geo,leg,np.full(len(ids),len(pairs)),width,fraction,bg.raw[j,ids],delta,
                             bend,compact,change,np.full(len(ids),seen),a,b,c])
    if not np.isfinite(values).all() or values.shape[1]!=len(FIELDS):
        raise ValueError('Bad point features')
    return np.column_stack([ids,start,rank]),values.astype(np.float32)


def readcsv(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def extract(job,dst):
    paths = {k:Path(v['path']) for k,v in job['files'].items()}
    if any(checksum(p)!=job['files'][k]['sha'] for k,p in paths.items()):
        raise ValueError('Source drift')
    meta = json.loads(paths['sensors'].read_text(encoding='utf8'))
    g = Geometry(json.loads(paths['model'].read_text(encoding='utf8')))
    scan = meta['scan']
    dt = scan['time_increment']
    tf,tree = transform_to_root(meta['tf_static'],scan['frame'])
    if meta['sequence']!=job['sequence'] or tree[-1]!='base_link':
        raise ValueError('Unexpected sensors')
    with np.load(paths['scans']) as raw,np.load(paths['odom']) as z:
        bg = Background(raw['raw'],raw['valid'],raw['stamp_ns'],raw['arrival_ns'],g.cs,tf,z['times'],z['values'])
    choices = defaultdict(list)
    for r in readcsv(paths['proposals']):
        choices[int(r['frame']),int(r['track_id'])].append(r)
    baseline = readcsv(paths['decisions'])
    blocks,keys,points = [],[],[]
    with paths['pose'].open(encoding='utf8') as stream:
        for f,fr in enumerate(map(json.loads,stream)):
            j,t = fr['scan_index'],fr['rgb_ns']
            if f!=fr['frame']:
                raise ValueError('Frame drift')
            for p in fr['tracks']:
                i = len(keys)
                tid = p['track_id']
                r = baseline[i]
                if (f,tid,j,t)!=tuple(int(r[k]) for k in ('frame','track_id','scan','rgb_ns')):
                    raise ValueError('Bad alignment')
                keys.append([f,tid,j,t])
                opts = choices[f,tid]
                if len(opts)!=int(r['proposals']) or len(opts)>3:
                    raise ValueError('Candidate set changed')
                if not opts:
                    continue
                if j<0 or bg.sa[j]>fr['arrival_ns'] or bg.st[j]+round((len(g.cs)-1)*dt*1e9)>t:
                    raise ValueError('Noncausal scan')
                spans = [tuple(int(v[k]) for k in ('start','end','rank')) for v in opts]
                block,features = compute(bg,j,g,job['shift'],dt,t,p,spans)
                for v in opts:
                    pos = np.flatnonzero(block[:,2]==int(v['rank']))
                    if not np.isclose(features[pos,0].max(),float(v['A']),atol=1e-6):
                        raise ValueError('Frozen geometric scores changed')
                blocks.append(np.c_[np.full(len(block),i),block])
                points.append(features)
    if len(keys)!=job['rows'] or f+1!=job['frames']:
        raise ValueError('Incomplete floor')
    np.savez_compressed(dst/f"floor{job['floor']}.npz",floor=job['floor'],keys=np.array(keys,np.int64),
                        points=np.concatenate(blocks).astype(np.int32),x=np.concatenate(points),fields=FIELDS)
    return sum(map(len,blocks))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode',choices=['full'],required=True)
    parser.add_argument('--split',choices=['validation'],required=True)
    parser.parse_args()
    root = Path.cwd().parent
    dst = root/('pass2' if (root/'pass1').exists() else 'pass1')
    dst.mkdir()
    cfg = json.loads(Path('config.json').read_text(encoding='utf8'))
    counts = {str(j['floor']):extract(j,dst) for j in cfg['jobs']}
    summary = dict(points=sum(counts.values()),floors=counts,products={p.name:checksum(p) for p in sorted(dst.iterdir())})
    write_json(dst/'summary.json',summary)
    print(json.dumps(summary))
