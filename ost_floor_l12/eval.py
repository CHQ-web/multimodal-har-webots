"""Process every detection using complete, already received scans only."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from semantic2d_calibration import transform_to_root
from geometry import Geometry,project,HEIGHT
from model import Background
from splitter import leg_metrics
from uncertainty import persistence_at_points
from candidates import GROUPS,TrackMemory,proposals,associate
from real_data import checksum,table,write_json


def replay(job,dst):
    paths = {k:Path(v['path']) for k,v in job['files'].items()}
    for k,path in paths.items():
        if checksum(path)!=job['files'][k]['sha']:
            raise ValueError('Changed input '+k)
    meta = json.loads(paths['sensors'].read_text(encoding='utf8'))
    s = meta['scan']
    dt = s['time_increment']
    tf,tree = transform_to_root(meta['tf_static'],s['frame'])
    g = Geometry(json.loads(paths['model'].read_text(encoding='utf8')))
    theta = s['angle_min']+s['angle_increment']*np.arange(s['beams'])
    if (tree[-1]!='base_link' or meta['sequence']!=job['sequence'] or
            not np.allclose(g.cs,np.c_[np.cos(theta),np.sin(theta)])):
        raise ValueError('Mismatched sensor')
    with np.load(paths['scans']) as raw,np.load(paths['odom']) as z:
        bg = Background(raw['raw'],raw['valid'],raw['stamp_ns'],raw['arrival_ns'],g.cs,tf,z['times'],z['values'])
    with paths['reference'].open(encoding='utf-8-sig') as f:
        baseline = list(csv.DictReader(f))
    memory = TrackMemory()
    rows,details = [],[]
    size = len(g.cs)
    for i,fr in enumerate(map(json.loads,paths['pose'].read_text(encoding='utf8').splitlines())):
        t,j = fr['rgb_ns'],fr['scan_index']
        tracks = fr['tracks']
        if i!=fr['frame']:
            raise ValueError('Missing frame')
        if not tracks:
            continue
        opts = []
        if j>=0:
            if bg.sa[j]>fr['arrival_ns'] or bg.st[j]+round((size-1)*dt*1e9)>t:
                raise ValueError('Future scan')
            clusters = g.clusters(bg.raw[j],bg.valid[j])
            spans = clusters[:,:2].astype(int)
            age = t-int(bg.st[j])-np.rint(np.arange(size)*dt*1e9)
            valid = bg.valid[j]&(age>=0)&(age<=50_000_000)
            ids = np.flatnonzero(valid)
            xy = np.zeros((size,2))
            xy[ids] = bg.xy(j,ids)
            xyz = np.c_[xy,np.zeros(size)]
            uv = project(xyz,*g.params)+[0,job['shift']]
            foot = project(xyz-[0,0,HEIGHT],*g.params)+[0,job['shift']]
            world = xy@bg.rot[j].T+bg.offset[j] if bg.ok[j] else None
            static = np.full(size,.5)
            if len(spans):
                ks = np.concatenate([np.arange(a,b+1) for a,b in spans])
                static[ks] = persistence_at_points(bg,j,xy[ks])
        for p in tracks:
            hist = memory.prior(p,t)
            opts.append(proposals(p,t,hist,spans,uv,foot,valid,world,static,leg_metrics(uv,foot,p))
                        if j>=0 else [])
        used = {k:set() for k in GROUPS}
        for p,choices,pred in zip(tracks,opts,associate(opts),strict=True):
            tid = p['track_id']
            ref = baseline[len(rows)]
            if (i,t,tid,j)!=tuple(int(ref[k]) for k in ('frame','rgb_ns','track_id','scan')):
                raise ValueError('Frozen replay order changed')
            item = dict(frame=i,rgb_ns=t,track_id=tid,scan=j)
            for q in choices:
                details.append(dict(item,**q))
            for key,col in [('L8','beam'),('L11-D','L11-D_beam')]:
                item[key] = int(ref[col]) if ref[key]=='accept' else -1
            for key in GROUPS:
                b = pred[key]
                if b<0:
                    continue
                q = choices[pred[key+'_rank']-1]
                if (j<0 or not valid[b] or q['start'] in used[key] or not q['start']<=b<=q['end']
                        or not .55<=pred[key+'_score']<=1):
                    raise ValueError('Invalid association')
                used[key].add(q['start'])
            rows.append(dict(item,proposals=len(choices),**pred))
    if i+1!=job['frames'] or len(rows)!=len(baseline) or len(rows)!=job['rows']:
        raise ValueError('Incomplete scene')
    no = job['floor']
    table(dst/f'decisions{no}.csv',rows,list(rows[0]))
    table(dst/f'proposals{no}.csv',details,list(details[0]))
    return dict(rows=len(rows),accepted={k:sum(r[k]>=0 for r in rows) for k in ('L8','L11-D',*GROUPS)})


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode',choices=['full'],required=True)
    parser.add_argument('--split',choices=['validation'],required=True)
    parser.parse_args()
    root = Path.cwd().parent
    dst = root/('pass2' if (root/'pass1').exists() else 'pass1')
    dst.mkdir()
    cfg = json.loads(Path('config.json').read_text(encoding='utf8'))
    floors = {str(j['floor']):replay(j,dst) for j in cfg['jobs']}
    result = dict(floors=floors,observations=sum(v['rows'] for v in floors.values()),
                  products={p.name:checksum(p) for p in sorted(dst.iterdir())},status='development_only')
    write_json(dst/'summary.json',result)
    print(json.dumps(result,allow_nan=False))
