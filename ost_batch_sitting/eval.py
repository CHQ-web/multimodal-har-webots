"""Recompute candidate tracks and masks from immutable per-frame evidence."""
from pathlib import Path
import argparse,json
import numpy as np
from real_data import checksum,write_json,table
from screen import tracks,windows

def read(path):
    return json.loads(path.read_text(encoding='utf8'))

def evaluate(job,dst):
    code=job['code']
    files={k:Path(item['path']) for k,item in job['files'].items()}
    for k,p in files.items():
        if checksum(p)!=job['files'][k]['sha']: raise ValueError('Input changed: '+str(p))
    meta,coverage,pose=map(read,[files['export.json'],files['coverage.json'],files['pose.json']])
    if not (meta['code']==pose['code']==code and meta['sequence']==job['name']): raise ValueError(code)
    for name,h in [('poses.npy',pose['poses']),('coverage.json',pose['coverage']),('projection.npz',coverage['projection']),
                   ('export.json',coverage['export']),('download.json',meta['hashes']['download.json'])]:
        if job['files'][name]['sha']!=h: raise ValueError(name)
    a=np.load(files['poses.npy'],allow_pickle=False)
    with np.load(files['projection.npz'],allow_pickle=False) as z:
        selected=z['selected']
        t,scan,ref,age,beams=[z[k] for k in ['t','scan','reference','age_ns','beams']]
        target=beams[:,0].astype(int)
        if not (len(t)==meta['frames'] and len(selected)==pose['frames'] and len(a)==pose['detections']
                and np.all(np.diff(t)>0) and np.isin(target,selected).all() and np.isin(a[:,0],selected).all()
                and np.isfinite(a).all() and np.isfinite(beams).all() and ref[target].all()
                and (age[target]>=18_750_000).all() and (age[target]<=50_000_000).all()):
            raise ValueError('Coverage, timing or pose mismatch')
        seqs=tracks(a,z,code)
    rows=[r for v in seqs.values() for r in v]
    clips=[w for seq in seqs.values() for w in windows(seq)]
    fields='code track frame ns row scan reference age_ms visible min_leg height angle hip_drop overlap loose sitting clear in_box nearest_shank_px gate_px hits beams echo strict reason'.split()
    table(dst/(code+'_poses.csv'),rows,fields)
    table(dst/(code+'_windows.csv'),clips,'code track first last unique support scans frames'.split())
    cases=[]
    for k,v in seqs.items():
        if not any(r['loose'] or r['sitting'] for r in v): continue
        p=max(v,key=lambda r:(r['strict'],r['sitting'],r['loose'],r['clear'],r['echo'],r['hits'],-r['hip_drop']))
        cases.append(dict(code=code,track=k,first=v[0]['frame'],last=v[-1]['frame'],example=p['frame'],row=p['row'],
                  **{key:sum(r[key] for r in v) for key in ['loose','sitting','echo','strict']}))
    table(dst/(code+'_review.csv'),cases,'code track first last example row loose sitting echo strict'.split())
    return dict(code=code,sequence=job['name'],camera_info=int(coverage['camera_info']),scans=meta['scans'],
        exact=meta['counts']['unique'],**coverage['counts'],pose_rows=len(rows),review_tracks=len(cases),
        **{key:sum(r[key] for r in rows) for key in ['clear','sitting','echo','strict']},
        clear_sitting=sum(r['clear']*r['sitting'] for r in rows),strict_windows=len(clips))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--mode',choices=['full'],required=True)
    parser.add_argument('--split',choices=['validation'],required=True)
    parser.parse_args()
    root=Path.cwd().parent
    dst=root/('pass2' if (root/'pass1').exists() else 'pass1')
    dst.mkdir()
    cfg=read(Path('config.json'))
    results=[evaluate(job,dst) for job in cfg['jobs']]
    table(dst/'coverage.csv',results,list(results[0]))
    summary=dict(observations=sum(r['pose_rows'] for r in results),strict=sum(r['strict'] for r in results),
                 windows=sum(r['strict_windows'] for r in results),status='reference_guided_screening_only',
                 products={p.name:checksum(p) for p in sorted(dst.iterdir())})
    write_json(dst/'summary.json',summary)
    print(json.dumps(summary,allow_nan=False))
