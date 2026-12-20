"""Evaluate detector-free SERC L14 associations on frozen rows. No HAR fitting."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from real_data import checksum,table,write_json
from semantic2d_calibration import pair_scans,read
from geometry import Geometry
from screen import measurements
from fusion import GROUPS,setup,infer,fit_offset,nearest_pairs

def rows(path):
    with path.open(encoding='utf-8-sig') as f: return list(csv.DictReader(f))

def run(files,out,zero_dx):
    paths={k:Path(v['path']) for k,v in files.items()}
    for k,p in paths.items():
        if checksum(p)!=files[k]['sha']: raise ValueError(k)
    base=rows(paths['candidates'])
    if len(base)!=86 or len({r['row'] for r in base})!=86 or min(int(r['frame']) for r in base)<=540:
        raise ValueError('eligibility')
    meta=read(paths['meta'])
    shift=read(paths['coverage'])['shift']
    g=Geometry(read(paths['cal']))
    poses=np.load(paths['poses'])
    with np.load(paths['data']) as z:
        raw=z['raw']
        images=z['images']
        st,sa=z['scan_t'].T
    t,a=images.T[:2]
    duration=round(meta['scan']['time_increment']*1080*1e9)
    j0=pair_scans(t,a,st,sa,duration)
    estimate,curve=fit_offset(g,raw,j0,images,paths['rgb'],shift)
    dx=0 if zero_dx else estimate
    table(out/'calibration.csv',curve,list(curve[0]))
    with np.load(paths['odom']) as od:
        bg,hist,at=setup(meta,od,raw,st,sa,g)
    outputs=[]
    pairs=[]
    detail=[]
    for ref in base:
        i,j,f,tr=[int(ref[k]) for k in ['row','scan','frame','track']]
        if j0[f]!=j or j<9 or st[j]+duration>t[f] or sa[j]>a[f]: raise ValueError('future scan')
        people={k:measurements(poses[k]) for k in np.flatnonzero(poses[:,0]==f)}
        people={k:v for k,v in people.items() if v}
        rec,valid,move,log=infer(g,shift,dx,bg,hist,at,j,t[f],a[f],people,i)
        if not valid: raise ValueError('missing odometry')
        key=dict(row=i,frame=f,track=tr,scan=j)
        pairs.extend(dict(**key,**p) for p in rec)
        if f==1960: detail=log
        outputs.append((key,rec,move))
    # Freeze decisions before looking at any semantic references.
    table(out/'pair_scores.csv',pairs,list(pairs[0]))
    table(out/'beams1960.csv',detail,list(detail[0]))
    anchor,rec1960,_=next(o for o in outputs if o[0]['frame']==1960)
    near=list(nearest_pairs(bg,anchor['scan'],[p['beam'] for p in rec1960]))
    with np.load(paths['data']) as z:
        labels,index=z['labels'],z['index']
    decisions=[]
    for (key,rec,move),ref in zip(outputs,base,strict=True):
        f,j=key['frame'],key['scan']
        if any(p['L14-A'] for p in rec)!=bool(int(ref['pair'])): raise ValueError(('A mismatch',f))
        for group in GROUPS:
            ids=[p['beam'] for p in rec if p[group]]
            person=any((labels[j,k:k+2]==4).all() for k in ids)
            state=('rejected' if not ids else 'unknown' if index[j]<0 else 'person' if person else 'nonperson')
            if group==GROUPS[0] and person!=bool(int(ref['person'])): raise ValueError('reference mismatch')
            decisions.append(dict(**key,group=group,accepted=int(bool(ids)),state=state,
                     pairs=len(ids),start_beams=' '.join(map(str,ids)),motion_mm=round(move*1000,3),
                     known=int(index[j]>=0)))
    table(out/'decisions.csv',decisions,list(decisions[0]))
    summary=[]
    for group in GROUPS:
        seq=[p for p in decisions if p['group']==group]
        summary.append(dict(group=group,rows=len(seq),known=sum(p['known'] for p in seq),
                        accepted=sum(p['accepted'] for p in seq),
                        **{k:sum(p['state']==k for p in seq) for k in ['person','nonperson','unknown','rejected']},
                        frame1960=next(p['state'] for p in seq if p['frame']==1960)))
    table(out/'groups.csv',summary,list(summary[0]))
    windows=[]
    for clip in rows(paths['windows']):
        for group in GROUPS:
            byframe={p['frame']:p for p in decisions if p['group']==group and p['track']==int(clip['track'])}
            obs=[byframe[int(f)] for f in clip['frame_indices'].split()]
            windows.append(dict(group=group,first=clip['first'],last=clip['last'],accepted=sum(p['accepted'] for p in obs),
                      unique_accepted=len({p['scan'] for p in obs if p['accepted']}),person=sum(p['state']=='person' for p in obs)))
    table(out/'windows.csv',windows,list(windows[0]))
    # Offline only. Never replace main labels or a decision with the nearest scan.
    j=int(next(p['scan'] for p in decisions if p['frame']==1960))
    evidence=[]
    for h in range(j-9,j+2):
        evidence.append(dict(scan=h,start_ms=round((st[h]-t[1960])/1e6,4),
                            end_ms=round((st[h]+duration-t[1960])/1e6,4),online=int(h<=j),
                            range366=float(raw[h,366]),range367=float(raw[h,367]),
                            class366=int(labels[h,366]),class367=int(labels[h,367])))
    table(out/'scan1960.csv',evidence,list(evidence[0]))
    aligned=[]
    for k,l,m in near:
        flags=next(p for p in rec1960 if p['beam']==k)
        aligned.append(dict(current_start=k,neighbor_start=l,max_delta_mm=round(m*1000,3),
                neighbor_first=int(labels[j+1,l]),neighbor_second=int(labels[j+1,l+1]),
                **{g:flags[g] for g in GROUPS}))
    table(out/'neighbor1960.csv',aligned,list(aligned[0]))
    return dict(observations=len(outputs),decisions=len(decisions),dx=dx,groups=summary,
                calibration=[p for p in curve if p['dx'] in (0,dx)])

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--mode',choices=['full'],required=True)
    a.add_argument('--split',choices=['validation'],required=True)
    a.parse_args()
    root=Path.cwd().parent
    out=root/('pass2' if (root/'pass1').exists() else 'pass1')
    out.mkdir()
    cfg=read(Path('config.json'))
    result=run(cfg['files'],out,cfg['zero_dx'])
    result['products']={p.name:checksum(p) for p in sorted(out.iterdir())}
    write_json(out/'summary.json',result)
    print(json.dumps(result,allow_nan=False))
