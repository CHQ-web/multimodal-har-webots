"""L9. Segment a frozen parent without category, identity, or future information."""
import numpy as np
from scipy.signal import find_peaks


def partition(ranges, step):
    """Return all non-overlapping half-open runs. Keep short fragments for auditing."""
    z=np.asarray(ranges,float)
    if z.ndim!=1 or not len(z) or not np.isfinite(z).all() or np.any(z<=0):
        raise ValueError("Bad range vector")
    cuts=np.flatnonzero(np.abs(np.diff(z))>np.maximum(.055,2.5*step*np.minimum(z[:-1],z[1:])))+1
    runs=[]
    edges=[0,*cuts,len(z)]
    for a,b in zip(edges,edges[1:]):
        # A more distant notch between two closer surfaces. No arbitrary slicing by length.
        peaks=find_peaks(z[a:b],prominence=.035,distance=4)[0]
        cuts2=[int(a),*(int(a+i) for i in peaks if 3<=i<=b-a-3),int(b)]
        runs.extend(zip(cuts2,cuts2[1:]))
    return runs


def leg_metrics(uv,foot,p):
    xy=np.asarray(p['keypoints'])
    h=p['box'][3]-p['box'][1]
    options=[]
    for k in (13,14):
        if not (p['mask'][k] and p['mask'][k+2]):
            continue
        ankle=xy[k+2]
        vec=xy[k]-ankle
        along=np.clip((uv-ankle)@vec/max(vec@vec,1e-9),0.,1.)
        ds=np.linalg.norm(uv-ankle-along[:,None]*vec,axis=1)
        da=np.linalg.norm(foot-ankle,axis=1)
        conf=min(1.,p['scores'][k],p['scores'][k+2])
        d,a=ds/(.08*h+3),da/(.14*h+5)
        options.append((k,ds,da,np.where((d<=1)&(a<=1),conf*np.exp(-.5*(d*d+a*a)),-1.)))
    return options


def choose(parts):
    valid=sorted((x for x in parts if x['state']=='viable'),key=lambda x:(-x['score'],x['beam']))
    if not valid:
        return 'no_child',None
    if valid[0]['score']<.55:
        return 'low_score',None
    if len(valid)>1 and valid[0]['score']-valid[1]['score']<.04:
        return 'ambiguous',None
    return 'accept',valid[0]


def refine(r,p,bg,g,shift,step,dt,gate,project,height):
    j,a,b,k=map(int,[r['scan'],r['start_beam'],r['end_beam'],r['beam']])
    z=bg.raw[j,a:b+1]
    points=bg.xy(j,slice(a,b+1))
    parts=partition(z,step)
    if len(parts)==1:
        if float(r['span_m'])>.24:
            return 'unsplit_wide',None,[]
        if r['L8']!='accept':
            return 'unchanged_reject',None,[]
        return 'accept',dict(beam=k,start=a,end=b,score=float(r['weight'])),[]
    xyz=np.column_stack([points,np.zeros(len(points))])
    uv=project(xyz,*g.params)+[0,shift]
    foot=project(xyz-[0,0,height],*g.params)+[0,shift]
    x,y,X,Y=p['box']
    options=leg_metrics(uv,foot,p)
    ages=(int(r['rgb_ns'])-int(bg.st[j])-np.rint(np.arange(a,b+1)*dt*1e9))/1e6
    inside=((uv>=[x,y])&(uv<=[X,Y])).all(axis=1)&(ages>=0)&(ages<=50)
    records=[]
    for l,h in parts:
        width=float(np.linalg.norm(points[h-1]-points[l]))
        c=dict(start=a+l,end=a+h-1,span=width,state='too_short')
        records.append(c)
        if h-l<3:
            continue
        if not .035<=width<=.24:
            c.update(state='width')
            continue
        if not options:
            c.update(state='no_leg')
            continue
        # Select an actual return. Penalize unstable endpoints within each fragment.
        center=(h+l-1)/2
        central=1.-.25*np.abs((np.arange(l,h)-center)/((h-l-1)/2))
        merit=np.array([e[3][l:h]*central for e in options])
        merit[:,~inside[l:h]]=-1.
        row,col=np.unravel_index(np.argmax(merit),merit.shape)
        if merit[row,col]<=0:
            c.update(state='projection')
            continue
        t=l+col
        knee,ds,da,_=options[row]
        side='left' if knee==13 else 'right'
        evidence=dict(side=side,shank_px=ds[t],floor_ankle_px=da[t],
                      L5_score=r['L5_score'],margin=r['margin'])
        hits,seen=bg.votes(j,points[l:h])
        result=gate(evidence,p,width,hits,seen)
        c.update(beam=int(a+t),score=float(result['reliability']),state='viable',side=side,
                 shank_px=float(ds[t]),floor_ankle_px=float(da[t]),age_ms=float(ages[t]),
                 static_hits=hits,history=seen)
    action,best=choose(records)
    return action,best,records
