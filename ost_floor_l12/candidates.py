"""Shared proposals and nested L12 association. No semantic labels or action inputs."""
import numpy as np
from scipy.optimize import linear_sum_assignment

GROUPS = ('L12-A','L12-B','L12-C','L12-D')
THRESHOLD = .55


def shortlist(spans, geo):
    """Keep three disjoint scan segments. A segment may have any valid beam in the box."""
    best = []
    for a,b in spans:
        pos = np.flatnonzero((geo[a:b+1] >= 0)) + a
        if len(pos):
            best.append((float(geo[pos].max()),int(a),int(b),pos))
    return sorted(best,key=lambda item:(-item[0],item[1]))[:3]


def choose(rows, key):
    """Maximum total surplus over abstention. At most one owner per cluster."""
    ids = sorted({q['start'] for opts in rows for q in opts})
    out = [None]*len(rows)
    if not ids:
        return out
    cost = np.full((len(rows),len(ids)+len(rows)),1e3)
    cost[:,len(ids):] = 0.
    lookup = {}
    for i,opts in enumerate(rows):
        for q in opts:
            j = ids.index(q['start'])
            if q[key]>=THRESHOLD:
                cost[i,j] = THRESHOLD-q[key]-1e-10
                lookup[i,j] = q
    for i,j in zip(*linear_sum_assignment(cost)):
        out[i] = lookup.get((i,j))
    return out


class TrackMemory:
    """Recent B proposals in odometry coordinates, rather than the last accepted beam alone."""
    def __init__(self):
        self.rows = {}

    def prior(self,p,t):
        tid = p['track_id']
        box = np.array(p['box'])
        h = box[3]-box[1]
        xy = (box[:2]+box[2:])/2
        last,old,scale,history = self.rows.get(tid,(None,xy,h,[]))
        if last is not None:
            if t<=last:
                raise ValueError('Invalid track clock')
            if max(scale/h,h/scale)>1.5 or np.linalg.norm(xy-old)>.5*min(h,scale):
                history = []
        history = [e for e in history if 0<t-e[0]<=250_000_000]
        self.rows[tid] = t,xy,h,history
        return history


def temporal(world,t,history):
    evidence = np.zeros(len(world))
    mass = 0.
    for time,locations,weights in history:
        age = (t-time)*1e-9
        if not 0<age<=.25:
            raise ValueError('History outside the causal interval')
        dist2 = np.sum((world[:,None]-locations[None])**2,axis=2)
        w = np.exp(-age/.12)
        evidence += w*np.max(weights*np.exp(-.5*dist2/(.09+.8*age)**2),axis=1)
        mass += w
    return evidence/mass if mass else None


def gate(q, rivals):
    """Only veto or reweight C. A rejected observation goes to visual fallback."""
    gap = q['C']-max([r['C'] for r in rivals]+[0.])
    reliability = .60*q['C']+.20*q['leg']+.20*(1-q['static'])
    if q['leg']<.20:
        reason = 'weak_leg'
    elif gap<.04:
        reason = 'ambiguous'
    elif reliability<THRESHOLD:
        reason = 'low_reliability'
    else:
        reason = 'accept'
    return reason, float(reliability), float(gap)


def proposals(p,t,history,spans,uv,foot,valid,world,static,legs):
    x,y,X,Y = p['box']
    h = Y-y
    if h<32 or Y>=358 or not len(spans):
        return []
    inside = valid & (uv[:,0]>=x)&(uv[:,0]<=X)&(uv[:,1]>=y)&(uv[:,1]<=Y)
    dx = (foot[:,0]-(x+X)*.5)/(.5*(X-x)+5)
    dy = (foot[:,1]-Y)/(.12*h+7)
    geo = np.where(inside & (np.abs(dx)<=1)&(np.abs(dy)<=1),
                   1-.55*np.abs(dx)-.45*np.abs(dy),-1.)
    leg = np.zeros(len(uv))
    for k,ds,da,_ in legs:
        conf = min(1.,p['scores'][k],p['scores'][k+2])
        leg = np.fmax(leg,conf*np.exp(-.5*((ds/(.08*h+3))**2+(da/(.14*h+5))**2)))
    result = []
    for rank,(a,left,right,idx) in enumerate(shortlist(spans,geo),1):
        b = .45*geo[idx]+.55*leg[idx]
        support = temporal(world[idx],t,history) if world is not None else None
        c = b if support is None else .75*b+.25*support
        ia,ib,ic = idx[np.argmax(geo[idx])],idx[np.argmax(b)],idx[np.argmax(c)]
        result.append(dict(start=left,end=right,rank=rank,A=a,B=float(b.max()),C=float(c.max()),
                           A_beam=int(ia),B_beam=int(ib),C_beam=int(ic),leg=float(leg[ic]),
                           static=float(static[ic]),history=len(history) if support is not None else 0,
                           support=float(support[np.argmax(c)]) if support is not None else -1.))
    if world is not None and result:
        history.append((t,world[[q['B_beam'] for q in result]].copy(),np.array([q['B'] for q in result])))
    return result


def associate(candidates):
    matches = {key:choose(candidates,key) for key in 'ABC'}
    for i,opts in enumerate(candidates):
        row = {}
        for key in 'ABC':
            q = matches[key][i]
            g = 'L12-'+key
            row[g] = int(q[key+'_beam']) if q else -1
            row[g+'_score'] = q[key] if q else 0.
            row[g+'_rank'] = q['rank'] if q else 0
        q = matches['C'][i]
        if q:
            alternative = [a for a in opts if a is not q]
            alternative += [a for j,other in enumerate(candidates) if j!=i for a in other if a['start']==q['start']]
            reason,weight,gap = gate(q,alternative)
        else:
            reason,weight,gap = 'C_reject',0.,0.
        take = reason=='accept'
        row.update({'L12-D':row['L12-C'] if take else -1,'L12-D_score':weight if take else 0.,
                    'L12-D_rank':row['L12-C_rank'] if take else 0,'reason':reason,
                    'reliability':weight,'margin':gap})
        yield row
