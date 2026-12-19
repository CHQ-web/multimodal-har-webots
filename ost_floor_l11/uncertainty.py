"""Causal lower-limb uncertainty experiments for the frozen L10-D replay."""
import numpy as np

SIZES={k:10 for k in ('L11-A','L11-B','L11-C','L11-D')}


class LegHistory:
    """Two actual observations per joint. Predictions are never written to history."""
    def __init__(self):
        self.state={}

    def update(self,p,t):
        tid=p['track_id']
        box=np.asarray(p['box'],float)
        origin=(box[:2]+box[2:])/2
        h=box[3]-box[1]
        if h<=0:
            raise ValueError('Bad track height')
        times,center,scale,cache=self.state.get(tid,(None,origin,h,{}))
        if times is not None:
            if times>=t:
                raise ValueError('Non-increasing track time')
            if (t-times>250_000_000 or max(h/scale,scale/h)>1.5 or
                    np.linalg.norm(origin-center)>.5*min(h,scale)):
                cache={}
        filled=dict(p,keypoints=np.array(p['keypoints'],float),mask=list(p['mask']),scores=list(p['scores']))
        ages=np.zeros(4)
        for k in range(13,17):
            prior=[q for q in cache.get(k,[]) if t-q[0]<=250_000_000]
            if p['mask'][k]:
                prior.append((t,(filled['keypoints'][k]-origin)/h,float(p['scores'][k])))
            elif prior:
                ts,pos,c=prior[-1]
                age=(t-ts)/1e9
                delta=np.zeros(2)
                if len(prior)==2:
                    last,old,_=prior[0]
                    delta=(pos-old)*min(1.,(t-ts)/(ts-last))
                    delta*=min(1.,.04/max(1e-9,np.linalg.norm(delta)))
                xy=origin+h*(pos+delta)
                reliability=min(1.,c)*np.exp(-age/.20)
                if (reliability>=.20 and (xy>=box[:2]-.05*h).all() and (xy<=box[2:]+.05*h).all()):
                    filled['keypoints'][k]=xy
                    filled['scores'][k]=float(reliability)
                    filled['mask'][k]=1
                    ages[k-13]=age
            cache[k]=prior[-2:]
        self.state[tid]=(t,origin,h,cache)
        return filled,ages


def guide(legs,p,inside,group):
    """Distinct confidence-dependent gate, Gaussian kernel, history and joint model."""
    h=p['box'][3]-p['box'][1]
    best=np.full(len(inside),-1.)
    for k,ds,da,hard in legs:
        c=float(np.clip(min(p['scores'][k],p['scores'][k+2]),0.,1.))
        d=ds/(.08*h+3)
        a=da/(.14*h+5)
        scale=1.+.75*(1.-c)
        if group=='L11-A':
            value=np.where((d<=scale)&(a<=scale),c*np.exp(-.5*(d*d+a*a)),-1.)
        elif group=='L11-B':
            value=c*np.exp(-.5*(d*d+a*a))
        elif group=='L11-C':
            value=hard
        elif group=='L11-D':
            value=(c/scale)*np.exp(-.5*(d*d+a*a)/(scale*scale))
        else:
            raise ValueError('Bad group')
        best=np.maximum(best,value)
    return np.where(inside,best,-1.)


def persistence_at_points(bg,j,points):
    # One vote per historical scan per current beam instead of a single parent-wide vote.
    mass=np.zeros(len(points))
    if not bg.ok[j]:
        return mass+.5
    world=points@bg.rot[j].T+bg.offset[j]
    for lag in (500_000_000,1_500_000_000,3_000_000_000):
        target=bg.st[j]-lag
        h=bg.st.searchsorted(target,side='right')-1
        if h<0 or not bg.ok[h] or bg.sa[h]>bg.sa[j] or target-bg.st[h]>50_000_000 or not bg.valid[h].any():
            mass+=.5
        else:
            mass+=bg.tree(h).query(world)[0]<=.06
    return mass/3


def evaluate(r,p,filled,history,geom,shift,dt,project,height,leg_metrics,accumulate,select):
    bg=history.bg
    j,a,b=[int(r[k]) for k in ('scan','start_beam','end_beam')]
    beams=np.arange(a,b+1)
    points=bg.xy(j,beams)
    age=(int(r['rgb_ns'])-int(bg.st[j])-np.rint(beams*dt*1e9))/1e6
    valid_time=(age>=0)&(age<=50)
    pack=history.collect(j,beams,True)
    xy=pack[0].reshape(-1,2)
    xyz=np.column_stack([xy,np.zeros(len(xy))])
    uv=project(xyz,*geom.params)+[0,shift]
    foot=project(xyz-[0,0,height],*geom.params)+[0,shift]
    x,y,X,Y=p['box']
    inside=((uv>=[x,y])&(uv<=[X,Y])).all(axis=1)
    observed=leg_metrics(uv,foot,p)
    recovered=leg_metrics(uv,foot,filled)
    parent=float(r['persistence'])
    local=persistence_at_points(bg,j,points)
    prior=.30*float(r['L5_score'])+.15*min(1.,float(r['margin'])/.35)
    result={}
    logs=[]
    legs=[]
    guided=[]
    # Recompute L10-D from the same scans and check against frozen output on every parent.
    for group in ('L10-D',*SIZES):
        use_history=group in ('L11-C','L11-D')
        guidance=guide(recovered if use_history else observed,filled if use_history else p,inside,
                       'L11-C' if group=='L10-D' else group).reshape(-1,10)
        count,support,center=accumulate(*pack,10,guidance)
        leg=guidance[:,0]
        persist=.5*(parent+local) if group=='L11-D' else parent
        score=prior+.10*(1-persist)-.25*persist+.30*np.maximum(0,leg)+.15*support
        action,idx=select(points,leg,valid_time,count,10,score)
        record=dict(action=action,beam='',weight=0.,count=0)
        if idx is not None:
            record.update(beam=int(beams[idx]),weight=float(score[idx]),count=int(count[idx]),
                          x=float(points[idx,0]),y=float(points[idx,1]),dist=float(bg.raw[j,beams[idx]]),
                          mean_x=float(center[idx,0]),mean_y=float(center[idx,1]),age=float(age[idx]))
        if group=='L10-D':
            if (r[group]!=action or r[group+'_beam']!=str(record['beam']) or
                    not np.isclose(float(r[group+'_weight']),record['weight'],rtol=0,atol=1e-10)):
                raise ValueError('L10-D reproduction failed')
            continue
        result[group]=record
        logs.append(np.column_stack([count,support,score]))
        legs.append(leg)
        guided.append(np.where(guidance>0,pack[1],-1))
    diagnostics=dict(beam=beams,leg=np.stack(legs,axis=1),time_ok=valid_time,aligned=pack[1],
                     guided=np.stack(guided,axis=1),metrics=np.stack(logs,axis=1),point_static=local)
    return result,diagnostics
