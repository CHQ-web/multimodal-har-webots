"""Static vertical residual correction, scan timing and one-to-one cluster proposals."""
import numpy as np
from scipy.optimize import linear_sum_assignment

from semantic2d_calibration import project, lens_table, pair_scans

HEIGHT = .3475


def shift(names, residual):
    # One vote per landmark, no horizontal refitting.
    return -float(np.median([np.median(residual[names==k]) for k in np.unique(names)]))


def calibrate(frames,names,delta):
    correction = np.empty(len(names))
    for i,(f,name) in enumerate(zip(frames,names)):
        use = (frames!=f)&(names!=name)
        if not use.any():
            raise ValueError("No independent fit points")
        correction[i] = shift(names[use],delta[use,1])
    return correction,shift(names,delta[:,1])


def timings(t,received,st,arr,duration):
    latest = pair_scans(t,received,st,arr,duration)
    mid = st+duration//2
    j = np.searchsorted(mid,t).clip(1,len(st)-1)
    j -= abs(t-mid[j-1])<=abs(t-mid[j])
    j[abs(t-mid[j])>25_000_000] = -1
    late = np.searchsorted(st+duration,t-500_000_000,side="right")-1
    late[(late<0)|(t-st[late.clip(min=0)]>550_000_000)] = -1
    return latest,j,late


class Geometry:
    def __init__(self,meta):
        g = meta["scan"]
        theta = g["angle_min"]+np.arange(g["beams"])*g["angle_increment"]
        self.cs = np.column_stack([np.cos(theta),np.sin(theta)])
        alt = meta["exploratory_model"]
        self.params = (np.array(alt["T_camera_from_laser"]),np.array(meta["raw_intrinsics"]["K"]).reshape(3,3),
                       lens_table([0,0,*alt["inverse_radial_coeffs"]]))

    def clusters(self,r,valid):
        # Never bridge an invalid beam. Separate surfaces at a range discontinuity.
        ok = valid & (r>=.5) & (r<=12)
        edge = ok[1:] & ok[:-1] & (np.abs(np.diff(r))<.14)
        starts = np.flatnonzero(ok & ~np.r_[False,edge])
        ends = np.flatnonzero(ok & ~np.r_[edge,False])
        width = np.linalg.norm(self.cs[starts]*r[starts,None]-self.cs[ends]*r[ends,None],axis=1)
        use = (ends-starts>=2)&(width>=.035)&(width<=.50)
        a,b = starts[use],ends[use]
        k = (a+b)//2
        xy = self.cs[k]*r[k,None]
        xyz = np.column_stack([xy,np.zeros(len(k))])
        spot = project(xyz,*self.params)
        foot = project(xyz-[0,0,HEIGHT],*self.params)
        keep = np.isfinite(spot).all(1)&np.isfinite(foot).all(1)&(spot[:,0]>=0)&(spot[:,0]<640)
        return np.column_stack((a,b,k,r[k],xy,spot,foot))[keep]


def match(boxes,clusters,dy=0,dx=0):
    """Columns left,right,mid,range,x,y,u,v,floor_u,floor_v. Track IDs never enter the cost."""
    n,k = len(boxes),len(clusters)
    result = [("no_candidate",None,None,None)]*n
    if not k or not n:
        return result
    x,y,X,Y = boxes.T[:,:,None]
    w,h = X-x,Y-y
    u,v,fu,fv = clusters[:,6:].T
    u,v,fu,fv = u+dx,v+dy,fu+dx,fv+dy
    du = abs(fu-(x+X)/2)/(.5*w+5)
    dv = abs(fv-Y)/(.12*h+7)
    valid = (u>=x)&(u<=X)&(v>=y)&(v<=Y)&(du<=1)&(dv<=1)&(Y<358)&(h>=32)
    cost = np.where(valid,.55*du+.45*dv,1e4)
    # Per-row dummy option permits abstention.
    rows,cols = linear_sum_assignment(np.column_stack([cost,np.full((n,n),.85)]))
    for i,j in zip(rows,cols):
        if h[i,0]<32 or Y[i,0]>=358:
            result[i] = ("small_or_cut",None,None,None)
        elif j>=k:
            if valid[i].any():
                result[i] = ("conflict_or_cost",None,None,None)
        else:
            d = cost[i,j]
            alt = min(np.min(np.delete(cost[i],j),initial=.85),np.min(np.delete(cost[:,j],i),initial=.85))
            gap = float(alt-d)
            result[i] = ("accepted" if gap>=.10 else "ambiguous",int(j),float(d),gap)
    return result
