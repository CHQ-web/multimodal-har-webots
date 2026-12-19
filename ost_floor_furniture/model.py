"""Label-free L5 post-filters. Lagged scans use past odometry in a single scene."""
import math
from functools import lru_cache
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

LAGS = (0.5, 1.5, 3.0)


class Background:
    def __init__(self, raw, valid, stamps, arrival, cs, transform, times, values):
        if (not np.all(np.diff(times)>0) or not np.all(np.diff(stamps)>0)
                or not np.all(np.isfinite(values[:,:7]))):
            raise ValueError("Invalid clocks or odometry")
        # Use pose at or before scan start. Never extrapolate stale poses.
        ii = times.searchsorted(stamps, side="right")-1
        self.ok = (ii>=0) & (stamps-times[ii]<=50_000_000)
        world = Rotation.from_quat(values[ii,3:7]).as_matrix()
        self.rot = (world@transform[:3,:3])[:,:2,:2]
        self.offset = values[ii,:2] + world[:,:2,:]@transform[:3,3]
        self.raw, self.valid, self.cs = raw, valid, cs
        self.st, self.sa = stamps, arrival
        self.tree = lru_cache(maxsize=64)(self._tree)

    def xy(self, j, idx):
        return self.cs[idx]*self.raw[j,idx,None]

    def _tree(self, j):
        idx = np.flatnonzero(self.valid[j])
        return cKDTree(self.xy(j,idx)@self.rot[j].T+self.offset[j])

    def votes(self, j, points):
        hits = seen = 0
        if self.ok[j]:
            world = points@self.rot[j].T+self.offset[j]
            for lag in LAGS:
                target = self.st[j]-round(lag*1e9)
                h = self.st.searchsorted(target,side="right")-1
                if (h<0 or not self.ok[h] or self.sa[h]>self.sa[j] or
                        target-self.st[h]>50_000_000 or not self.valid[h].any()):
                    continue
                distances = self.tree(h).query(world)[0]
                hits += int(np.mean(distances<=.06)>=.60)
                seen += 1
        return hits,seen


def decide(r,p,width,hits,seen):
    # L6 and L7 are independent branches off L5. L8 fuses soft evidence.
    if not 0<=hits<=seen<=len(LAGS):
        raise ValueError("Impossible history")
    static = hits>=2
    h = p["box"][3]-p["box"][1]
    span_ok = .055<=width<=.24
    pair = bool(r["side"])
    geo = conf = 0.
    if pair:
        k = {"left":13,"right":14}[r["side"]]
        if not (p["mask"][k] and p["mask"][k+2]):
            raise ValueError("Inconsistent joint mask")
        ds = float(r["shank_px"])/(.08*h+3)
        da = float(r["floor_ankle_px"])/(.14*h+5)
        conf = min(1.,float(min(p["scores"][k],p["scores"][k+2])))
        geo = math.exp(-.5*(ds**2+da**2))
    l7 = ("missing_pair" if not pair else "width" if not span_ok else
          "projection" if max(ds,da)>1 else "accept")
    # Unknown lags carry half evidence. The score is not a calibrated probability.
    persistence = (hits+.5*(len(LAGS)-seen))/len(LAGS)
    shape = math.exp(-.5*((width-.135)/.085)**2)
    margin = min(1.,float(r["margin"])/.35)
    score = (.30*float(r["L5_score"])+.15*margin+.30*geo*conf+
             .15*shape+.10*(1-persistence)-.25*persistence)
    l8 = "missing_pair" if not pair else "low_reliability" if score<.55 else "accept"
    weight = score if l8=="accept" else 0.
    return dict(L6="persistent" if static else "accept", L7=l7, L8=l8,
                span_m=width, static_hits=hits, history=seen, persistence=persistence,
                leg_conf=conf, geometry=geo, shape=shape, reliability=score, weight=weight)
