"""Causal R0-R5 interventions on frozen three-class fusion. No labels or future flags."""
import numpy as np
from scipy.special import expit
from rise_features import score
from semantic_three_way import stack_inputs

ARMS = ("R0","R1","R2","R3","R4","R5")
MEMORY = ("R3","R5")
RADAR = ("R4","R5")
KEYS = ["valid","conf","ankles","knees","crop","delta_valid","delta_conf","recent_min"]


def risk_sequence(x,frame,ns,crop,accepted,heads,remember=True):
    """One ordered track. A repeated camera frame never updates the memory twice."""
    current = np.ones(len(x))
    risk = np.ones(len(x))
    out = x.copy()
    adjusted = np.zeros(len(x),int)
    confident = np.full(17,-10**12,dtype=np.int64)
    last = np.zeros((17,2))
    alert_until = -1
    prev = None
    history = []
    for i,(a,f,stamp) in enumerate(zip(x,frame,ns)):
        if not accepted[i]:
            prev = None
            continue
        if prev is not None and frame[prev]==f:
            current[i],risk[i],out[i] = current[prev],risk[prev],out[prev]
            continue
        if prev is None or f!=frame[prev]+1 or not 0<stamp-ns[prev]<=110000000:
            history.clear()
            confident.fill(-10**12)
            alert_until = -1
        sc = a[:,2].astype(float)
        n,q = a[:,3].sum(),sc.mean()
        current[i] = 1-np.clip(q,0,1)
        history.append((n,q))
        history = history[-4:]
        before = history[max(0,len(history)-2)]
        feat = np.array([n,q,sc[15:].mean(),sc[13:15].mean(),crop[i],
                         n-before[0],q-before[1],min(r[0] for r in history)])
        if n>=6:
            margins = []
            for h in heads:
                v = feat.copy()
                if crop[i]<0:  # SAFER has no recorded crop flag. Neutral in standardized space.
                    v[4] = h["head"]["mu"][4]
                margins.append(score(v[None],h["head"])[0]-h["threshold"])
            risk[i] = expit(np.mean(margins))
        if remember:
            # Use only an alarm from a previous valid frame. K3 handles invisible joints.
            if stamp<=alert_until:
                age = (stamp-confident)/1e9
                ix = (a[:,3]>.5)&(sc<.6)&(age>0)&(age<=.20)
                weight = .5*np.exp(-age[ix]/.12)
                out[i,ix,:2] += weight[:,None]*(last[ix]-a[ix,:2])
                adjusted[i] = ix.sum()
            good = (a[:,3]>.5)&(sc>=.6)
            last[good],confident[good] = a[good,:2],stamp
            if n>=6 and risk[i]>.5:
                alert_until = int(stamp)+200000000
        prev = i
    return current,risk,out,adjusted


def fuse(arm,base,post,cam,baseline,coef,current,risk,q1,q2,*,audit=None):
    if arm not in ARMS:
        raise ValueError(arm)
    r = np.zeros_like(risk) if arm=="R0" else current if arm=="R1" else risk
    # A convex replacement, not an extra vote for the same L8 beams.
    laser = baseline
    if arm in RADAR:
        candidate = np.where(np.isfinite(q1),q1,q2)
        laser = np.where(np.isfinite(candidate),(1-r)*baseline+r*np.clip(candidate,-3,3),baseline)
    terms = stack_inputs(base,post,cam,laser)
    terms[...,:2] *= (1-.5*r)[None,:,None,None]
    scores = terms@coef
    if audit is not None:
        audit.update(scores=scores,laser=laser,base=base)
    result = scores.argmax(-1)
    return np.where((base<0)|((post==0)&(cam==0)&(laser==0)),base,result)
