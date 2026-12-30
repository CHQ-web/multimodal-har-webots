"""Window-local motion reliability. No event IDs, annotations or future observations."""
import numpy as np

ARMS=tuple(f"W{i}" for i in range(6))
SCALE=np.array([1280.,720.])
CORE=[5,6,11,12]


def filter_motion(arm,x,m):
    """Return a fresh motion array and observability flags for the *current* endpoint."""
    if arm not in ARMS or x.shape[1:]!=(32,17,4) or m.shape!=(len(x),32,5):
        raise ValueError("Bad arm or window")
    out=m.copy()
    seen=(m[:,:,4]>.5)&(m[:,:,3]>0)
    paired=seen[:,1:]&seen[:,:-1]
    step=m[:,1:,:2]*SCALE
    h=m[:,:,3]*720.
    # Undo centre and height normalization to measure joint motion in image pixels.
    joints=x[:,:,CORE,:]
    ok=(joints[...,3]>.5)&(joints[...,2]>=.3)
    valid=ok[:,1:]&ok[:,:-1]&paired[...,None]
    quality=np.minimum(joints[:,1:,:,2],joints[:,:-1,:,2])*valid
    support=(valid[:,:,:2].any(2)&valid[:,:,2:].any(2)&(valid.sum(2)>=3))
    shift=np.diff(joints[...,:2]*h[:,:,None,None],axis=1)
    torso=step+(shift*quality[...,None]).sum(2)/quality.sum(2).clip(.001)[...,None]
    large=(abs(step[...,1])>20)&paired
    error=abs(step[...,1]-torso[...,1])
    conflict=large&support&(error>12)&(abs(torso[...,1])<.5*abs(step[...,1]))
    confidence=quality.sum(2)/valid.sum(2).clip(1)
    blend=conflict*np.clip((error-12)/16,0,1)*confidence.clip(0,1)
    if arm in ("W1","W2"):
        out[:,1:,1]=np.where(large if arm=="W1" else conflict,0.,m[:,1:,1])
    if arm in ("W3","W4","W5"):
        out[:,1:,:2]+=(torso-step)*blend[...,None]/SCALE
    # Current evidence of settling must not bridge a missing box. Retain the last 4
    # increments. If movement persists, keep all history even after a bad box.
    height=np.maximum(40,h[:,-1])
    current=step[:,-4:]
    speed=np.linalg.norm(current,axis=2).mean(1)/height
    quiet=paired[:,-4:].all(1)&(speed<.012)
    bad=conflict[:,:-4].any(1)
    sparse=(x[:,-8:,15:17,3]>.5).all(2).sum(1)<3
    decay=bad&quiet&sparse
    if arm in ("W4","W5"):
        age=np.arange(30,-1,-1)
        w=np.exp2(-np.maximum(age-3,0)/6.)
        out[:,1:,:2]*=np.where(decay[:,None],w,1.)[...,None]
    # Strong torso ascent followed by a quiet torso and poor bilateral ankle support.
    rise=np.where(support,torso[...,1],0.)[:,-20:-3].sum(1)<-.10*height
    settled=(support[:,-3:].all(1)&(np.linalg.norm(torso[:,-3:],axis=2).mean(1)<.014*height))
    guard=decay&rise&settled
    return out,dict(large=large.sum(1),conflict=conflict.sum(1),decay=decay,guard=guard,
                    modified=(abs(out[:,:,:2]-m[:,:,:2])>1e-8).any((1,2)))


def complete(arm,p,b,flags,audit):
    # Never alter Sitting or abstentions. Require agreement from the rise direction head
    # and no reliable contradictory gait vote. Decisions are never backdated.
    if arm!="W5":
        return p
    allow=flags["guard"]&(b["direct"]>0)&(audit["gate"]*audit["swing"]>=0)
    return np.where((p==0)&allow,1,p)
