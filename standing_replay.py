"""Frozen P4 sequences and M10 heads. Recompute three-class decisions without retraining."""
import numpy as np
import torch
from semantic_p4 import sequences, route, windows, predict, score, phase_features, run
from semantic_three_way import posture, decide
from semantic_fusion_heads import visual_features


def routing(z, accepted):
    for ids in sequences(z):
        i = ids[0]
        frame = z["frame"][ids].flatten()
        r = route(dict(tick=frame, count=accepted[ids].astype(int).flatten(),
            tid=np.full(len(frame),z["track_id"][i]),box=z["boxes"][ids].reshape(-1,4)*2,
            x=z["X"][ids].reshape(-1,17,4)),{},"P4")
        yield ids,r


@torch.no_grad()
def forward(X, boxes, routes, predictors, heads):
    # Hold selection, track segments and gaps fixed. Use original rolling 32-step history.
    m4,aux,phase = heads
    pieces = []
    for ids,r in routes:
        observed = r["tid"]>=0
        a = X[ids].reshape(-1,17,4).copy()
        b = boxes[ids].reshape(-1,4)*2
        a[~observed] = 0
        b[~observed] = 0
        ends,u,v = windows(dict(r,x=a,box=b))
        if len(ends):
            pieces.append((ids,ends,u,v,r["segment"][ends]))
    z = np.concatenate([a[2] for a in pieces])
    b = np.concatenate([a[3] for a in pieces])
    u,v = torch.from_numpy(z).cuda(),torch.from_numpy(b).cuda()
    v[...,2:4] = 0
    logits = np.stack([net(u,v) for net in predictors])
    raw,diag = predict(z,b,logits,m4,aux)
    h = score(phase_features(z,b),phase)
    if not np.isfinite(logits).all() or not np.isfinite(h).all():
        raise ValueError("Invalid forward pass")
    offset = 0
    outputs = np.full((len(predictors),len(X)),-1,int)
    for ids,ends,_,_,segments in pieces:
        for ix in np.split(np.arange(len(ends)),np.flatnonzero(np.diff(segments))+1):
            loc = ix+offset
            final = ends[ix]%32==31
            for j in range(len(predictors)):
                p = run(raw[1,j,loc],raw[2,j,loc],diag[:,loc].T,h[loc],"N5")
                outputs[j,ids[ends[ix][final]//32]] = p[final]
        offset += len(ends)
    return outputs


def classify(z, accepted, routes, predictors, heads, model, radar):
    base = forward(z["X"],z["boxes"],routes,predictors,heads)
    geo,q = map(np.asarray,zip(*(posture(x,t,f) for x,t,f in zip(z["X"],accepted,z["frame"]))))
    motion,g,_ = map(np.asarray,zip(*(visual_features(z,i,u) for i,u in enumerate(accepted))))
    pose = q*score(geo, model["heads"]["pose"]).clip(-3,3)
    cam = g*score(motion, model["heads"]["visual"]).clip(-3,3)
    pred = decide(base,pose,cam,radar,model["coef"])[2]
    return base,pose,cam,pred
