"""Frozen J3 counterfactuals. Interventions affect the current trailing window only."""
import numpy as np
import torch
from ost_fusion_i.model import inputs
from ost_fusion_j.model import Memory
from masked_gcn_tcn import ReferenceGCNTCN
from semantic_y_policy import recoveries,moving

ARMS=tuple(f"Z{i}" for i in range(6))


def plan(x,m,tid,segment,ends):
    # Only a completed same-track outage can change a current or later prediction.
    # Keep pre-outage observations. Discard stale contributions from missing joints only.
    mask=np.zeros((len(ends),32,2),np.float32)
    cues=recoveries(x,m,tid,segment)
    for cue in cues:
        i=cue["tick"]
        a=cue["gap"]
        weight=min(1.,a/8)*np.clip(cue["confidence"],0,1)
        for row in range(np.searchsorted(ends,i),np.searchsorted(ends,i+31)):
            k=ends[row]
            if np.any(tid[i:k+1]!=tid[i]) or np.any(segment[i:k+1]!=segment[i]):
                break
            start=max(0,31+i-a-k)
            stop=31+i-k
            mask[row,start:stop]=(1,weight)
    # Movement veto is recomputed causally for the current endpoint.
    veto=np.zeros(len(ends),bool)
    for r in np.flatnonzero(mask[:,:,0].any(1)):
        k=ends[r]
        veto[r]=(k<4 or (tid[k-4:k]!=tid[k]).any() or
                 (segment[k-4:k]!=segment[k]).any() or moving(m,k))
    return mask,veto


def branches(net,x,m,mask):
    held,signals=inputs(x,m)
    alpha=net.alpha(x,m,held)
    valid=held[...,3:4]
    seen=x[...,3]>.5
    carried=(~seen)&(valid[...,0]>.5)
    gain=net.encoder.gains(signals)
    base=net.encoder.base
    denom=valid.sum(2).clamp_min(1.)

    def graph(v):
        z=base.gcn1(held*v,base.A)*v
        return base.gcn2(z,base.A)*v

    def classify(z,w):
        pose=(z*w.unsqueeze(-1)).sum(2)/denom
        feat=torch.cat([pose*gain[...,:1],m[...,:4]*gain[...,1:]],-1)
        return base.classifier(base.tcn(feat.transpose(1,2))[:,:,-1])

    z=graph(valid)
    # Z0 original. Z1 removes decay but retains the joint and the learned gate.
    # Z2 masks carried joints before message passing. Keep the same denominator.
    results=[classify(z,alpha),classify(z,(valid[...,0]>.5).float()),
             classify(graph(valid*seen.unsqueeze(-1)),alpha)]
    # Z3/Z4 reweight held contributions after graph propagation. No old vote is rewritten.
    for i in range(2):
        results.append(classify(z,alpha*(1-mask[...,i,None]*carried)))
    def mean(w):
        return (alpha*w).sum((1,2))/w.sum((1,2)).clamp_min(1)
    gap=carried*(mask[...,0,None]>.5)
    meta=torch.stack([mean(gap),gap.sum((1,2)),mean(seen),gain[:,-1,0]],-1)
    return torch.stack(results),meta


def selective(logits,veto,active):
    # Z5 only substitutes the Z4 scores for uncertain original classification.
    # Scores are uncalibrated. No annotation or previous corrected output is used.
    p=softmax(logits[0])
    top=np.sort(p,axis=-1)
    use=active&~veto&((top[...,-1]-top[...,-2])<.25)
    return np.where(use[...,None],logits[4],logits[0]),use


def softmax(x):
    y=np.exp(x-x.max(-1,keepdims=True))
    return y/y.sum(-1,keepdims=True)


def predictor(cfg,t):
    def state(k):
        key="sha" if k=="weights" else k+"_sha"
        return torch.load(t.checked(cfg[k],cfg[key]),map_location="cpu",weights_only=True)
    base=ReferenceGCNTCN()
    base.load_state_dict(state("weights")["state_dict"])
    adapter=state("adapter")
    net=Memory(base,adapter["gate"],"J3")
    net.restore(adapter)
    net.cuda().eval()
    x=torch.zeros(32,32,17,4,device="cuda")
    m=torch.zeros(32,32,5,device="cuda")
    mask=torch.zeros(32,32,2,device="cuda")
    for _ in range(3):
        branches(net,x,m,mask)
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=torch.cuda.current_stream()):
        logits,stats=branches(net,x,m,mask)

    def forward(a,b,c):
        # The CUDA graph references parameter storage directly.
        _keep_alive=net
        out=torch.empty((5,len(a),3),device="cuda")
        diag=torch.empty((len(a),4),device="cuda")
        for i in range(0,len(a),32):
            k=min(32,len(a)-i)
            x[:k].copy_(a[i:i+k])
            m[:k].copy_(b[i:i+k])
            mask[:k].copy_(c[i:i+k])
            g.replay()
            out[:,i:i+k].copy_(logits[:,:k])
            diag[i:i+k].copy_(stats[:k])
        return out.cpu().numpy(),diag.cpu().numpy()
    return forward
