"""Causal reliability gating on frozen F representations, with G's per-joint history."""
import torch
from torch import nn

if __package__:
    from ost_fusion_gh.model import history
else:
    from history_model import history


def gap(valid):
    """Length of the current missing run including leading gaps."""
    t = torch.arange(1, valid.shape[1]+1,device=valid.device).view(1,-1)
    return (t-torch.where(valid,t,0).cummax(1).values).float()/32


def inputs(x,m):
    held,age = history(x)
    seen = age==0
    box = m[...,4]>.5
    prev_box = torch.nn.functional.pad(m[:,:-1,4],(1,0))
    signals = torch.stack([seen[:,:,:11].float().mean(-1),seen[:,:,11:].float().mean(-1),
                  (age>0).float().mean(-1),(age<0).float().mean(-1),
                  (x[...,2]*seen).mean(-1),age.clamp_min(0).float().mean(-1)/32,
                  box.float(),prev_box,gap(seen.any(-1)),gap(box)],-1)
    return held, signals


class Gated(nn.Module):
    def __init__(self,base):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(10,32),nn.SiLU(),nn.Linear(32,2))
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)
        self.base = base.requires_grad_(False).eval()

    def train(self,mode=True):
        super().train(mode)
        self.base.eval()
        return self

    def gains(self,signals):
        return 2*torch.sigmoid(self.gate(signals))

    def forward(self,x,m):
        held, signals = inputs(x,m)
        valid = held[...,3:4]
        z = self.base.gcn1(held*valid,self.base.A)*valid
        z = self.base.gcn2(z,self.base.A)*valid
        pose = z.sum(2)/valid.sum(2).clamp_min(1.)
        gains = self.gains(signals)
        features = torch.cat([pose*gains[...,:1],m[...,:4]*gains[...,1:]],-1)
        return self.base.classifier(self.base.tcn(features.transpose(1,2))[:,:,-1])


def load(path,cfg,classes):
    from reference_loader import load as load_reference
    from data import checked
    if cfg["group"]!="I" or cfg["backbone"]!="F":
        raise ValueError("Expected I on F")
    base = load_reference(path,dict(cfg,group="A"),classes)
    bundle = torch.load(checked(cfg["gate"],cfg["gate_sha"]),map_location="cpu",weights_only=True)
    if (bundle["base"]!=cfg["weight_sha"] or bundle["windows"]!=cfg["windows"]
            or bundle["classes"]!=classes or bundle["epoch"]!=cfg["gate_epoch"]):
        raise ValueError("Mismatched gate checkpoint")
    model = Gated(base)
    model.gate.load_state_dict(bundle["gate"],strict=True)
    return model.to(cfg["device"]).eval()


@torch.inference_mode()
def predict(net,skeleton,motion):
    device = next(net.parameters()).device
    x,m = torch.from_numpy(skeleton).to(device),torch.from_numpy(motion).to(device)
    logits = torch.cat([net(a,b) for a,b in zip(x.split(32),m.split(32))])
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite gated predictions")
    return logits.argmax(1).cpu().numpy()
