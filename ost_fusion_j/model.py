"""Per-joint causal memory decay on the frozen F backbone with the I gate."""
import math

import torch
from torch import nn

if __package__:
    from ost_fusion_i.model import Gated, inputs
else:
    from gate_model import Gated, inputs

COUNTS = {"Iplus": 418, "J1": 0, "J2": 145, "J3": 563}


def features(x, m, held):
    """Speed and acceleration from consecutive valid observations only, carried through gaps."""
    seen = x[..., 3] > .5
    t = torch.arange(x.shape[1], device=x.device)[None, :, None]
    last = torch.where(seen, t, -1).cummax(1).values
    age = torch.where(last < 0, -1, t-last)
    prev = torch.roll(seen, 1, 1) & (t > 0)
    pair = seen & prev
    xy = x[..., :2]
    velocity = (xy - xy.roll(1, 1)) * pair.unsqueeze(-1)
    acceleration = (velocity - velocity.roll(1, 1)) * (pair & pair.roll(1, 1)).unsqueeze(-1)
    idx = last.clamp_min(0)
    speed = velocity.norm(dim=-1).gather(1, idx)
    accel = acceleration.norm(dim=-1).gather(1, idx)
    box = m[..., 4:5] > .5
    box_speed = m[..., :2].norm(dim=-1, keepdim=True) * box * box.roll(1, 1) * (t > 0)
    signals = torch.stack((held[..., 2], age.clamp_min(0).float()/32, speed, accel,
                           box_speed.expand_as(age), seen.float().mean(-1, keepdim=True).expand_as(age),
                           box.float().expand_as(age)), -1)
    return signals, age, idx


def retained(rate, age, idx):
    # Subtract the prefix at the last observation to reset the integral per joint.
    prefix = (rate * (age > 0)).cumsum(1)
    elapsed = (prefix - prefix.gather(1, idx)).clamp_min(0)
    return (-elapsed).exp() * (age >= 0)


class Memory(nn.Module):
    def __init__(self, base, gate, arm):
        super().__init__()
        if arm not in COUNTS:
            raise ValueError(arm)
        self.arm = arm
        self.decay = None
        if arm in ("J2", "J3"):
            self.decay = nn.Sequential(nn.Linear(7, 16), nn.SiLU(), nn.Linear(16, 1), nn.Softplus())
            nn.init.zeros_(self.decay[2].weight)
            nn.init.constant_(self.decay[2].bias, math.log(math.expm1(math.log(2)/8)))
        self.encoder = Gated(base)
        self.encoder.gate.load_state_dict(gate)
        self.encoder.gate.requires_grad_(arm in ("Iplus", "J3"))

    def alpha(self, x, m, held):
        signals, age, idx = features(x, m, held)
        if self.arm == "J1":
            return torch.exp2(-age.float()/8) * (age >= 0)
        if self.decay is None:
            return (age >= 0).float()
        return retained(self.decay(signals).squeeze(-1), age, idx)

    def forward(self, x, m):
        if self.arm == "Iplus":
            return self.encoder(x, m)
        held, signals = inputs(x, m)
        alpha = self.alpha(x, m, held)
        valid = held[..., 3:4]
        base = self.encoder.base
        z = base.gcn1(held*valid, base.A)*valid
        z = base.gcn2(z, base.A)*valid
        # Keep the denominator independent of decay, even if every joint is held.
        pose = (z * alpha.unsqueeze(-1)).sum(2)/valid.sum(2).clamp_min(1.)
        gain = self.encoder.gains(signals)
        joint = torch.cat([pose*gain[..., :1], m[..., :4]*gain[..., 1:]], -1)
        return base.classifier(base.tcn(joint.transpose(1, 2))[:, :, -1])

    def adapter(self):
        return dict(gate=self.encoder.gate.state_dict(),
                    decay=None if self.decay is None else self.decay.state_dict())

    def restore(self, state):
        if (state["decay"] is None) != (self.decay is None):
            raise ValueError("Inconsistent decay checkpoint")
        if self.decay is not None:
            self.decay.load_state_dict(state["decay"])
        self.encoder.gate.load_state_dict(state["gate"])


def load(path, cfg, classes):
    from data import checked
    from reference_loader import load as original
    base = original(path, dict(cfg, group="A"), classes)
    read = lambda key: torch.load(checked(cfg[key], cfg[key+"_sha"]), map_location="cpu", weights_only=True)
    gate, state = read("gate"), read("adapter")
    arm = cfg["group"]
    if (state["arm"] != arm or state["parent"] != cfg["gate_sha"] or state["epoch"] != cfg["selected"]
            or gate["base"] != cfg["weight_sha"] or gate["windows"] != cfg["windows"]
            or gate["classes"] != classes):
        raise ValueError("Wrong experiment or parent weights")
    net = Memory(base, gate["gate"], arm)
    net.restore(state)
    return net.to(cfg["device"]).eval()


@torch.inference_mode()
def predict(net, skeleton, motion):
    device = next(net.parameters()).device
    x, m = torch.from_numpy(skeleton).to(device), torch.from_numpy(motion).to(device)
    logits = torch.cat([net(a,b) for a,b in zip(x.split(32),m.split(32))])
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite logits")
    return logits.argmax(1).cpu().numpy()
