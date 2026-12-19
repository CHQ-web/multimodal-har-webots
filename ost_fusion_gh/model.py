"""Inference-only G/H adapters for a frozen round-two F classifier."""
import torch

HALF_LIFE = 8


def history(x):
    """Return last observed joint and age per window. -1 marks no history."""
    t = torch.arange(x.shape[1], device=x.device).view(1, -1, 1)
    last = torch.where(x[..., 3] > .5, t, -1).cummax(dim=1).values
    idx = last.clamp_min(0).unsqueeze(-1).expand_as(x)
    held = x.gather(1, idx).masked_fill((last < 0).unsqueeze(-1), 0.)
    return held, torch.where(last >= 0, t-last, -1)


def weights(age, motion):
    """Per-frame relative reliability before temporal convolution."""
    evidence = torch.where(age >= 0, torch.exp2(-age.float()/HALF_LIFE), 0.)
    pose = evidence.mean(-1, keepdim=True)
    box = (motion[..., 4:5] > .5).float()
    scale = (pose + box).clamp_min(1e-8)
    return pose / scale, box / scale


def forward(net, x, motion, wp, wm):
    valid = x[..., 3:4]
    encoded = net.gcn1(x * valid, net.A) * valid
    encoded = net.gcn2(encoded, net.A) * valid
    skeleton = encoded.sum(2) / valid.sum(2).clamp_min(1)
    # Equal reliability must reproduce F's unscaled 64 + 4 channel input.
    features = torch.cat((skeleton * (2*wp), motion[..., :4] * (2*wm)), -1)
    return net.classifier(net.tcn(features.transpose(1, 2))[:, :, -1])


def load(path, cfg, classes):
    from reference_loader import load as load_reference
    if cfg["group"] not in ("G", "H") or cfg["backbone"] != "F" or cfg["half_life"] != HALF_LIFE:
        raise ValueError("Unexpected inference protocol")
    return load_reference(path, dict(cfg, group="A"), classes), cfg["group"]


@torch.inference_mode()
def predict(bundle, skeleton, motion):
    net, arm = bundle
    device = next(net.parameters()).device
    x, age = history(torch.from_numpy(skeleton).to(device))
    m = torch.from_numpy(motion).to(device)
    if arm == "G":
        logits = torch.cat([net(a,b) for a,b in zip(x.split(32),m.split(32))])
    elif arm == "H":
        wp, wm = weights(age, m)
        logits = torch.cat([forward(net,a,b,p,q) for a,b,p,q in
                            zip(x.split(32),m.split(32),wp.split(32),wm.split(32))])
    else:
        raise ValueError("Unknown policy")
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite output")
    return logits.argmax(1).cpu().numpy()
