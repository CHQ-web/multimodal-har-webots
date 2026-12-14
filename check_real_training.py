"""Read-only readiness check for the current real-data batch. Does not run training."""
import json
from pathlib import Path
import argparse

from real_data import BASE, CLASSES, LAB, checksum, pose_root


def check(base,pose_device="cpu"):
    manifest=base/"manifests/safer_pilot.json"
    plan=json.loads(manifest.read_text(encoding="utf8"))
    if not plan["videos"]:
        return {"ready":False,"reason":"No approved SAFER development batch in local manifest"}
    if not all(s["available"] for s in plan["videos"]):
        return {"ready":False,"reason":"Missing verified development videos"}
    digest=checksum(manifest)
    folder=pose_root(base,pose_device)/digest[:16]
    if not (folder/"windows.json").is_file():
        return {"ready":False,"reason":"Build windows for this exact pilot first"}
    import numpy as np
    import torch
    from masked_gcn_tcn import MaskedGCNTCN
    from prepare_safer_windows import check_features
    spec=json.loads((folder/"windows.json").read_text(encoding="utf8"))
    if spec.get("pose_device","cpu") != pose_device or (pose_device=="cuda" and
            spec.get("rtmo",{}).get("provider")!="CUDAExecutionProvider"):
        raise ValueError("Unexpected pose device or provider")
    if spec["pilot_sha256"]!=digest or spec["test_used"] or tuple(spec["classes"])!=CLASSES:
        raise ValueError("Window manifest mismatch")
    expected={}
    for s in plan["videos"]:
        if s["split"] not in {"train","validation"} or not s["video"].startswith(LAB+"Videos/"):
            raise ValueError("Unexpected data source")
        expected[f"safer_{s['split']}_{Path(s['video']).stem}"]=s["subject"]
    seen=set()
    result={}
    device="cuda" if torch.cuda.is_available() else "cpu"
    model=MaskedGCNTCN().to(device).eval()
    for split in ("train","validation"):
        src=folder/f"{split}.npz"
        if checksum(src)!=spec["splits"][split]["sha256"]:
            raise ValueError("Window checksum mismatch")
        with np.load(src,allow_pickle=False) as data:
            x,m,y,scene,pid=(data[k] for k in ("X","motion","y","scene","subject"))
            check_features(x,m)
            if not (len(x)==len(y)==len(scene)==len(pid)) or set(y)!={0,1,2}:
                raise ValueError("Empty class or inconsistent rows")
            if any(not name.startswith("safer_"+split+"_") or expected.get(name)!=p for name,p in zip(scene,pid)):
                raise ValueError("Window source outside the approved split")
            if seen.intersection(pid):
                raise ValueError("Shared subjects")
            seen.update(pid)
            with torch.inference_mode():
                logits=model(torch.from_numpy(x[:8]).to(device),torch.from_numpy(m[:8]).to(device))
                if logits.shape!=(min(len(y),8),3) or not torch.isfinite(logits).all():
                    raise ValueError("Model interface mismatch")
            result[split]=dict(subjects=len(set(pid)),windows=len(y),counts=np.bincount(y).tolist())
    return dict(ready=True,folder=str(folder),device=device,splits=result,training=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=BASE)
    parser.add_argument("--pose-device",choices=("cpu","cuda"),default="cpu")
    args=parser.parse_args()
    status=check(args.root.resolve(),args.pose_device)
    print(json.dumps(status,indent=2))
    raise SystemExit(0 if status["ready"] else 2)
