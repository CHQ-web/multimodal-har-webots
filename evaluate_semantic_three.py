"""Reproduce M1/M3/M4 and evaluate M7-M10 on identical Semantic2D development data."""
import sys
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
from semantic_p4 import t,dataset,prepare,visual,REVIEW
from semantic_fusion_heads import evidence,fuse,visual_features,radar_features
from semantic_three_way import (ARMS,posture,cross_fit,gate_features,fit_gate,expit,
                                stack_inputs,fit_stack,decide)
from semantic_three_report import report

PARENT=t.RESULTS/"semantic_p4_m/run_20261227_012851"


def build_bank(d,accepted,world,stamp,good):
    geo,cam,laser=[],[],[]
    for i,take in enumerate(accepted):
        geo.append(posture(d["X"][i],take,d["frame"][i]))
        cam.append(visual_features(d,i,take))
        r=d["lidar"][i,:,0]
        laser.append(radar_features(stamp[i],world[i,:,0],take&good[i]&d["lidar_mask"][i,:,0],
                                   r[:,4],r[:,3],False))
    x,q=map(np.asarray,zip(*geo))
    u,v,_=map(np.asarray,zip(*cam))
    a,b,_=map(np.asarray,zip(*laser))
    return dict(pose=(x,q>0),visual=(u,v>0),L8=(a,b>0)),q


def learn(d,base,bank,q,counts,prior):
    y,tid=d["y"],d["track_id"]
    train=(d["split"]=="train")&(base[0]>=0)
    heads,z=cross_fit(bank,y,tid,train)
    geo,cam,radar=z
    for name,data in (("visual",cam),("L8",radar)):
        np.testing.assert_allclose(prior[name][~train],data[~train],atol=1e-8)
    x=gate_features(q,counts["L8w"][0],counts["L8"][1],cam,radar)
    beta=fit_gate(x,base,radar,y,tid,train)
    gate=expit(x@beta)
    post=q*geo
    design=stack_inputs(base,post,cam,gate*radar)
    coef=fit_stack(design,y,tid,train)
    return dict(heads=heads,beta=beta.tolist(),coef=coef.tolist(),
                tracks=len(set(tid[train])),training_windows=int(train.sum())),post,cam,radar,gate,coef


@torch.no_grad()
def worker(out):
    proof=t.read(PARENT/"verification.json")
    t.require(proof["status"]=="PASS" and not proof["test_used"] and proof["engine"]==t.REV and
              t.checksum(REVIEW/"audit.json")==proof["audit"],"Reference changed")
    d=dataset()
    rivals,world,stamp,good,odom=prepare(d)
    seeds,base,accepted=visual(d,rivals)
    scores,counts,_=evidence(d,accepted,world,stamp,good,base[0]>=0)
    ref=fuse(base,scores)
    with np.load(t.checked(PARENT/"predictions.npz",proof["files"]["predictions.npz"])) as a:
        t.require(odom==proof["odom"] and seeds==proof["seeds"] and np.array_equal(ref,a["pred"])
                  and np.array_equal(d["window_id"],a["window_id"]) and np.array_equal(accepted,a["accepted"]),
                  "Unpaired replay")
    bank,quality=build_bank(d,accepted,world,stamp,good)
    model,post,cam,radar,gate,coef=learn(d,base,bank,quality,counts,scores)
    t.write_json(out/"model.json",model)
    m7,m8,_=decide(base,post,cam,radar,coef)
    _,m9,m10=decide(base,post,cam,gate*radar,coef)
    _,no9,no10=decide(base,post,cam,np.zeros_like(radar),coef)
    pred=np.stack([ref[0],ref[2],ref[3],m7,m8,m9,m10])
    present=counts["L8"][0]>0
    t.require(np.array_equal(no9,m7) and np.array_equal(m10[:,~present],no10[:,~present]) and
              np.array_equal(m8[:,~present],m7[:,~present]) and np.array_equal(m9[:,~present],m7[:,~present])
              and np.all((pred<0)==(base<0)),"Coverage or fallback drift")
    keep=d["split"]!="train"
    result={k:d[k][keep] for k in ("scene","y","track_id","window_id","paired","split")}
    result.update(pred=pred[:,:,keep],no10=no10[:,keep],post=post[keep],cam=cam[keep],radar=radar[keep],
                  gate=gate[keep],quality=quality[keep],present=present[keep])
    np.savez_compressed(out/"predictions.npz",**result)
    report(out,result,seeds)
    t.write_json(out/"verification.json",dict(status="PASS",test_used=False,engine=t.REV,
        seeds=seeds,arms=ARMS,matched=ref.size,parent=t.checksum(PARENT/"verification.json"),
        code={f:t.checksum(t.HERE/f) for f in ("evaluate_semantic_three.py","semantic_three_way.py",
             "semantic_three_report.py","semantic_p4.py","semantic_fusion_heads.py","rise_features.py")},
        files={p.name:t.checksum(p) for p in out.iterdir()}))


if __name__=="__main__":
    if len(sys.argv)>1:
        torch.set_num_threads(1)
        with torch.cuda.stream(torch.cuda.Stream()):
            worker(Path(sys.argv[1]))
    else:
        t.engine(t.OST.resolve())
        from open_scientisttwo.runner import execute
        out=t.RESULTS/"semantic_three_way"/datetime.now().strftime("run_%Y%m%d_%H%M%S")
        out.mkdir(parents=True)
        print(out,flush=True)
        execute([sys.executable,"-B","-u",str(Path(__file__).resolve()),str(out)],t.HERE,timeout=1800)
        t.require((out/"verification.json").exists(),"Missing receipt")
        print("PASS",out)
