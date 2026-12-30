"""X comparisons on continuous 25 Hz decisions. Verify W4's independent window snapshot."""
import numpy as np
import torch
from semantic_w_eval import t,cohort,weights,predictor,MOTION,training,REFERENCE as V
from semantic_w_eval import track_forward,finish,filter_motion,motion,classify,routing
from semantic_x_speed import transitions

REFERENCE=t.RESULTS/"semantic_w/full_20261230_221435_417074"
LOCK="0d6f5234c9ed8440f65e0c5910cbf4e63de646b76727a89729913a0656e29a47"


def run(out,task):
    ref=t.read(t.checked(REFERENCE/"verification.json",LOCK))
    t.require(ref["status"]=="PASS" and not ref["test_used"] and ref["engine"]==t.REV,"W reference")
    for name,h in ref["code"].items():
        t.checked(t.HERE/name,h)
    for name,h in ref["files"].items():
        t.checked(REFERENCE/name,h)
    old=t.read(t.checked(V/"verification.json",ref["reference"]))
    heads=t.read(t.checked(V/"release.json",old["files"]["release.json"]))
    orig,subjects,info=training()
    t.require(all(heads[k]==v for k,v in orig.items()) and info==ref["training"],"Head drift")
    z,take,a,model,baseline,bank=cohort()
    models,*aux=weights()
    t.require(ref["seeds"]==a["seeds"]==[m["training_seed"] for m in models],"Seed drift")
    code=["semantic_x_policy.py","semantic_x_eval.py","semantic_x_speed.py",*ref["code"]]
    meta=dict(seeds=ref["seeds"],reference=LOCK,device=torch.cuda.get_device_name(0))
    torch.set_float32_matmul_precision("high")
    nets=[predictor(m) for m in models]
    if task=="stream":
        from semantic_x_stream import stream
        meta.update(stream(out,nets,aux,model,baseline,heads,ref["seeds"]))
        return code+["semantic_x_stream.py","evaluate_p.py","p_candidates.py","continuous_metrics.py"],meta
    # Semantic2D endpoints are 32 steps apart. Never count them as consecutive frames.
    routes=list(routing(z,take))
    _,post,cam,_=classify(z,take,routes,nets,aux,model,a["laser"])
    base=track_forward("W4",z["X"],z["boxes"],routes,nets,aux)
    m,flags=filter_motion("W4",z["X"],motion(z["boxes"],take))
    p,_=finish("W4",z["X"],m,flags,base,post,cam,a["laser"],model,baseline,bank,heads)
    with np.load(REFERENCE/"predictions.npz") as f:
        np.testing.assert_array_equal(z["window_id"],f["window"])
        np.testing.assert_array_equal(p,f["pred"][list(f["arms"]).index("W4")])
    meta.update(frozen_endpoints=int(p.size))
    torch.set_float32_matmul_precision("highest")
    transitions(out,MOTION,REFERENCE,baseline,[predictor(m) for m in models],aux,model,heads,subjects)
    return code,meta
