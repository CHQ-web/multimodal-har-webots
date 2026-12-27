"""Recheck fixed evidence. Width filtering is a sensitivity check, not ownership truth."""
from pathlib import Path
import sys
import numpy as np
from audit_three_way import verified
from diagnose_semantic_walk import rows, scores, raw_data, t
from semantic_fusion_heads import kinematics
from rise_features import score
from walk_diagnostic import gait


def narrow(records, head, cap=.24):
    # Upper end of the existing L7 leg-width band. Preserve the original timestamp gaps.
    use = [r for r in records if float(r['width_m']) <= cap]
    tm = np.array([int(r['stamp_ns']) for r in use], dtype=np.int64)
    xy = np.array([[float(r['x']),float(r['y'])] for r in use])
    span = (tm[-1]-tm[0])/1e9 if len(tm) else 0.
    if len(tm)<3 or span<.2:
        return len(tm), span, None
    desc = kinematics(tm, xy, np.ones(len(tm)))
    return len(tm), span, float(score(desc[None],head)[0].clip(-3,3))


def worker(a,b,out):
    proof = verified(a)
    t.require(a.resolve()!=b.resolve() and proof==verified(b), "Not a verified repeat")
    for f, sha in proof["code"].items():
        t.checked(t.HERE/f,sha)
    d, ref, accepted, err, cases, parent, model = scores(out)
    for name in ("contributions.csv", "interventions.csv"):
        t.checked(out/name,proof["files"][name])
    z, _ = raw_data(d,parent)
    clock = {}
    by_scene = {}
    for r in rows(a/"diagnosis.csv"):
        by_scene[r["window"]] = r["case"].split("_")[0]
    from semantic_p4 import BASE
    meta = t.read(BASE/"snapshot/config.json")
    for sc in meta["scenes"]:
        source = sc["files"]["scans"]
        with np.load(t.checked(source["path"],source["sha"])) as f:
            clock[sc["code"]] = f["stamp_ns"]
    beams = rows(a/"beams.csv")
    result = []
    for i in cases:
        key = d["window_id"][i]
        recs = [r for r in beams if r["window"]==key]
        for r in recs:
            r["stamp_ns"] = clock[by_scene[key]][int(r["scan"])]
        t.require(np.all(np.diff([r["stamp_ns"] for r in recs])>0), "Duplicates")
        head = model["heads"]["L8"]
        _, _, full = narrow(recs,head,np.inf)
        np.testing.assert_allclose(full,ref["radar"][i],atol=1e-5)
        count, span, logits = narrow(recs,head)
        # Freeze the original gate, all visual scores and Sitting mask. No fallback on failed support.
        rescue = None
        if logits is not None:
            margin = d["visual"][:,i]+model["coef"][3]*ref["gate"][i]*logits
            rescue = int((err[:,i] & (margin<=0)).sum())
        result.append(dict(window=key, scans=len(recs), retained=count, seconds=span,
            full=full, width_filtered=logits, rescued=rescue))
    t.write_rows(out/"width.csv",result)
    cohorts = []
    for name, mask in (("any_walk_error",err.any(0)), ("all_walk_correct",(d["y"]==0)&(d["pred"][1]==0).all(0)),
                       ("all_stand_correct",(d["y"]==1)&(d["pred"][1]==1).all(0))):
        for i in np.flatnonzero(mask):
            ids = np.flatnonzero(accepted[i])
            _, ix = np.unique(z["frame"][i,ids],return_index=True)
            cohorts.append(dict(group=name, window=d["window_id"][i], frames=len(ix),
                               post=ref["post"][i], **gait(z["X"][i,ids[ix]])))
    t.write_rows(out/"gait_reference.csv",cohorts)
    t.write_json(out/"audit.json",dict(status="PASS",test_used=False,engine=t.REV,
        input_hashes=[t.checksum(p/"verification.json") for p in (a,b)],
        n_unique_rgb=len(set(zip(np.repeat(d["scene"][cases],32),z["frame"][cases].flatten()))),
        n_unique_scans=len(set((by_scene[r["window"]], r["scan"]) for r in beams)),
        code=t.checksum(Path(__file__)), files={p.name:t.checksum(p) for p in sorted(out.iterdir())}))


if __name__=="__main__":
    a,b=map(Path,sys.argv[1:3])
    if len(sys.argv)==4:
        worker(a,b,Path(sys.argv[3]))
    else:
        t.engine(t.OST.resolve())
        from open_scientisttwo.runner import execute
        out=a/("audit_"+b.name)
        out.mkdir()
        execute([sys.executable,"-B",str(Path(__file__).resolve()),str(a),str(b),str(out)],t.HERE,timeout=600)
        t.require((out/"audit.json").exists(),"Incomplete audit")
        print("PASS",out)
