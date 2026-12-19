"""Paired event-level delays. Time unit is the 40 ms model grid, not GPU wall time."""
from collections import defaultdict
from statistics import mean,median


def confirm(pred,target,horizon):
    """End of first run of three correct post-anchor ticks, or the prespecified cap."""
    if len(pred)<horizon:
        raise ValueError("Incomplete follow-up")
    n = 0
    for i,p in enumerate(pred[:horizon]):
        n = n+1 if p==target else 0
        if n==3:
            return i
    return horizon


def trace_rows(result,events,models):
    data = {}
    for case in result["conditions"]:
        source,n = case["source"],case["frames"]
        after = n//2
        for model,labels in zip(models,case["labels"],strict=True):
            for policy,seqs in zip(result["policies"],labels,strict=True):
                for e,p in zip(events,seqs,strict=True):
                    if len(p)!=33 or not set(p)<=set(range(3)):
                        raise ValueError("Bad prediction trace")
                    old,y = e["old"],e["new"]
                    q = p[1:]
                    switch = confirm(q,y,32)
                    recovery = confirm(q[after:],y,24)
                    key = (e["event"],model["training_seed"],model["group"],source,n,policy)
                    if key in data:
                        raise ValueError("Duplicate event")
                    data[key] = dict(event=e["event"],domain=e["domain"],kind=e["kind"],subject=e["subject"],
                        action=e["action"],bridge=e["bridge"],seed=key[1],model=key[2],source=source,frames=n,
                        policy=policy,initial=p[0],target=y,old=old,offset_ms=e["offset"],
                        confirm_tick=switch if switch<32 else None,confirmed=int(switch<32),
                        grid_ms=switch*40,annotation_ms=(switch*40+e["offset"] if switch<32 else None),
                        wrong_before_return=int(q[after-1]!=y) if n else None,
                        recovery_tick=recovery if recovery<24 else None,recovered=int(recovery<24),
                        recheck_ms=recovery*40,old_first8=sum(v==old for v in q[:8]),
                        old_post8=sum(v==old for v in q[after:after+8]),end_correct=int(q[-1]==y),
                        predictions="".join(map(str,p)))
    return data


def paired(data):
    for k,a in data.items():
        event,seed,model,source,n,policy = k
        if policy!="hold" or not n:
            continue
        cut = data[(*k[:-1],"cut")]
        off = data[(*k[:-1],"off")]
        raw = data[(event,seed,model,"clean",0,"hold")]
        same = data[(event,seed,model,"clean",0,"cut")]
        plain = data[(event,seed,model,"clean",0,"off")]
        if raw["predictions"]!=same["predictions"]:
            raise ValueError("Gap intervention affected unmodified input")
        row = {key:a[key] for key in ("event","domain","kind","subject","action","bridge","seed","model",
                                      "source","frames")}
        for key in ("confirmed","grid_ms","recovered","recheck_ms","old_first8","old_post8","end_correct"):
            row.update({tag+"_"+key:r[key] for tag,r in (("hold",a),("cut",cut),("off",off),("clean",raw))})
            row["delta_"+key] = a[key]-cut[key]
        row.update(pre_old=int(raw["initial"]==raw["old"]),pre_new=int(raw["initial"]==raw["target"]),
                   both_wrong=int(a["wrong_before_return"] and cut["wrong_before_return"]),
                   both_responded=int(a["confirmed"] and cut["confirmed"]),
                   both_recovered=int(a["recovered"] and cut["recovered"]),
                   extra_vs_clean_ms=a["grid_ms"]-raw["grid_ms"],
                   vs_off_ms=a["grid_ms"]-off["grid_ms"],
                   vs_off_adjusted_ms=(a["grid_ms"]-off["grid_ms"])-(raw["grid_ms"]-plain["grid_ms"]),
                   hold_wrong=int(a["wrong_before_return"]),cut_wrong=int(cut["wrong_before_return"]))
        yield row


def avg(rows,k):
    return mean(r[k] for r in rows) if rows else None


def summarize(rows):
    """Equal event-condition-seed weights, plus separate subject and seed sensitivity."""
    groups = defaultdict(list)
    people = defaultdict(list)
    for r in rows:
        groups[r["seed"]].append(r)
        people[r["subject"]].append(r)
    lost = [r for r in rows if r["both_wrong"]]
    matched = [r for r in rows if r["both_responded"]]
    recover = [r for r in rows if r["both_recovered"]]
    out = dict(events=len(set(r["event"] for r in rows)),subjects=len(people),pairs=len(rows))
    for k in ("clean_grid_ms","hold_grid_ms","cut_grid_ms","off_grid_ms","delta_grid_ms",
              "extra_vs_clean_ms","vs_off_ms","vs_off_adjusted_ms","hold_recheck_ms",
              "cut_recheck_ms","off_recheck_ms","delta_recheck_ms","delta_old_first8","delta_old_post8"):
        out[k] = avg(rows,k)
    for key in ("clean_confirmed","hold_confirmed","cut_confirmed","hold_recovered","cut_recovered",
                "hold_end_correct","cut_end_correct","pre_new","pre_old","hold_wrong","cut_wrong"):
        out[key+"_pct"] = 100*avg(rows,key)
    for label,key in (("delay","delta_grid_ms"),("reentry","delta_recheck_ms")):
        seed_means = [avg(g,key) for g in groups.values()]
        subject_means = [avg(g,key) for g in people.values()]
        out.update({label+"_slower":sum(r[key]>0 for r in rows),label+"_faster":sum(r[key]<0 for r in rows),
                    label+"_same":sum(r[key]==0 for r in rows),label+"_median_ms":median(r[key] for r in rows),
                    label+"_min_seed_ms":min(seed_means),label+"_max_seed_ms":max(seed_means),
                    label+"_positive_seeds":sum(z>0 for z in seed_means),
                    label+"_equal_subject_ms":mean(subject_means),
                    label+"_positive_subjects":sum(z>0 for z in subject_means)})
    out.update(both_wrong=len(lost),lost_hold_ms=avg(lost,"hold_recheck_ms"),
               lost_cut_ms=avg(lost,"cut_recheck_ms"),lost_delta_ms=avg(lost,"delta_recheck_ms"),
               both_responded=len(matched),responders_delta_ms=avg(matched,"delta_grid_ms"),
               both_recovered=len(recover),recovered_delta_ms=avg(recover,"delta_recheck_ms"))
    return out
