"""Training seed is the unit of analysis. No independence assumptions across windows."""
from statistics import mean, stdev
from math import sqrt, isfinite

ARM_NAMES = ("Iplus","J2","J3")
DOMAINS = ("Combined","SAFER","UP-Fall")
OUTAGES = ("pose","upper","lower","box","both")
# Two-sided t_{0.975,4}, for the pre-specified five training seeds only.
T4 = 2.7764451051977987


def require(condition, message):
    if not condition:
        raise ValueError(message)


def metrics(rows):
    """Return percentage points, equal weighting within each original protocol."""
    clean = [r for r in rows if r["kind"]=="outage" and r["frames"]==0]
    main = [r for r in rows if r["kind"]=="outage" and r["frames"]]
    extended = [r for r in rows if r["kind"]=="extended"]
    levels = [r for r in rows if r["kind"]=="random"]
    require(len(rows)==66 and len(clean)==1 and len(main)==30 and
            len(extended)==9 and len(levels)==26, "Wrong comparison grid")
    require(all(isfinite(r["macro_f1"]) and 0<=r["macro_f1"]<=1 for r in rows),"Invalid F1")
    def score(rs):
        return 100*mean(r["macro_f1"] for r in rs)
    random = []
    for pct in range(0,51,10):
        part = [r for r in levels if r["extra_pct"]==pct]
        require(sorted(r["seed"] for r in part)==list(range(2026,2031 if pct else 2027)),
                "Wrong random evaluation masks")
        random.append(score(part))
    require(random[0]==score(clean),"Clean scores differ between protocols")
    def grid(subset):
        return {(r["source"],r["position"],r["frames"]) for r in subset}
    require(grid(main)=={(s,p,n) for s in OUTAGES for p in ("middle","tail") for n in (4,8,16)},
            "Missing or repeated outage")
    require(grid(extended)=={(s,"tail",n) for s in ("pose","box","both") for n in (20,24,28)},
            "Missing or repeated extra condition")
    result = dict(outage_mean=score(main),clean=score(clean),random_mean=mean(random),random_50=random[-1],
                  worst=100*min(r["macro_f1"] for r in main),extended_mean=score(extended),
                  outage_minus_clean=score(main)-score(clean))
    for source in OUTAGES:
        result[source+"_mean"] = score([r for r in main if r["source"]==source])
    for r in main+extended:
        if r["position"]=="tail":
            result[r["source"]+"_tail_"+str(r["frames"])] = 100*r["macro_f1"]
    return result


def paired(a,b):
    """Positive means the first arm did better. CI concerns seed variability only."""
    require(len(a)==len(b)==5,"Five paired training seeds required")
    diffs = [x-y for x,y in zip(a,b)]
    delta = mean(diffs)
    radius = T4*stdev(diffs)/sqrt(5)
    loo = [mean(diffs[:i]+diffs[i+1:]) for i in range(5)]
    return dict(delta_pp=delta,sd_pp=stdev(diffs),lo95_pp=delta-radius,hi95_pp=delta+radius,
                wins=sum(v>0 for v in diffs),ties=sum(v==0 for v in diffs),losses=sum(v<0 for v in diffs),
                min_pp=min(diffs),max_pp=max(diffs),fresh4_pp=mean(diffs[1:]),
                loo_min_pp=min(loo),loo_max_pp=max(loo))


def summarize(rows,seeds):
    require(len(seeds)==len(set(seeds))==5 and seeds[0]==2026,"Wrong training seeds")
    expected = {(s,d,a):[] for s in seeds for d in DOMAINS for a in ARM_NAMES}
    for r in rows:
        expected[r["training_seed"],r["domain"],r["model"]].append(r)
    scores = {k:metrics(v) for k,v in expected.items()}
    per_seed = [dict(training_seed=s,domain=d,model=a,**v) for (s,d,a),v in scores.items()]
    summary, contrasts, individual = [], [], []
    for d in DOMAINS:
        for k in scores[seeds[0],d,"J3"]:
            values = {a:[scores[s,d,a][k] for s in seeds] for a in ARM_NAMES}
            for a,v in values.items():
                summary.append(dict(domain=d,metric=k,model=a,mean=mean(v),sample_sd=stdev(v),
                                    minimum=min(v),maximum=max(v),fresh4_mean=mean(v[1:])))
            for other in ARM_NAMES[:-1]:
                contrasts.append(dict(domain=d,metric=k,control=other,**paired(values["J3"],values[other])))
            for i,s in enumerate(seeds):
                individual.append(dict(domain=d,metric=k,training_seed=s,**{a:v[i] for a,v in values.items()},
                        J3_minus_Iplus_pp=values["J3"][i]-values["Iplus"][i],
                        J3_minus_J2_pp=values["J3"][i]-values["J2"][i]))
    return per_seed,summary,contrasts,individual
