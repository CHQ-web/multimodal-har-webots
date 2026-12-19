"""Score a frozen set of decisions against a separate single-source review."""
import csv
import json
from collections import Counter
from pathlib import Path

from real_data import checksum, table


def review(path, cards, source):
    digest = checksum(cards)
    cases = json.loads(cards.read_text(encoding="utf8"))["cases"]
    ids = {r["id"]:r for r in cases}
    seen = {}
    with Path(path).open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            i = int(row["id"])
            if i in seen or i not in ids or row["source"]!=source or row["manifest"]!=digest:
                raise ValueError("Unknown or duplicated case, reviewer type or card set")
            label = row["label"].strip().upper()
            case = ids[i]
            if label in ("U","N"):
                beams = set()
            elif label and len(set(label))==len(label) and set(label)<=set(case["beams"]):
                beams = {case["beams"][c] for c in label}
            else:
                raise ValueError(f"Bad candidate on card {i}")
            seen[i] = (case,label,beams)
    if not seen:
        raise ValueError("Empty review")
    return seen


def classify(label, beams, pred):
    if label=="U":
        return "unknown"
    if pred is None:
        return "tn" if label=="N" else "miss"
    if label=="N":
        return "false_alarm"
    return "correct" if pred in beams else "wrong_cluster"


def ratio(n,d):
    return n/d if d else None


def summarize(c):
    tp = c["correct"]
    wrong = c["false_alarm"]+c["wrong_cluster"]
    assigned = tp+wrong
    positive = tp+c["wrong_cluster"]+c["miss"]
    n = positive+c["false_alarm"]+c["tn"]
    return dict(reviewed=n+c["unknown"],unknown=c["unknown"],evaluated=n,positive=positive,
                negative=n-positive,assigned=assigned,correct=tp,wrong_cluster=c["wrong_cluster"],
                false_alarm=c["false_alarm"],miss=c["miss"],tn=c["tn"],
                precision=ratio(tp,assigned),recall=ratio(tp,positive),
                f1=ratio(2*tp,assigned+positive),coverage=ratio(assigned,n),
                wrong_per_evaluable=ratio(wrong,n),wrong_per_assignment=ratio(wrong,assigned))


def score(path, cards, source, predictions, output):
    refs = review(path,cards,source)
    counts = {k:Counter() for k in ("L1","L2","L3","L4","L5")}
    details = []
    for i,(case,label,beams) in sorted(refs.items()):
        p = predictions[(case["frame"],case["track_id"])]
        if int(p["scan"])!=case["scan"]:
            raise ValueError("Scan mismatch")
        row = dict(id=i,frame=case["frame"],track_id=case["track_id"],stratum=case["stratum"],
                   label=label,source=source,reference_beams="|".join(map(str,sorted(beams))),
                   candidate_beam=p["beam"])
        for k,c in counts.items():
            pred = int(p["beam"]) if p[k]=="accept" else None
            row[k] = classify(label,beams,pred)
            c[row[k]] += 1
        details.append(row)
    table(output,details,list(details[0]))
    return {k:summarize(c) for k,c in counts.items()}
