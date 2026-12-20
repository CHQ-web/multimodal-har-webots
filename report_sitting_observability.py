"""Join exact semantic references only after both raw-beam replays have passed."""
from pathlib import Path
import argparse
import csv
import numpy as np
from align_floor_lidar_labels import CLASSES
from run_sitting_observability import OUT, FLOORS_ROOT, read, verified, checksum
from real_data import table, write_json

REGIONS = ('expanded','box','leg','exclusive','relaxed','parent','parent_leg')
GROUPS = ('L8','L11-D')
FURNITURE = {'Chair','Table','Sofa'}


def rows(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def counts(mask, labels, known):
    if not known:
        return -1, -1
    return int((mask & (labels==4)).sum()), int((mask & np.isin(labels,[1,6,7])).sum())


def selected(k, labels, known):
    if k<0:
        return 'reject'
    return CLASSES[labels[k]] if known else 'unknown'


def summarize(group):
    known = [r for r in group if r['known']]
    result = dict(n=len(group), scans=sum(r['scan']>=0 for r in group), known=len(known),
                  pairs=sum(r['pairs']>0 for r in known),
                  leg_returns=sum(r['leg_beams']>0 for r in known),
                  furniture_leg=sum(r['leg_furniture']>0 for r in known))
    for key in REGIONS:
        result[key] = sum(r[key+'_person']>0 for r in known)
    for g in GROUPS:
        result[g+'_accepted'] = sum(r[g+'_label']!='reject' for r in group)
        for name in ['unknown','Person','Sofa','Table','Chair']:
            result[g+'_'+name] = sum(r[g+'_label']==name for r in group)
        result[g+'_miss_in_parent'] = sum(r['parent_leg_person']>0 and
                                          r[g+'_label'] in FURNITURE for r in known)
    return result


def audit(task, review):
    cfg = verified(task)
    joint = Path(cfg['joint'])
    src = read(FLOORS_ROOT/'report/sources.json')['runs']
    manifest = joint/review/'manifest.csv'
    audit_record = read(manifest.parent/'audit.json')
    if (checksum(manifest)!=audit_record['products']['manifest.csv'] or
            checksum(joint/'pass1/windows.npz')!=audit_record['window_sha'] or
            'reviewed_'+audit_record['extra'][:16]!=review):
        raise ValueError('Review version mismatch')
    with np.load(joint/'pass1/windows.npz') as z:
        ids, frames = z['window_id'],z['frame']
    output, stats, label_hashes = [], [], {}
    for job in cfg['jobs']:
        n = job['floor']
        label = FLOORS_ROOT.parent/job['sequence']/'point_labels/reference.npz'
        label_hashes[str(n)] = checksum(label)
        if label_hashes[str(n)]!=src[str(n)]['labels']:
            raise ValueError('Unexpected semantic reference')
        with np.load(label) as z:
            labels, idx = z['labels'],z['source_index']
        with np.load(task/f'pass1/masks{n}.npz') as z:
            bits = np.unpackbits(z['bits'],axis=1,count=int(z['width'])).astype(bool)
            fields = z['fields']
        obs = rows(task/f'pass1/observations{n}.csv')
        for tid in job['ids']:
            windows = {}
            approved = set()
            for r in rows(manifest):
                if r['scene']==f'F{n}' and int(r['track_id'])==tid and r['action']=='Sitting' and r['identity']=='Same':
                    i = int(r['array_index'])
                    if ids[i]!=r['window_id']:
                        raise ValueError('Window mismatch')
                    windows[r['window_id']] = set(frames[i].tolist())
                    if r['split']=='floor_reviewed':
                        approved.add(r['window_id'])
            if not windows:
                raise ValueError('Missing reviewed windows')
            seen = set()
            group = []
            for r, flags in zip(obs,bits,strict=True):
                if int(r['track'])!=tid:
                    continue
                j,f = int(r['scan']),int(r['frame'])
                if r['mode']=='online':
                    seen.add(f)
                known = j>=0 and idx[j]>=0
                lab = labels[j] if known else None
                if known and (lab.min()<0 or lab.max()>=len(CLASSES)):
                    raise ValueError('Invalid class')
                mask = dict(zip(fields,flags.T,strict=True))
                mask['parent_leg'] = mask['parent'] & mask['leg']
                keys = [k for k,v in windows.items() if f in v]
                item = dict(r,track=tid,frame=f,scan=j,known=int(known),pairs=int(r['pairs']),
                            sitting=int(bool(keys)),approved=int(any(k in approved for k in keys)),
                            windows='|'.join(keys))
                for key in REGIONS:
                    m = mask[key]
                    item[key+'_beams'] = int(m.sum())
                    item[key+'_person'],item[key+'_furniture'] = counts(m,lab,known)
                item['leg_person_ids'] = ' '.join(map(str,np.flatnonzero(mask['leg'] & (lab==4)))) if known else ''
                for g in GROUPS:
                    item[g+'_label'] = selected(int(r[g]),lab,known) if r['mode']=='online' else 'offline'
                output.append(item)
                group.append(item)
            if set.union(*windows.values())-seen:
                raise ValueError('Missing target frame')
            for mode in ('online','offline'):
                subset = [r for r in group if r['mode']==mode]
                for key in ('full','sitting','approved',*windows):
                    selected_rows = [r for r in subset if key=='full' or r.get(key) or key in r['windows'].split('|')]
                    values = summarize(selected_rows)
                    if mode=='offline':
                        values = {k:(None if k.startswith(GROUPS) or k.startswith('parent') else v)
                                  for k,v in values.items()}
                    stats.append(dict(floor=n,track=tid,mode=mode,scope=key,**values))
    dest = task/('report_'+review[9:])
    dest.mkdir(exist_ok=True)
    for name, records in [('observations',output),('summary',stats)]:
        table(dest/(name+'.csv'),records,list(records[0]))
    write_json(dest/'receipt.json',dict(verification=checksum(task/'verification.json'),labels=label_hashes,
            report=checksum(Path(__file__)),manifest=checksum(manifest),evaluation_only=True,
            products={p.name:checksum(p) for p in dest.glob('*.csv')}))
    print(dest)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--review',default='reviewed_d5d4bda80c64af06')
    args = parser.parse_args()
    audit(Path(read(OUT/'latest.json')['run']),args.review)
