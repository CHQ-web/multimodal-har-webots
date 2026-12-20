"""Independent grid, timing and proposal checks plus a fixed-score top-1 diagnostic."""
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
from ost_floor_l12.candidates import GROUPS,associate,choose
from report_semantic2d_floor_l12 import ALL,OUT,FLOORS_ROOT,verified,read,rows,checksum,write_json,selected


def verify():
    task = Path(read(OUT/'latest.json')['run'])
    cfg = verified(task)
    dest = task/'report'
    proof = read(dest/'receipt.json')
    if proof['proof']!=checksum(task/'verification.json'):
        raise ValueError('Wrong report')
    for k,v in proof['products'].items():
        if checksum(dest/(k+'.csv'))!=v:
            raise ValueError('Changed report')
    totals = {k:Counter() for k in ('all','sitting','strict')}
    for job in cfg['jobs']:
        n = job['floor']
        inputs = job['files']
        for meta in inputs.values():
            if checksum(Path(meta['path']))!=meta['sha']:
                raise ValueError('Changed source')
        dt = read(Path(inputs['sensors']['path']))['scan']['time_increment']
        with np.load(inputs['scans']['path']) as z:
            valid,clock = z['valid'],z['stamp_ns']
        label = FLOORS_ROOT.parent/job['sequence']/'point_labels/reference.npz'
        if checksum(label)!=read(FLOORS_ROOT/'report/sources.json')['runs'][str(n)]['labels']:
            raise ValueError('Changed semantic reference')
        with np.load(label) as z:
            labels,source = z['labels'],z['source_index']
        byframe = defaultdict(list)
        for r in rows(dest/'observations.csv'):
            if int(r['floor'])==n:
                byframe[int(r['frame'])].append(r)
        log = defaultdict(list)
        for r in rows(task/f'pass1/proposals{n}.csv'):
            opt = {k:(int(v) if k in ('start','end','rank','history') or k.endswith('_beam') else float(v))
                   for k,v in r.items() if k not in ('scan','track_id','frame','rgb_ns')}
            log[int(r['frame']),int(r['track_id'])].append(opt)
        for f,batch in byframe.items():
            opts = [log[f,int(r['track_id'])] for r in batch]
            top1 = choose([q[:1] for q in opts],'A')
            used = {g:set() for g in GROUPS}
            for r,p,q,short in zip(batch,associate(opts),top1,opts,strict=True):
                t,j = int(r['rgb_ns']),int(r['scan'])
                for g in ALL:
                    k = int(r[g])
                    if g in GROUPS and p[g]!=k:
                        raise ValueError('Assignment mismatch')
                    if k<0:
                        continue
                    if j<0 or not valid[j,k] or not 0<=t-int(clock[j])-round(k*dt*1e9)<=50_000_000:
                        raise ValueError('Stale or invalid beam')
                    if g in GROUPS:
                        a = short[int(r[g+'_rank'])-1]['start']
                        if a in used[g]:
                            raise ValueError('Reused cluster')
                        used[g].add(a)
                b = -1 if q is None else q['A_beam']
                name = selected(b,labels[j] if j>=0 else None,j>=0 and source[j]>=0)
                for key,c in totals.items():
                    if key!='all' and (not int(r['sitting']) or (key=='strict' and not r['strict'])):
                        continue
                    c['observations']+=1
                    c['top1_'+name]+=1
                    c['top3_'+r['L12-A_label']]+=1
                    c['changed']+=int(b!=int(r['L12-A']))
                    c['shared_person']+=int(b==int(r['L12-A']) and name=='Person')
                    if key=='strict':
                        c['rank_'+r['strict_rank']]+=1
    if tuple(c['observations'] for c in totals.values())!=(8704,998,31):
        raise ValueError('Cohort drift')
    result = dict(status='PASS',report=checksum(dest/'receipt.json'),script=checksum(Path(__file__)),
                  diagnostic='Fixed A scores with only first-ranked cluster versus top three',results=totals)
    write_json(dest/'top1_check.json',result)
    print(totals)


if __name__=='__main__':
    verify()
