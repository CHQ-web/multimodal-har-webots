"""Frozen paired Engineering L11 replay through Open-ScientistTwo."""
from datetime import datetime
from pathlib import Path
import shutil
from run_semantic2d_floor_l10 import (ROOT as PRIOR, RESULTS, DATA, FLOORS, read, checksum,
                                      write_json, engine, OST, REV, HERE, lock)

ROOT=RESULTS/'lidar_l11_v1'


def run(no,audits):
    name,n=FLOORS[no]
    proof=read(PRIOR/name/'latest.json')
    old=Path(proof['run'])
    prior=old/'pass1/decisions.csv'
    if (proof['status']!='PASS' or proof['passes']!=2 or proof['engine']!=REV or
            checksum(old/'snapshot/config.json')!=proof['snapshot']['config.json'] or
            checksum(old/'pass1/summary.json')!=proof['summary'] or
            checksum(prior)!=read(old/'pass1/summary.json')['products'][prior.name] or
            checksum(old/'pass2/decisions.csv')!=checksum(prior)):
        raise ValueError('Invalid L10 verification')
    cfg=read(old/'snapshot/config.json')
    if (cfg['floor'],cfg['sequence'],cfg['frames'])!=(no,name,n):
        raise ValueError('Wrong prior')
    if checksum(HERE/'ost_floor_furniture/model.py')!=proof['snapshot']['model.py']:
        raise ValueError('L8 gate changed')
    cfg['files']['l10']=dict(path=str(prior),sha=checksum(prior))
    task=ROOT/name/datetime.now().strftime('run_%Y%m%d_%H%M%S_%f')
    snap=task/'snapshot'
    snap.mkdir(parents=True)
    for src in ['ost_floor_l11/eval.py','ost_floor_l11/uncertainty.py','ost_floor_l10/temporal.py','ost_floor_l9/splitter.py','ost_floor_furniture/model.py',
                'real_data.py','semantic2d_calibration.py']:
        shutil.copyfile(HERE/src,snap/Path(src).name)
    shutil.copyfile(HERE/'ost_semantic2d/model.py',snap/'geometry.py')
    for k in ('temporal.py','splitter.py','geometry.py','model.py','semantic2d_calibration.py'):
        if checksum(snap/k)!=proof['snapshot'][k]:
            raise ValueError('Frozen dependency changed: '+k)
    write_json(snap/'config.json',cfg)
    write_json(snap/'task_spec.json',dict(title='Semantic2D adaptive leg uncertainty',primary_metric='l11d_coverage',
               higher_is_better=True,eval_timeout=900))
    frozen={p.name:checksum(p) for p in snap.iterdir()}
    protect=audits.hashes(snap)
    passes=[]
    for i in [1,2]:
        print('Open-ScientistTwo',task,'pass',i,flush=True)
        metric=audits.evaluate(snap,mode='full',split='validation')
        audits.protect(snap,protect)
        out=task/f'pass{i}'
        if (frozen!={p.name:checksum(p) for p in snap.iterdir()} or metric!=read(out/'summary.json') or
                any(h!=checksum(out/f) for f,h in metric['products'].items())):
            raise ValueError('Invalid snapshot or outputs')
        passes.append(metric)
    if passes[0]!=passes[1] or checksum(task/'pass1/summary.json')!=checksum(task/'pass2/summary.json'):
        raise ValueError('Replay mismatch')
    receipt=dict(status='PASS',engine=REV,driver=checksum(Path(__file__)),sequence=name,run=str(task),
                 snapshot=frozen,passes=2,summary=checksum(task/'pass1/summary.json'),verified_for_fusion=False)
    write_json(task/'verification.json',receipt)
    write_json(task.parent/'latest.json',receipt)
    print('PASS',no,metric['status'],{k:v['accepted'] for k,v in metric['groups'].items()},flush=True)


if __name__=='__main__':
    with lock(ROOT):
        audits=engine(OST.resolve())
        for floor in (8,4):
            run(floor,audits)
