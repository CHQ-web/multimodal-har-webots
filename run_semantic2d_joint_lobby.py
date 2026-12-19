"""Common local OST double-replay runner and lobby association entry point."""
from datetime import datetime
from pathlib import Path
import shutil
from run_semantic2d_floor_l11 import (ROOT as FLOORS_ROOT,FLOORS,OST,REV,HERE,engine,lock,
                                         read,write_json,checksum)
from real_data import BASE
from run_semantic2d_windows import PREVIOUS
from semantic2d_sitting_cache import ASSOC,WINDOWS,REVIEW

ROOT=BASE/'processed/semantic2d_joint_v1'
LOBBY=ROOT/'lobby'
NAME='2024-04-04-12-16-41'


def verified(src):
    proof=read(src/'verification.json')
    if proof['status']!='PASS' or proof['passes']!=2:
        raise ValueError('Unverified '+str(src))
    for f,h in proof['snapshot'].items():
        if checksum(src/'snapshot'/f)!=h:
            raise ValueError('Changed upstream snapshot '+f)
    for i in [1,2]:
        out=src/f'pass{i}'
        if checksum(out/'summary.json')!=proof['summary']:
            raise ValueError('Changed summary')
        for f,h in read(out/'summary.json')['products'].items():
            if checksum(out/f)!=h:
                raise ValueError('Changed product '+f)
    return read(src/'snapshot/config.json')


def frozen(p):
    return dict(path=str(p),sha=checksum(p))


def execute(root,title,cfg,sources,metric):
    audits=engine(OST.resolve())
    task=root/datetime.now().strftime('run_%Y%m%d_%H%M%S_%f')
    snap=task/'snapshot'
    snap.mkdir(parents=True)
    for src,key in sources:
        shutil.copyfile(HERE/src,snap/key)
    write_json(snap/'config.json',dict(cfg,engine=REV))
    write_json(snap/'task_spec.json',dict(title=title,primary_metric=metric,higher_is_better=True,eval_timeout=1800))
    hashes={p.name:checksum(p) for p in snap.iterdir()}
    protect=audits.hashes(snap)
    for i in (1,2):
        print('Open-ScientistTwo',task,'pass',i,flush=True)
        result=audits.evaluate(snap,mode='full',split='validation')
        audits.protect(snap,protect)
        if i==1:
            first=result
        if (first!=result or result!=read(task/f'pass{i}/summary.json') or
                hashes!={p.name:checksum(p) for p in snap.iterdir()}):
            raise ValueError('Replay mismatch')
    receipt=dict(status='PASS',engine=REV,run=str(task),passes=2,snapshot=hashes,
                 summary=checksum(task/'pass1/summary.json'),development_only=True)
    write_json(task/'verification.json',receipt)
    verified(task)
    write_json(root/'latest.json',receipt)
    print('PASS',task,result[metric],flush=True)
    return task


def run():
    base=verified(ASSOC)['files']
    prev=verified(PREVIOUS)['files']
    meta=read(ASSOC/'pass1/summary.json')
    d=BASE/'processed/semantic2d_calibration_v1'
    files=dict(model=base['model'],scans=base['scans'],pose=prev['poses'],matches=prev['matches'],
               prior=frozen(PREVIOUS/'pass1/decisions.csv'),sensors=frozen(d/'sensors.json'),odom=frozen(d/'odom.npz'))
    cfg=dict(sequence=NAME,frames=13522,rows=33165,shift=meta['calibration']['deploy_shift_px'],files=files)
    sources=[('ost_semantic_joint/lobby.py','eval.py'),('ost_semantic2d/model.py','geometry.py'),
             ('ost_floor_l9/splitter.py','splitter.py'),('ost_floor_l10/temporal.py','temporal.py'),
             ('ost_floor_l11/uncertainty.py','uncertainty.py'),('ost_floor_furniture/model.py','model.py'),
             ('semantic2d_calibration.py','semantic2d_calibration.py'),('real_data.py','real_data.py')]
    for name,_ in FLOORS.values():
        proof=read(FLOORS_ROOT/name/'latest.json')
        if any(checksum(HERE/src)!=proof['snapshot'][key] for src,key in sources if key!='eval.py'):
            raise ValueError('Inconsistent algorithm')
    with lock(LOBBY):
        execute(LOBBY,'Semantic2D lobby L8 and L11-D',cfg,sources,'rows')


if __name__=='__main__':
    run()
