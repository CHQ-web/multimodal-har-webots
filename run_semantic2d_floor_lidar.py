"""Freeze two independent floor sequences for Open-ScientistTwo L1-L5 replays."""
from datetime import datetime
import shutil
from pathlib import Path
from run_semantic2d_floor_visual import (BASE,DATA,RESULTS,VIS,FLOORS,OST,engine,REV,HERE,
                                        checksum,write_json,read,lock)
from run_semantic2d_floor_crop import CROP

ROOT=RESULTS/'lidar_l1_l5_v1'


def run(no, audits):
    name,n=FLOORS[no]
    root,res=DATA/name,RESULTS/name
    crop=res/CROP
    origin=root/VIS
    calib=read(res/'floor_validation.json')
    inputs=read(res/'summary.json')
    proof=read(crop/'verification.json')
    summary=read(crop/'summary.json')
    if (proof['status']!='PASS' or proof['summary']!=checksum(crop/'summary.json') or
        inputs['sequence']!=name or not calib['spatial']['lobby_geometry_equal'] or
        calib['hashes']['summary.json']!=checksum(res/'summary.json')):
        raise ValueError('Unverified inputs')
    files=dict(model=(BASE/'results/semantic2d_calibration_v1/summary.json',calib['spatial']['lobby_sha256']),
               scans=(root/'semantic2d/scans.npz',inputs['source_hashes']['scans.npz']),
               sync=(res/'sync.csv',calib['hashes']['sync.csv']),
               pose=(crop/'poses_C.jsonl',summary['sha256']['poses_C.jsonl']),
               baseline=(origin/'poses.jsonl',proof['baseline']['poses.jsonl']))
    task=ROOT/name/datetime.now().strftime('run_%Y%m%d_%H%M%S_%f')
    snap=task/'snapshot'
    snap.mkdir(parents=True)
    for src,dst in [('ost_floor_lidar/eval.py','eval.py'),('ost_semantic2d/model.py','geometry.py'),
                    ('ost_lidar/model.py','model.py'),('real_data.py','real_data.py'),
                    ('semantic2d_calibration.py','semantic2d_calibration.py')]:
        shutil.copyfile(HERE/src,snap/dst)
    write_json(snap/'config.json',dict(files={k:dict(path=str(p),sha=h) for k,(p,h) in files.items()},
               sequence=name,engine=REV,floor=no,frames=n,count=inputs['scans'],shift=calib['spatial']['shift_px'],
               rows=summary['groups'][0]['track_rows']))
    write_json(snap/'task_spec.json',dict(title='Semantic2D floor association',primary_metric='l1_coverage',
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
