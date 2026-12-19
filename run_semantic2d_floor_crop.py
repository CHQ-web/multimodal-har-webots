"""Frozen GPU crop cache followed by two Open-ScientistTwo ablation passes."""
import argparse
from datetime import datetime
from pathlib import Path
import shutil

from run_semantic2d_floor_visual import (DATA, RESULTS, FLOORS, VIS, BASE, HERE, REV, OST,
                                       engine, lock, checksum, read, write_json)
from semantic2d_crop_cache import collect, BLOCK, path_for

CROP = 'crop_abc_v1'


def run(no, audits):
    name, n = FLOORS[no]
    root = DATA/name
    src, out = root/VIS, RESULTS/name/CROP
    v = read(src/'verification.json')
    if (v['status'] != 'PASS' or v['sequence'] != name or v['score']['frames'] != n
            or v['score']['audit_sha256'] != checksum(src/'audit.json')):
        raise ValueError('Baseline not verified')
    lobby = BASE/'results/semantic2d_crop_ablation_v1'
    ref = read(lobby/'summary.json')
    for f,h in [('semantic2d_crop_cache.py',read(lobby/'cache_config.json')['code_sha256']),
                ('semantic2d_crop_ablation.py',ref['code_sha256']),('mot_crop_ablation.py',ref['recovery_sha256'])]:
        if checksum(HERE/f) != h:
            raise ValueError('Lobby code changed: '+f)
    with lock(out):
        collect(root, out, 0)
        job = out/'ost'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        snap = job/'snapshot'
        snap.mkdir(parents=True)
        shutil.copyfile(HERE/'ost_floor_crop/eval.py',snap/'eval.py')
        paths = [src/'verification.json',src/'audit.json',src/'config.json',src/'summary.json',
                 out/'runtime.json',out/'cache_config.json', Path(__file__).resolve()]
        paths.extend(HERE/file for file in ('real_data.py','extract_semantic2d.py','extract_mot.py',
                     'semantic2d_crop_cache.py','semantic2d_crop_ablation.py','mot_crop_ablation.py',
                     'recover_occluded_pose.py','webots_pose_association.py'))
        chunks=[path_for(out,i) for i in range(0,n,BLOCK)]
        write_json(snap/'config.json',dict(sequence=name,frames=n,project=str(HERE),root=str(root),out=str(out),
                   engine=REV,hashes={str(p):checksum(p) for p in paths},crops={p.name:checksum(p) for p in chunks}))
        write_json(snap/'task_spec.json',dict(title='Semantic2D fixed-track pose recovery',
                   primary_metric='c_coverage_pct',higher_is_better=True,eval_timeout=900))
        frozen = {p.name:checksum(p) for p in snap.iterdir()}
        protected = audits.hashes(snap)
        passes=[]
        for i in [1,2]:
            print('Open-ScientistTwo',name,'pass',i,flush=True)
            score=audits.evaluate(snap,mode='full',split='validation')
            audits.protect(snap,protected)
            if frozen != {p.name:checksum(p) for p in snap.iterdir()}:
                raise ValueError('Modified task')
            for file,h in score['products'].items():
                if checksum(out/file)!=h:
                    raise ValueError('Output changed: '+file)
            write_json(job/f'pass{i}.json',score)
            passes.append(score)
        if passes[0]!=passes[1] or score['summary']!=checksum(out/'summary.json'):
            raise ValueError('Replay mismatch')
        proof=dict(status='PASS',engine=REV,run=str(job),sequence=name,passes=2,snapshot=frozen,
                   summary=score['summary'],baseline=v['score']['products'],development_only=True)
        write_json(job/'verification.json',proof)
        write_json(out/'verification.json',proof)
        print('Verified',out,score['groups'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--floor',type=int,choices=[4,8])
    args=p.parse_args()
    audits=engine(OST.resolve())
    for no in [args.floor] if args.floor else [8,4]:
        run(no,audits)
