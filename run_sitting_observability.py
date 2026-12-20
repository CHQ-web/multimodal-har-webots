"""Replay all 16 tracks with reviewed sitting intervals. No beam labels in OST."""
from pathlib import Path
from run_semantic2d_joint_lobby import (ROOT, FLOORS_ROOT, FLOORS, HERE, execute,
                                         verified, frozen, lock, read, checksum)

OUT = FLOORS_ROOT.parent / 'sitting_observability_v1'
TARGETS = {4: [0, 1, 2, 3], 8: [1, 3, 7, 9, 11, 19, 39, 40, 41, 47, 50, 57]}


def run():
    joint = Path(read(ROOT/'latest.json')['run'])
    scenes = verified(joint)['scenes']
    jobs = []
    for no, ids in TARGETS.items():
        name, n = FLOORS[no]
        old = Path(read(FLOORS_ROOT/name/'latest.json')['run'])
        cfg = verified(old)
        scene = next(s for s in scenes if s['code'] == f'F{no}')
        files = {k: cfg['files'][k] for k in ('prior','model','pose','scans','sensors')}
        files['decisions'] = frozen(old/'pass1/decisions.csv')
        for k in ('pose','scans','sensors','decisions'):
            if files[k]['sha'] != scene['files'][k]['sha']:
                raise ValueError('Mismatched joint source '+k)
        receipt = read(old/'verification.json')
        for src, key in [('ost_semantic2d/model.py','geometry.py'),
                         ('semantic2d_calibration.py','semantic2d_calibration.py'),
                         ('ost_floor_l9/splitter.py','splitter.py')]:
            if checksum(HERE/src) != receipt['snapshot'][key]:
                raise ValueError('Changed dependency '+key)
        if (cfg['sequence'], cfg['frames']) != (name,n):
            raise ValueError('Scene mismatch')
        jobs.append(dict(floor=no, sequence=name, ids=ids, files=files, shift=cfg['shift']))
    sources = [('ost_observability/eval.py','eval.py'), ('real_data.py','real_data.py'),
               ('ost_semantic2d/model.py','geometry.py'), ('ost_floor_l9/splitter.py','splitter.py'),
               ('semantic2d_calibration.py','semantic2d_calibration.py')]
    with lock(OUT):
        return execute(OUT,'Raw 2D scans near tracked legs',dict(jobs=jobs, joint=str(joint)),
                       sources,'online_observations')


if __name__ == '__main__':
    run()
