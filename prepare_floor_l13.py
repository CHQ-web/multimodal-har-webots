"""Extract per-beam inputs from frozen L12 shortlists without any semantic labels."""
from pathlib import Path
from run_semantic2d_floor_l12 import OUT as PRIOR,SHARED,HERE,read,checksum,frozen,verified,execute,lock
OUT = PRIOR.parent/'lidar_l13_v1'
FEATURES = OUT/'features'


def run():
    prev = Path(read(PRIOR/'latest.json')['run'])
    cfg = verified(prev)
    receipt = read(prev/'verification.json')
    sources = [(p,k) for p,k in SHARED if k!='uncertainty.py']
    for p,k in sources:
        if checksum(HERE/p)!=receipt['snapshot'][k]:
            raise ValueError('Changed '+k)
    for job in cfg['jobs']:
        job['files'].pop('reference')
        for name in ('proposals','decisions'):
            job['files'][name] = frozen(prev/f"pass1/{name}{job['floor']}.csv")
    sources += [('ost_floor_l13/features.py','eval.py'),('real_data.py','real_data.py')]
    with lock(FEATURES):
        return execute(FEATURES,'L13 unlabelled point features',dict(jobs=cfg['jobs'],prior=str(prev)),sources,'points')


if __name__=='__main__':
    run()
