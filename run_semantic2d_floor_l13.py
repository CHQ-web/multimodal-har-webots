"""Two isolated OST runs. Each trains on one floor and scores the other."""
from pathlib import Path
from prepare_floor_l13 import OUT,FEATURES,verified,execute,lock,read,frozen,checksum,HERE
from run_semantic2d_floor_l12 import FLOORS_ROOT


def run():
    features = Path(read(FEATURES/'latest.json')['run'])
    cfg = verified(features)
    jobs = {j['floor']:j for j in cfg['jobs']}
    prior = Path(cfg['prior'])
    if checksum(HERE/'ost_floor_l12/candidates.py')!=read(prior/'verification.json')['snapshot']['candidates.py']:
        raise ValueError('Changed assignment implementation')
    src = [('ost_floor_l13/eval.py','eval.py'),('ost_floor_l13/learn.py','learn.py'),
           ('ost_floor_l12/candidates.py','candidates.py'),('real_data.py','real_data.py')]
    refs = read(FLOORS_ROOT/'report/sources.json')['runs']
    for source,target in [(4,8),(8,4)]:
        label = FLOORS_ROOT.parent/jobs[source]['sequence']/'point_labels/reference.npz'
        if checksum(label)!=refs[str(source)]['labels']:
            raise ValueError('Wrong source label hash')
        files = dict(source=frozen(features/f'pass1/floor{source}.npz'),
                     target=frozen(features/f'pass1/floor{target}.npz'),source_labels=frozen(label))
        dest = OUT/f'eval{target}'
        with lock(dest):
            execute(dest,f'L13 training on floor {source} and validation on {target}',
                    dict(source=source,target=target,files=files),src,'observations')


if __name__=='__main__':
    run()
