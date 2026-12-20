"""Open-ScientistTwo paired L12 replay for all Engineering floors."""
from pathlib import Path
from run_semantic2d_joint_lobby import FLOORS_ROOT,FLOORS,HERE,execute,verified,frozen,lock,read,checksum

OUT = FLOORS_ROOT.parent/'lidar_l12_v1'
SHARED = [('ost_semantic2d/model.py','geometry.py'), ('ost_floor_furniture/model.py','model.py'),
          ('ost_floor_l9/splitter.py','splitter.py'), ('ost_floor_l11/uncertainty.py','uncertainty.py'),
          ('semantic2d_calibration.py','semantic2d_calibration.py')]


def run():
    jobs = []
    for no,(name,n) in FLOORS.items():
        old = Path(read(FLOORS_ROOT/name/'latest.json')['run'])
        cfg = verified(old)
        receipt = read(old/'verification.json')
        if (cfg['floor'],cfg['sequence'],cfg['frames'])!=(no,name,n):
            raise ValueError('Wrong scene')
        for path,key in SHARED:
            if checksum(HERE/path)!=receipt['snapshot'][key]:
                raise ValueError('Changed dependency '+key)
        files = {k:cfg['files'][k] for k in ('scans','model','sensors','pose','odom')}
        files['reference'] = frozen(old/'pass1/decisions.csv')
        jobs.append(dict(floor=no,sequence=name,files=files,shift=cfg['shift'],frames=n,rows=cfg['rows']))
    sources = SHARED+[('real_data.py','real_data.py'),('ost_floor_l12/eval.py','eval.py'),
                      ('ost_floor_l12/candidates.py','candidates.py')]
    with lock(OUT):
        return execute(OUT,'L12 multi-candidate 2D scan association',dict(jobs=jobs),sources,'observations')


if __name__=='__main__':
    run()
