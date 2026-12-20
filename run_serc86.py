"""Frozen SERC subset from the first five-scene screen. No training."""
from run_semantic2d_joint_lobby import BASE,HERE,Path,verified,execute,lock,frozen,read,checksum
from fetch_sitting_batch import DATA,SCENES

PREV=BASE/'results/semantic2d_screen_v1/run_20261220_184627_416765'
ROOT=BASE/'results/serc86_v1'
D=DATA/SCENES['SE']

def main():
    job=next(q for q in verified(PREV)['jobs'] if q['code']=='SE')
    f=job['files']
    for item in f.values():
        if checksum(Path(item['path']))!=item['sha']: raise ValueError('Previous source changed')
    files=dict(poses_csv=frozen(PREV/'pass1/SE_poses.csv'),meta=f['export.json'],coverage=f['coverage.json'],
               poses=f['poses.npy'],data=frozen(D/'data.npz'),cal=frozen(BASE/'results/semantic2d_calibration_v1/summary.json'))
    if files['data']['sha']!=read(D/'export.json')['hashes']['data.npz'] or files['cal']['sha']!=read(D/'coverage.json')['calibration']:
        raise ValueError('Source hash')
    sources=[('ost_serc86/eval.py','eval.py'),('ost_semantic2d/model.py','geometry.py'),
             ('semantic2d_calibration.py','semantic2d_calibration.py')]
    for name in ['screen.py','splitter.py','model.py','real_data.py']:
        sources.append((PREV/'snapshot'/name,name))
    with lock(ROOT):
        task=execute(ROOT,'SERC 86 raw and labelled beam audit',dict(files=files),sources,'observations')
        print(read(task/'pass1/summary.json'))

if __name__=='__main__': main()
