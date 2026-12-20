"""Use the PyCharm interpreter and the pinned local Open-ScientistTwo audit engine."""
from fetch_sitting_batch import SCENES,DATA
from run_semantic2d_joint_lobby import BASE,HERE,read,execute,frozen,lock,checksum
ROOT=BASE/'results/semantic2d_screen_v1'

def main():
    jobs=[]
    reference=None
    for code,name in SCENES.items():
        d=DATA/name
        files={k:frozen(d/k) for k in ['download.json','export.json','coverage.json','projection.npz','pose.json','poses.npy']}
        m=read(d/'export.json')
        if reference is None: reference=sorted(m['tf'])
        if sorted(m['tf'])!=reference: raise ValueError('Changed sensor mount')
        if (read(d/'pose.json')['script']!=checksum(HERE/'pose_sitting_batch.py') or
            read(d/'coverage.json')['calibration']!=checksum(BASE/'results/semantic2d_calibration_v1/summary.json')):
            raise ValueError('Changed projection or GPU code')
        jobs.append(dict(code=code,name=name,files=files))
    sources=[('ost_batch_sitting/eval.py','eval.py'),('ost_batch_sitting/screen.py','screen.py'),
             ('ost_semantic_windows/model.py','model.py'),('ost_floor_l9/splitter.py','splitter.py'),
             ('real_data.py','real_data.py'),('pose_sitting_batch.py','pose_sitting_batch.py'),
             ('fetch_sitting_batch.py','fetch_sitting_batch.py'),('unpack_sitting_batch.py','unpack_sitting_batch.py')]
    with lock(ROOT):
        task=execute(ROOT,'Semantic2D sitting discovery, no training',dict(jobs=jobs),sources,'observations')
        print((task/'pass1/coverage.csv').read_text(encoding='utf-8-sig'))

if __name__=='__main__': main()
