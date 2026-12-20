"""PyCharm entry point for frozen L14-A through D."""
from run_serc86 import BASE,D,verified,execute,lock,frozen,read,checksum,HERE
PREV=BASE/'results/serc86_v1/run_20261220_212112_735105'
ROOT=BASE/'results/serc_l14_v1'

def run():
    upstream=verified(PREV)['files']
    files={k:upstream[k] for k in ['poses','meta','coverage','data','cal']}
    od=BASE/'processed/serc_l14_v1'
    files.update(candidates=frozen(PREV/'pass1/candidates.csv'),windows=frozen(PREV/'pass1/visual_windows.csv'),
                 rgb=frozen(D/'images.bin'),odom=frozen(od/'odom.npz'),receipt=frozen(od/'odom.json'))
    proof=read(od/'odom.json')
    meta=read(D/'export.json')
    if not (files['odom']['sha']==proof['sha'] and proof['frames']==[['odom','base_link']] and
            files['rgb']['sha']==meta['hashes']['images.bin'] and proof['bag']==meta['hashes'][D.name+'.bag']
            and proof['script']==checksum(HERE/'export_serc_l14_odom.py')):
        raise ValueError('Data provenance')
    sources=[('ost_serc_l14/eval.py','eval.py'),('ost_serc_l14/fusion.py','fusion.py'),
             ('ost_floor_l10/temporal.py','temporal.py'),('ost_floor_furniture/model.py','background.py'),
             ('export_serc_l14_odom.py','export_serc_l14_odom.py')]
    for name in ['screen.py','model.py','splitter.py','semantic2d_calibration.py','geometry.py','real_data.py']:
        sources.append((PREV/'snapshot'/name,name))
    for zero in [False,True]:
        dest=ROOT/'zero_dx' if zero else ROOT
        with lock(dest):
            task=execute(dest,'SERC 86 L14 causal association and odometry',dict(files=files,zero_dx=zero),sources,'observations')
            print((task/'pass1/groups.csv').read_text(encoding='utf-8-sig'))
if __name__=='__main__': run()
