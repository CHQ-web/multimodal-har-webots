"""Check both OST runs and render a local evidence table with the original frame."""
from pathlib import Path
import csv,base64,json
import numpy as np
from run_serc_l14 import ROOT,PREV,verified,read,checksum,D,HERE

def rows(p):
    with p.open(encoding='utf-8-sig') as f: return list(csv.DictReader(f))

def main():
    runs=[]
    for label,root in [('proposal',ROOT),('control',ROOT/'zero_dx')]:
        task=Path(read(root/'latest.json')['run'])
        cfg=verified(task)
        for v in cfg['files'].values():
            if checksum(Path(v['path']))!=v['sha']: raise ValueError('changed input')
        if cfg['zero_dx']!=(label=='control'): raise ValueError('wrong run')
        p=task/'pass1'
        dec=rows(p/'decisions.csv')
        assert len(dec)==344 and len({(x['row'],x['group']) for x in dec})==344
        for entry in rows(p/'groups.csv'):
            sub=[x for x in dec if x['group']==entry['group']]
            assert len(sub)==86 and sum(int(x['accepted']) for x in sub)==int(entry['accepted'])
            for key in ['person','nonperson','unknown','rejected']:
                assert sum(x['state']==key for x in sub)==int(entry[key])
        runs.append(dict(groups=rows(p/'groups.csv'),neighbor=rows(p/'neighbor1960.csv'),
                         beams=rows(p/'beams1960.csv'),windows=rows(p/'windows.csv'),
                         dx=read(p/'summary.json')['dx'],path=str(task)))
    verified(PREV)
    card=next(x for x in read(PREV/'pass1/overlay.json') if x['frame']==1960)
    with np.load(D/'data.npz') as data:
        _,_,off,size=data['images'][1960]
        laser=data['raw'][5601]
        assert np.array_equal(data['labels'][5601],np.full(1081,-1))
        for run in runs:
            for p in run['neighbor']:
                k=int(p['current_start'])
                p['range_m']=[round(float(x),3) for x in laser[k:k+2]]
    with (D/'images.bin').open('rb') as fp:
        fp.seek(off)
        image=base64.b64encode(fp.read(size)).decode()
    page=(HERE/'serc_l14_report.html').read_text(encoding='utf8')
    result=Path(runs[0]['path'])/'L14.html'
    result.write_text(page.replace('__JPG__',image).replace('__RUNS__',json.dumps(runs,allow_nan=False)),encoding='utf8')
    print(result,card['frame'],card['track'])

if __name__=='__main__': main()
