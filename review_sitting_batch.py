"""Build a private local viewer. Raw JPEGs stay on D, with optional SVG overlays."""
import base64,csv,json
from collections import Counter
from run_sitting_batch import ROOT,DATA,SCENES,read,checksum
from run_semantic2d_joint_lobby import verified,Path
import numpy as np

def rows(p):
    with p.open(encoding='utf-8-sig') as fp: return list(csv.DictReader(fp))

def build(task):
    cfg=verified(task)
    out=task/'pass1'
    extra={r['code']+'_'+r['row']:r for r in rows(task/'offline_timing.csv') if r['offline']=='candidate'}
    extra_points=read(task/'offline_points.json')
    cards=[]
    counts=Counter()
    for job in cfg['jobs']:
        code=job['code']
        d=DATA/SCENES[code]
        meta=read(d/'export.json')
        for file in ['poses.npy','projection.npz','export.json']:
            if checksum(d/file)!=job['files'][file]['sha']: raise ValueError(file)
        for file in ['images.bin','data.npz']:
            if checksum(d/file)!=meta['hashes'][file]: raise ValueError(file)
        a=np.load(d/'poses.npy')
        b=np.load(d/'projection.npz')['beams']
        idx=np.load(d/'data.npz')['images']
        examples={int(r['row']) for r in rows(out/(code+'_review.csv'))}
        with (d/'images.bin').open('rb') as fp:
            for p in rows(out/(code+'_poses.csv')):
                i,f=int(p['row']),int(p['frame'])
                if p['sitting']=='1' and p['clear']=='1': counts[p['reason']]+=1
                if p['sitting']=='0' and i not in examples: continue
                _,_,offset,n=idx[f]
                fp.seek(offset)
                jpeg=base64.b64encode(fp.read(n)).decode()
                lo,hi=np.searchsorted(b[:,0],[f,f+1])
                hits=set(map(int,p['beams'].split()))
                points=[[round(x,1),round(y,1),int(k in hits)] for _,k,_,x,y,_,_ in b[lo:hi]]
                pose=np.c_[a[i,1:35].reshape(17,2),a[i,35:]].round(2).tolist()
                key=code+'_'+str(i)
                cards.append(dict(p=p,jpeg=jpeg,points=points,pose=pose,offline=extra.get(key),alt=extra_points.get(key)))
    cards.sort(key=lambda x:tuple(-int(x['p'][k]) for k in ['strict','sitting','clear','in_box']))
    page=Path(__file__).with_name('sitting_review.html').read_text(encoding='utf8')
    (task/'review.html').write_text(page.replace('__LOCAL_CARDS__',json.dumps(cards,separators=(',',':'),allow_nan=False)),encoding='utf8')
    print(task/'review.html',len(cards),counts)
if __name__=='__main__':
    build(Path(read(ROOT/'latest.json')['run']))
