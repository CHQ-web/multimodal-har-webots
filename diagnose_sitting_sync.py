"""Optional offline sensitivity check only. No transfer of beam labels and no relabeling."""
from collections import Counter,defaultdict
from review_sitting_batch import ROOT,DATA,read,verified,Path,rows,checksum,np
from pose_sitting_batch import Geometry,project,HEIGHT,CAL,SHIFT
from real_data import table
import json
from unittest.mock import patch
import sys
HERE=Path(__file__).resolve().parent
with patch.object(sys,'path',[str(HERE/'ost_semantic_windows'),str(HERE/'ost_floor_l9'),*sys.path]):
    from ost_batch_sitting.screen import measurements,match

def run(task):
    cfg=verified(task)
    g=Geometry(read(CAL))
    records=[]
    points={}
    if checksum(HERE/'ost_batch_sitting/screen.py')!=checksum(task/'snapshot/screen.py'): raise ValueError('snapshot')
    for job in cfg['jobs']:
        d=DATA/job['name']
        if checksum(d/'data.npz')!=read(d/'export.json')['hashes']['data.npz']: raise ValueError('data')
        a=np.load(d/'poses.npy')
        by_frame=defaultdict(list)
        for i,p in enumerate(a): by_frame[int(p[0])].append(i)
        with np.load(d/'data.npz') as z:
            t,st=z['images'][:,0],z['scan_t'][:,0]
            index,labels,raw=z['index'],z['labels'],z['raw']
        known=np.flatnonzero(index>=0)
        use=st[known]+round(540*read(d/'export.json')['scan']['time_increment']*1e9)
        for row in rows(task/'pass1'/(job['code']+'_poses.csv')):
            if row['clear']!='1' or row['sitting']!='1': continue
            f=int(row['frame'])
            k=int(np.argmin(abs(use-t[f])))
            rec=dict(code=job['code'],frame=f,row=row['row'],primary=row['reason'],offline='no_reference',
                     dt_ms=round(float(use[k]-t[f])/1e6,3),scan=int(known[k]),hits=0)
            if abs(use[k]-t[f])<=25_000_000:
                j=known[k]
                b=np.flatnonzero((labels[j]==4)&(raw[j]>=.5)&(raw[j]<=12))
                xyz=np.c_[g.cs[b]*raw[j,b,None],np.zeros(len(b))]
                uv=project(xyz,*g.params)+[0,SHIFT]
                foot=project(xyz-[0,0,HEIGHT],*g.params)+[0,SHIFT]
                beams=np.c_[b*0+f,b,raw[j,b],uv,foot]
                people={i:measurements(a[i]) for i in by_frame[f]}
                match([p for p in people.values() if p],beams)
                p=people[int(row['row'])]
                rec.update(offline='candidate' if p['strict'] else 'no_match',hits=p['hits'])
                if p['strict']:
                    good=set(map(int,p['beams'].split()))
                    points[job['code']+'_'+row['row']]=[[round(x,1),round(y,1),int(k in good)]
                        for _,k,_,x,y,_,_ in beams if 0<=x<640 and 0<=y<360]
            records.append(rec)
    table(task/'offline_timing.csv',records,'code frame row primary offline dt_ms scan hits'.split())
    (task/'offline_points.json').write_text(json.dumps(points,allow_nan=False),encoding='utf8')
    print('Nearest labeled midpoint within 25 ms, existing clear candidates only',Counter(r['offline'] for r in records))
if __name__=='__main__': run(Path(read(ROOT/'latest.json')['run']))
