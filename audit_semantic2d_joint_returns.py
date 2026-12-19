"""Offline QA only. No point references enter feature files, splits or action viewer."""
from collections import Counter
import numpy as np
from pathlib import Path
from real_data import table,write_json,checksum
from run_semantic2d_joint_lobby import ROOT,FLOORS_ROOT,FLOORS,read,verified
from semantic2d_action_review import csvrows
from align_floor_lidar_labels import CLASSES


def main():
    task=Path(read(ROOT/'latest.json')['run'])
    cfg=verified(task)
    source=read(FLOORS_ROOT/'report/sources.json')
    folder=task/'radar_audit'
    folder.mkdir(exist_ok=True)
    records=list(csvrows(task/'pass1/windows.csv'))
    with np.load(task/'pass1/windows.npz') as z:
        data=dict(z)
    rows=[]
    totals=[]
    for no,(name,n) in FLOORS.items():
        code='F'+str(no)
        p=FLOORS_ROOT.parent/name/'point_labels/reference.npz'
        src=source['runs'][str(no)]
        entry=next(s for s in cfg['scenes'] if s['code']==code)
        if (checksum(p)!=src['labels'] or Path(src['run'])/'pass1/decisions.csv'!=Path(entry['files']['decisions']['path'])):
            raise ValueError('Point labels changed')
        with np.load(p) as z:
            labels,ref=z['labels'],z['source_index']
        for q,g in enumerate(data['groups']):
            unique={}
            for i,r in enumerate(records):
                if r['scene']!=code:
                    continue
                c=Counter()
                mask=data['lidar_mask'][i,:,q]
                for step in np.flatnonzero(mask&data['source_new'][i]):
                    j=int(data['scan'][i,step])
                    b=int(data['beam'][i,step,q])
                    label=CLASSES[labels[j,b]] if ref[j]>=0 else 'unknown'
                    c[label]+=1
                    unique[j,b]=label
                rows.append(dict(scene=code,group=g,window_id=r['window_id'],track_id=r['track_id'],
                         steps=int(mask.sum()),unique=sum(c.values()),unknown=c['unknown'],person=c['Person'],
                         furniture=c['Table']+c['Chair'],other=sum(c.values())-sum(c[k] for k in ['unknown','Table','Chair','Person']),
                         overlap_identity_risk=r['id_review'],pose_qc=r['pose_qc']))
            cnt=Counter(unique.values())
            totals.append(dict(scene=code,group=g,distinct_beams=len(unique),known=len(unique)-cnt['unknown'],
                         person=cnt['Person'],furniture=cnt['Chair']+cnt['Table'],unknown=cnt['unknown']))
    table(folder/'reference_windows.csv',rows,list(rows[0]))
    table(folder/'coverage.csv',totals,list(totals[0]))
    print(totals)
    print([r for r in rows if r['scene']=='F8' and r['track_id']=='41' and r['pose_qc']=='1'])
    write_json(folder/'receipt.json',dict(evaluation_only=True,products={f.name:checksum(f) for f in folder.glob('*.csv')}))


if __name__=='__main__':
    main()
