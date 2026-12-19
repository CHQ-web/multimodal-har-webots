"""Exact scan-to-label join for offline evaluation only. No alignment by nearest time."""
from collections import Counter,defaultdict
import hashlib
import io
import zipfile

import numpy as np
from download_floor_lidar_labels import FOLDER, FLOORS
from run_semantic2d_floor_visual import DATA, RESULTS, read, checksum, write_json

CLASSES = ('Background','Chair','Door','Elevator','Person','Pillar','Sofa','Table','Bin','Wall')


def align(no):
    name = FLOORS[no][0]
    src = DATA/name/'semantic2d/scans.npz'
    dest = RESULTS/name/'point_labels'
    dest.mkdir(exist_ok=True,parents=True)
    zpath = FOLDER/(name+'.zip')
    if checksum(zpath)!=read(zpath.with_suffix('.json'))['sha256']:
        raise ValueError('Unexpected ZIP')
    with np.load(src) as z:
        scans = z['raw']
    def digest(values):
        return hashlib.sha256(values.tobytes()).digest()
    lookup = defaultdict(list)
    for idx,row in enumerate(scans):
        lookup[digest(row)].append(idx)
    labels=np.full(scans.shape,-1,np.int8)
    index=np.full(len(scans),-1,np.int32)
    counts=Counter()
    with zipfile.ZipFile(zpath) as z:
        prefix=name+'/scans_lidar/'
        paths=sorted(p for p in z.namelist() if p.startswith(prefix) and p.endswith('.npy'))
        for p in paths:
            a=np.load(io.BytesIO(z.read(p)),allow_pickle=False)
            if a.shape!=(1081,) or a.dtype!=scans.dtype:
                raise ValueError(p)
            matches=lookup.get(digest(a),[])
            if len(matches)!=1:
                counts['ambiguous' if matches else 'unmatched']+=1
                continue
            j=matches[0]
            if a.tobytes()!=scans[j].tobytes():
                raise ValueError('Range mismatch')
            y=np.load(io.BytesIO(z.read(p.replace('/scans_lidar/','/semantic_label/'))),allow_pickle=False)
            if y.shape!=(1081,) or not np.isin(y,np.arange(10)).all():
                raise ValueError('Unknown class')
            if index[j]!=-1:
                if index[j]>=0:
                    counts['matched']-=1
                    counts['conflicting_pairs']+=int(not np.array_equal(y,labels[j]))
                    counts['nonunique_scans']+=1
                index[j]=-2
                labels[j]=-1
                counts['repeat']+=1
                continue
            labels[j]=y
            index[j]=int(p.split('/')[-1][:-4])
            counts['matched']+=1
    path=dest/'reference.npz'
    np.savez_compressed(path,labels=labels,source_index=index)
    summary=dict(sequence=name,scans=len(scans),official=len(paths),counts=dict(counts),
                 classes=CLASSES,zip_sha256=checksum(zpath),scans_sha256=checksum(src),sha256=checksum(path))
    write_json(dest/'receipt.json',summary)
    print(no,len(paths),counts,flush=True)


if __name__=='__main__':
    for floor in (8,4):
        align(floor)
