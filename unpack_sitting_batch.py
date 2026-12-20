"""Use the project rosbags interpreter. Exact alignment only, with explicit unknowns."""
from pathlib import Path
from collections import defaultdict,Counter
import json,zipfile,io,hashlib
import numpy as np
from semantic2d_ros_export import AnyReader,stamp,camera
from real_data import BASE,checksum,write_json

def export(d):
    info=json.loads((d/'download.json').read_text(encoding='utf8'))
    name=info['sequence']
    bag=d/(name+'.bag')
    rgb='/zed_node/rgb_raw/image_raw_color/compressed'
    cam='/zed_node/rgb_raw/camera_info'
    images,scan_t,raw,models,transforms=[],[],[],[],[]
    geom=None
    with AnyReader([bag]) as reader,(d/'images.tmp').open('wb') as f:
        topics=[c for c in reader.connections if c.topic in [rgb,cam,'/scan','/tf_static']]
        for con,arrival,b in reader.messages(connections=topics):
            m=reader.deserialize(b,con.msgtype)
            if con.topic==rgb:
                images.append((stamp(m),arrival,f.tell(),len(m.data)))
                f.write(m.data.tobytes())
            elif con.topic==cam:
                c=camera(m)
                if c not in models: models.append(c)
            elif con.topic=='/tf_static':
                for tf in m.transforms:
                    v,q=tf.transform.translation,tf.transform.rotation
                    tr=[tf.header.frame_id,tf.child_frame_id,v.x,v.y,v.z,q.x,q.y,q.z,q.w]
                    if tr not in transforms: transforms.append(tr)
            else:
                g={k:getattr(m,k) for k in ['angle_min','angle_increment','time_increment','range_min','range_max']}
                g.update(frame=m.header.frame_id,beams=len(m.ranges))
                if geom and geom!=g: raise ValueError('Laser geometry changed')
                geom=g
                raw.append(m.ranges)
                scan_t.append((stamp(m),arrival))
    print(name,len(images),len(raw),len(models),flush=True)
    if not images or len(models)>1 or not raw or geom['beams']!=1081: raise ValueError((name,models))
    raw=np.stack(raw)
    lookup=defaultdict(list)
    def key(x): return hashlib.sha256(x.tobytes()).digest()
    for i,x in enumerate(raw): lookup[key(x)].append(i)
    labels=np.full(raw.shape,-1,np.int8)
    index=np.full(len(raw),-1,np.int32)
    counts=Counter()
    archive=info['files']['point_labels']
    if checksum(Path(archive['file']))!=archive['sha']: raise ValueError('labels hash')
    with zipfile.ZipFile(archive['file']) as z:
        def read(p): return np.load(io.BytesIO(z.read(p)),allow_pickle=False)
        for p in sorted(z.namelist()):
            if '/scans_lidar/' not in p or not p.endswith('.npy'): continue
            counts['reference']+=1
            x=read(p)
            if x.shape!=(1081,) or x.dtype!=raw.dtype: raise ValueError(p)
            matches=lookup.get(key(x),[])
            if len(matches)!=1:
                counts['ambiguous' if matches else 'unmatched']+=1
                continue
            j=matches[0]
            if raw[j].tobytes()!=x.tobytes(): raise ValueError(p)
            if index[j]!=-1:
                index[j]=-2
                labels[j]=-1
                counts['duplicate']+=1
                continue
            y=read(p.replace('/scans_lidar/','/semantic_label/'))
            if y.shape!=(1081,) or not np.isin(y,np.arange(10)).all(): raise ValueError(p)
            labels[j]=y
            index[j]=int(Path(p).stem)
    counts['unique']=int((index>=0).sum())
    counts['with_person']=int((labels==4).any(1).sum())
    if not counts['unique']: raise ValueError(counts)
    (d/'images.tmp').replace(d/'images.bin')
    np.savez(d/'data.npz',images=np.array(images,np.int64),scan_t=np.array(scan_t,np.int64),
             raw=raw,labels=labels,index=index)
    print(name,counts,flush=True)
    write_json(d/'export.json',dict(sequence=name,code=info['code'],camera=models[0] if models else None,tf=transforms,scan=geom,
                counts=dict(counts),frames=len(images),scans=len(raw),hashes={p.name:checksum(p) for p in
                [bag,d/'images.bin',d/'data.npz',d/'download.json',Path(__file__)]}))

if __name__=='__main__':
    for path in sorted((BASE/'processed/semantic2d_screen_v1').glob('*/download.json')):
        if not (path.parent/'export.json').exists(): export(path.parent)
