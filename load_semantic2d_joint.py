"""Only verified development cohorts. Weights are separate from raw metre features."""
from pathlib import Path
import numpy as np
from real_data import BASE,checksum
from safer_quality import read

ROOT=BASE/'processed/semantic2d_joint_v1'
PLAN={'M1':('J2',None,False),'M2':('J3',None,False),'M3':('J2','L8',False),
      'M4':('J2','L8',True),'M5':('J2','L11-D',True),'M6':('J3','L11-D',True)}


def load_joint(arm,split='train',paired=False,task=None):
    if split not in ('train','validation'):
        raise ValueError('Development partitions only')
    backbone,group,weighted=PLAN[arm]
    folder=(Path(task) if task else Path(read(ROOT/'latest.json')['run']))/'development'
    receipt=read(folder/'audit.json')
    src=folder/(split+'.npz')
    if (not receipt['development_only'] or checksum(src)!=receipt['products'][src.name] or
            checksum(folder/'leakage.json')!=receipt['products']['leakage.json'] or
            any(read(folder/'leakage.json')['intersections'].values())):
        raise ValueError('Unverified development split')
    with np.load(src,allow_pickle=False) as z:
        idx=z['paired'] if paired else np.ones(len(z['y']),bool)
        batch={k:z[k][idx] for k in ['X','motion','y','window_id','array_index','source_new']}
        batch.update(backbone=backbone,group=group)
        if group:
            q=list(z['groups']).index(group)
            radar=z['lidar'][idx,:,q,:]
            batch.update(lidar=radar[:,:,:3].copy(),lidar_mask=z['lidar_mask'][idx,:,q])
            if weighted:
                batch.update(weight=radar[:,:,4].copy(),age_ms=radar[:,:,3].copy())
    return batch
