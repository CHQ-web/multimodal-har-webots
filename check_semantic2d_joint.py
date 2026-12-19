"""Read-only development smoke test. No training or action scoring."""
import json,sys,hashlib,base64
from pathlib import Path
import numpy as np
from load_semantic2d_joint import ROOT,BASE,PLAN,read,checksum,load_joint

J=BASE/'results/fusion_j_seeds_v2/20261218_223658_492330/evaluation_20261218_224637_489277'


def check():
    task=Path(read(ROOT/'latest.json')['run'])
    folder=task/'development'
    info=read(folder/'audit.json')
    for k,h in info['products'].items():
        assert checksum(folder/k)==h,k
    union=[]
    for split in info['split']:
        with np.load(folder/(split+'.npz')) as z:
            union.extend(z['array_index'].tolist())
            if split=='pending':
                assert (z['y']==-1).all()
    with np.load(task/'pass1/windows.npz') as z:
        assert sorted(union)==list(range(len(z['window_id'])))
        keys=set(z['window_id'][z['scene']!='Lobby'])
    review=task/'floor_annotation'
    receipt=read(review/'receipt.json')
    assert checksum(review/'index.html')==receipt['html'] and receipt['manifest']==info['window_sha']
    for filename,h in receipt['clips'].items():
        clip=review/'clips'/filename
        assert checksum(clip)==h
        c=json.loads(clip.read_text(encoding='ascii')[8:-2])
        keys.remove(c['id'])
        assert all(len(c[k])==32 for k in ('idx','pose','box','frames'))
        assert max(c['idx'])+1==len(c['images'])
        for image in c['images']:
            assert base64.b64decode(image,validate=True)[:2]==bytes([255,216])
    assert not keys
    for paired in (True,False):
        for split in ('train','validation'):
            ref=load_joint('M1',split,paired)
            n=len(ref['y'])
            for arm in PLAN:
                b=load_joint(arm,split,paired)
                for key in ('X','motion','y','window_id','array_index'):
                    assert np.array_equal(ref[key],b[key])
                assert b['X'].shape==(n,32,17,4) and b['motion'].shape==(n,32,5)
                if b['group']:
                    m=b['lidar_mask']
                    assert b['lidar'].shape==(n,32,3) and not b['lidar'][~m].any()
                    assert np.allclose(np.linalg.norm(b['lidar'][...,1:],axis=2),b['lidar'][...,0])
                    if 'weight' in b:
                        assert np.array_equal(b['weight']>0,m)
                    if paired:
                        assert np.all(m.sum(1)>=16)
            print('Matched M1-M6',split,'paired',paired,n,np.bincount(ref['y'],minlength=3))
    proof=read(J/'verification.json')
    assert proof['status']=='PASS' and not proof['test_used']
    for k,h in proof['snapshot'].items():
        assert checksum(J/'snapshot'/k)==h
    sys.path.insert(0,str(J/'snapshot'))
    import torch
    from model import load
    torch.set_num_threads(1)
    for cfg in read(J/'snapshot/config.json'):
        if cfg['training_seed']!=2026 or cfg['group'] not in ('J2','J3'):
            continue
        assert checksum(Path(cfg['weights']))==cfg['weight_sha']
        net=load(Path(cfg['weights']),dict(cfg,device='cpu'),['Walking','Standing','Sitting'])
        batch=load_joint('M1' if cfg['group']=='J2' else 'M2')
        with torch.inference_mode():
            pred=net(torch.from_numpy(batch['X'][:8]),torch.from_numpy(batch['motion'][:8]))
        assert tuple(pred.shape)==(8,3) and torch.isfinite(pred).all()
        print(cfg['group'],'frozen CPU forward pass',tuple(pred.shape))
    print('PASS',len(union),'windows,',len(receipt['clips']),'review clips')


if __name__=='__main__':
    check()
