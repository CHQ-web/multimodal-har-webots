"""Build two representations of the same seated prefixes. Never concatenate them."""
from check_xrf_sitting import read,QC,CACHE,BASE,ROOT,checksum,write_json,video,np,cv2,hashlib
from real_data import table
from ost_semantic_windows.model import features,motion
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
OUT=BASE/'results/sitting_round3'
EXCLUDE={'05_37_11':'hand_over_face','10_37_11':'hands_cover_knees'}
def leg_gap(r):
    with np.load(CACHE/(r['take']+'.npz')) as d:
        k=d['pose'][r['start']:r['start']+32,:34].reshape(-1,17,2)
    h=k[:,15:17,1].mean(1)-k[:,5:7,1].mean(1)
    assert np.all(h>0)
    knee=k[:,13,0]-k[:,14,0]
    ankle=k[:,15,0]-k[:,16,0]
    # Reject crossed shanks or less than 8% lateral separation at either end.
    return float(np.min(np.minimum(abs(knee),abs(ankle))*np.sign(knee*ankle)/h))
def stack(items):
    return {k:np.stack([item[k] for item in items]) for k in items[0]}
def encode(d,r,idx,clock):
    a=d['pose'][idx]
    xy=a[:,:34].reshape(-1,17,2)
    scores=a[:,34:]
    xy360=xy*.5
    mask=(scores>=.30)&(xy360>=0).all(2)&(xy360<[640,360]).all(2)
    lo=np.where(mask[...,None],xy360,np.inf).min(axis=1)
    hi=np.where(mask[...,None],xy360,-np.inf).max(axis=1)
    pad=.07*(hi[:,1:]-lo[:,1:])
    box=np.column_stack([lo-pad,hi+pad])
    assert (d['status'][idx]==1).all() and mask[:,11:].all() and mask.sum(1).min()>=14
    return dict(window_id='XRF55-'+r['take'],group='XRF55-S'+r['subject'],frame=idx,source_ms=d['ms'][idx],
                grid_ms=clock,native_xy=xy,confidence=scores,boxes=box,X=features(box,xy360,scores,mask),
                motion=motion(box),action='Sitting',y=2,has_lidar=False)
def build_one(r):
    p=ROOT/'scene1'/(r['take']+'.mkv')
    assert checksum(p)==r['sha']
    with np.load(CACHE/(p.stem+'.npz')) as d:
        idx=np.arange(r['start'],r['start']+32)
        t=d['ms'][idx]
        native=encode(d,r,idx,t)
        grid=t[0]+np.arange(32)*40
        sel=idx[np.searchsorted(t,grid,'right')-1]
        aligned=encode(d,r,sel,grid)
        assert (grid>=aligned['source_ms']).all() and (grid-aligned['source_ms']).max()<68
    rec={k:v for k,v in r.items() if k not in ['hashes','eligible','reason']}
    rec.update(window_id=native['window_id'],source=str(p),original_action='37 standing up',label='Sitting',
               last=int(idx[-1]),start_ms=int(t[0]),last_ms=int(t[-1]),native_frames=32,aligned_unique=len(set(sel)),
               role='development_only',has_lidar=0)
    folder=OUT/'preview'/p.stem
    folder.mkdir(exist_ok=True,parents=True)
    if not all((folder/f'{i}.jpg').exists() for i in idx):
        pics,ts=video(p)
        for j,i in enumerate(idx):
            assert hashlib.sha256(pics[i]).hexdigest()==r['hashes'][j]
            assert cv2.imwrite(str(folder/f'{i}.jpg'),cv2.resize(pics[i],(640,360),interpolation=cv2.INTER_AREA),[cv2.IMWRITE_JPEG_QUALITY,83])
    return rec,native,aligned
def build():
    cv2.setNumThreads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    rows=[read(p) for p in sorted(QC.glob('*.json')) if 1<=int(p.stem[-2:])<=14]
    assert len(rows)==266 and len(set(r['subject'] for r in rows))==19
    used=set();chosen=[];counts=Counter()
    assert {r['take'] for r in rows}=={f"{r['subject']}_37_{j:02d}" for r in rows for j in range(1,15)}
    for r in rows:
        if not r['eligible']:continue
        gap=leg_gap(r)
        r['horizontal_gap']=round(gap,6)
        if gap<.08:r['reason']='crossed_or_close_shanks'
        elif r['take'] in EXCLUDE:r['reason']=EXCLUDE[r['take']]
        elif used.intersection(r['hashes']):r['reason']='shared_frame'
        elif counts[r['subject']]>=10:r['reason']='participant_cap'
        else:
            chosen.append(r);used.update(r['hashes']);counts[r['subject']]+=1
            r['reason']='selected'
    assert len(used)==len(chosen)*32 and len(chosen)==len(set(r['sha'] for r in chosen))
    if not chosen:raise ValueError('No accepted windows')
    print('Preparing',len(chosen),counts,flush=True)
    with ThreadPoolExecutor(3) as pool:
        records,native,aligned=zip(*pool.map(build_one,chosen))
    for name,items in [('sitting_native15',native),('sitting_visual',aligned)]:
        arrays=stack(items)
        assert all(np.isfinite(arrays[k]).all() for k in ['X','motion','confidence','boxes'])
        np.savez_compressed(OUT/(name+'.npz'),**arrays)
    table(OUT/'windows.csv',records,list(records[0]))
    table(OUT/'screen.csv',rows,['take','subject','eligible','reason','start','min_joints','min_leg','hip_delta','upper_delta','leg_separation','horizontal_gap','unique','sha'])
    write_json(OUT/'frame_hashes.json',{r['take']:r['hashes'] for r in chosen})
    hk=[]
    for d in sorted(CACHE.parent.glob('2025-*')):
        meta=read(d/'export.json');screen=read(d/'screen.json')
        hk.append(dict(scene=d.name,rgb=meta['frames'],wj716=meta['scans']['/wj716/scan'],rplidar=meta['scans']['/rplidar/scan'],
              processed=screen['processed'],auto_clear=screen['clear'],selected=0,
              review='table blocks hips and knees' if screen['clear'] else 'no qualifying pose in sampled frames'))
    table(OUT/'semantic2d.csv',hk,list(hk[0]))
    cards=[dict(take=r['take'],start=r['start'],kp=np.round(n['native_xy'].astype(float)*.5,1).tolist(),valid=n['X'][:,:,3].astype(int).tolist(),
                leg=r['min_leg'],joints=r['min_joints'],indices=(a['frame']-r['start']).tolist()) for r,n,a in zip(records,native,aligned)]
    html=Path(__file__).with_name('sitting_round3_review.html').read_text(encoding='utf8')
    (OUT/'review.html').write_text(html.replace('/*DATA*/',json.dumps(cards,separators=(',',':'))),encoding='utf8')
    stats=dict(windows=len(chosen),subjects=len(counts),per_subject=dict(counts),native_unique_frames=len(used),
        aligned_source_frames=sum(r['aligned_unique'] for r in records),min_joints=min(r['min_joints'] for r in records),
        min_leg=min(r['min_leg'] for r in records),dispositions=dict(Counter(r['reason'] for r in rows)),
        matched_2d_lidar=0,role='development only. Middle frame visual review, pose checks on all 32 frames.',
        sources=['https://aiotgroup.github.io/XRF55/','https://www.kaggle.com/datasets/airslab2020/xrf55-rgb-depth-ir','https://huggingface.co/datasets/TempleRAIL/semantic2d'],
        semantic2d=hk,hashes={f:checksum(OUT/f) for f in ['sitting_visual.npz','sitting_native15.npz','windows.csv','frame_hashes.json','screen.csv','semantic2d.csv','review.html']})
    write_json(OUT/'summary.json',stats)
    print(stats['windows'],stats['dispositions'])
if __name__=='__main__':build()
