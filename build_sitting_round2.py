"""Curate real Sitting windows. No new association, smoothing, augmentation, or training."""
import base64,json,hashlib,sys
from pathlib import Path
import numpy as np
from pose_sitting_round2 import ROOT,HK,TEMPLE,screen_imports,checksum,write_json
from real_data import BASE,table
from ost_semantic_windows.model import features,grids,motion,LIMIT
OUT=BASE/'results/semantic2d_sitting_round2_v1'
# Reviewed clips, right-side subject. Do not split this pair of track fragments across folds.
ALLOW={290:(1900,1939),293:(2058,2293)}
GROUP=HK+'_front_sofa_right'
def load(d):
    meta=json.loads((d/'rtmo.json').read_text())
    export=json.loads((d/'export.json').read_text())
    if meta['sha']!=checksum(d/'rtmo.npz') or meta['export']!=checksum(d/'export.json'): raise ValueError('pose manifest')
    for k in ['images.bin','data.npz']:
        if checksum(d/k)!=export['hashes'][k]: raise ValueError('inputs')
    obs=np.load(d/'rtmo.npz')['poses']
    native=np.load(d/'data.npz')
    im=native['images']
    scaled=obs.copy()
    # Preserve aspect ratio in the existing 640x360 reference coordinates.
    if d.name.startswith(HK): scaled[:,1:35]*=.75
    empty=np.full(len(im),-1)
    seqs=screen_imports().tracks(scaled,dict(t=im[:,0],scan=empty,source=empty,age_ns=empty,beams=np.empty((0,7))),d.name)
    rows=[p for seq in seqs.values() for p in seq if p['sitting'] and p['clear']]
    report=dict(scene=d.name,rgb=len(im),rtmo=meta['processed'],detections=len(obs),auto_clear=len(rows),
                candidate_tracks=len({p['track'] for p in rows}))
    return native,obs,seqs,report

def lidar(native,refs,tag,f):
    st,arr,seq=native[tag+'_times'].T
    params=native[tag+'_params']
    finish=st+np.rint(params[:,3]*(params[:,7]-1)*1e9).astype(np.int64)
    if any((np.diff(x)<0).any() for x in [finish,arr]): raise ValueError('scan order')
    t,a=native['images'][f,:2].T
    j=np.minimum(finish.searchsorted(t,'right'),arr.searchsorted(a,'right'))-1
    if (j<0).any() or np.any(t<finish[j]) or np.any(a<arr[j]): raise ValueError('future data')
    raw=native[tag+'_scans'][j]
    valid=np.isfinite(raw)&(raw>=np.maximum(.15,params[j,5,None]))&(raw<=params[j,6,None])
    index=refs[tag+'_index'][j]
    labels=refs[tag+'_labels'][j].copy()
    labels[~valid]=-1
    any_person=(labels==4).any(1)
    sid=np.unique(j)
    context={tag+'_scans':len(sid),tag+'_labelled':len(np.unique(j[index>=0])),
             tag+'_person_anywhere':len(np.unique(j[any_person])),tag+'_max_age_ms':round((t-finish[j]).max()/1e6,2)}
    data={tag+'_'+k:v for k,v in dict(scan=j,seq=seq[j],stamp_ns=st[j],end_ns=finish[j],arrival_ns=arr[j],
        params=params[j],raw=raw,valid=valid,labels=labels,reference=index,copies=refs[tag+'_copies'][j]).items()}
    return context,data

def stack(items):
    return {k:np.stack([item[k] for item in items]) for k in items[0]}

def main():
    OUT.mkdir(exist_ok=True,parents=True)
    stats=[];candidates=[]
    for name in (TEMPLE,HK,HK+'_end'):
        d=ROOT/name
        native,obs,seqs,report=load(d)
        stats.append(report)
        print(report,flush=True)
        for track,seq in seqs.items():
            for p in seq:
                if p['clear'] and p['sitting']:
                    candidates.append(dict(scene=name,track=track,frame=p['frame'],row=p['row'],min_leg=p['min_leg'],
                                     visible=p['visible'],overlap=p['overlap']))
    refs=np.load(d/'references.npz')
    im=native['images']
    items=[]; contexts=[];manifest=[];cards=[];used=set()
    with (d/'images.bin').open('rb') as stream:
        for track,(start,stop) in ALLOW.items():
            sel=[p for p in seqs[track] if start<=p['frame']<=stop]
            assert [p['frame'] for p in sel]==list(range(start,stop+1))
            assert all(p['clear'] and p['sitting'] for p in sel)
            for clock,ix,age in grids(im[start:stop+1,0]):
                f=start+ix
                if len(set(f))!=32 or age.max()>LIMIT: raise ValueError('grid')
                rows=[sel[k] for k in ix]
                a=obs[[p['row'] for p in rows]]
                xy=a[:,1:35].reshape(-1,17,2);score=a[:,35:]
                mask=np.stack([p['mask'] for p in rows])
                box=np.stack([p['box'] for p in rows])+[80,0,80,0]
                assert np.all(xy[:,11:,:].mean(1)[:,0]>340) and mask[:,11:].all()
                assert (mask.sum(1)>=13).all() and np.all(a[:,0]==f)
                key='HKU-SIT-%02d'%(len(items)+1)
                frames=[]
                for i in f:
                    stream.seek(im[i,2])
                    jpg=stream.read(im[i,3])
                    sha=hashlib.sha256(jpg).hexdigest()
                    if sha in used: raise ValueError('duplicate RGB')
                    used.add(sha)
                    frames.append(base64.b64encode(jpg).decode())
                x=features(box,xy*.75+[80,0],score,mask)
                items.append(dict(X=x,motion=motion(box),boxes=box.astype(np.float32),native_xy=xy.astype(np.float32),
                     confidence=score.astype(np.float32),grid_ns=clock,rgb_ns=im[f,0],arrival_ns=im[f,1],frame=f,
                     source_seq=im[f,4],window_id=key,track_id=track,group=GROUP,action='Sitting',y=2))
                rec=dict(window_id=key,group=GROUP,track_id=track,first=int(im[f[0],4]),last=int(im[f[-1],4]),
                         visible_min=int(mask.sum(1).min()),leg_min=round(float(score[:,11:].min()),4),
                         steps=32,verified_person_lidar=0)
                ctx=dict(window_id=key)
                for tag in ['wj716','rplidar']:
                    summary,part=lidar(native,refs,tag,f)
                    ctx.update(part); rec.update(summary)
                manifest.append(rec);contexts.append(ctx)
                cards.append(dict(info=rec,images=frames,pose=np.dstack([xy,score]).round(3).tolist(),seq=im[f,4].tolist()))
    table(OUT/'screen.csv',stats,list(stats[0]))
    table(OUT/'candidates.csv',candidates,list(candidates[0]))
    table(OUT/'windows.csv',manifest,list(manifest[0]))
    np.savez_compressed(OUT/'sitting_visual.npz',**stack(items))
    np.savez_compressed(OUT/'lidar_context_only.npz',**stack(contexts))
    report=dict(windows=len(items),unique_frames=len(used),groups=1,review='RGB spot check + all-frame RTMO checks',
                split='development only; group together',target_lidar_confirmed=0,source=HK,
                hku_ref=checksum(d/'references.npz'),repro={str(p.name):checksum(p) for p in [Path(__file__),Path('pose_sitting_round2.py')]})
    data=stack(contexts)
    for tag in ['wj716','rplidar']:
        j=data[tag+'_scan']
        report[tag]=dict(unique=len(np.unique(j)),labelled=len(np.unique(j[data[tag+'_reference']>=0])),
                      scene_person=len(np.unique(j[(data[tag+'_labels']==4).any(2)])))
    template=Path(__file__).with_name('sitting_round2.html').read_text(encoding='utf8')
    (OUT/'review.html').write_text(template.replace('__DATA__',json.dumps(cards,separators=(',',':'),allow_nan=False)),encoding='utf8')
    report['hashes']={p.name:checksum(p) for p in OUT.iterdir() if p.name!='summary.json' and p.is_file()}
    write_json(OUT/'summary.json',report)
    print(report)
if __name__=='__main__': main()
