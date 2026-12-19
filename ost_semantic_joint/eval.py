"""Three-scene prediction-only alignment. Human actions are joined separately."""
from collections import defaultdict,Counter
from pathlib import Path
import argparse,csv,json,hashlib
import numpy as np
from real_data import checksum,table,write_json
from model import grids,features,motion,overlap,pose_quality,transitions,longest_missing,LIMIT

GROUPS=('L8','L11-D')


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def csvrows(path):
    with path.open(encoding='utf-8-sig') as f:
        yield from csv.DictReader(f)


def load(scene):
    files={k:Path(v['path']) for k,v in scene['files'].items()}
    for k,v in scene['files'].items():
        check(checksum(files[k])==v['sha'],'Changed '+k)
    tracks=defaultdict(list)
    ds=csvrows(files['decisions'])
    gates=csvrows(files['gate']) if 'gate' in files else None
    index=csvrows(files['index'])
    with np.load(files['scans']) as z:
        raw,valid,st,sa=[z[k] for k in ('raw','valid','stamp_ns','arrival_ns')]
    meta=json.loads(files['sensors'].read_text(encoding='utf8'))
    check(meta['sequence']==scene['name'] and meta['hashes']['scans.npz']==scene['files']['scans']['sha'],'Wrong sensor')
    s=meta['scan']
    dt=s['time_increment']
    angle=s['angle_min']+np.arange(s['beams'])*s['angle_increment']
    cs=np.column_stack([np.cos(angle),np.sin(angle)])
    hashes={}
    with files['pose'].open(encoding='utf8') as poses, files['archive'].open('rb') as rgb:
        for i,fr in enumerate(map(json.loads,poses)):
            ix=next(index)
            j,t=fr['scan_index'],fr['rgb_ns']
            check((fr['frame'],t,fr['arrival_ns'],j)==tuple(int(ix[k]) for k in
                  ('frame','rgb_ns','arrival_ns','scan_index')) and i==fr['frame'],'Image alignment')
            people=fr['tracks']
            if not people:
                continue
            rgb.seek(int(ix['offset']))
            payload=rgb.read(int(ix['size']))
            check(payload.startswith(b'\xff\xd8') and payload.endswith(b'\xff\xd9'),'Invalid image')
            hashes[i]=hashlib.sha256(payload).hexdigest()
            boxes=[np.asarray(p['box'],float) for p in people]
            used=set()
            for u,p in enumerate(people):
                r=next(ds)
                g=next(gates) if gates is not None else r
                tid=p['track_id']
                for line in (r,g):
                    check(tuple(int(line[k]) for k in ('frame','rgb_ns','scan','track_id'))==(i,t,j,tid),'Decision alignment')
                check(r['L8']==g['L8'] and r['beam']==g['beam'],'L8 drift')
                mask=np.array([r[k]=='accept' for k in GROUPS])
                beams=np.full(2,-1,np.int32)
                radar=np.zeros((2,5),np.float32)
                for q,(key,w) in enumerate([('beam','weight'),('L11-D_beam','L11-D_weight')]):
                    if not mask[q]:
                        continue
                    k=int(r[key])
                    weight=float(g[w] if q==0 else r[w])
                    check(r['L5']=='accept' and j>=0 and 0<=k<len(cs) and valid[j,k] and
                          sa[j]<=fr['arrival_ns'] and st[j]+round(dt*(len(cs)-1)*1e9)<=t and
                          (q,k) not in used,'Noncausal or duplicate return')
                    used.add((q,k))
                    age=(t-int(st[j])-round(k*dt*1e9))/1e6
                    distance=raw[j,k]
                    check(.5<=distance<=12 and 0<=age<=50 and .55<=weight<=1,'Invalid lidar')
                    beams[q]=k
                    radar[q]=[distance,*(cs[k]*distance),age,weight]
                tracks[tid].append((i,t,j,boxes[u],p['keypoints'],p['scores'],p['mask'],mask,
                                 radar,beams,overlap(boxes[u],boxes[:u]+boxes[u+1:])))
    check(i+1==scene['frames'] and sum(map(len,tracks.values()))==scene['rows'] and
          next(index,None) is None and next(ds,None) is None and
          (gates is None or next(gates,None) is None),'Truncated source')
    return tracks,hashes


def build(scene,arrays,rows,excluded,flags_log):
    tracks,hashes=load(scene)
    code=scene['code']
    before=len(rows)
    count_ex=len(excluded)
    for tid,records in sorted(tracks.items()):
        frame,t,j,b,xy,scores,vis,gates,laser,beam,occluded = map(np.asarray,zip(*records))
        check(np.all(np.diff(frame)>0) and np.isin(vis,[0,1]).all(),"Duplicate observation or mask")
        pose = features(b,xy,scores,vis.astype(bool))
        trans = transitions(b,pose,frame,t)
        for clock,idx,age in grids(t):
            key = f"{code}_T{tid:04d}_{int(clock[0])}"
            base = dict(scene=code,window_id=key,track_first_ns=int(t[0]),track_last_ns=int(t[-1]),track_id=tid,start_ns=int(clock[0]),end_ns=int(clock[-1]),
                        start_frame=int(frame[idx[0]]),end_frame=int(frame[idx[-1]]),
                        unique_frames=len(np.unique(idx)),max_age_ms=round(float(age.max())/1e6,4))
            check(np.all(age>=0),"Future sampled")
            if age.max()>LIMIT:
                excluded.append(dict(**base,reason="track_observation_older_than_100ms"))
                continue
            # Include native transitions between sampled frames, even if skipped by the grid.
            lo,hi = int(idx[0]),int(idx[-1])+1
            changes = slice(lo+1,hi)
            flags = {k:int(v[changes].sum()) for k,v in trans.items()}
            boundary = lo>0 and any(trans[k][lo] for k in ("gap","box_jump","pose_jump"))
            crowded = occluded[lo:hi]>.35
            basic,strict = pose_quality(pose[idx])
            risks = [k for k in ("gap","box_jump","pose_jump") if flags[k]]
            if boundary:
                risks.append("boundary")
            if crowded.any():
                risks.append("overlap")
            if flags["unobserved"]>(hi-lo-1)*.5:
                risks.append("weak_pose")
            for h in range(lo,hi):
                reasons = [k for k in ("gap","box_jump","pose_jump") if trans[k][h]]
                if occluded[h]>.35:
                    reasons.append("overlap")
                if reasons:
                    flags_log.append(dict(window_id=key,frame=int(frame[h]),prev_frame=int(frame[h-1]) if h else -1,
                                         step=int(np.searchsorted(idx,h)),flags="|".join(reasons)))
            row = dict(**base,native_observations=hi-lo,good_pose_steps=basic,pose_qc=int(strict),
                       id_review=int(bool(risks)),risks="|".join(risks),overlap_frames=int(crowded.sum()),
                       boundary=int(boundary),**flags)
            features_l = laser[idx].astype(np.float32)
            features_l[:,:,3] += age[:,None]/1e6
            features_l[~gates[idx]] = 0
            native = np.unique(idx)
            for g,name in enumerate(GROUPS):
                mask = gates[idx,g]
                row[name+"_steps"] = int(mask.sum())
                row[name+"_unique"] = int(gates[native,g].sum())
                row[name+"_max_gap"] = longest_missing(mask)
                row[name+"_fresh50"] = int((mask&(features_l[:,g,3]<=50)).sum())
            for k,x in dict(scene=code,jpeg_sha=np.array([hashes[int(f)] for f in frame[idx]]),X=pose[idx],motion=motion(b[idx]),boxes=b[idx].astype(np.float32),frame=frame[idx],
                            grid_ns=clock,rgb_ns=t[idx],scan=j[idx],beam=beam[idx],track_id=tid,window_id=key,
                            lidar=features_l,lidar_mask=gates[idx],source_new=np.r_[True,np.diff(idx)>0],
                            id_review=bool(risks),pose_qc=strict).items():
                arrays[k].append(x)
            rows.append(row)
    return dict(name=scene['name'],frames=scene['frames'],tracks=len(tracks),rows=scene['rows'],
                windows=len(rows)-before,excluded=len(excluded)-count_ex)


def run(cfg,dest):
    rows,excluded,events=[],[],[]
    arrays=defaultdict(list)
    stats={s['code']:build(s,arrays,rows,excluded,events) for s in cfg['scenes']}
    a={k:np.stack(v) for k,v in arrays.items()}
    n=len(rows)
    check(n==len(set(a['window_id'])) and stats['Lobby']['windows']==674,'Window ID mismatch')
    check(a['X'].shape==(n,32,17,4) and a['motion'].shape==(n,32,5) and
          a['lidar'].shape==(n,32,2,5) and all(np.isfinite(a[k]).all() for k in ('X','motion','lidar','boxes')),
          'Invalid tensor')
    mask=a['lidar_mask']
    age=a['grid_ns']-a['rgb_ns']
    check(np.array_equal(mask,a['beam']>=0) and not a['lidar'][~mask].any() and
          a['lidar'][...,3].max()<=150.001 and not a['motion'][:,0,:2].any()
          and (np.diff(a['grid_ns'])==40_000_000).all() and age.min()>=0 and age.max()<=LIMIT,'Invalid mask/time')
    # Check the full pre-existing lobby grid byte-for-byte before joining labels.
    lobby=a['scene']=='Lobby'
    check(checksum(Path(cfg['original']['path']))==cfg['original']['sha'],'Lobby manifest changed')
    with np.load(cfg['original']['path']) as old:
        for k in ('X','motion','frame','rgb_ns','scan','grid_ns','pose_qc','id_review','track_id'):
            check(np.array_equal(old[k],a[k][lobby]),'Lobby changed '+k)
        check(np.array_equal(np.char.add('Lobby_',old['window_id']),a['window_id'][lobby]),'Lobby IDs changed')
    for code in stats:
        sub=a['scene']==code
        ok=sub&a['pose_qc']
        ready=mask.sum(axis=1)>=16
        stats[code].update(pose_ok=int(ok.sum()),review=int((sub&a['id_review']).sum()),
           both_with_pose=int((ok&ready.all(axis=1)).sum()),
           coverage={g:dict(half=int((sub&ready[:,q]).sum()),pose_half=int((ok&ready[:,q]).sum()),
                    fraction=float(mask[sub,:,q].mean())) for q,g in enumerate(GROUPS)})
    for name,data in [('windows',rows),('excluded',excluded),('identity_events',events)]:
        table(dest/(name+'.csv'),data,list(data[0]))
    np.savez_compressed(dest/'windows.npz',**a,groups=np.array(GROUPS),
                       lidar_fields=np.array(['range_m','laser_x_m','laser_y_m','age_at_grid_ms','weight']))
    return dict(windows=n,scenes=stats,excluded=len(excluded),development_only=True,
                shapes={k:list(v.shape) for k,v in a.items()},labels_included=False)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=['full'],required=True)
    p.add_argument('--split',choices=['validation'],required=True)
    p.parse_args()
    root=Path.cwd().parent
    dst=root/('pass2' if (root/'pass1').exists() else 'pass1')
    dst.mkdir()
    summary=run(json.loads(Path('config.json').read_text(encoding='utf8')),dst)
    summary['products']={f.name:checksum(f) for f in sorted(dst.iterdir())}
    write_json(dst/'summary.json',summary)
    print(json.dumps(summary,allow_nan=False))
