"""Attach reviewed actions after OST, create development folds and audit source overlap."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import hashlib
import numpy as np
from run_semantic2d_joint_lobby import BASE,ROOT,WINDOWS,REVIEW,verified,read,checksum,write_json
from semantic2d_action_review import validate,csvrows,ACTIONS
from real_data import table

LABELS=ACTIONS[:3]
PRETRAIN=BASE/'processed/safer_upfall_v2/20261218_120925_053245'
PAD=3_250_000_000


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def components(rows,eligible):
    blocks=[]
    for i in sorted(eligible,key=lambda ix:int(rows[ix]['track_first_ns'])):
        r=rows[i]
        start=int(r['track_first_ns'])-PAD
        end=int(r['track_last_ns'])
        if not blocks or blocks[-1]['end']<start:
            blocks.append(dict(start=start,end=end,ids=[]))
        b=blocks[-1]
        b['end']=max(b['end'],end)
        b['ids'].append(i)
    return blocks


def partition(rows,labels,active,both):
    # One lobby recording. Never split a source track, overlapping tracks or shared history.
    blocks=components(rows,active)
    counts=[]
    for b in blocks:
        ids=b['ids']
        counts.append(np.r_[np.bincount(labels[ids],minlength=3),
                           np.bincount(labels[ids][both[ids]],minlength=3)])
    counts=np.array(counts)
    totals=counts.sum(0)
    masks=np.random.default_rng(20261219).random((20000,len(blocks)))<.2
    v=masks@counts
    viable=((v[:,:3]>0)&(v[:,:3]<totals[:3])).all(1)
    if not viable.any():
        raise ValueError('Insufficient disjoint class support')
    # No classifier outputs, metrics or lidar semantics enter the stratification.
    penalty=np.abs(v/np.maximum(1,totals)-.20)
    loss=penalty[:,:3].sum(1)+.5*penalty[:,3:].sum(1)+np.abs(v[:,:3].sum(1)/len(active)-.2)
    select=masks[np.argmin(np.where(viable,loss,np.inf))]
    for number,(block,val) in enumerate(zip(blocks,select)):
        block.update(split='validation' if val else 'train',block=number)
        for i in block['ids']:
            rows[i].update(split=block['split'],block=number)
    return blocks


def fp(x,m):
    return hashlib.sha256(x.tobytes()+m.tobytes()).hexdigest()


def audit_split(a,rows,blocks):
    checks={}
    features=[fp(x,m) for x,m in zip(a['X'],a['motion'])]
    groups=[]
    for part in ('train','validation'):
        ids=[i for i,r in enumerate(rows) if r['split']==part]
        signals=dict(window=set(),track=set(),frame=set(),jpeg=set(),scan=set(),beam=set(),features=set(),skeleton=set())
        for i in ids:
            code=a['scene'][i]
            signals['window'].add(a['window_id'][i])
            signals['track'].add((code,int(a['track_id'][i])))
            signals['frame'].update((code,int(f)) for f in a['frame'][i])
            signals['jpeg'].update(a['jpeg_sha'][i])
            signals['scan'].update((code,int(j)) for j in a['scan'][i] if j>=0)
            signals['beam'].update((code,int(j),int(k)) for j,bs in zip(a['scan'][i],a['beam'][i]) for k in bs if k>=0)
            signals['features'].add(features[i])
            signals['skeleton'].add(hashlib.sha256(a['X'][i].tobytes()).hexdigest())
        groups.append(signals)
    checks.update({k:len(groups[0][k]&groups[1][k]) for k in groups[0]})
    checks['history_block']=sum(max(t['start'],v['start'])<=min(t['end'],v['end'])
           for t in blocks if t['split']=='train' for v in blocks if v['split']=='validation')
    manifest=read(PRETRAIN/'windows.json')
    require(read(PRETRAIN/'verification.json')['status']=='PASS','Unverified pretraining data')
    for part in ('train','validation'):
        src=PRETRAIN/(part+'.npz')
        require(checksum(src)==manifest['splits'][part]['sha256'],'Pretrain source changed')
        with np.load(src,allow_pickle=False) as z:
            prior={fp(x,m) for x,m in zip(z['X'],z['motion'],strict=True)}
        checks['same_tensor_as_pretrain_'+part]=len(set(features)&prior)
    require(not any(checks.values()),str(checks))
    return dict(intersections=checks,development_only=True,independent_subjects_verified=False,
                recording_shared=['Lobby'],test_used=False,full_recording_disjoint=False,
                history_padding_seconds=PAD/1e9,blocks=len(blocks),pretrain_manifest=checksum(PRETRAIN/'windows.json'),
                train_tracks=len(groups[0]['track']),validation_tracks=len(groups[1]['track']))


def pack(dest,name,a,ids,y,both):
    idx=np.asarray(ids,dtype=np.int64)
    columns=('X','motion','boxes','scene','track_id','window_id','grid_ns','frame','scan','rgb_ns',
             'source_new','beam','lidar','lidar_mask','id_review','pose_qc')
    np.savez_compressed(dest/(name+'.npz'),**{k:a[k][idx] for k in columns},
                        y=y[idx],array_index=idx,paired=both[idx],groups=a['groups'],
                        lidar_fields=a['lidar_fields'],classes=np.array(LABELS))


def make(task,extra=None):
    cfg=verified(task)
    src=task/'pass1'
    digest=checksum(src/'windows.npz')
    rows=list(csvrows(src/'windows.csv'))
    with np.load(src/'windows.npz',allow_pickle=False) as z:
        a=dict(z)
    require([r['window_id'] for r in rows]==list(a['window_id']),'Window order')
    labels=WINDOWS/'annotations'/REVIEW/'semantic2d_actions_reviewed.csv'
    require(checksum(labels)==REVIEW,'Wrong lobby labels')
    original=list(csvrows(WINDOWS/'pass1/windows.csv'))
    answers={'Lobby_'+k:v for k,v in validate(labels,original,cfg['original']['sha']).items()}
    require(len(answers)==674,'Incomplete lobby annotations')
    if extra:
        updates=validate(extra,[r for r in rows if r['scene']!='Lobby'],digest)
        answers.update(updates)
    dest=task/('reviewed_'+checksum(extra)[:16] if extra else 'development')
    dest.mkdir(exist_ok=True)
    bad={(r['scene'],r['track_id']) for r in rows if r['window_id'] in answers and
         answers[r['window_id']]['identity']!='Same'}
    y=np.full(len(rows),-1,dtype=np.int64)
    half=a['lidar_mask'].sum(1)>=16
    both=half.all(1)
    active=[]
    for i,r in enumerate(rows):
        response=answers.get(r['window_id'])
        action,identity='Pending','Pending'
        if response:
            require(all(r[k]==response[k] for k in ('track_id','start_frame','end_frame')),'Invalid annotation')
            action,identity=response['action'],response['identity']
            if action in LABELS and identity=='Same':
                y[i]=LABELS.index(action)
        risks=[]
        if y[i]<0:
            risks.append('unlabelled_or_outside_classes')
        if (r['scene'],r['track_id']) in bad:
            risks.append('track_has_switch_or_uncertain')
        if not a['pose_qc'][i]:
            risks.append('pose')
        if a['id_review'][i]:
            risks.append('identity_risk')
        r.update(array_index=i,action=action,identity=identity,action_id=int(y[i]),
                 common_half=int(both[i]),exclude='|'.join(risks),block='',
                 split='pending' if not response else 'quarantine')
        if not risks:
            if r['scene']=='Lobby':
                active.append(i)
            else:
                r['split']='floor_reviewed'
    blocks=partition(rows,y,active,both)
    leakage=audit_split(a,rows,blocks)
    splits=defaultdict(list)
    for i,r in enumerate(rows):
        splits[r['split']].append(i)
    for part,ids in splits.items():
        pack(dest,part,a,ids,y,both)
    pending=[rows[i] for i in splits['pending']]
    if pending:
        pending.sort(key=lambda r:(not (r['pose_qc']=='1' and r['id_review']=='0' and r['common_half']),
                                  r['scene'],int(r['track_id']),int(r['start_ns'])))
        table(dest/'pending_review.csv',pending,list(rows[0]))
    table(dest/'manifest.csv',rows,list(rows[0]))
    table(dest/'time_blocks.csv',[dict(block=b['block'],split=b['split'],start=b['start'],end=b['end'],n=len(b['ids']))
                                    for b in blocks],['block','split','start','end','n'])
    balance=[]
    scopes={'labelled_pose_same':[i for i in range(len(y)) if y[i]>=0 and a['pose_qc'][i]],
            'development':active,**splits}
    for scope,ids in scopes.items():
        for mode,mask in [('any',np.ones(len(y),bool)),('L8',half[:,0]),('L11-D',half[:,1]),('paired',both)]:
            selected=[i for i in ids if mask[i]]
            counts=Counter(y[i] for i in selected)
            balance.append(dict(scope=scope,mode=mode,total=len(selected),
                                **{name:counts[c] for c,name in enumerate(LABELS)},
                                other_or_unlabelled=counts[-1],
                                tracks=len({(rows[i]['scene'],rows[i]['track_id']) for i in selected})))
    table(dest/'balance.csv',balance,list(balance[0]))
    scene_summary={}
    for s in cfg['scenes']:
        obs=[r for r in rows if r['scene']==s['code']]
        scene_summary[s['code']]=dict(identity=Counter(r['identity'] for r in obs),
            flags=Counter(k for r in obs for k in r['risks'].split('|') if k),
            review_priority=sum(r['common_half'] and r['pose_qc']=='1' and r['id_review']=='0' for r in obs))
    write_json(dest/'leakage.json',leakage)
    result=dict(window_sha=digest,reviewed_lobby=REVIEW,extra=checksum(extra) if extra else None,
                scene=scene_summary,split={k:len(v) for k,v in splits.items()},development_only=True,
                paired_three_class_ready=False,radar_ownership_confirmed=False,script=checksum(Path(__file__)),
                products={p.name:checksum(p) for p in sorted(dest.iterdir()) if p.name!='audit.json'})
    write_json(dest/'audit.json',result)
    print('Finished:',dest)
    print(result['split'],scene_summary,leakage)
    for r in balance:
        if r['scope'] in ('development','train','validation') and r['mode'] in ('any','paired'):
            print(r)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--floor-labels',type=Path)
    args=p.parse_args()
    make(Path(read(ROOT/'latest.json')['run']),args.floor_labels)
