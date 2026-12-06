"""Freeze the final candidate and held-out scene list before any test inference."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random

from capture_partial_sitting import DATA as RECOVERY_DATA, CONFIG, capture
from challenge_round2_common import ROOT, DATA, protocol, sha256, read_json, write_json
from generate_challenge_dataset import chair, COLORS
from generate_webots_dataset import actor
from run_dual_pass_ablation import GROUPS, HISTORY

LOCK = ROOT / 'final_heldout_protocol.json'
OUT = ROOT / 'results/final_heldout'
CHECKPOINT = ROOT / 'results/masked_recovery/models/reference/best.pth'
SOURCES = (
    'final_heldout_protocol.py', 'final_heldout_evaluation.py',
    'capture_partial_sitting.py', 'generate_challenge_dataset.py', 'generate_webots_dataset.py',
    'webots/controllers/capture_dataset/capture_dataset.py',
    'webots/controllers/dataset_pose/dataset_pose.py', 'validate_webots_dataset.py',
    'challenge_visual.py', 'challenge_round2_common.py', 'association_variants.py',
    'history_lidar_association.py', 'dual_pass_association.py', 'diagnose_second_pass.py',
    'webots_lidar_geometry.py', 'prepare_masked_recovery.py', 'recover_occluded_pose.py',
    'webots_pose_association.py', 'causal_occlusion_recovery.py', 'masked_recovery_windows.py',
    'masked_gcn_tcn.py', 'baseline_model.py', 'evaluate_masked_recovery.py',
    'evaluate_dual_pass_action.py', 'evaluate_baseline_action.py', 'baseline_eval_common.py',
    'evaluate_baseline_tracking.py', 'train_gcn_tcn.py', 'challenge_replay.py',
)


def sitting_specs():
    """Three new layouts fixed in advance, including two distinct blocker heights."""
    for seed, hip_panel in ((13529,False),(24682,True),(35791,False)):
        rng = random.Random(seed)
        name = f'recovery_test_partial_sitting_{seed}'
        x,y = rng.uniform(-.65,.65),rng.uniform(.05,.8)
        cx,cy = rng.uniform(-.30,.30),rng.uniform(-5.6,-5.1)
        palette = rng.sample(COLORS,3)
        direction = 1 if seed%2 else -1
        people = [actor(1,'Sitting',x,y,palette[0]),
                  actor(2,'Walking',-2.6*direction,y+rng.uniform(.85,1.4),
                        palette[1],direction=direction,speed=rng.uniform(.90,1.12),path_length=6.1),
                  actor(3,'Standing',-1.55*direction,y-.15,palette[2],direction=-direction)]
        by = y-.75
        target_x = x+(.02 if hip_panel else .37)
        bx = cx+(target_x-cx)*(by-cy)/(y-cy)
        height = .87 if hip_panel else .46
        yield dict(scene=name,case='partial_sitting',split='test',seed=seed,frames=128,
                   fps=25,width=1280,height=720,actors=people,
                   objects=chair(x,y)+[((bx,by,height/2),(.30,.18,height),(.40,.46,.50))],
                   room=[11,13.5],camera_position=[cx,cy,rng.uniform(1.18,1.30)],
                   lidar_position=[rng.uniform(1.,1.8),cy+.65,.77],lidar_beams=1080,
                   camera_fov=1.1,motion_family=name,
                   dropout=dict(random_probability=0.,full_scan_frames=[],range_noise_std_m=0.))


def scene_dir(entry):
    if entry['split'] != 'test':
        raise ValueError('Expected locked test scene')
    path = (ROOT/entry['data']).resolve()
    if not (path.is_relative_to(DATA) or path.is_relative_to(RECOVERY_DATA)):
        raise ValueError('Unexpected capture path')
    return path


def verify_file(entry,name):
    path = scene_dir(entry)/name
    if sha256(path) != entry['summary']['sha256'][name]:
        raise ValueError(f'Input checksum mismatch: {path}')
    return path


def rgb_hash(entry):
    h=hashlib.sha256()
    for f in range(1,entry['frames']+1):
        h.update(sha256(scene_dir(entry)/'rgb'/f'{f:04d}.png').encode('ascii'))
    return h.hexdigest()


def freeze():
    if LOCK.exists() or (OUT/'manifest.json').exists():
        raise FileExistsError('Final protocol already present; use its locked evaluation')
    base,_ = protocol()
    source = read_json(HISTORY/'train_selection.json')
    alpha,h,l,gate=(source[k] for k in ('alpha','history_weight','lidar_weight','gate'))
    prior=read_json(CHECKPOINT.parent/'metrics.json')
    if sha256(CHECKPOINT)!=prior['checkpoint_sha256'] or prior['best_epoch']!=37:
        raise ValueError('Selected checkpoint differs from validated epoch 37')
    if sha256(ROOT/'results/masked_recovery/windows.json')!=prior['config']['windows_sha256']:
        raise ValueError('Training input changed')
    tests=[e for e in read_json(DATA/'challenge_manifest.json')['sequences']
           if e['split']=='test' and e['lidar_resolution']==1080]
    if len(tests)!=3 or any(e['state']!='structural_QA_pass' for e in tests):
        raise ValueError('Expected all three pre-reserved challenge families')
    specs=list(sitting_specs())
    for s in specs:
        if (RECOVERY_DATA/s['scene']).exists():
            raise ValueError('New test scene was already captured before freeze')
    fixed=dict(
        scope='Final independent test; fixed controls, no tuning or training after freeze',
        frozen_at=datetime.now(timezone.utc).isoformat(),
        proposed='D-v3', groups=list(GROUPS),
        checkpoint=CHECKPOINT.relative_to(ROOT).as_posix(), checkpoint_sha256=sha256(CHECKPOINT),
        classifier='ReferenceGCNTCN', best_epoch=37,
        predictor_sha256={k:base['runtime']['models'][k]['sha256'] for k in ('tracking','pose')},
        parameters=dict(alpha=alpha,history_weight=h,lidar_weight=l,gate_m=gate,beams=1080,
                        detection_threshold=.1,high_threshold=.5,activation_threshold=.6,
                        full_pose_threshold=.7,roi_pose_threshold=.5,joint_threshold=.3,
                        window=32,min_adequate_pose_frames=16,max_consecutive_gap=3,max_total_gap=6,
                        minimum_label_iou=base['tracking_iou'],action_stride=1,stitch_max_gap=0),
        association_configs={'H':[0,0,0],'D-v2':[l,0,0],'H-dual':[0,h,0],
                             'D-v3-history':[l,h,0],'D-v3':[l,h,l]},
        primary='identity_consistent_correct_rate_all_eligible',
        secondary=['HOTA','IDF1','IDSW','coverage_aware_macro_f1','action_coverage','wrong_person_attribution_rate','per_class'],
        scene_policy='Three reserved challenge families at 1080 beams plus three prespecified new partial-sitting scenes; report all six',
        existing_test=[dict(scene=e['scene'],data=e['data'].replace('\\','/'),split=e['split'],
                            frames=e['frames'],summary=e['summary'],rgb_sha256=rgb_hash(e)) for e in tests],
        planned_test_specs=specs,
        source_sha256={p:sha256(ROOT/p) for p in SOURCES},
        development_receipts={p:sha256(ROOT/p) for p in (
            'results/dual_pass_ablation/replay.json','results/dual_pass_ablation/metrics.json',
            'results/dual_pass_ablation/action_metrics.json','results/masked_recovery/windows.json',
            'results/challenge_history_v2/train_selection.json')},
    )
    for e in fixed['existing_test']:
        for name in e['summary']['sha256']:
            verify_file(e,name)
    write_json(LOCK,fixed)
    print('Frozen',LOCK,sha256(LOCK),flush=True)


def validate_lock():
    locked=read_json(LOCK)
    base,_=protocol()
    for p,h in {**locked['source_sha256'],**locked['development_receipts']}.items():
        if sha256(ROOT/p)!=h:
            raise ValueError(f'Frozen input changed: {p}')
    if sha256(ROOT/locked['checkpoint'])!=locked['checkpoint_sha256']:
        raise ValueError('Frozen classifier changed')
    for key,h in locked['predictor_sha256'].items():
        if sha256(Path(base['runtime']['models'][key]['path']))!=h:
            raise ValueError(f'Frozen predictor changed: {key}')
    return locked


def acquire():
    locked=validate_lock()
    manifest=OUT/'manifest.json'
    if manifest.exists():
        test_entries()
        print('Existing final test manifest verified',flush=True)
        return
    captured=[]
    for spec in locked['planned_test_specs']:
        e=capture(spec)
        captured.append(dict(scene=e['scene'],data=e['data'],split='test',frames=e['frames'],
                             summary=e['summary'],rgb_sha256=rgb_hash(e)))
        print('QA PASS',e['scene'],e['qa']['partial_sitting_with_shoulder_and_hip_or_knee_frames'],flush=True)
    write_json(manifest,dict(protocol_sha256=sha256(LOCK),sequences=locked['existing_test']+captured))
    test_entries()


def test_entries():
    locked=validate_lock()
    manifest=read_json(OUT/'manifest.json')
    if manifest['protocol_sha256']!=sha256(LOCK):
        raise ValueError('Protocol changed after capture')
    expected={e['scene'] for e in locked['existing_test']} | {s['scene'] for s in locked['planned_test_specs']}
    seq=manifest['sequences']
    if len(seq)!=len(expected) or {e['scene'] for e in seq}!=expected:
        raise ValueError('Final test scene list mismatch')
    for e in seq:
        if e['split']!='test':
            raise ValueError('Wrong split')
        if e['scene'].startswith('recovery_'):
            spec=next(s for s in locked['planned_test_specs'] if s['scene']==e['scene'])
            if read_json(CONFIG/f'{e["scene"]}.json')!=spec:
                raise ValueError('Test layout changed')
        elif e not in locked['existing_test']:
            raise ValueError('Reserved input changed')
        for name in e['summary']['sha256']:
            verify_file(e,name)
        if rgb_hash(e)!=e['rgb_sha256']:
            raise ValueError('Raw RGB changed')
    return seq


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('freeze','capture'))
    {'freeze':freeze,'capture':acquire}[parser.parse_args().stage]()
