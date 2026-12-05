"""Capture and QA only independent challenge scenes, never the frozen dataset."""
import argparse
import json
import os
from pathlib import Path
import subprocess

from generate_challenge_dataset import ROOT, CONFIG, WORLDS, DATA, SPLITS, RESOLUTIONS
from run_webots_dataset import DEFAULT_EXECUTABLE
from baseline_eval_common import sha256
from validate_webots_dataset import validate, read_rows, bbox_iou

import cv2
import numpy as np
from collections import defaultdict
from itertools import combinations


def challenge_qa(folder):
    qa,tile=validate(folder)
    # Existing structural validator supports arbitrary actor IDs. Here assess
    # pairwise box overlap for crowds, and relative visible-area reductions.
    gt=defaultdict(list); pixels=defaultdict(list)
    for r in read_rows(folder/'ground_truth.csv'):
        gt[int(r['frame'])].append(r); pixels[r['person_id']].append(int(r['visible_pixels']))
    max_iou=0.; overlapping=0; multiple=0
    for rs in gt.values():
        boxes=[np.array([int(r[k]) for k in ('x1','y1','x2','y2')]) for r in rs if r['visible']=='1']
        ious=[bbox_iou(a,b) for a,b in combinations(boxes,2)]
        peak=max(ious,default=0.)
        max_iou=max(max_iou,peak); overlapping+=peak>=.20; multiple+=len(boxes)>=3
    meta=json.loads((folder/'metadata.json').read_text(encoding='utf-8'))
    qa.update(resolution_family=meta['resolution_family'],sensor_condition=meta['sensor_condition'],resolution=meta['lidar_resolution'],
              max_pairwise_visible_box_iou=float(max_iou),frames_with_pair_iou_ge_020=int(overlapping),frames_with_3plus_visible_actors=int(multiple),
              actor_frames_below_half_sequence_max_pixels=sum(sum(v<.5*max(vs) for v in vs) for vs in pixels.values()),
              invisible_actor_frames=sum(sum(v==0 for v in vs) for vs in pixels.values()),
              visibility_proxy_note='Per-actor visible pixel reduction relative to max in same sequence; not exact occlusion percentage.')
    (folder/'qa_report.json').write_text(json.dumps(qa,indent=2),encoding='utf-8')
    cv2.imwrite(str(folder/'annotated_preview.png'),tile)
    return qa


def manifest():
    DATA.mkdir(parents=True,exist_ok=True)
    entries=[]
    for path in sorted(CONFIG.glob('challenge_*.json')):
        spec=json.loads(path.read_text(encoding='utf-8')); folder=DATA/spec['scene']
        summary=folder/'capture_summary.json'; qa=folder/'qa_report.json'
        report=json.loads(qa.read_text(encoding='utf-8')) if qa.exists() else None
        status='structural_QA_pass' if summary.exists() and report and report.get('resolution_family')==spec['resolution_family'] else ('captured_requires_QA' if summary.exists() else ('partial_capture' if folder.exists() else 'planned'))
        entries.append({'scene':spec['scene'],'split':spec['split'],'case':spec['case'],'seed':spec['seed'],
                        'motion_family':spec['motion_family'],'resolution_family':spec['resolution_family'],'lidar_resolution':spec['lidar_beams'],
                        'sensor_condition':spec['sensor_condition'],'frames':spec['frames'],'actor_count':len(spec['actors']),
                        'state':status,'config':str(path.relative_to(ROOT)),'data':str(folder.relative_to(ROOT)),
                        'config_sha256':sha256(path),'summary':json.loads(summary.read_text(encoding='utf-8')) if summary.exists() else None,'qa':report})
    (DATA/'challenge_manifest.json').write_text(json.dumps({'schema_version':1,'sequences':entries},indent=2),encoding='utf-8')
    return entries


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--split',choices=('all',*SPLITS),default='all')
    p.add_argument('--scene',action='append'); p.add_argument('--resolution',type=int,choices=RESOLUTIONS)
    p.add_argument('--webots',type=Path,default=DEFAULT_EXECUTABLE); p.add_argument('--timeout',type=int,default=300)
    args=p.parse_args()
    env=os.environ.copy(); env['PATH']=str(ROOT/'.venv/Scripts')+os.pathsep+env['PATH']
    # The original manifest is hash-protected by the frozen protocol.
    original=ROOT/'data/simulation/dataset_manifest.json'; before=sha256(original)
    entries=manifest()
    selected=[e for e in entries if (not args.scene or e['scene'] in args.scene) and (args.split=='all' or e['split']==args.split) and (args.resolution is None or e['lidar_resolution']==args.resolution)]
    if not selected: raise RuntimeError('No selected challenge scenes. Run generate_challenge_dataset.py first.')
    if args.scene and set(args.scene)!={e['scene'] for e in selected}: raise RuntimeError('Unknown or filtered scene name')
    # Process train families first (then validation, then test), preserving paired design.
    selected.sort(key=lambda e:(SPLITS[e['split']],e['resolution_family'],e['lidar_resolution']))
    for i,e in enumerate(selected,1):
        name=e['scene']; folder=DATA/name
        if e['state']=='structural_QA_pass':
            print(f'[{i}/{len(selected)}] Skip validated: {name}',flush=True); continue
        if e['state']=='partial_capture':
            raise RuntimeError(f'Incomplete capture kept intact: {folder}; resolve before continuing')
        print(f'[{i}/{len(selected)}] {name}',flush=True)
        if not (folder/'capture_summary.json').exists():
            if folder.exists(): raise RuntimeError(f'Incomplete capture kept intact: {folder}')
            siblings=[s for s in selected if s['resolution_family']==e['resolution_family']]
            # Capture all resolutions in one run when no sibling exists yet.
            paired=(len(siblings)==3 and e['lidar_resolution']==360 and all(not (DATA/s['scene']).exists() for s in siblings))
            world=WORLDS/(f'{e["resolution_family"]}_paired.wbt' if paired else f'{name}.wbt')
            subprocess.run([str(args.webots),'--mode=fast','--no-rendering','--batch','--minimize','--stdout','--stderr','--port=1250',str(world)],env=env,cwd=ROOT,check=True,timeout=args.timeout)
            if paired and any(not (DATA/s['scene']/'capture_summary.json').exists() for s in siblings): raise RuntimeError('Simultaneous resolution capture incomplete')
            if not (folder/'capture_summary.json').exists(): raise RuntimeError(f'Capture incomplete: {folder}')
        summary=json.loads((folder/'capture_summary.json').read_text(encoding='utf-8'))
        for f,digest in summary['sha256'].items():
            if sha256(folder/f)!=digest: raise RuntimeError(f'Capture hash changed: {name}/{f}')
        q=challenge_qa(folder)
        print(f'QA PASS {name}: {q["frames"]} frames, {q["actor_frames"]} actor-frames, {q["lidar_rows"]} scan rows, overlap {q["max_pairwise_visible_box_iou"]:.3f}',flush=True)
        manifest()
        if sha256(original)!=before: raise RuntimeError('Original dataset manifest changed')
    completed=manifest()
    print(f'Challenge dataset: {sum(e["state"]=="structural_QA_pass" for e in completed)}/{len(completed)} validated, original manifest unchanged.',flush=True)


if __name__=='__main__': main()
