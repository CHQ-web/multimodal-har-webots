"""Shared input, scope and integrity checks for challenge development replay."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data/challenge_simulation'
OUT=ROOT/'results/challenge_round2'
BASE_PROTOCOL=ROOT/'results/baseline_A_frozen_protocol.json'
BCD_PROTOCOL=ROOT/'results/association_variants/frozen_bcd.json'
RESOLUTIONS=(360,720,1080)
GROUPS=('A','B','C1','C2','C3','D1','D2','D3')


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()


def read_json(path): return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8'); temp.replace(path)


def rows(path):
    with path.open(newline='',encoding='utf-8') as f: return list(csv.DictReader(f))


def entries():
    """Only the nine verified development families, with 360 as visual source."""
    manifest=read_json(DATA/'challenge_manifest.json')
    overview=read_json(DATA/'challenge_overview.json')
    verified={p['family'] for p in overview['pair_checks'] if p['split']!='test' and p['rgb_pixels_identical'] and p['gt_and_joints_identical'] and p['encoded_video_hash_identical']}
    by=defaultdict(dict)
    for e in manifest['sequences']:
        if e['split'] not in ('train','validation'): continue
        if e['state']!='structural_QA_pass' or e['resolution_family'] not in verified: raise RuntimeError('Unverified challenge family')
        by[e['resolution_family']][e['lidar_resolution']]=e
    if len(by)!=9 or any(set(v)!=set(RESOLUTIONS) for v in by.values()): raise RuntimeError('Unexpected development family set')
    return dict(sorted(by.items()))


def protocol():
    p=read_json(BASE_PROTOCOL); b=read_json(BCD_PROTOCOL)
    if b['baseline_protocol_sha256']!=sha256(BASE_PROTOCOL): raise RuntimeError('Original BCD protocol changed')
    for source,digest in {**p['source_sha256'],**b['source_sha256']}.items():
        if sha256(ROOT/source)!=digest: raise RuntimeError(f'Original frozen source changed: {source}')
    if sha256(ROOT/'data/simulation/dataset_manifest.json')!=p['manifest_sha256']: raise RuntimeError('Original manifest changed')
    if sha256(Path(p['checkpoint']))!=p['checkpoint_sha256']: raise RuntimeError('Classifier checkpoint changed')
    return p,b


def scene_dir(e):
    if e['split'] not in ('train','validation'): raise RuntimeError('Held-out inference forbidden')
    return ROOT/e['data']


def verify_file(e,name):
    path=scene_dir(e)/name
    if sha256(path)!=e['summary']['sha256'][name]: raise RuntimeError(f'Input hash mismatch: {path}')
    return path


def rgb_sequence_hash(e):
    h=hashlib.sha256(); d=scene_dir(e)/'rgb'
    for i in range(1,e['frames']+1):
        h.update(sha256(d/f'{i:04d}.png').encode('ascii'))
    return h.hexdigest()


def visual_folder(family): return OUT/'visual'/family


def verify_visual(e,stage):
    folder=visual_folder(e['resolution_family']); receipt=read_json(folder/f'{stage}_receipt.json')
    if receipt['stage']!=stage or receipt['source_scene']!=e['scene'] or receipt['frames']!=e['frames'] or receipt['source_sha256']!=sha256(ROOT/'challenge_visual.py'): raise RuntimeError('Visual receipt mismatch')
    p,_=protocol(); key='tracking' if stage=='detection' else 'pose'
    if receipt['model_sha256']!=p['runtime']['models'][key]['sha256']: raise RuntimeError('Visual model changed')
    expected=verify_file(e,'video.mp4') if stage=='detection' else None
    input_hash=sha256(expected) if expected else rgb_sequence_hash(e)
    if receipt['input_sha256']!=input_hash: raise RuntimeError('Visual input changed')
    for name,digest in receipt['outputs'].items():
        if sha256(folder/name)!=digest: raise RuntimeError(f'Visual output changed: {folder/name}')
    return receipt


def gt_records(entry):
    import numpy as np
    by=defaultdict(list)
    for r in rows(verify_file(entry,'ground_truth.csv')):
        if r['visible']=='1': by[int(r['frame'])].append({'person_id':r['person_id'],'label':int(r['label']),'box':np.array([float(r[k]) for k in ('x1','y1','x2','y2')])})
    return by
