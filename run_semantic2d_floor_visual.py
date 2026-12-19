"""Run the frozen lobby visual baseline on two independent floors through Open-ScientistTwo."""
import argparse
import csv
from datetime import datetime
from pathlib import Path
import shutil

from extract_semantic2d import index, read, lock
from real_data import BASE, checksum, write_json
from replay_ost_safer import HERE, OST, REV, engine

FLOORS = {4: ('2024-04-11-14-37-14', 6918), 8: ('2024-04-04-14-50-01', 7998)}
DATA = BASE/'processed/semantic2d_floors_v1'
RESULTS = BASE/'results/semantic2d_floors_v1'
VIS = 'processed/semantic2d_visual_v1'


def prepare(name, n):
    root, result = DATA/name, RESULTS/name
    original = read(root/'manifest.json')['semantic2d']
    report = read(result/'floor_validation.json')
    if not (name == original['sequence'] == report['sequence'] and
            n == original['rgb_frames'] == report['rgb_decoded']):
        raise ValueError('Floor input mismatch')
    for f in ['sync.csv','pairs_scan_end.csv']:
        if checksum(result/f) != report['hashes'][f]:
            raise ValueError('Unverified pairing file: '+f)
    # Keep scene-specific roots compatible with the lobby extractor and its audit.
    archive = root/'processed/semantic2d_rgb_v1'
    pairs = root/'results/semantic2d_calibration_v1/pairs_scan_end.csv'
    archive.mkdir(exist_ok=True, parents=True)
    pairs.parent.mkdir(exist_ok=True, parents=True)
    if not pairs.exists():
        shutil.copyfile(result/pairs.name,pairs)
    if checksum(pairs) != report['hashes'][pairs.name]:
        raise ValueError('Cached pairs changed')
    if not (archive/'manifest.json').exists():
        with (result/'sync.csv').open(encoding='utf8') as src, pairs.open(encoding='utf8') as sync, (
                archive/'images.tmp').open('wb') as images, (archive/'frames.tmp').open('w',encoding='utf8',newline='') as fp:
            w = csv.writer(fp)
            w.writerow(['frame','rgb_ns','arrival_ns','scan_index','offset','size','member'])
            for i,(r,s) in enumerate(zip(csv.DictReader(src),csv.DictReader(sync),strict=True)):
                keys = ['rgb_ns','arrival_ns','scan_index']
                if (i!=int(r['frame']) or i!=int(s['rgb_index']) or any(r[k]!=s[k] for k in keys)
                        or r['member']!=f'rgb/{i:06d}.jpg'):
                    raise ValueError(f'Time/index mismatch at {i}')
                b = (root/'semantic2d'/r['member']).read_bytes()
                w.writerow([i,*(r[k] for k in keys),images.tell(),len(b),f'{i:06d}.jpg'])
                images.write(b)
        (archive/'images.tmp').replace(archive/'images.bin')
        (archive/'frames.tmp').replace(archive/'frames.csv')
        write_json(archive/'manifest.json', dict(sequence=name,frames=n,bag_sha256=original['bag_sha256'],
                   pairs_sha256=checksum(pairs),index_sha256=checksum(archive/'frames.csv'),
                   archive_sha256=checksum(archive/'images.bin')))
    _,meta,rows,fps = index(root)
    if (meta['sequence']!=name or meta['bag_sha256']!=original['bag_sha256'] or len(rows)!=n or fps!=15):
        raise ValueError('Bad source manifest or tracker FPS')
    return report['timing']['online']


def run(no, audits):
    name,n = FLOORS[no]
    root = DATA/name
    dst = root/VIS
    print('Preparing',no,name,n,flush=True)
    paired = prepare(name,n)
    baseline = read(BASE/VIS/'config.json')
    files = {HERE/f:h for f,h in baseline['sha256'].items() if f.endswith('.py')}
    for f,h in baseline['sha256'].items():
        if f.endswith('.pth'):
            files[Path.home()/'.roboflow/models'/f] = h
        if f.endswith('.onnx'):
            files[Path.home()/'.cache/rtmlib/hub/checkpoints'/f] = h
    for p in [HERE/'check_semantic2d_extraction.py',HERE/'real_data.py',root/'processed/semantic2d_rgb_v1/manifest.json',
              RESULTS/name/'floor_validation.json']:
        files[p] = checksum(p)
    result = RESULTS/name/'visual_ost'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    snapshot = result/'snapshot'
    snapshot.mkdir(parents=True)
    shutil.copyfile(HERE/'ost_floor_visual/eval.py',snapshot/'eval.py')
    write_json(snapshot/'config.json',dict(project=str(HERE),root=str(root),sequence=name,frames=n,
               online=paired,engine=REV,files={str(k):v for k,v in files.items()},
               baseline={k:v for k,v in baseline.items() if k not in ('source','frames')}))
    write_json(snapshot/'task_spec.json',dict(title='Semantic2D full visual coverage',primary_metric='frames',
               higher_is_better=True,eval_timeout=5400))
    hashes = {p.name:checksum(p) for p in snapshot.iterdir()}
    protected = audits.hashes(snapshot)
    scores = []
    for i in [1,2]:
        print('Open-ScientistTwo',name,'pass',i,'progress',dst/'progress.json',flush=True)
        score = audits.evaluate(snapshot,mode='full',split='validation')
        audits.protect(snapshot,protected)
        if hashes != {p.name:checksum(p) for p in snapshot.iterdir()}:
            raise RuntimeError('Modified snapshot')
        write_json(result/f'pass{i}.json',score)
        scores.append(score)
        print(score,flush=True)
    if scores[0]!=scores[1] or scores[0]['frames']!=n or checksum(dst/'audit.json')!=scores[0]['audit_sha256']:
        raise ValueError('Audit mismatch')
    proof = dict(status='PASS',sequence=name,engine=REV,snapshot=hashes,driver_sha256=checksum(Path(__file__)),
                 score=scores[0],passes=2,scope='One cached GPU extraction, two integrity audits. No labels or fusion.')
    write_json(result/'verification.json',proof)
    write_json(dst/'verification.json',dict(proof,run=str(result)))
    print('PASS',name,result,flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--floor',type=int,choices=[4,8])
    parser.add_argument('--status',action='store_true')
    args=parser.parse_args()
    selected=[args.floor] if args.floor else list(FLOORS)
    if args.status:
        for no in selected:
            name,n=FLOORS[no]
            dst=DATA/name/VIS
            f=dst/'progress.json'
            state=read(f) if f.exists() else {}
            print(f'F{no}: {state.get("done",0)}/{n}, tracks={state.get("stats",{}).get("track_rows",0)}, '
                  f'last ETA={state.get("eta_s","?")}s, verified={(dst/"verification.json").exists()}')
    else:
        audits=engine(OST.resolve())
        with lock(RESULTS/'visual_batch'):
            for no in selected:
                run(no,audits)
