"""Check the frozen floor products and export selected visual examples without re-running inference."""
import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path

import cv2
import numpy as np

from preview_semantic2d import Painter, render
from run_semantic2d_floor_visual import DATA, RESULTS, VIS, FLOORS, REV, read, checksum, write_json

# Digest of the concatenated JPEG message payloads, independently read from each source ROS bag.
ROS_RGB = {4:'9a64b5280300fa9fa6bd10dabbb2668453ed80741a7d89cfe9352f1c6d1fcf7a',
           8:'ad201356d22a9d48786d346fad23f8ac30013155e0656b2e39b0002bffc2a678'}
SAMPLES = {4:[8,85,255], 8:[1531,5518,5672]}


def summarize(track):
    frames = np.array([r[0] for r in track])
    times = np.array([r[1] for r in track], dtype=np.int64)
    usable = np.array([r[2]>=6 for r in track])
    lower = np.array([sum(r[3][11:])==6 for r in track])
    gaps = np.diff(frames)-1
    return dict(first=int(frames[0]),last=int(frames[-1]),observations=len(track),
                absent_inside_span=int(gaps.sum()),rgb_intervals_over_100ms=int((np.diff(times)>100000000).sum()),
                with_6_joints=int(usable.sum()),both_hips_knees_ankles=int(lower.sum()))


def report(no):
    name,n = FLOORS[no]
    root, dest = DATA/name, RESULTS/name/'visual'
    src = root/VIS
    proof = read(src/'verification.json')
    audit = read(src/'audit.json')
    config = read(src/'config.json')
    if (proof['status']!='PASS' or proof['engine']!=REV or proof['sequence']!=name or
            checksum(src/'audit.json')!=proof['score']['audit_sha256'] or audit['frames']!=n or
            config['source']['archive_sha256']!=ROS_RGB[no] or
            checksum(root/'processed/semantic2d_rgb_v1/images.bin')!=ROS_RGB[no]):
        raise ValueError('Invalid proof or original RGB mismatch')
    for product,sha in proof['score']['products'].items():
        if checksum(src/product)!=sha:
            raise ValueError(product)
    dest.mkdir(exist_ok=True,parents=True)
    tracks = defaultdict(list)
    shots=[]
    with (src/'poses.jsonl').open(encoding='utf8') as f:
        for line in f:
            r=json.loads(line)
            i=r['frame']
            for t in r['tracks']:
                tracks[t['track_id']].append((i,r['rgb_ns'],t['valid_joints'],t['mask']))
            if i in SAMPLES[no]:
                img=cv2.imread(str(root/'semantic2d'/f'rgb/{i:06d}.jpg'))
                canvas=Painter(config['tracker_fps']).draw(img,r,f'Floor {no}  /  spot check')
                shots.append(cv2.resize(canvas,(960,630),interpolation=cv2.INTER_AREA))
    if len(shots)!=3 or not cv2.imwrite(str(dest/'sample_frames.jpg'),np.vstack(shots)):
        raise ValueError('Incomplete examples')
    rows=[dict(floor=no,sequence=name,track_id=k,**summarize(v)) for k,v in sorted(tracks.items())]
    if (len(rows)!=audit['track_ids'] or sum(r['observations'] for r in rows)!=audit['stats']['track_rows']
            or sum(r['with_6_joints'] for r in rows)!=audit['stats']['with_6_joints']):
        raise ValueError('Unreconciled track totals')
    with (dest/'per_track.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    render(root,src,dest)
    summary=dict(floor=no,sequence=name,ros_payload_sha256=ROS_RGB[no],audit=audit,
                 all_lower_joints=sum(r['both_hips_knees_ankles'] for r in rows),
                 samples=SAMPLES[no],visuals={f:checksum(dest/f) for f in
                 ('per_track.csv','sample_frames.jpg','timeline.csv','preview.mp4','example.jpg')})
    write_json(dest/'visual_summary.json',summary)
    print(name,summary['all_lower_joints'],dest,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--floor',type=int,choices=[4,8])
    args=parser.parse_args()
    for no in [args.floor] if args.floor else FLOORS:
        report(no)
