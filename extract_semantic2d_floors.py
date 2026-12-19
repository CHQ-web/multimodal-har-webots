"""Export unchanged RGB JPEGs, scan arrays, TF, camera metadata and odometry. Run with tools/ros."""
import csv
import sys
from pathlib import Path

import numpy as np
from rosbags.highlevel import AnyReader

from real_data import BASE, checksum, write_json
from semantic2d_ros_export import export, stamp

CAM = '/zed_node/rgb_raw/image_raw_color/compressed'


def extract(name):
    if name not in ('2024-04-11-14-37-14', '2024-04-04-14-50-01'):
        raise ValueError(name)
    folder = BASE / 'processed/semantic2d_floors_v1' / name
    src, cache = folder/'semantic2d', folder/'calibration'
    bag = src/(name+'.bag')
    rgb = src/'rgb'
    rgb.mkdir(exist_ok=True)
    times, scans, ranges, intensities = [], [], [], []
    geometry = None
    with AnyReader([bag]) as reader:
        sel = [c for c in reader.connections if c.topic in (CAM, '/scan')]
        expected = {t: sum(c.msgcount for c in sel if c.topic == t) for t in (CAM, '/scan')}
        print(name, expected, flush=True)
        for conn, arrival, raw in reader.messages(connections=sel):
            msg = reader.deserialize(raw, conn.msgtype)
            timing = stamp(msg), arrival
            if conn.topic == CAM:
                data = msg.data.tobytes()
                if not data.startswith(b'\xff\xd8') or not data.endswith(b'\xff\xd9'):
                    raise ValueError(f'Invalid JPEG at {len(times)}')
                (rgb/f'{len(times):06d}.jpg').write_bytes(data)
                times.append(timing)
            else:
                g = (len(msg.ranges), msg.angle_min, msg.angle_increment, msg.range_min, msg.range_max)
                if geometry and geometry != g:
                    raise ValueError('Changing laser geometry')
                geometry = g
                scans.append(timing)
                ranges.append(msg.ranges.copy())
                intensities.append(msg.intensities.copy())
    if not times or not scans or len(times) != expected[CAM] or len(scans) != expected['/scan']:
        raise ValueError('Incomplete messages')
    t, a = np.array(times, np.int64).T
    st, sa = np.array(scans, np.int64).T
    if any((np.diff(x) < 0).any() for x in (t, a, st, sa)):
        raise ValueError('Non-monotonic timestamps')
    idx = np.minimum(np.searchsorted(st,t,side='right'),np.searchsorted(sa,a,side='right'))-1
    idx[t-st[idx.clip(min=0)]>50_000_000] = -1
    ages = (t-st[idx])/1e6
    with (src/'pairs.csv').open('w',newline='',encoding='utf8') as f:
        w = csv.writer(f)
        w.writerow(['rgb_index','rgb_ns','arrival_ns','scan_index','age_ms'])
        for i,k in enumerate(idx):
            w.writerow([i,t[i],a[i],k,ages[i] if k>=0 else ''])
    raw = np.stack(ranges)
    valid = np.isfinite(raw) & (raw >= geometry[3]) & (raw < geometry[4]) & (raw > 0)
    np.savez_compressed(src/'scans.npz',raw=raw,valid=valid,stamp_ns=st,arrival_ns=sa,
                        intensities=np.stack(intensities))
    meta = dict(sequence=name, rgb_topic=CAM, scan_topic='/scan', rgb_frames=len(t), scans=len(st),
                paired=int((idx>=0).sum()), tolerance_ms=50, duration_s=float((t[-1]-t[0])/1e9),
                median_age_ms=float(np.median(ages[idx>=0])), beams=geometry[0], angle_min=geometry[1],
                angle_increment=geometry[2], range_min=geometry[3], range_max=geometry[4],
                spatial_projection_verified=False, identity_and_action_gt_verified=False,
                bag_sha256=checksum(bag), zip_sha256=checksum(BASE/'datasets/TempleRAIL/semantic2d/rosbags'/(name+'.zip')),
                valid_fraction=float(valid.mean()), valid_excludes_maximum_range=True)
    write_json(folder/'manifest.json',dict(semantic2d=meta))
    print(meta,flush=True)
    export(src,cache,10)


if __name__ == '__main__':
    for scene in sys.argv[1:]:
        extract(scene)
