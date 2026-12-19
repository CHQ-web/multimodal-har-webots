"""Replay floor timing and score frozen lobby projection vs. per-floor vertical-line fits."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import semantic2d_calibration as cal
from semantic2d_controls import HEIGHT, metrics, rows
from download_semantic2d_floors import ROOT, BASE, SCENES
from ost_semantic2d.model import Geometry, timings
from real_data import checksum, write_json

OUT = ROOT / 'results/semantic2d_floors_v1'
LABELS = Path(__file__).with_name('semantic2d_floors_controls.csv')
LOBBY = ROOT / 'results/semantic2d_calibration_v1/summary.json'
SHIFT = -6.435438184857617  # fixed from lobby association v2, no fitting on these controls


def pct(x):
    return np.percentile(x, [50, 95, 100]).tolist()


def check_rgb(src, count):
    def decode(i):
        img = cv2.imread(str(src/'rgb'/f'{i:06d}.jpg'))
        if img is None or img.shape != (360,640,3):
            raise ValueError(f'Frame {i} failed decode')
    if len(list((src/'rgb').glob('*.jpg'))) != count:
        raise ValueError('RGB count')
    with ThreadPoolExecutor(6) as pool:
        for _ in pool.map(decode, range(count)):
            pass


def sync(src, dest, model, st, sa):
    cal.verify_pairs(src, dest, model['scan'])
    a = np.loadtxt(dest/'pairs_scan_end.csv',delimiter=',',skiprows=1,usecols=(0,1,2,4,9),dtype=np.int64)
    ids, t, arrival, stored, slow = a.T
    duration = round(model['scan_duration_ms']*1e6)
    online, off, _ = timings(t,arrival,st,sa,duration)
    ok, valid = online>=0, off>=0
    if not np.array_equal(online,stored) or np.any(sa[online[ok]]>arrival[ok]) or np.any(st[online[ok]]+duration>t[ok]):
        raise ValueError('Causality violation')
    mid = st + duration//2
    # Check two bracketing scans independently, including both stream boundaries.
    right = np.searchsorted(mid,t)
    best = np.minimum(abs(t-mid[(right-1).clip(min=0)]),abs(t-mid[right.clip(max=len(st)-1)]))
    if not np.array_equal(best<=25_000_000,valid) or not np.array_equal(best[valid],abs(mid[off[valid]]-t[valid])):
        raise ValueError('Offline sync mismatch')
    with (dest/'sync.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f)
        w.writerow(['frame','rgb_ns','arrival_ns','scan_index','start_age_ms','mid_age_ms','last_beam_age_ms',
                    'offline_scan','offline_mid_age_ms','low_motion','member'])
        for i,j,k in zip(ids,online,off):
            ages=[(t[i]-st[j]-x)/1e6 for x in (0,duration//2,duration)] if j>=0 else ['']*3
            w.writerow([i,t[i],arrival[i],j,*ages,k,(t[i]-mid[k])/1e6 if k>=0 else '',slow[i],f'rgb/{i:06d}.jpg'])
    return dict(online=int(ok.sum()),online_missing=ids[~ok].tolist(),offline=int(valid.sum()),
                offline_missing=ids[~valid].tolist(),rgb_gaps_over_100ms=int((np.diff(t)>100_000_000).sum()),
                rgb_max_gap_ms=float(np.diff(t).max()/1e6),scan_max_gap_ms=float(np.diff(st).max()/1e6),
                online_abs_mid_ms_p50_p95_max=pct((t[ok]-mid[online[ok]])/1e6),
                online_last_beam_ms_p50_p95_max=pct((t[ok]-st[online[ok]]-duration)/1e6),
                offline_abs_mid_ms_p50_p95_max=pct(best[valid]/1e6),
                offline_future_end=int(np.sum(st[off[valid]]+duration>t[valid])),
                nominal_end_after_recording=int(np.sum(st+duration>sa)),hardware_sync_verified=False)


def spatial(no, model, src, dest, raw, valid):
    meta = cal.read(LOBBY)
    if model['raw_intrinsics']!=meta['raw_intrinsics'] or model['scan']!=meta['scan'] or not np.allclose(
            model['T_camera_from_laser'],meta['T_camera_from_laser'],rtol=0,atol=1e-8):
        raise ValueError('Camera geometry differs from lobby')
    lobby, floor = Geometry(meta), Geometry(model)
    labels = [r for r in rows(LABELS) if int(r['floor'])==no]
    pairs = rows(dest/'pairs_scan_end.csv')
    pts, ref, frame_ids = [], [], []
    for row in labels:
        i,k,u,v = [int(row[key]) for key in ('frame','beam','u','v')]
        j = int(pairs[i]['scan_index'])
        if i%10==0 or pairs[i]['low_motion']!='1' or j<0 or not valid[j,k]:
            raise ValueError(f'Invalid control {i}/{k}')
        pts.append([*(floor.cs[k]*float(raw[j,k])),-HEIGHT])
        ref.append([u,v])
        frame_ids.append(i)
    pts,ref = np.array(pts), np.array(ref)
    T = np.array(model['T_camera_from_laser'])
    K = floor.params[1]
    pred = {'tf_pinhole': cal.project(pts,T,K),
            'lobby_fixed': cal.project(pts,*lobby.params)+[0,SHIFT],
            'floor_fit': cal.project(pts,*floor.params),
            'floor_fit_lobby_shift': cal.project(pts,*floor.params)+[0,SHIFT]}
    stats={k:metrics(p,ref) for k,p in pred.items()}
    idx = np.unique([r['landmark'] for r in labels],return_index=True)[1]
    first={k:metrics(p[idx],ref[idx]) for k,p in pred.items()}
    with (dest/'control_errors.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f)
        w.writerow([*labels[0],'scan','model','pred_u','pred_v','error_px'])
        for n,row in enumerate(labels):
            for key,values in pred.items():
                w.writerow([*row.values(),pairs[frame_ids[n]]['scan_index'],key,*values[n],np.linalg.norm(values[n]-ref[n])])
    panels=[]
    for i in sorted(set(frame_ids)):
        im=cv2.imread(str(src/'rgb'/f'{i:06d}.jpg'))
        for n in np.flatnonzero(np.array(frame_ids)==i):
            for key,color in [('tf_pinhole',(10,155,255)),('lobby_fixed',(50,255,60))]:
                point=tuple(np.rint(pred[key][n]).astype(int))
                cv2.circle(im,point,6,color,2,cv2.LINE_AA)
            cv2.drawMarker(im,tuple(ref[n]),(0,0,0),cv2.MARKER_CROSS,15,4)
            cv2.drawMarker(im,tuple(ref[n]),(255,255,255),cv2.MARKER_CROSS,15,2)
        cv2.rectangle(im,(0,0),(639,31),(40,33,20),-1)
        cv2.putText(im,f'F{no} / {i}    + mark    orange: TF    green: lobby corrected',(10,22),0,.55,(255,255,255),1,cv2.LINE_AA)
        panels.append(im)
    if len(panels)%2: panels.append(np.zeros_like(panels[0]))
    if not cv2.imwrite(str(dest/'controls.jpg'),np.vstack([np.hstack(panels[k:k+2]) for k in range(0,len(panels),2)])):
        raise OSError('Cannot write panel')
    return dict(controls=len(labels),frames=len(set(frame_ids)),height_m=HEIGHT,shift_px=SHIFT,
                lobby_geometry_equal=True,models=stats,first_per_feature=first,
                label_sha256=checksum(LABELS),lobby_sha256=checksum(LOBBY),
                evidence='Assistant-marked static floor contacts, no surveyed laser spot or identity truth')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reuse-calibration',action='store_true')
    args=parser.parse_args()
    cv2.setNumThreads(1)
    for no,name in zip([4,8],SCENES):
        folder, dest = BASE/name, OUT/name
        src=folder/'semantic2d'
        dest.mkdir(parents=True,exist_ok=True)
        if not args.reuse_calibration:
            cal.analyze(src,folder/'calibration',dest)
        model=cal.read(dest/'summary.json')
        if model['sequence']!=name:
            raise ValueError('Wrong sequence')
        for fn in [src/'scans.npz',src/'pairs.csv',src/(name+'.bag')]:
            if checksum(fn)!=model['source_hashes'][fn.name]:
                raise ValueError(fn)
        with np.load(src/'scans.npz') as z:
            timing=sync(src,dest,model,z['stamp_ns'],z['arrival_ns'])
            space=spatial(no,model,src,dest,z['raw'],z['valid'])
        print(name,timing,flush=True)
        print({k:(v['median_px'],v['rmse_px'],v['within_10px']) for k,v in space['models'].items()},flush=True)
        check_rgb(src,model['rgb'])
        report=dict(sequence=name,floor=no,rgb_decoded=model['rgb'],scans=model['scans'],
                    info_matches=model['camera_info_matches'],timing=timing,spatial=space,
                    verified_for_fusion=False,hashes={p:checksum(dest/p) for p in
                    ['summary.json','sync.csv','control_errors.csv','controls.jpg','pairs_scan_end.csv']})
        write_json(dest/'floor_validation.json',report)
        print('Verified',dest,flush=True)


if __name__ == '__main__':
    main()
