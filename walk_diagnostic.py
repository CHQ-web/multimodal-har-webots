"""Native RGB, RTMO, odometry and laser checks. No person identity or action inference from labels."""
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from ost_semantic2d.model import project, HEIGHT
from ost_semantic_windows.model import overlap, transitions
from semantic_fusion_heads import kinematics


def amplitude(x):
    if len(x) < 4:
        return None
    return float(np.diff(np.percentile(x, [10, 90]))[0])


def gait(pose):
    vis = pose[:, :, 3] > .5
    both = vis[:, 15] & vis[:, 16]
    delta = pose[both, 15, :2] - pose[both, 16, :2]
    out = dict(ankle_pairs=int(both.sum()), knee_pairs=int(vis[:, 13:15].all(1).sum()),
               ankle_span=amplitude(np.linalg.norm(delta, axis=1)),
               ankle_dx=amplitude(delta[:, 0]), ankle_dy=amplitude(delta[:, 1]))
    for k, name in ((13, 'left'), (14, 'right')):
        ok = vis[:, [k-2, k, k+2]].all(1)
        a, b, c = pose[ok][:, [k-2, k, k+2], :2].transpose(1, 0, 2)
        v, w = a-b, c-b
        den = np.linalg.norm(v, axis=1)*np.linalg.norm(w, axis=1)
        good = den > 1e-4
        cos = (v[good]*w[good]).sum(1)/den[good]
        out[name+'_knee_deg'] = amplitude(np.degrees(np.arccos(np.clip(cos, -1, 1))))
    return out


def ego(odom, stamp):
    times = odom['times']
    ix = times.searchsorted(stamp, side='right')-1
    if ix.min() < 0 or np.max(stamp-times[ix]) > 50_000_000:
        raise ValueError('Stale odometry')
    v = odom['values'][ix]
    yaw = np.unwrap(Rotation.from_quat(v[:, 3:7]).as_euler('xyz')[:, 2])
    return dict(base_path_m=np.linalg.norm(np.diff(v[:, :2], axis=0), axis=1).sum(),
                yaw_deg=np.degrees(np.abs(np.diff(yaw)).sum()))


def image_motion(images, boxes, people):
    # Estimate local background flow between adjacent frames, masking all tracked people.
    flows, target, counts = [], [], []
    gray = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in images]
    masks = []
    for frame in people:
        mask = np.full(gray[0].shape, 255, np.uint8)
        for p in frame:
            x, y, X, Y = np.rint(p['box']).astype(int)
            cv2.rectangle(mask, (x-6, y-6), (X+6, Y+6), 0, -1)
        masks.append(mask)
    feet = np.column_stack([boxes[:, [0, 2]].mean(1), boxes[:, 3]])
    for j, (a, b) in enumerate(zip(gray, gray[1:])):
        u = cv2.goodFeaturesToTrack(a, 400, .008, 6, mask=masks[j])
        if u is None:
            continue
        v, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, u, None)
        back, rev, _ = cv2.calcOpticalFlowPyrLK(b, a, v, None)
        x, y = np.rint(v[:, 0]).astype(int).T
        keep = (ok[:, 0] & rev[:, 0]).astype(bool) & (np.linalg.norm((back-u)[:, 0], axis=1) < 1.)
        keep &= (x >= 0) & (y >= 0) & (x < b.shape[1]) & (y < b.shape[0])
        keep[keep] &= masks[j+1][y[keep], x[keep]] > 0
        ids = np.flatnonzero(keep)
        if len(ids) < 8:
            continue
        ids = ids[np.argsort(np.linalg.norm(u[ids, 0]-feet[j], axis=1))[:30]]
        flows.append(np.median((v-u)[ids, 0], axis=0))
        counts.append(len(ids))
        target.append(feet[j+1]-feet[j])
    norm = np.linalg.norm
    return dict(flow_pairs=len(counts), bg_path_px=sum(map(norm, flows)),
                foot_net_px=norm(feet[-1]-feet[0]),
                bg_net_px=norm(np.sum(flows, axis=0)) if counts else None,
                relative_net_px=norm(np.sum(target, axis=0)-np.sum(flows, axis=0)) if counts else None)


def continuity(boxes, pose, frames, clock, tid, people):
    events = transitions(boxes, pose, frames, clock)
    crowd = [overlap(b, [np.asarray(p['box']) for p in pp if p['track_id'] != tid])
             for b, pp in zip(boxes, people)]
    i = (np.minimum(boxes[:-1, 2:], boxes[1:, 2:]) -
         np.maximum(boxes[:-1, :2], boxes[1:, :2])).clip(0).prod(1)
    area = (boxes[:, 2:]-boxes[:, :2]).prod(1)
    return dict(gaps=events['gap'].sum(), box_jumps=events['box_jump'].sum(),
                pose_jumps=events['pose_jump'].sum(), max_overlap=max(crowd),
                min_iou=np.min(i/(area[:-1]+area[1:]-i)))


def distance(p, uv):
    pts = np.asarray(p['keypoints'])
    choices = []
    for k in (13, 14):
        if not (p['mask'][k] and p['mask'][k+2]):
            continue
        a, b = pts[k], pts[k+2]
        v = b-a
        t = np.clip((uv-a)@v/max(1e-8, v@v), 0, 1)
        choices.append((np.linalg.norm(uv-a-t*v), k))
    return min(choices, default=(np.inf, -1))


def beam_check(bg, geometry, shift, scan, beam, target, others):
    j, k = int(scan), int(beam)
    if j < 0 or k < 0 or not bg.valid[j, k] or not bg.ok[j]:
        raise ValueError('Unavailable measurement')
    cluster = geometry.clusters(bg.raw[j], bg.valid[j])
    row, = cluster[cluster[:, 2] == k]
    lo, hi = map(int, row[:2])
    points = bg.xy(j, np.arange(lo, hi+1))
    hit, seen = bg.votes(j, points)
    uv, floor = row[6:8] + [0, shift], row[8:10] + [0, shift]
    ds, knee = distance(target, uv)
    if knee < 0:
        raise ValueError('Missing target leg for L8')
    da = np.linalg.norm(np.array(target['keypoints'][knee+2])-floor)
    h = target['box'][3]-target['box'][1]
    rival = min((distance(p, uv)[0] for p in others), default=np.inf)
    xyz = np.column_stack([points, np.zeros(len(points))])
    pixels = project(xyz, *geometry.params) + [0, shift]
    xyz_center = np.r_[bg.xy(j, np.array([k]))[0], 0.]
    np.testing.assert_allclose(project((xyz_center-[0, 0, HEIGHT])[None], *geometry.params)[0]+[0,shift], floor)
    info = dict(beam=k, scan=j, u=uv[0], v=uv[1], foot_u=floor[0], foot_v=floor[1],
                leg=knee, shank_px=ds, floor_px=da, other_closer=int(rival < ds),
                static_hits=hit, history=seen, width_m=np.linalg.norm(points[-1]-points[0]),
                near=int(ds <= .08*h+3 and da <= .14*h+5), range_m=bg.raw[j, k])
    return info, pixels, uv


def track_speed(clock, pos):
    if len(clock) < 3 or clock[-1]-clock[0] < 200_000_000:
        raise ValueError('Too few scans')
    return np.expm1(kinematics(np.asarray(clock), np.asarray(pos), np.ones(len(clock)))[0])
