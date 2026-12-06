"""Persistent CPU RTMO worker with the frozen pose interpreter and recovery policy."""
import contextlib
import json
import sys
from time import perf_counter

import cv2
import numpy as np

from challenge_visual import setup_pose
from recover_occluded_pose import full_matches, crop_candidate, valid_count, skeleton_box


def process(body, request):
    start = perf_counter()
    image = cv2.imread(request['rgb'])
    if image is None or image.shape[:2] != (720,1280):
        raise ValueError('Invalid raw frame')
    read_ms = (perf_counter()-start)*1000
    body.pose_model.score_thr = .7
    start = perf_counter()
    kp, scores = body(image)
    valid = (scores >= .3).sum(axis=1) >= 4
    raw = {'keypoints': kp[valid].tolist(), 'scores': scores[valid].tolist()}
    full_ms = (perf_counter()-start)*1000

    start = perf_counter()
    boxes = [np.asarray(t['box'],dtype=float) for t in request['tracks']]
    matches = full_matches(boxes,raw)
    missing = [i for i in range(len(boxes)) if i not in matches or valid_count(*matches[i]) < 6]
    sources = {i:'full' for i in matches}
    body.pose_model.score_thr = .5
    for i in sorted(missing,key=lambda j:-np.prod(boxes[j][2:]-boxes[j][:2])):
        others = [b for j,b in enumerate(boxes) if j != i]
        used = [skeleton_box(*p) for j,p in matches.items() if j != i and valid_count(*p) >= 6]
        candidate,_ = crop_candidate(body,image,boxes[i],others,used)
        if candidate is not None:
            matches[i]=candidate
            sources[i]='crop'
    poses=[]
    for i,t in enumerate(request['tracks']):
        k,s=matches.get(i,(np.zeros((17,2)),np.zeros(17)))
        s=np.where(np.isfinite(k).all(axis=1)&np.isfinite(s),s,0.)
        k=np.where(np.isfinite(k),k,0.)
        poses.append(dict(raw_track_id=t['track_id'],box=t['box'],source=sources.get(i,'missing'),
                          recovered=dict(keypoints=k.tolist(),scores=s.tolist(),valid_joints=valid_count(k,s))))
    return dict(poses=poses,png_read_ms=read_ms,rtmo_ms=full_ms,
                recovery_ms=(perf_counter()-start)*1000,roi_calls=len(missing))


def main():
    # Third-party progress output belongs on stderr, never in the JSON channel.
    with contextlib.redirect_stdout(sys.stderr):
        body=setup_pose()
    print(json.dumps({'ready':True}),flush=True)
    for line in sys.stdin:
        with contextlib.redirect_stdout(sys.stderr):
            response=process(body,json.loads(line))
        print(json.dumps(response,allow_nan=False),flush=True)


if __name__=='__main__':
    main()
