"""Extract shared RF-DETR or RTMO observations once per development family."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter
import importlib.metadata

from challenge_round2_common import ROOT, entries, protocol, scene_dir, verify_file, rgb_sequence_hash, visual_folder, verify_visual, sha256, write_json


def setup_detector():
    import torch
    from rfdetr import RFDETRNano
    if not torch.cuda.is_available(): raise RuntimeError('Frozen visual protocol requires CUDA')
    return RFDETRNano(device='cuda')


def detection(e,model,folder):
    import cv2
    import numpy as np
    import torch
    from rfdetr.assets.coco_classes import COCO_CLASSES
    video=verify_file(e,'video.mp4'); cap=cv2.VideoCapture(str(video))
    if not cap.isOpened(): raise RuntimeError(f'Cannot open {video}')
    n=0; count=0; low=0; times=[]
    final=folder/'detections.csv'; tmp=folder/'detections.csv.tmp'
    try:
        with tmp.open('w',newline='',encoding='utf-8') as f:
            w=csv.writer(f); w.writerow(['frame','confidence','x1','y1','x2','y2'])
            while True:
                ok,frame=cap.read()
                if not ok: break
                n+=1; rgb=cv2.cvtColor(cv2.resize(frame,(1280,720)),cv2.COLOR_BGR2RGB)
                torch.cuda.synchronize(); start=perf_counter(); pred=model.predict(rgb,threshold=.1); torch.cuda.synchronize(); times.append((perf_counter()-start)*1000)
                keep=np.array([COCO_CLASSES[int(c)]=='person' for c in pred.class_id],dtype=bool); pred=pred[keep]
                for b,c in zip(pred.xyxy,pred.confidence):
                    w.writerow([n,float(c),*b.tolist()]); count+=1; low+=float(c)<.5
    finally: cap.release()
    if n!=e['frames']: raise RuntimeError('Unexpected video length')
    tmp.replace(final)
    return {'detection_records':count,'low_confidence_records':low,'median_predict_ms':float(np.median(times[3:] or times)), 'timing_scope':'synchronized model.predict only; excludes frame IO and tracking; first three calls per scene excluded'},sha256(video),[final]


def setup_pose():
    from rtmlib import Body
    b=Body(pose='rtmo',mode='lightweight',to_openpose=False,backend='onnxruntime',device='cpu')
    b.pose_model.score_thr=.7
    return b


def pose(e,body,folder):
    import cv2
    import numpy as np
    frame_dir=scene_dir(e)/'rgb'; final=folder/'pose_raw.jsonl'; tmp=folder/'pose_raw.jsonl.tmp'
    input_hash=rgb_sequence_hash(e); people=0; frames_with_pose=0; times=[]
    with tmp.open('w',encoding='utf-8') as f:
        for i in range(1,e['frames']+1):
            frame=cv2.imread(str(frame_dir/f'{i:04d}.png'))
            if frame is None or frame.shape[:2]!=(720,1280): raise RuntimeError('Invalid raw RGB')
            start=perf_counter(); kp,scores=body(frame); times.append((perf_counter()-start)*1000)
            valid=(scores>=.3).sum(axis=1)>=4; kp=kp[valid]; scores=scores[valid]
            people+=len(kp); frames_with_pose+=int(len(kp)>0)
            f.write(json.dumps({'frame':i,'timestamp':i/25.,'video_timestamp':(i-1)/25.,'image_source':'webots_raw_png','keypoints':kp.tolist(),'scores':scores.tolist()},allow_nan=False)+'\n')
    tmp.replace(final)
    return {'pose_records':people,'frames_with_pose':frames_with_pose,'median_pose_ms':float(np.median(times[3:] or times)),'timing_scope':'CPU RTMO call only; first three calls per scene excluded'},input_hash,[final]


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('stage',choices=('detection','pose')); args=p.parse_args()
    base,_=protocol(); key='tracking' if args.stage=='detection' else 'pose'; model_info=base['runtime']['models'][key]
    model_path=Path(model_info['path']); expected=model_info['sha256']
    if sha256(model_path)!=expected: raise RuntimeError('Frozen predictor weights missing or changed')
    model=None
    package_names=('rfdetr','torch','supervision','trackers') if args.stage=='detection' else ('rtmlib','onnxruntime','opencv-python')
    versions={n:importlib.metadata.version(n) for n in package_names}
    for family, variants in entries().items():
        e=variants[360]; out=visual_folder(family); out.mkdir(parents=True,exist_ok=True)
        receipt=out/f'{args.stage}_receipt.json'
        if receipt.exists(): verify_visual(e,args.stage); print('SKIP verified',args.stage,family,flush=True); continue
        if model is None: model=setup_detector() if args.stage=='detection' else setup_pose()
        metrics,source,files=(detection if args.stage=='detection' else pose)(e,model,out)
        if sha256(model_path)!=expected: raise RuntimeError('Frozen model changed during inference')
        data={'stage':args.stage,'source_scene':e['scene'],'family':family,'split':e['split'],'frames':e['frames'],'source_sha256':sha256(ROOT/'challenge_visual.py'),'model_sha256':expected,'input_sha256':source,'versions':versions,'outputs':{f.name:sha256(f) for f in files},**metrics}
        write_json(receipt,data); print('PASS',args.stage,family,metrics,flush=True)


if __name__=='__main__': main()
