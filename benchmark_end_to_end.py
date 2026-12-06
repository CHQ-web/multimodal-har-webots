"""Sequential hardware benchmark of the frozen A and D-v3 pipelines."""
import argparse
from collections import defaultdict
import csv
import ctypes
from itertools import islice
import json
import os
from pathlib import Path
import subprocess
import threading
from time import perf_counter

import cv2
import numpy as np
import supervision as sv
import torch

from association_variants import cluster_sequence, make_tracker
from causal_occlusion_recovery import normalize_pose
from challenge_round2_common import ROOT, read_json, rows, sha256, write_json
from challenge_visual import setup_detector
from dual_pass_association import DualPassIoU
from final_heldout_protocol import LOCK, OUT as FINAL, test_entries, validate_lock, scene_dir
from masked_gcn_tcn import ReferenceGCNTCN
from masked_recovery_windows import window
from rfdetr.assets.coco_classes import COCO_CLASSES

OUT = ROOT/'results/hardware_benchmark'
GROUPS = ('A','D-v3')
MIB = 1024**2
WARMUP = 10


class DeviceMemory:
    """Sample total NVIDIA device memory with NVML every 100 ms."""
    class Info(ctypes.Structure):
        _fields_ = [(k,ctypes.c_ulonglong) for k in ('total','free','used')]

    def __init__(self):
        self.dll=ctypes.WinDLL(str(Path(os.environ.get('SystemRoot',r'C:\Windows'))/'System32/nvml.dll'))
        self.check(self.dll.nvmlInit_v2())
        self.handle=ctypes.c_void_p()
        self.check(self.dll.nvmlDeviceGetHandleByIndex_v2(0,ctypes.byref(self.handle)))
        self.samples=[]; self.timed=False; self.stop=threading.Event(); self.error=None
        self.baseline=self.query()
        self.thread=threading.Thread(target=self.sample,daemon=True)

    @staticmethod
    def check(code):
        if code: raise RuntimeError(f'NVML error {code}')

    def query(self):
        data=self.Info()
        self.check(self.dll.nvmlDeviceGetMemoryInfo(self.handle,ctypes.byref(data)))
        return dict(total_mib=data.total/MIB,used_mib=data.used/MIB)

    def sample(self):
        try:
            while not self.stop.is_set():
                self.samples.append(dict(timestamp=perf_counter(),timed=self.timed,**self.query()))
                self.stop.wait(.1)
        except Exception as exc:
            self.error=exc

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self,*args):
        self.stop.set()
        self.thread.join()
        self.dll.nvmlShutdown()
        if self.error is not None and args[0] is None: raise self.error


class PoseWorker:
    def __enter__(self):
        self.proc=subprocess.Popen(
            [str(ROOT/'.venv-pose/Scripts/python.exe'),'-u',str(ROOT/'benchmark_pose_worker.py')],
            cwd=ROOT,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,encoding='utf-8',
            creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        if json.loads(self.proc.stdout.readline()).get('ready') is not True:
            raise RuntimeError('Pose worker failed to initialize')
        return self

    def run(self,rgb,tracks):
        self.proc.stdin.write(json.dumps({'rgb':str(rgb),'tracks':tracks})+'\n')
        self.proc.stdin.flush()
        line=self.proc.stdout.readline()
        if not line: raise RuntimeError(f'Pose worker stopped: {self.proc.poll()}')
        return json.loads(line)

    def __exit__(self,*args):
        self.proc.stdin.close()
        try: self.proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self.proc.terminate(); self.proc.wait()
        self.proc.stdout.close()


def scene_run(e,group,locked,detector,worker,model,limit=None):
    """Process synchronized frames in order; output labels before reading the next."""
    folder=scene_dir(e); meta=read_json(folder/'metadata.json'); p=locked['parameters']
    clusters={}
    metric=(DualPassIoU(meta,clusters,p['alpha'],p['history_weight'],p['lidar_weight'],
            p['gate_m'],p['history_weight'],p['lidar_weight']) if group=='D-v3' else None)
    tracker=make_tracker(float(meta['fps']),metric)
    if metric is not None: metric.tracker=tracker
    boxes,joints=defaultdict(dict),defaultdict(dict)
    cap=cv2.VideoCapture(str(folder/'video.mp4'))
    if not cap.isOpened(): raise ValueError('Cannot open video')
    scan_file=(folder/'lidar.csv').open(newline='',encoding='utf-8') if metric is not None else None
    scan_reader=csv.DictReader(scan_file) if scan_file else None
    durations=[]; record=[]; out_labels=[]; out_abst=[]
    count=min(e['frames'],limit) if limit else e['frames']
    try:
        for f in range(1,count+1):
            frame_start=perf_counter()
            t=perf_counter()
            ok,frame=cap.read()
            if not ok: raise ValueError('Short video')
            rgb=cv2.cvtColor(cv2.resize(frame,(1280,720)),cv2.COLOR_BGR2RGB)
            video_ms=(perf_counter()-t)*1000
            t=perf_counter()
            if metric is not None:
                scan=list(islice(scan_reader,p['beams']))
                if len(scan)!=p['beams'] or any(int(r['frame'])!=f for r in scan):
                    raise ValueError('Scan/frame alignment mismatch')
                clusters.update(cluster_sequence(scan,meta))
                clusters.pop(f-2,None)
            lidar_ms=(perf_counter()-t)*1000

            torch.cuda.synchronize(); t=perf_counter()
            pred=detector.predict(rgb,threshold=p['detection_threshold'])
            keep=np.array([COCO_CLASSES[int(c)]=='person' for c in pred.class_id],dtype=bool)
            pred=pred[keep]
            d=sv.Detections(xyxy=np.asarray(pred.xyxy,dtype=np.float32).reshape(-1,4),
                            confidence=np.asarray(pred.confidence,dtype=np.float32),
                            class_id=np.zeros(len(pred),int),data={'source_index':np.arange(len(pred),dtype=int)})
            torch.cuda.synchronize()
            detector_ms=(perf_counter()-t)*1000
            t=perf_counter()
            if metric is not None: metric.begin(f,d)
            tracked=tracker.update(d)
            if metric is not None: metric.finish(tracked)
            tracks=[dict(track_id=int(tid),box=list(map(int,box)))
                    for box,tid in zip(tracked.xyxy,tracked.tracker_id) if tid>=0]
            tracking_ms=(perf_counter()-t)*1000

            t=perf_counter()
            response=worker.run(folder/'rgb'/f'{f:04d}.png',tracks)
            pose_roundtrip_ms=(perf_counter()-t)*1000
            t=perf_counter()
            xs,ms,tids=[],[],[]
            for pose in response['poses']:
                tid=pose['raw_track_id']; b=np.array(pose['box'],dtype=float)
                boxes[tid][f]=b; joints[tid][f]=normalize_pose(b,pose,'recovered')
                if f>=32:
                    result,reason=window(boxes[tid],joints[tid],f)
                    if reason: out_abst.append((f,tid,reason))
                    else:
                        x,m=result; xs.append(x); ms.append(m); tids.append(tid)
            prep_ms=(perf_counter()-t)*1000
            torch.cuda.synchronize(); t=perf_counter()
            if xs:
                with torch.inference_mode():
                    labels=model(torch.from_numpy(np.stack(xs)).cuda(),
                                 torch.from_numpy(np.stack(ms)).cuda()).argmax(dim=1).cpu().tolist()
                out_labels.extend((f,tid,label) for tid,label in zip(tids,labels))
            torch.cuda.synchronize()
            classifier_ms=(perf_counter()-t)*1000
            record.extend((f,t['track_id'],*t['box']) for t in tracks)
            elapsed=(perf_counter()-frame_start)*1000
            durations.append(dict(scene=e['scene'],frame=f,tracks=len(tracks),actions=len(tids),
                    roi_calls=response['roi_calls'],video_read_ms=video_ms,lidar_ms=lidar_ms,
                    detector_ms=detector_ms,tracking_ms=tracking_ms,png_read_ms=response['png_read_ms'],
                    rtmo_ms=response['rtmo_ms'],recovery_ms=response['recovery_ms'],
                    pose_roundtrip_ms=pose_roundtrip_ms,window_ms=prep_ms,classifier_ms=classifier_ms,total_ms=elapsed))
    finally:
        cap.release()
        if scan_file is not None: scan_file.close()
    return durations,record,out_labels,out_abst


def check_outputs(e,group,records,labels,abstentions):
    folder=FINAL/'replay'/group/e['scene']
    prior=read_json(folder/'action_predictions.json')
    expected=[tuple(int(r[k]) for k in ('frame','track_id','x1','y1','x2','y2'))
              for r in rows(folder/'trajectories.csv')]
    label_set={(r['frame'],r['track_id'],r['label']) for r in prior['predictions']}
    abst_set={(r['frame'],r['track_id'],r['reason']) for r in prior['abstentions']}
    return dict(track_records_equal=records==expected,
                trajectory_symmetric_difference=len(set(records)^set(expected)),
                action_predictions_equal=set(labels)==label_set,
                action_symmetric_difference=len(set(labels)^label_set),
                abstentions_equal=set(abstentions)==abst_set,emitted_actions=len(labels))


def timing_summary(records):
    values={}
    for k in (k for k in records[0] if k.endswith('_ms')):
        arr=np.array([r[k] for r in records])
        values[k]=dict(mean=float(arr.mean()),median=float(np.median(arr)),p95=float(np.percentile(arr,95)))
    total=sum(r['total_ms'] for r in records)
    return dict(frames=len(records),action_output_count=sum(r['actions'] for r in records),
                sequential_fps=len(records)*1000/total,total_processing_seconds=total/1000,timing=values)


def write_csv(path,records):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0])); w.writeheader(); w.writerows(records)


def benchmark(group):
    locked=validate_lock(); es=test_entries()
    if not torch.cuda.is_available(): raise RuntimeError('CUDA is unavailable')
    dst=OUT/group
    if (dst/'metrics.json').exists(): raise FileExistsError(f'Completed benchmark exists: {dst}')
    dst.mkdir(parents=True,exist_ok=True)
    with DeviceMemory() as mem, PoseWorker() as worker:
        detector=setup_detector()
        model=ReferenceGCNTCN().cuda()
        model.load_state_dict(torch.load(ROOT/locked['checkpoint'],map_location='cpu',weights_only=True)['state_dict'])
        model.eval()
        with torch.inference_mode():
            for _ in range(3):
                model(torch.zeros((1,32,17,4),device='cuda'),torch.zeros((1,32,5),device='cuda'))
        torch.cuda.synchronize()
        scene_run(es[0],group,locked,detector,worker,model,limit=WARMUP)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        mem.timed=True
        records=[]; checks=[]; start=perf_counter()
        for e in es:
            duration,tracks,labels,abst=scene_run(e,group,locked,detector,worker,model)
            records.extend(duration)
            checks.append(dict(scene=e['scene'],**check_outputs(e,group,tracks,labels,abst)))
            print(group,e['scene'],f'{timing_summary(duration)["sequential_fps"]:.2f} FPS',checks[-1],flush=True)
        wall=perf_counter()-start
        torch.cuda.synchronize()
        allocated=torch.cuda.max_memory_allocated()/MIB
        reserved=torch.cuda.max_memory_reserved()/MIB
        mem.timed=False
    timed=[r for r in mem.samples if r['timed']]
    if not timed: raise ValueError('No device memory samples')
    summary=timing_summary(records)
    summary.update(group=group,protocol_sha256=sha256(LOCK),benchmark_source_sha256=sha256(Path(__file__)),
                   pose_worker_sha256=sha256(ROOT/'benchmark_pose_worker.py'),warmup_frames=WARMUP,
                   device=torch.cuda.get_device_name(0),torch_version=str(torch.__version__),
                   torch_cuda_runtime=torch.version.cuda,rtmo_device='CPU ONNX Runtime (.venv-pose)',
                   timing_scope='Sequential MP4 decoding, PNG reading, D-v3 CSV scan parsing and clustering, detection, tracking with audits, RTMO/ROI via IPC, causal window and per-frame classification; excludes simulator, rendering, disk output and model loading',
                   wall_clock_seconds=wall,torch_peak_allocated_mib=allocated,torch_peak_reserved_mib=reserved,
                   device_baseline_used_mib=mem.baseline['used_mib'],device_total_mib=mem.baseline['total_mib'],
                   device_peak_timed_mib=max(r['used_mib'] for r in timed),
                   device_peak_including_initialization_mib=max(r['used_mib'] for r in mem.samples),
                   device_memory_sample_interval_ms=100,device_time_samples=len(timed),output_checks=checks,
                   scenes={e['scene']:timing_summary([r for r in records if r['scene']==e['scene']]) for e in es})
    write_csv(dst/'frame_timing.csv',records)
    write_csv(dst/'device_memory.csv',mem.samples)
    write_json(dst/'metrics.json',summary)
    print(group,summary['sequential_fps'],'FPS; median',summary['timing']['total_ms']['median'],
          'ms; p95',summary['timing']['total_ms']['p95'],'ms; peak allocated',allocated,'MiB',flush=True)


def compare():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    metrics=[read_json(OUT/g/'metrics.json') for g in GROUPS]
    for m in metrics:
        if m['protocol_sha256']!=sha256(LOCK) or m['frames']!=684:
            raise ValueError('Benchmark inputs differ')
    result=[]
    for m in metrics:
        result.append(dict(group=m['group'],frames=m['frames'],FPS=m['sequential_fps'],
                           median_ms=m['timing']['total_ms']['median'],p95_ms=m['timing']['total_ms']['p95'],
                           mean_ms=m['timing']['total_ms']['mean'],torch_allocated_mib=m['torch_peak_allocated_mib'],
                           torch_reserved_mib=m['torch_peak_reserved_mib'],device_peak_mib=m['device_peak_timed_mib'],
                           device_baseline_mib=m['device_baseline_used_mib']))
    write_csv(OUT/'comparison.csv',result)
    write_json(OUT/'comparison.json',{'protocol_sha256':sha256(LOCK),'results':result})
    fig,axes=plt.subplots(1,3,figsize=(14,4.6))
    for ax,key,label in zip(axes[:2],('FPS','median_ms'),('Sequential FPS','Median latency (ms)')):
        bars=ax.bar(GROUPS,[r[key] for r in result],color=['#69859B','#23847E'])
        ax.bar_label(bars,fmt='%.2f',padding=3)
        ax.set_ylabel(label); ax.grid(axis='y',alpha=.2)
        ax.set_ylim(0,max(r[key] for r in result)*1.2)
    stages=('video_read_ms','lidar_ms','detector_ms','tracking_ms','pose_roundtrip_ms','window_ms','classifier_ms')
    names=('Video','LiDAR','Detector','Tracking','RTMO + ROI + IPC','Window','GCN-TCN')
    bottom=np.zeros(len(GROUPS))
    for key,name in zip(stages,names):
        vals=np.array([m['timing'][key]['mean'] for m in metrics])
        axes[2].bar(GROUPS,vals,bottom=bottom,label=name); bottom+=vals
    axes[2].set_ylabel('Mean time per frame (ms)')
    axes[2].legend(fontsize=7,loc='upper left',bbox_to_anchor=(1.02,1))
    fig.suptitle('RTX 4050 Laptop GPU | Full sequential pipeline, 684 frames per group')
    fig.tight_layout(); fig.savefig(OUT/'hardware_comparison.png',dpi=180,bbox_inches='tight'); plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('group',choices=(*GROUPS,'compare'))
    group=parser.parse_args().group
    compare() if group=='compare' else benchmark(group)
