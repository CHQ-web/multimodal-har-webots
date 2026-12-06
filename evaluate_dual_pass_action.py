"""Evaluate every tracker with the fixed retrained reference GCN-TCN and ROI policy."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from challenge_round2_common import ROOT, verify_visual, visual_folder, read_json, write_json, sha256, protocol, gt_records
from masked_recovery_windows import development
from prepare_masked_recovery import OUT as RECOVERY, recover, pose_file
from run_dual_pass_ablation import OUT, GROUPS


def validated_replays():
    report=read_json(OUT/'replay.json')
    expected={(g,e['scene']) for g in GROUPS for e in development()}
    if {(r['group'],r['scene']) for r in report['scenes']}!=expected:
        raise ValueError('Incomplete replay')
    for r in report['scenes']:
        path=OUT/'replay'/r['group']/r['scene']/'trajectories.csv'
        if sha256(path)!=r['track_sha256']:
            raise ValueError('Replay trajectory changed')
    return report


class CachedPose:
    def __init__(self, body):
        self.body = body
        self.cache = {}

    def __call__(self, crop):
        key = (crop.shape, hashlib.sha256(crop.tobytes()).digest())
        if key not in self.cache:
            self.cache[key] = tuple(np.array(a,copy=True) for a in self.body(crop))
        return tuple(a.copy() for a in self.cache[key])


def pose():
    from rtmlib import Body
    validated_replays()
    base,_=protocol()
    info=base['runtime']['models']['pose']
    if sha256(Path(info['path']))!=info['sha256']:
        raise ValueError('Pose model changed')
    body=Body(pose='rtmo',mode='lightweight',to_openpose=False,backend='onnxruntime',device='cpu')
    body.pose_model.score_thr=.5
    for e in (v for v in development() if v['split']=='validation'):
        scene=e['scene']
        if scene.startswith('challenge_'):
            verify_visual(e,'pose')
            raw=visual_folder(e['resolution_family'])/'pose_raw.jsonl'
        else:
            raw=RECOVERY/scene/'pose_raw.jsonl'
            if sha256(raw)!=read_json(raw.parent/'pose_receipt.json')['output_sha256']:
                raise ValueError('Raw poses changed')
        cached=CachedPose(body)
        previous={}
        for g in GROUPS:
            folder=OUT/'replay'/g/scene
            tracks=folder/'trajectories.csv'
            key=sha256(tracks)
            if key not in previous and g in ('H','D-v2'):
                source=pose_file(e,g)
                receipt=read_json(source.parent/'receipt.json')
                if receipt['track_sha256']==key:
                    previous[key]=source
            dst=folder/'poses.jsonl'
            if key in previous:
                dst.write_bytes(previous[key].read_bytes())
            else:
                recover(e,raw,tracks,dst,cached)
                previous[key]=dst
            write_json(folder/'pose_receipt.json',dict(track_sha256=key,raw_sha256=sha256(raw),
                       pose_sha256=sha256(dst),model_sha256=info['sha256']))
            print('Pose',scene,g,flush=True)


def inputs(e,group):
    from causal_occlusion_recovery import normalize_pose
    path=OUT/'replay'/group/e['scene']/'poses.jsonl'
    receipt=read_json(path.parent/'pose_receipt.json')
    if sha256(path)!=receipt['pose_sha256'] or sha256(path.parent/'trajectories.csv')!=receipt['track_sha256']:
        raise ValueError('Pose/replay mismatch')
    tracks=defaultdict(list)
    boxes,joints=defaultdict(dict),defaultdict(dict)
    with path.open(encoding='utf-8') as f:
        for line in f:
            r=json.loads(line); frame,tid=r['frame'],r['raw_track_id']
            bbox=np.asarray(r['box'],dtype=float)
            if frame in boxes[tid]:
                raise ValueError('Repeated track frame')
            boxes[tid][frame]=bbox
            joints[tid][frame]=normalize_pose(bbox,r,'recovered')
            tracks[frame].append({'track_id':tid,'box':bbox})
    return tracks,boxes,joints


def action():
    import csv
    from unittest.mock import patch
    import torch
    import evaluate_masked_recovery as inference
    import evaluate_baseline_action as evaluator
    from masked_gcn_tcn import ReferenceGCNTCN
    validated_replays()
    base,_=protocol()
    ck=RECOVERY/'models/reference/best.pth'
    metrics=read_json(ck.parent/'metrics.json')
    if sha256(ck)!=metrics['checkpoint_sha256']:
        raise ValueError('Fixed checkpoint changed')
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=ReferenceGCNTCN().to(device)
    model.load_state_dict(torch.load(ck,map_location=device,weights_only=True)['state_dict'])
    model.eval()
    results=[]
    for g in GROUPS:
        grouped=defaultdict(list); unmatched=defaultdict(list)
        for e in (v for v in development() if v['split']=='validation'):
            scene=e['scene']; domain='challenge' if scene.startswith('challenge_') else 'partial_sitting'
            with patch.object(inference,'inputs',inputs):
                tracks,pred,abst=inference.predict(e,g,{'reference':model},device)
            with patch.object(evaluator,'read_gt',return_value=gt_records(e)):
                audit,extra=evaluator.evaluate_scene(scene,e['frames'],tracks,pred['reference'],abst,base)
            path=OUT/'replay'/g/scene/'action_audit.csv'
            with path.open('w',newline='',encoding='utf-8') as f:
                writer=csv.DictWriter(f,fieldnames=list(audit[0])); writer.writeheader(); writer.writerows(audit)
            for name in (domain,'combined'):
                grouped[name].extend(audit); unmatched[name].extend(extra)
        for domain in grouped:
            results.append(dict(group=g,domain=domain,**evaluator.summarize(grouped[domain],unmatched[domain])))
        combined = next(r for r in results if r['group']==g and r['domain']=='combined')
        print(g, 'combined identity and action correct', combined['identity_consistent_correct_rate_all_eligible'],flush=True)
    write_json(OUT/'action_metrics.json',dict(checkpoint_sha256=sha256(ck),scope='validation only',rows=results))
    fields=('group','domain','action_coverage','coverage_aware_macro_f1','wrong_person_attribution_rate','identity_consistent_correct_rate_all_eligible')
    with (OUT/'action_comparison.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); w.writeheader(); w.writerows(results)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    tracking={r['group']:r for r in read_json(OUT/'metrics.json')['rows']
              if r['split']=='validation' and r['domain']=='combined'}
    activities={r['group']:r for r in results if r['domain']=='combined'}
    x=np.arange(len(GROUPS))
    fig,axes=plt.subplots(3,1,figsize=(11,10),sharex=True)
    for ax,data,keys,scale in (
        (axes[0],tracking,('HOTA','IDF1'),100),
        (axes[1],tracking,('IDSW',),1),
        (axes[2],activities,('coverage_aware_macro_f1','identity_consistent_correct_rate_all_eligible'),100)):
        width=.35
        for i,key in enumerate(keys):
            bars=ax.bar(x+(i-(len(keys)-1)/2)*width,
                        [scale*data[g][key] for g in GROUPS],width,label=key.replace('_',' '))
            ax.bar_label(bars,fmt='%.1f' if scale==100 else '%d',padding=3,fontsize=8)
        ax.set_ylabel('Percent' if scale==100 else 'Count')
        ax.set_ylim(0,100 if scale==100 else max(1,max(tracking[g]['IDSW'] for g in GROUPS))*1.2)
        ax.legend(fontsize=9,loc='upper right')
        ax.grid(axis='y',alpha=.2)
    axes[-1].set_xticks(x, GROUPS)
    fig.suptitle('Dual-stage association ablation | Six validation scenes')
    fig.tight_layout()
    fig.savefig(OUT/'validation_ablation.png',dpi=180,bbox_inches='tight')
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('pose','action'))
    {'pose':pose,'action':action}[p.parse_args().stage]()
