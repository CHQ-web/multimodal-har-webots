"""Compare expanded and original GCN-TCN on identical challenge validation replay.

Only validation families; the cached A/B/D3 trajectories and skeletons remain
unchanged. Coverage is fixed by the observation policy, not by the classifier.
"""
import argparse
from pathlib import Path

import torch
from baseline_model import GCN_TCN
import evaluate_baseline_action as original
from evaluate_challenge_round2 import verify_replay
from challenge_round2_common import ROOT,DATA,OUT,entries,protocol,gt_records,read_json,write_json,sha256


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--run-dir',type=Path,required=True); a=p.parse_args()
    run=a.run_dir.resolve(); root=ROOT/'results/training'
    if not run.is_relative_to(root): raise RuntimeError('Unexpected training run directory')
    train=read_json(run/'training_metrics.json'); cfg=read_json(run/'training_config.json'); checkpoint=run/'best_model.pth'
    if sha256(checkpoint)!=train['checkpoint_sha256'] or not train['test_untouched'] or cfg['model_source_sha256']!=sha256(ROOT/'baseline_model.py'): raise RuntimeError('Checkpoint integrity mismatch')
    base,_=protocol(); verify_replay(require_pose=True); prior=read_json(OUT/'action_metrics.json')
    if prior['checkpoint_sha256']!=base['checkpoint_sha256']: raise RuntimeError('Old action results checkpoint mismatch')
    es=[v[360] for v in entries().values() if v[360]['split']=='validation']; lookup={e['scene']:e for e in es}
    original.DATA=DATA; original.read_gt=lambda scene:gt_records(lookup[scene])
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); model=GCN_TCN(num_classes=3).to(device)
    new=torch.load(checkpoint,map_location='cpu',weights_only=True); model.load_state_dict(new['model_state_dict']); model.eval()
    groups={}
    for g in ('A','B','D3'):
        audits=[]; unmatched=[]
        for e in es:
            tracks,pred,abst=original.infer_scene(e['scene'],e['frames'],model,base,device,OUT/'replay'/g)
            x,y=original.evaluate_scene(e['scene'],e['frames'],tracks,pred,abst,base); audits.extend(x); unmatched.extend(y)
        old=prior['groups'][g]['aggregate']['validation']; new=original.summarize(audits,unmatched)
        if old['eligible_person_frames']!=new['eligible_person_frames'] or old['matched_action_person_frames']!=new['matched_action_person_frames']: raise RuntimeError('Coverage should be unchanged with the same observations')
        groups[g]={'old':old,'new':new}
        print(g,'coverage',new['action_coverage'],'old/new coverage-aware macro-F1',old['coverage_aware_macro_f1'],new['coverage_aware_macro_f1'],flush=True)
    write_json(run/'challenge_validation_person_frame_metrics.json',{'scope':'challenge validation only; no test; old/new classifier on same A/B/D3 cache','old_checkpoint_sha256':base['checkpoint_sha256'],'new_checkpoint_sha256':train['checkpoint_sha256'],'groups':groups})


if __name__=='__main__': main()
