"""Evaluate frozen B/C/D replay using the same metrics as baseline A."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from baseline_eval_common import ROOT, RESULTS, PROTOCOL, EVALUATION, load_frozen_test, sha256

OUT = RESULTS / 'association_variants'


def check():
    protocol, entries = load_frozen_test()
    freeze_path = OUT / 'frozen_bcd.json'
    freeze = json.loads(freeze_path.read_text(encoding='utf-8'))
    receipt = json.loads((OUT / 'test_replay_receipts.json').read_text(encoding='utf-8'))
    if freeze['baseline_protocol_sha256'] != sha256(PROTOCOL) or receipt['frozen_sha256'] != sha256(freeze_path):
        raise RuntimeError('Protocol mismatch')
    for source, digest in freeze['source_sha256'].items():
        if sha256(ROOT / source) != digest:
            raise RuntimeError(f'Frozen source mismatch: {source}')
    for name, digest in receipt['output_sha256'].items():
        if sha256(OUT / name) != digest:
            raise RuntimeError(f'Changed variant output: {name}')
    expected = {(g, e['scene']) for g in 'BCD' for e in entries}
    if {(r['group'], r['scene']) for r in receipt['scenes']} != expected:
        raise RuntimeError('Missing scene')
    return protocol, entries, receipt


def save(path, data):
    path.write_text(json.dumps(data, indent=2), encoding='utf-8')


def write(path, data):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)


def tracking(protocol, entries):
    from trackeval.metrics import HOTA, Identity, CLEAR
    from evaluate_baseline_tracking import trackeval_data, extract
    for g in 'BCD':
        metrics = (HOTA(), Identity({'THRESHOLD': protocol['tracking_iou'], 'PRINT_CONFIG': False}),
                   CLEAR({'THRESHOLD': protocol['tracking_iou'], 'PRINT_CONFIG': False}))
        cache = [dict() for m in metrics]
        per_scene = []
        for e in entries:
            scene = e['scene']; d = trackeval_data(scene, e['frames'], OUT / g)
            for m, store in zip(metrics, cache):
                store[scene] = m.eval_sequence(d)
            per_scene.append({'scene': scene, 'case': e['case'], **extract(*(s[scene] for s in cache))})
        combined = extract(*(m.combine_sequences(s) for m, s in zip(metrics, cache)))
        save(OUT / g / 'tracking_metrics.json', {'aggregate': combined, 'per_scene': per_scene})
        write(OUT / g / 'tracking_metrics.csv', per_scene)
        print(g, json.dumps(combined), flush=True)


def action(protocol, entries):
    import torch
    from baseline_model import GCN_TCN
    from evaluate_baseline_action import infer_scene, evaluate_scene, summarize
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint = torch.load(Path(protocol['checkpoint']), map_location='cpu', weights_only=True)
    if checkpoint['epoch'] != protocol['best_epoch']:
        raise RuntimeError('Wrong checkpoint epoch')
    model = GCN_TCN(num_classes=3).to(device)
    model.load_state_dict(checkpoint['model_state_dict']); model.eval()
    for g in 'BCD':
        audit, unmatched, per_scene = [], [], []
        for e in entries:
            s, n = e['scene'], e['frames']
            tracks, predictions, abstentions = infer_scene(s, n, model, protocol, device, OUT / g)
            a, u = evaluate_scene(s, n, tracks, predictions, abstentions, protocol)
            audit.extend(a); unmatched.extend(u)
            per_scene.append({'scene': s, 'case': e['case'], **summarize(a, u)})
        result = summarize(audit, unmatched)
        save(OUT / g / 'action_metrics.json', {'aggregate': result, 'per_scene': per_scene,
             'checkpoint_sha256': protocol['checkpoint_sha256'], 'response_delay': None})
        write(OUT / g / 'person_frame_audit.csv', audit)
        print(g, 'macro-F1', result['matched_prediction_classification']['macro_f1'], 'coverage', result['action_coverage'], flush=True)


def compare(receipt):
    from collections import Counter
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    comparison, per_scene = [], []
    for g in 'ABCD':
        path = EVALUATION if g == 'A' else OUT / g
        t = json.loads((path / 'tracking_metrics.json').read_text(encoding='utf-8'))
        a = json.loads((path / 'action_metrics.json').read_text(encoding='utf-8'))
        stats = Counter()
        for s in receipt['scenes']:
            if s['group'] == g:
                stats.update({k:v for k,v in s.items() if isinstance(v, int)})
        def row(tr, ac):
            return {'HOTA': tr['HOTA'], 'IDF1': tr['IDF1'], 'MOTA': tr['MOTA'], 'AssA': tr['AssA'],
                    'IDSW': tr['IDSW'], 'Frag': tr['Frag'], 'accuracy': ac['matched_prediction_classification']['accuracy'],
                    'macro_F1': ac['matched_prediction_classification']['macro_f1'], 'coverage_aware_macro_F1': ac['coverage_aware_macro_f1'],
                    'coverage': ac['action_coverage'], 'wrong_person_rate': ac['wrong_person_attribution_rate'],
                    'identity_consistent_correct_rate': ac['identity_consistent_correct_rate_all_eligible']}
        comparison.append({'group': g, **row(t['aggregate'], a['aggregate']),
                           **{k: stats[k] if g != 'A' else None for k in ('low_detections', 'second_pass_frames', 'candidate_pairs', 'eligible_lidar_detections', 'lidar_pairs', 'nonzero_lidar_pairs')}})
        lookup = {r['scene']:r for r in a['per_scene']}
        for r in t['per_scene']:
            per_scene.append({'group':g, 'scene':r['scene'], 'case':r['case'], **row(r, lookup[r['scene']])})
    write(OUT / 'comparison.csv', comparison)
    write(OUT / 'comparison_by_scene.csv', per_scene)
    save(OUT / 'comparison.json', {'groups':comparison,'note':'Cached replay, no new detector or pose inference. No transition or end-to-end timing claim.'})
    fig, ax = plt.subplots(figsize=(9,5))
    x = np.arange(4); width=.19
    metrics = [('HOTA','#245B81'),('IDF1','#4A87A8'),('coverage_aware_macro_F1','#D99B51'),('coverage','#748A64')]
    for k,(m,color) in enumerate(metrics):
        vals = [r[m]*100 for r in comparison]
        bars = ax.bar(x+(k-1.5)*width, vals, width, label=m.replace('_',' '), color=color)
        ax.bar_label(bars, fmt='%.1f', fontsize=8, padding=2)
    ax.set(xticks=x, xticklabels=['A: visual','B: confidence','C: fixed LiDAR','D: gated LiDAR'], ylabel='Percent', ylim=(0,108), title='Frozen held-out association comparison')
    ax.legend(loc='upper center', ncol=4, bbox_to_anchor=(.5,-.12), fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / 'comparison.png', dpi=180); plt.close(fig)
    print(json.dumps(comparison, indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('tracking','action','compare'))
    args=parser.parse_args()
    p,e,r=check()
    if args.phase=='tracking': tracking(p,e)
    elif args.phase=='action': action(p,e)
    else: compare(r)


if __name__=='__main__': main()
