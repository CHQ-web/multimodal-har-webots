"""Compare H vs D-v2 with the same recovered-pose policy and two fixed classifiers."""
import csv
from collections import defaultdict
from unittest.mock import patch

import numpy as np
import torch

import evaluate_baseline_action as action
from challenge_round2_common import gt_records, protocol, read_json, sha256, write_json
from masked_recovery_windows import development, inputs, window
from prepare_masked_recovery import GROUPS, OUT
from run_association_variants import id_counts
from train_masked_recovery import MODELS


def predict(e, group, models, device):
    tracks, boxes, joints = inputs(e, group)
    predictions = {k: {} for k in models}
    abstentions = {}
    keys, xs, ms = [], [], []
    for tid, bs in boxes.items():
        for f in sorted(bs):
            if f < 32:
                continue
            features, reason = window(bs, joints[tid], f)
            if reason:
                abstentions[f,tid] = reason
            else:
                x, m = features
                xs.append(x); ms.append(m); keys.append((f,tid))
    with torch.inference_mode():
        for i in range(0, len(keys), 64):
            x, m = [torch.from_numpy(np.stack(a[i:i+64])).to(device) for a in (xs, ms)]
            for key, model in models.items():
                labels = model(x,m).argmax(dim=1).tolist()
                predictions[key].update({frame_tid: {'label': label}
                                          for frame_tid, label in zip(keys[i:i+64], labels)})
    return tracks, predictions, abstentions


def main():
    base, _ = protocol()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    weights, models = {}, {}
    for key, constructor in MODELS.items():
        folder = OUT / 'models' / key
        weights[key] = sha256(folder/'best.pth')
        info = read_json(folder/'metrics.json')
        if weights[key] != info['checkpoint_sha256'] or info['config']['windows_sha256'] != sha256(OUT/'windows.json'):
            raise ValueError('Checkpoint or dataset mismatch')
        model = constructor().to(device)
        model.load_state_dict(torch.load(folder/'best.pth', map_location=device, weights_only=True)['state_dict'])
        models[key] = model.eval()
    archive = defaultdict(list)
    false_predictions = defaultdict(list)
    id_scores = defaultdict(lambda:[0,0])
    report = {}
    for e in (s for s in development() if s['split'] == 'validation'):
        name = e['scene']
        domain = 'new_partial_sitting' if name.startswith('recovery_') else 'original_challenge'
        for group in GROUPS:
            tracks, predictions, abstentions = predict(e, group, models, device)
            gt = gt_records(e)
            records = [(f, t['track_id'], *t['box']) for f, people in tracks.items() for t in people]
            num, den = id_counts(gt, records)
            id_scores[group,domain][0] += num; id_scores[group,domain][1] += den
            # Bind the evaluator's dataset reader only for this call. GT is loaded after prediction.
            with patch.object(action, 'read_gt', return_value=gt):
                for key, pred in predictions.items():
                    audit, extra = action.evaluate_scene(name, e['frames'], tracks, pred, abstentions, base)
                    archive[group,key,domain].extend(audit)
                    false_predictions[group,key,domain].extend(extra)
                    dst = OUT / 'validation' / name / group / key
                    dst.mkdir(parents=True, exist_ok=True)
                    with (dst / 'action_audit.csv').open('w', newline='', encoding='utf-8') as f:
                        writer = csv.DictWriter(f, fieldnames=list(audit[0]))
                        writer.writeheader(); writer.writerows(audit)
                    write_json(dst / 'scene_metrics.json', action.summarize(audit,extra))
    for (group,key,domain), audit in archive.items():
        score = action.summarize(audit, false_predictions[group,key,domain])
        num, den = id_scores[group,domain]
        score['tracking_idf1_iou05'] = 2*num/max(1,den)
        report.setdefault(domain, {}).setdefault(group, {})[key] = score
    write_json(OUT/'validation_metrics.json', dict(checkpoints=weights, splits=report,
               scope='rolling validation windows, scene-disjoint splits; no held-out test inference'))
    for domain, group_results in report.items():
        for group, scores in group_results.items():
            m = scores['masked']
            print(domain, group, 'coverage', m['action_coverage'], 'F1', m['coverage_aware_macro_f1'],
                  'Sitting recall', m['coverage_aware_per_class']['Sitting']['recall'], flush=True)


if __name__ == '__main__':
    main()
