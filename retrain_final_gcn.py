"""Fresh training of the selected reference classifier in the PyCharm project."""
from datetime import datetime
import shutil

import torch

from challenge_round2_common import read_json, sha256, write_json
import train_masked_recovery as training


def main():
    source = training.OUT
    summary = read_json(source / 'windows.json')
    for split in ('train', 'validation'):
        if sha256(source / f'{split}.npz') != summary['splits'][split]['sha256']:
            raise ValueError(f'{split} window checksum mismatch')
    if summary.get('test_used') is not False:
        raise ValueError('Expected development-only windows')

    run = source / 'final_retraining' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    run.mkdir(parents=True)
    for name in ('windows.json', 'train.npz', 'validation.npz'):
        shutil.copy2(source / name, run / name)
    print('Fresh reference GCN-TCN run:', run, flush=True)
    print('CUDA device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU', flush=True)
    for split in ('train', 'validation'):
        print(split, summary['splits'][split]['samples'], 'windows', flush=True)

    training.OUT = run
    training.train('reference')

    original = source / 'models/reference'
    current = run / 'models/reference'
    previous = read_json(original / 'metrics.json')
    latest = read_json(current / 'metrics.json')
    if sha256(original / 'best.pth') != previous['checkpoint_sha256']:
        raise ValueError('Previous reference checkpoint checksum mismatch')
    prior_weights = torch.load(original / 'best.pth', map_location='cpu', weights_only=True)['state_dict']
    new_weights = torch.load(current / 'best.pth', map_location='cpu', weights_only=True)['state_dict']
    same_weights = prior_weights.keys() == new_weights.keys() and all(
        torch.equal(prior_weights[key], new_weights[key]) for key in prior_weights
    )
    write_json(run / 'retraining_comparison.json', {
        'previous_checkpoint_sha256': previous['checkpoint_sha256'],
        'new_checkpoint_sha256': latest['checkpoint_sha256'],
        'window_hashes_equal': all(sha256(source / f'{s}.npz') == sha256(run / f'{s}.npz')
                                   for s in ('train', 'validation')),
        'state_dict_exactly_equal': same_weights,
        'validation_metrics_equal': latest['validation'] == previous['validation'],
        'best_epoch': latest['best_epoch'],
        'validation': latest['validation'],
        'test_used': False,
    })
    print('Identical model tensors:', same_weights, flush=True)
    print('Validation:', latest['validation'], flush=True)
    print('Checkpoint:', current / 'best.pth', flush=True)


if __name__ == '__main__':
    main()
