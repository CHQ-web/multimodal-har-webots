"""Fit a missing-mask-aware GCN-TCN and matched-data reference on development windows."""
import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from challenge_round2_common import ROOT, read_json, sha256, write_json
from masked_gcn_tcn import MaskedGCNTCN, ReferenceGCNTCN
from prepare_masked_recovery import OUT
from train_gcn_tcn import evaluate, set_seed, train_epoch

MODELS = {'masked': MaskedGCNTCN, 'reference': ReferenceGCNTCN}


def load(split, spec):
    path = OUT / f'{split}.npz'
    if sha256(path) != spec['sha256']:
        raise ValueError('Training windows changed')
    with np.load(path, allow_pickle=False) as data:
        x, m, y = (data[k] for k in ('X','motion','y'))
        scenes = set(data['scene'])
        if not all(f'_{split}_' in s for s in scenes):
            raise ValueError('Unexpected scene split')
        if not np.isin(x[...,3], [0,1]).all() or not np.isin(m[...,4], [0,1]).all():
            raise ValueError('Unexpected mask values')
        if not np.isfinite(x).all() or not np.isfinite(m).all() or (x[...,3] > m[...,4,None]).any():
            raise ValueError('Invalid model features')
        return TensorDataset(*(torch.from_numpy(a) for a in (x,m,y))), scenes


def train(key, seed=2026):
    spec = read_json(OUT / 'windows.json')['splits']
    datasets = {s: load(s, spec[s]) for s in ('train','validation')}
    train_set, train_scenes = datasets['train']
    val_set, val_scenes = datasets['validation']
    if train_scenes & val_scenes:
        raise ValueError('Train/validation overlap')
    dst = OUT / 'models' / key
    dst.mkdir(parents=True, exist_ok=True)
    configuration = dict(model=key, seed=seed, epochs=50, patience=10, batch_size=8, lr=.001,
                         weight_decay=.0001, windows_sha256=sha256(OUT/'windows.json'),
                         model_sha256=sha256(ROOT/'masked_gcn_tcn.py'), trainer_sha256=sha256(ROOT/'train_masked_recovery.py'))
    weights_path = dst / 'best.pth'
    if (dst / 'metrics.json').exists():
        cached = read_json(dst / 'metrics.json')
        if cached['config'] != configuration or cached['checkpoint_sha256'] != sha256(weights_path):
            raise ValueError('Training inputs differ from completed run. Archive the run before retraining.')
        print('Verified', key, flush=True)
        return
    set_seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_set, batch_size=8, shuffle=True, generator=generator)
    val_loader = DataLoader(val_set, batch_size=8)
    counts = torch.bincount(train_set.tensors[-1], minlength=3)
    if counts.min() < 1:
        raise ValueError('Training lacks a class')
    weights = (len(train_set) / (3 * counts)).to(device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
    model = MODELS[key]().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    history = []
    best = (-1., -float('inf'))
    for epoch in range(1, 51):
        loss = train_epoch(model, train_loader, optimizer, loss_fn, weights, device)
        metrics, _, _ = evaluate(model, val_loader, loss_fn, weights, device)
        score = (metrics['macro_f1'], -metrics['loss'])
        history.append({'epoch':epoch, 'train_loss':loss, 'val_f1':score[0], 'val_loss':-score[1]})
        if score > best:
            best, best_epoch = score, epoch
            temp = dst / 'best.tmp'
            torch.save({'model':key, 'state_dict':model.state_dict(), 'epoch':epoch}, temp)
            temp.replace(weights_path)
        if epoch - best_epoch >= 10:
            break
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True)['state_dict'])
    metrics, _, _ = evaluate(model, val_loader, loss_fn, weights, device)
    write_json(dst / 'metrics.json', dict(config=configuration, history=history, best_epoch=best_epoch,
               parameters=sum(p.numel() for p in model.parameters()), validation=metrics,
               device=str(device), checkpoint_sha256=sha256(weights_path), test_used=False))
    print(key, 'epoch', best_epoch, 'filtered validation macro-F1', metrics['macro_f1'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=(*MODELS, 'both'), default='both')
    choice = parser.parse_args().model
    for name in MODELS if choice == 'both' else [choice]:
        train(name)
