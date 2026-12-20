"""One direction of cross-floor validation, with source references only."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from learn import GROUPS,SEED,EPOCHS,MIN_PROB,load,split_check,labels_for_training,train_mlp,normalize,assign
from real_data import checksum,write_json


def run(cfg,dst):
    inputs = {k:Path(v['path']) for k,v in cfg['files'].items()}
    if any(checksum(p)!=cfg['files'][k]['sha'] for k,p in inputs.items()):
        raise ValueError('Changed source')
    if set(inputs)!={'source','target','source_labels'}:
        raise ValueError('Wrong fold inputs')
    src,target = load(inputs['source']),load(inputs['target'])
    split_check(src,target)
    if (int(src['floor']),int(target['floor']))!=(cfg['source'],cfg['target']):
        raise ValueError('Swapped floors')
    x,y = labels_for_training(src,load(inputs['source_labels']))
    model,mean,sd = train_mlp(x,y)
    with torch.inference_mode():
        prob = model(normalize(target['x'],mean,sd)).flatten().sigmoid().numpy()
    selected,scores = assign(target,prob)
    np.savez_compressed(dst/'model.npz',mean=mean,sd=sd,fields=src['fields'],
                        **{k:v.numpy() for k,v in model.state_dict().items()})
    np.savez_compressed(dst/'scores.npz',groups=GROUPS,prob=prob,scores=scores,selected=selected,
                        keys=target['keys'],points=target['points'])
    return dict(status='development_only',source=cfg['source'],target=cfg['target'],train_points=len(x),
                positive_points=int(y.sum()),seed=SEED,epochs=EPOCHS,min_probability=MIN_PROB,
                parameters=sum(p.numel() for p in model.parameters()),torch=str(torch.__version__),
                observations=len(selected),accepted=dict(zip(GROUPS,(selected>=0).sum(0).tolist())))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode',choices=['full'],required=True)
    parser.add_argument('--split',choices=['validation'],required=True)
    parser.parse_args()
    root = Path.cwd().parent
    dst = root/('pass2' if (root/'pass1').exists() else 'pass1')
    dst.mkdir()
    summary = run(json.loads(Path('config.json').read_text(encoding='utf8')),dst)
    summary['products'] = {p.name:checksum(p) for p in sorted(dst.iterdir())}
    write_json(dst/'summary.json',summary)
    print(json.dumps(summary,allow_nan=False))
