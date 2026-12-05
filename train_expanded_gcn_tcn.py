"""Train a new shared GCN-TCN from expanded labelled development windows.

No held-out test data or test metrics enter selection. Compare the old and new
checkpoints on exactly the same expanded validation windows. Preserve the old
trainer, model source, data, and frozen A/B/C/D protocols.
"""
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader,TensorDataset
from baseline_model import GCN_TCN
from train_gcn_tcn import set_seed,train_epoch,evaluate,classification_metrics,save_plots
from challenge_round2_common import ROOT,protocol,sha256,read_json,write_json
from build_expanded_gcn_dataset import DEFAULT,RESULTS

CLASSES=('Walking','Standing','Sitting')


def load_split(folder,split,summary):
    filename=folder/f'{split}_dataset.npz'; spec=summary['splits'][split]
    if sha256(filename)!=spec['sha256']: raise RuntimeError('Dataset fingerprint changed')
    with np.load(filename,allow_pickle=False) as file: d={k:file[k] for k in file.files}
    x,m,y=d['X'],d['motion'],d['y']; n=len(y)
    if x.shape!=(n,32,17,4) or m.shape!=(n,32,4) or y.ndim!=1 or n!=spec['samples']: raise RuntimeError('Invalid dataset shape')
    if set(y.tolist())!={0,1,2} or not np.isfinite(x).all() or not np.isfinite(m).all() or not np.isin(x[...,3],[0,1]).all(): raise RuntimeError('Invalid labels or features')
    for scene in d['scene_ids']:
        if not (scene.startswith(f'webots_{split}_') or (scene.startswith(f'challenge_{split}_') and scene.endswith('_r0360'))): raise RuntimeError(f'Split or resolution leakage: {scene}')
    keys=list(zip(d['scene_ids'],d['track_ids'],d['start_frames'],d['end_frames']))
    if len(set(keys))!=n or not np.all(d['valid_pose_frames']>=24) or not np.all(d['matched_label_frames']>=24): raise RuntimeError('Invalid or duplicate windows')
    return d,TensorDataset(torch.from_numpy(x.astype(np.float32,copy=False)),torch.from_numpy(m.astype(np.float32,copy=False)),torch.from_numpy(y.astype(np.int64,copy=False)))


def per_domain(d,pred):
    out={}
    for domain,prefix in (('original','webots_'),('challenge','challenge_')):
        idx=np.array([s.startswith(prefix) for s in d['scene_ids']],dtype=bool)
        true=d['y'][idx]; p=pred[idx]; result=classification_metrics(true,p)
        if set(true.tolist())!={0,1,2}:
            # A walking-only domain is not a valid three-class macro-F1 test.
            result['macro_f1']=None
            result['note']='Domain lacks at least one class; report accuracy, class support and per-class recall, not three-class macro-F1.'
        out[domain]={'samples':len(true),**result}
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-dir',type=Path,default=DEFAULT); p.add_argument('--output-dir',type=Path)
    p.add_argument('--epochs',type=int,default=50); p.add_argument('--batch-size',type=int,default=8); p.add_argument('--lr',type=float,default=.001)
    p.add_argument('--weight-decay',type=float,default=1e-4); p.add_argument('--patience',type=int,default=10); p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--device',choices=('auto','cuda','cpu'),default='auto'); p.add_argument('--smoke-test',action='store_true')
    a=p.parse_args()
    if min(a.epochs,a.batch_size,a.patience)<1 or a.lr<=0 or a.weight_decay<0: p.error('Invalid hyperparameters')
    old_proto,_=protocol(); folder=a.dataset_dir.resolve(); summary=read_json(folder/'dataset_summary.json')
    if not summary.get('test_untouched') or summary['builder_sha256']!=sha256(ROOT/'build_expanded_gcn_dataset.py'): raise RuntimeError('Dataset builder integrity mismatch')
    if summary['original_manifest_sha256']!=sha256(ROOT/'data/simulation/dataset_manifest.json') or summary['challenge_manifest_sha256']!=sha256(ROOT/'data/challenge_simulation/challenge_manifest.json'): raise RuntimeError('Manifest changed after dataset building')
    for source_hashes in summary['sources'].values():
        for name,digest in source_hashes.items():
            if sha256(ROOT/name)!=digest: raise RuntimeError(f'Training input changed: {name}')
    train,ts=load_split(folder,'train',summary); val,vs=load_split(folder,'validation',summary)
    if set(train['scene_ids'])&set(val['scene_ids']): raise RuntimeError('Train/val leakage')
    set_seed(a.seed); device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device)
    if device.type=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    counts=np.bincount(train['y'],minlength=3); weights=len(train['y'])/(3*counts); cw=torch.tensor(weights,dtype=torch.float32,device=device)
    criterion=nn.CrossEntropyLoss(weight=cw); generator=torch.Generator().manual_seed(a.seed)
    tl=DataLoader(ts,batch_size=a.batch_size,shuffle=True,generator=generator,num_workers=0); vl=DataLoader(vs,batch_size=a.batch_size,shuffle=False,num_workers=0)
    model=GCN_TCN(num_classes=3).to(device); optimizer=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=a.weight_decay)
    params=sum(x.numel() for x in model.parameters()); print(f'Device {device} | train {len(ts)} | validation {len(vs)} | parameters {params}',flush=True)
    print('Train classes',dict(zip(CLASSES,counts.tolist())),'train weights',weights.tolist(),flush=True)
    if a.smoke_test:
        x,m,y=next(iter(tl)); x,m,y=x.to(device),m.to(device),y.to(device); loss=criterion(model(x,m),y); loss.backward(); optimizer.step()
        if not torch.isfinite(loss): raise RuntimeError('Smoke test nonfinite loss')
        print('Smoke test passed; no weights saved',float(loss.item()),flush=True); return
    root=RESULTS/'training'; out=(a.output_dir or root/f'expanded_v2_{datetime.now().strftime("%Y%m%d_%H%M%S_%f")}').resolve()
    if not out.is_relative_to(root) or out==root or out.exists(): raise RuntimeError('Choose a new dedicated run under results/training')
    out.mkdir(parents=True)
    cfg={'model':'GCN_TCN','parameters':params,'epochs':a.epochs,'batch_size':a.batch_size,'lr':a.lr,'weight_decay':a.weight_decay,'patience':a.patience,'seed':a.seed,'device':str(device),'gpu':torch.cuda.get_device_name(device) if device.type=='cuda' else None,'torch_version':str(torch.__version__),'train_class_counts':counts.tolist(),'class_weights':weights.tolist(),'class_labels':dict(enumerate(CLASSES)),'dataset_dir':str(folder),'dataset_sha256':{s:summary['splits'][s]['sha256'] for s in ('train','validation')},'dataset_summary_sha256':sha256(folder/'dataset_summary.json'),'training_source_sha256':sha256(Path(__file__)),'model_source_sha256':sha256(ROOT/'baseline_model.py'),'shared_training_helpers_sha256':sha256(ROOT/'train_gcn_tcn.py'),'old_checkpoint_sha256':old_proto['checkpoint_sha256'],'selection_metric':'validation_macro_f1_then_weighted_loss','test_untouched':True,'scope':'quality-filtered windows only, not end-to-end behavior recognition'}
    write_json(out/'training_config.json',cfg)
    history=[]; best_f,best_loss,best_epoch,stale=-1.,float('inf'),0,0
    started=perf_counter()
    if device.type=='cuda': torch.cuda.reset_peak_memory_stats(device)
    with (out/'training_history.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=['epoch','train_loss','validation_loss','validation_accuracy','validation_macro_f1']); w.writeheader()
        for epoch in range(1,a.epochs+1):
            loss=train_epoch(model,tl,optimizer,criterion,cw,device); v,_,_=evaluate(model,vl,criterion,cw,device)
            row={'epoch':epoch,'train_loss':loss,'validation_loss':v['loss'],'validation_accuracy':v['accuracy'],'validation_macro_f1':v['macro_f1']}; history.append(row); w.writerow(row); f.flush()
            better=v['macro_f1']>best_f+1e-8 or (abs(v['macro_f1']-best_f)<=1e-8 and v['loss']<best_loss-1e-6)
            if better:
                best_f,best_loss,best_epoch,stale=v['macro_f1'],v['loss'],epoch,0
                torch.save({'model_state_dict':{k:t.detach().cpu() for k,t in model.state_dict().items()},'epoch':epoch,'validation_macro_f1':best_f,'config':cfg},out/'best_model.pth')
            else: stale+=1
            print(f'Epoch {epoch:02d}/{a.epochs} | loss {loss:.4f} | val loss {v["loss"]:.4f} | val acc {v["accuracy"]:.2%} | macro-F1 {v["macro_f1"]:.4f}{" best" if better else ""}',flush=True)
            if stale>=a.patience: print('Early stopping',epoch,flush=True); break
    training_time=perf_counter()-started; peak=torch.cuda.max_memory_allocated(device)/(1024**2) if device.type=='cuda' else None
    new=torch.load(out/'best_model.pth',map_location='cpu',weights_only=True); model.load_state_dict(new['model_state_dict']); new_metrics,new_pred,new_probs=evaluate(model,vl,criterion,cw,device)
    old=torch.load(Path(old_proto['checkpoint']),map_location='cpu',weights_only=True); model.load_state_dict(old['model_state_dict']); old_metrics,old_pred,old_probs=evaluate(model,vl,criterion,cw,device)
    details=[]
    for i,y in enumerate(val['y']):
        details.append({'scene_id':str(val['scene_ids'][i]),'track_id':int(val['track_ids'][i]),'start_frame':int(val['start_frames'][i]),'end_frame':int(val['end_frames'][i]),'true_label':int(y),'old_prediction':int(old_pred[i]),'new_prediction':int(new_pred[i]),'new_p_walking':float(new_probs[i,0]),'new_p_standing':float(new_probs[i,1]),'new_p_sitting':float(new_probs[i,2])})
    with (out/'validation_predictions.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(details[0])); w.writeheader(); w.writerows(details)
    report={'status':'completed_expanded_train_validation_only','best_epoch':best_epoch,'epochs_run':len(history),'validation':new_metrics,'old_checkpoint_same_validation':old_metrics,'new_by_domain':per_domain(val,new_pred),'old_by_domain':per_domain(val,old_pred),'training_elapsed_seconds':training_time,'peak_training_torch_memory_mib':peak,'checkpoint_sha256':sha256(out/'best_model.pth'),'old_checkpoint_sha256':old_proto['checkpoint_sha256'],'test_untouched':True,'note':'Both models evaluated on identical expanded quality-filtered validation windows. Challenge validation has walking only. Not end-to-end or held-out metrics.'}
    write_json(out/'training_metrics.json',report); save_plots(out,history,report)
    print(json.dumps(report,indent=2),flush=True); print('Training complete:',out,flush=True)


if __name__=='__main__': main()
