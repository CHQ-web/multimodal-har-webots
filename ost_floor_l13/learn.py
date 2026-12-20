"""CPU-only reproducible training. No target-floor labels, track IDs, times or floor ID as inputs."""
import numpy as np
import torch
from torch import nn
from candidates import choose

GROUPS = ('L13-A','L13-B','L13-C','L13-D')
SEED = 2026
EPOCHS = 12
MIN_PROB = .80


def load(path):
    with np.load(path,allow_pickle=False) as z:
        return dict(z)


def labels_for_training(data,ref):
    row,beam = data['points'][:,:2].T
    scan = data['keys'][row,2]
    if np.any(scan<0):
        raise ValueError('Unpaired features')
    keep = ref['source_index'][scan]>=0
    labels = ref['labels'][scan[keep],beam[keep]]
    if not np.all((labels>=0)&(labels<=9)) or len(np.unique(labels==4))!=2:
        raise ValueError('Invalid training reference')
    return data['x'][keep],(labels==4).astype(np.float32)


def split_check(train,target):
    if {int(train['floor']),int(target['floor'])}!={4,8}:
        raise ValueError('Expected different floors')
    if not np.array_equal(train['fields'],target['fields']):
        raise ValueError('Feature drift')
    if np.intersect1d(train['keys'][:,3],target['keys'][:,3]).size:
        raise ValueError('Shared RGB timestamp')


def normalize(x,mean,sd):
    return torch.from_numpy(np.clip((x-mean)/sd,-6,6).astype(np.float32))


def train_mlp(x,y):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    mean = x.mean(0,dtype=np.float64).astype(np.float32)
    sd = x.std(0,dtype=np.float64).clip(.0001).astype(np.float32)
    inputs = normalize(x,mean,sd)
    labels = torch.from_numpy(y)
    net = nn.Sequential(nn.Linear(x.shape[1],32),nn.ReLU(),nn.Linear(32,16),nn.ReLU(),nn.Linear(16,1))
    optimizer = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.0001)
    loss = nn.BCEWithLogitsLoss()
    for _ in range(EPOCHS):
        for batch in torch.randperm(len(labels)).split(512):
            optimizer.zero_grad(set_to_none=True)
            value = loss(net(inputs[batch]).flatten(),labels[batch])
            if not torch.isfinite(value):
                raise ValueError('Training divergence')
            value.backward()
            optimizer.step()
    net.eval()
    return net,mean,sd


def assign(data,prob):
    # Identical eligible points, disjoint clusters, one choice per actor and cluster.
    keys,points,x = (data[k] for k in ('keys','points','x'))
    d = np.where(prob>=MIN_PROB,.8*prob+.2*x[:,0],-1.)
    scores = np.column_stack((x[:,-3:],d))
    if not np.isfinite(scores).all():
        raise ValueError('Bad scores')
    selected = np.full((len(keys),4),-1,dtype=np.int32)
    opts = [[] for _ in keys]
    cuts = np.flatnonzero(np.any(np.diff(points[:,[0,2]],axis=0),axis=1))+1
    for ids in np.split(np.arange(len(points)),cuts):
        row,_,start,rank = map(int,points[ids[0]])
        q = dict(start=start,rank=rank)
        for k,g in enumerate(GROUPS):
            u = int(ids[np.argmax(scores[ids,k])])
            q[g],q[g+'_idx'] = float(scores[u,k]),u
        opts[row].append(q)
    breaks = np.flatnonzero(np.diff(keys[:,0]))+1
    for ids in np.split(np.arange(len(keys)),breaks):
        batch = [opts[i] for i in ids]
        for k,g in enumerate(GROUPS):
            used = set()
            for i,q in zip(ids,choose(batch,g),strict=True):
                if q is None:
                    continue
                u = q[g+'_idx']
                if q['start'] in used or points[u,0]!=i:
                    raise ValueError('Point or cluster conflict')
                selected[i,k] = u
                used.add(q['start'])
    return selected,scores
