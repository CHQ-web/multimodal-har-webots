"""Causal Semantic2D sampling, with diagnostics separate from action labels."""
import numpy as np

GROUPS = ("L1","L2","L3","L4","L5")
STEP = 40_000_000
LIMIT = 100_000_000


def grids(t):
    if not len(t) or not np.all(np.diff(t)>0):
        raise ValueError("Invalid track clock")
    for start in range(int(t[0]),int(t[-1])-31*STEP+1,32*STEP):
        clock = start + np.arange(32,dtype=np.int64)*STEP
        index = np.searchsorted(t,clock,side="right")-1
        age = clock-t[index]
        yield clock,index,age


def intersection(a,b):
    return np.maximum(0,np.minimum(a[...,2:],b[...,2:])-np.maximum(a[...,:2],b[...,:2])).prod(-1)


def overlap(box, others):
    if not len(others):
        return 0.
    return float(intersection(box,np.array(others)).max()/np.prod(box[2:]-box[:2]))


def features(box, xy, scores, visible):
    size = box[:,2:]-box[:,:2]
    if not (size>0).all():
        raise ValueError("Degenerate box")
    center = (box[:,:2]+box[:,2:])/2
    pose = np.zeros((len(box),17,4),np.float32)
    pose[:,:,:2] = np.where(visible[:,:,None],(xy-center[:,None,:])/np.maximum(1,size[:,None,1:]),0.)
    pose[:,:,2] = np.where(visible,scores,0.)
    pose[:,:,3] = visible
    return pose


def motion(box):
    b = box.astype(np.float32)
    c = (b[:,2:]+b[:,:2])*.5
    return np.column_stack((np.diff(c,axis=0,prepend=c[:1])/[640,360],
                            (b[:,2:]-b[:,:2])/[640,360],np.ones(len(b)))).astype(np.float32)


def transitions(box,pose,frame,t):
    # Index i measures change from the preceding native observation of this ID.
    size = box[:,2:]-box[:,:2]
    center = (box[:,2:]+box[:,:2])*.5
    area = size.prod(1)
    move = np.linalg.norm(np.diff(center,axis=0),axis=1)/np.maximum(1,np.minimum(size[1:,1],size[:-1,1]))
    inter = intersection(box[1:],box[:-1])
    iou = inter/(area[1:]+area[:-1]-inter)
    scale = np.maximum(area[1:]/area[:-1],area[:-1]/area[1:])
    common = (pose[1:,:,3]*pose[:-1,:,3]).astype(bool)
    delta = np.linalg.norm(np.diff(pose[:,:,:2],axis=0),axis=-1)
    # Median displacement of shared joints in box-height units.
    delta[~common] = np.inf
    count = common.sum(1)
    sorted_delta = np.sort(delta,axis=1)
    row = np.arange(len(count))
    median = (sorted_delta[row,count//2]+sorted_delta[row,np.maximum(0,(count-1)//2)])/2
    return dict(gap=np.r_[False,(np.diff(frame)>1)|(np.diff(t)>LIMIT)],
                box_jump=np.r_[False,(move>.45)|(iou<.10)|(scale>2.25)],
                pose_jump=np.r_[False,(count>=6)&(median>.28)],
                unobserved=np.r_[True,count<6])


def pose_quality(pose):
    good = pose[:,:,3].sum(1)>=6
    basic = int(good.sum())
    strict = bool(good[0] and good[-1] and basic>=26 and not
                  np.lib.stride_tricks.sliding_window_view(~good,4).all(1).any())
    return basic,strict


def longest_missing(mask):
    return int(np.diff(np.r_[-1,np.flatnonzero(mask),len(mask)]).max()-1)
