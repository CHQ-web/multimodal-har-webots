"""Build exact scan lookups. Unknown or conflicting references are excluded."""
from fetch_sitting_round2 import ROOT,HK,write_json,checksum,zipfile,io,Path
import numpy as np,hashlib,json
from collections import defaultdict
def key(x): return hashlib.sha256(x).digest()
def main():
    meta=json.loads((ROOT/'hku_labels.json').read_text())
    if checksum(Path(meta['file']))!=meta['sha']: raise ValueError('archive')
    dirs=[ROOT/HK,ROOT/(HK+'_end')]
    products={d:{} for d in dirs}
    with zipfile.ZipFile(meta['file']) as z:
        for kind,tag in [('wj716','wlr716'),('rplidar','rplidar')]:
            scans=[np.load(d/'data.npz')[kind+'_scans'] for d in dirs]
            # Published .npy scans use zero for invalid beams. Keep native bags untouched.
            allraw=np.vstack(scans)
            invalid=~np.isfinite(allraw)
            allraw[invalid]=0
            lookup=defaultdict(list)
            for i,v in enumerate(allraw): lookup[key(v)].append(i)
            count=np.zeros(len(allraw),int)
            refs=np.full(len(allraw),-1,int)
            labels=np.full(allraw.shape,-1,np.int8)
            prefix=HK+'/scans_lidar_'+tag+'/'
            for p in z.namelist():
                if not p.startswith(prefix) or not p.endswith('.npy'):continue
                b=z.read(p)
                matches=lookup.get(key(b[128:]),[])
                if len(matches)!=1: continue
                j=matches[0]
                x=np.load(io.BytesIO(b),allow_pickle=False)
                if x.shape!=allraw[j].shape or x.tobytes()!=allraw[j].tobytes(): raise ValueError('bad match')
                idx=int(Path(p).stem)
                y=np.load(io.BytesIO(z.read(p.replace('/scans_lidar_','/semantic_label_'))),allow_pickle=False)
                if y.shape!=x.shape or not np.isin(y,np.arange(10)).all(): raise ValueError('classes')
                if count[j] and not np.array_equal(y,labels[j]):
                    refs[j]=-2
                    labels[j]=-1
                elif not count[j]:
                    refs[j]=idx
                    labels[j]=y
                count[j]+=1
            for d,s in zip(dirs,[slice(0,len(scans[0])),slice(len(scans[0]),None)]):
                print(d.name,kind,len(refs[s]),'matched',sum(refs[s]>=0),'duplicates',sum(count[s]>1),'conflicts',sum(refs[s]==-2),flush=True)
                for k,val in [('labels',labels),('index',refs),('copies',count),('invalid',invalid)]:
                    products[d][kind+'_'+k]=val[s]
    for d,data in products.items():
        np.savez_compressed(d/'references.npz',**data)
if __name__=='__main__': main()
