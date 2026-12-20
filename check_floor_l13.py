"""Independent point scores, per-floor isolation, matching and cohort checks for L13."""
import numpy as np
from scipy.special import expit
from report_semantic2d_floor_l13 import FEATURES,OUT,Path,read,rows,verified,checksum,write_json,GROUPS


def check():
    features = Path(read(FEATURES/'latest.json')['run'])
    cfg = verified(features)
    dest = OUT/features.name/'report'
    proof = read(dest/'receipt.json')
    for k,h in proof['products'].items():
        if checksum(dest/(k+'.csv'))!=h:
            raise ValueError('Report changed')
    checks = {}
    for path in proof['folds']:
        run = Path(path)
        job = verified(run)
        n = job['target']
        if job['source']!=12-n or job['files']['source_labels']['sha']==next(
                read(Path(p)/'snapshot/config.json')['files']['source_labels']['sha']
                for p in proof['folds'] if p!=path):
            raise ValueError('Source overlap')
        src = next(j for j in cfg['jobs'] if j['floor']==n)
        inputs = src['files']
        if any(checksum(Path(v['path']))!=v['sha'] for v in inputs.values()):
            raise ValueError('Feature input drift')
        with np.load(inputs['scans']['path']) as z:
            stamps,valid = z['stamp_ns'],z['valid']
        dt = read(Path(inputs['sensors']['path']))['scan']['time_increment']
        with np.load(features/f'pass1/floor{n}.npz') as z:
            X,keys,points = z['x'],z['keys'],z['points']
        ix,b,cluster,rank = points.T
        j = keys[ix,2]
        age = keys[ix,3]-stamps[j]-np.rint(b*dt*1e9)
        if (j<0).any() or not valid[j,b].all() or age.min()<0 or age.max()>50e6:
            raise ValueError('Timing mismatch')
        with np.load(run/'pass1/model.npz') as z:
            a = np.clip((X-z['mean'])/z['sd'],-6,6)
            for k in ('0','2','4'):
                a = a@z[k+'.weight'].T+z[k+'.bias']
                if k!='4':
                    a = np.maximum(0,a)
        p = expit(a.ravel())
        with np.load(run/'pass1/scores.npz') as z:
            err = float(np.max(np.abs(p-z['prob'])))
            selected,scores = z['selected'],z['scores']
        if err>2e-5 or not np.allclose(scores[:,3],np.where(p>=.8,.8*p+.2*X[:,0],-1.),atol=2e-5):
            raise ValueError('MLP mismatch')
        table = [r for r in rows(dest/'observations.csv') if int(r['floor'])==n]
        used = set()
        for k,g in enumerate(GROUPS):
            for i,u in enumerate(selected[:,k]):
                if int(table[i][g])!=(-1 if u<0 else b[u]):
                    raise ValueError('Selection mismatch')
                if u<0:
                    continue
                token = k,keys[i,0],cluster[u]
                if token in used or ix[u]!=i or scores[u,k]<.55-1e-6:
                    raise ValueError('Shared cluster or low score')
                used.add(token)
                lo,hi = np.searchsorted(ix,[i,i+1])
                pool = np.flatnonzero(cluster[lo:hi]==cluster[u])+lo
                if u!=pool[scores[pool,k].argmax()]:
                    raise ValueError('Within-cluster selection mismatch')
        checks[str(n)] = dict(points=len(ix),rows=len(keys),max_probability_difference=err,
                              min_age_ms=float(age.min()/1e6),max_age_ms=float(age.max()/1e6))
    item = dict(status='PASS',checks=checks,report=checksum(dest/'receipt.json'),code=checksum(Path(__file__)))
    write_json(dest/'independent_check.json',item)
    print(item)


if __name__=='__main__':
    check()
