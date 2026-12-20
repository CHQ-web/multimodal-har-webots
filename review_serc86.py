"""Pack a standalone local SERC review with unaltered JPEG data and two switchable scans."""
import json,base64
import numpy as np
from run_serc86 import ROOT,D,verified,read,Path,checksum

def build():
    run=Path(read(ROOT/'latest.json')['run'])
    files=verified(run)['files']
    for k in ['data','meta']:
        if checksum(Path(files[k]['path']))!=files[k]['sha']: raise ValueError(k)
    if checksum(D/'images.bin')!=read(D/'export.json')['hashes']['images.bin']: raise ValueError('image source')
    cases=read(run/'pass1/overlay.json')
    index=np.load(D/'data.npz')['images']
    with (D/'images.bin').open('rb') as src:
        for r in cases:
            ns,_,pos,size=index[r['frame']]
            if ns!=r['ns']: raise ValueError('image alignment')
            src.seek(pos)
            r['jpg']=base64.b64encode(src.read(size)).decode()
            r.pop('ns')
    template=Path(__file__).with_name('serc86.html').read_text(encoding='utf8')
    (run/'SERC86.html').write_text(template.replace('__CASES__',json.dumps(cases,separators=(',',':'),allow_nan=False)),encoding='utf8')
    print(run/'SERC86.html',len(cases))

if __name__=='__main__': build()
