"""Download only new real scenes. HKU is a targeted range near the surveyed sofa, not a full bag."""
from fetch_sitting_batch import get,member,ThreadPoolExecutor,BASE,write_json,checksum,zipfile,io,URL
import fetch_sitting_batch as source
from pathlib import Path
import sys

ROOT=BASE/'processed/semantic2d_sitting_round2'
TEMPLE='2024-04-11-15-24-29'
HK='2025-11-11-21-27-17'
SIZE=14326517368

def hongkong(pool,tail=False):
    d=ROOT/(HK+'_end' if tail else HK)
    d.mkdir(exist_ok=True,parents=True)
    offsets=list(range(11839000000,12015000000,8000000) if tail else range(7740000000,7932000000,8000000))
    def run(start):
        path=d/f'{start}.range'
        if not path.exists() or path.stat().st_size!=8000000:
            tmp=path.with_suffix('.partial')
            tmp.write_bytes(get('rosbags',SIZE,start,8000000))
            tmp.replace(path)
        return dict(offset=start,len=path.stat().st_size,sha=checksum(path))
    items=[]
    for row in pool.map(run,offsets):
        items.append(row)
        print('HK',len(items),len(offsets),flush=True)
    write_json(d/'source.json',dict(sequence=HK,url=URL+'rosbags.zip',parts=items))

def temple(pool):
    source.DATA=ROOT
    d=ROOT/TEMPLE
    d.mkdir(exist_ok=True,parents=True)
    files={}
    for key,size,folder in [('rosbags',SIZE,'rosbags'),('semantic2d_data',1445584162,'point_labels')]:
        with zipfile.ZipFile(io.BytesIO(get(key,size,size-65536,65536))) as z:
            entry=next(e for e in z.infolist() if Path(e.filename).stem==TEMPLE and e.filename.endswith('.zip'))
        files[folder]=member(pool,key,size,entry,TEMPLE,folder)
    write_json(d/'download.json',dict(sequence=TEMPLE,code='EC',files=files))

if __name__=='__main__':
    with ThreadPoolExecutor(6) as pool:
        if '--tail' in sys.argv:
            hongkong(pool,True)
        else:
            hongkong(pool)
            temple(pool)
