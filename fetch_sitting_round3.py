"""Fetch the remaining two S2D rooms. Preserve native dual scanner data and labels."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import io,zipfile
import fetch_sitting_batch as src
from real_data import BASE,checksum,write_json
NAMES=['2025-11-10-15-53-51','2025-11-18-22-13-37']
ROOT=BASE/'processed/sitting_round3'
def run():
    src.DATA=ROOT
    src.print=lambda *a,**kw:print(*a,**kw) if a[2]%20==0 or a[2]==a[3] else None
    with ThreadPoolExecutor(8) as pool:
        for name in NAMES:
            folder=ROOT/name
            folder.mkdir(exist_ok=True,parents=True)
            files={}
            for key,size,kind in [('rosbags',14326517368,'rosbags'),('semantic2d_data',1445584162,'point_labels')]:
                with zipfile.ZipFile(io.BytesIO(src.get(key,size,size-65536,65536))) as z:
                    info=next(e for e in z.infolist() if e.filename.endswith('/'+name+'.zip'))
                try: files[kind]=src.member(pool,key,size,info,name,kind)
                except ValueError as e:
                    if str(e)!='No semantic reference' or kind!='point_labels': raise
                    p=src.ORIG/kind/(name+'.zip')
                    src.valid(p,info.file_size,info.CRC)
                    with zipfile.ZipFile(p) as z:
                        for tag in ['rplidar','wlr716']:
                            if not any('/semantic_label_'+tag+'/' in q and q.endswith('.npy') for q in z.namelist()): raise
                    files[kind]=dict(file=str(p),url=src.URL+key+'.zip',sha=checksum(p),size=info.file_size,crc=info.CRC)
                write_json(folder/'sources.json',files)
            print('verified',name,flush=True)
if __name__=='__main__':run()
