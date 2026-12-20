"""Reference-only lookup. Never infer correspondence from scan order."""
from fetch_sitting_round2 import HK,ROOT,source,member,get,io,zipfile,write_json,ThreadPoolExecutor
from pathlib import Path

if __name__=='__main__':
    size=1445584162
    source.DATA=ROOT
    key='semantic2d_data'
    with zipfile.ZipFile(io.BytesIO(get(key,size,size-65536,65536))) as z:
        info=next(p for p in z.infolist() if Path(p.filename).stem==HK and p.filename.endswith('.zip'))
    with ThreadPoolExecutor(6) as pool:
        try:
            meta=member(pool,key,size,info,HK,'point_labels')
        except ValueError as e:
            if str(e)!='No semantic reference': raise
            path=source.ORIG/'point_labels'/(HK+'.zip')
            source.valid(path,info.file_size,info.CRC)
            with zipfile.ZipFile(path) as z:
                for k in ['wlr716','rplidar']:
                    z.getinfo(HK+'/semantic_label_'+k+'/0000003.npy')
            meta=dict(file=str(path),sha=source.checksum(path),member=info.filename,crc=info.CRC,
                      url=source.URL+key+'.zip',size=info.file_size)
    write_json(ROOT/'hku_labels.json',meta)
