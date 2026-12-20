"""Only the five new Temple sequences. Preserve source ZIPs and check both layers."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import zipfile,io,time,struct,zlib,shutil
import requests
from real_data import BASE,write_json,checksum
from jrdb_alternatives import REVISIONS
from download_semantic2d_floors import valid

SCENES={'MZ':'2025-07-18-17-43-11','GL':'2025-07-08-14-22-44','SE':'2025-07-08-13-32-08',
        'F6':'2024-04-04-13-48-45','F9':'2024-04-04-14-18-32'}
ORIG=BASE/'datasets/TempleRAIL/semantic2d'
DATA=BASE/'processed/semantic2d_screen_v1'
URL='https://huggingface.co/datasets/TempleRAIL/semantic2d/resolve/'+REVISIONS['TempleRAIL/semantic2d']+'/dataset/'


def get(source,size,start,n):
    for retry in range(6):
        try:
            hi=start+n-1
            with requests.get(URL+source+'.zip',headers={'Range':f'bytes={start}-{hi}','Accept-Encoding':'identity'},
                              stream=True,timeout=(15,90)) as response:
                if response.status_code!=206 or response.headers.get('Content-Range')!=f'bytes {start}-{hi}/{size}':
                    raise ValueError('unexpected response '+str(response.status_code))
                b=response.content
                if len(b)!=n:
                    raise ValueError('Short range')
                return b
        except (ValueError,requests.RequestException) as e:
            print(source,start,type(e).__name__,retry,flush=True)
            if retry==5:
                raise
            time.sleep(2**retry)


def block(source,size,start,n,dst):
    if not dst.exists() or dst.stat().st_size!=n:
        b=get(source,size,start,n)
        dst.write_bytes(b)
    return dst


def member(pool,source,size,entry,name,folder):
    path=ORIG/folder/(name+'.zip')
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        pos=entry.header_offset+size-65536
        header=get(source,size,pos,256)
        if header[:4]!=b'PK\x03\x04' or entry.compress_type!=8 or not header[30:].startswith(entry.filename.encode()):
            raise ValueError('Unexpected ZIP member')
        pos+=30+sum(struct.unpack_from('<HH',header,26))
        tmp=path.with_suffix('.zip.partial')
        parts=DATA/'parts'/folder/name
        parts.mkdir(parents=True,exist_ok=True)
        step=8*1024**2
        todo=[pool.submit(block,source,size,pos+i,min(step,entry.compress_size-i),parts/f'{i}.range')
              for i in range(0,entry.compress_size,step)]
        dec=zlib.decompressobj(-15)
        with tmp.open('wb') as fp:
            for i,f in enumerate(todo):
                fp.write(dec.decompress(f.result().read_bytes()))
                print(name,folder,i+1,len(todo),flush=True)
            fp.write(dec.flush())
        if not dec.eof or dec.unused_data:
            raise ValueError('Incomplete stream')
        valid(tmp,entry.file_size,entry.CRC)
        tmp.rename(path)
        for f in todo:
            f.result().unlink()
    valid(path,entry.file_size,entry.CRC)
    with zipfile.ZipFile(path) as z:
        if folder=='rosbags':
            info=z.getinfo(name+'.bag')
            bag=DATA/name/info.filename
            if not bag.exists():
                tmp=bag.with_suffix('.bag.partial')
                with z.open(info) as src, tmp.open('wb') as dst:
                    shutil.copyfileobj(src,dst,1024**2)
                valid(tmp,info.file_size,info.CRC)
                tmp.rename(bag)
            valid(bag,info.file_size,info.CRC)
        elif not any('/semantic_label/' in p for p in z.namelist()):
            raise ValueError('No semantic reference')
    return dict(file=str(path),url=URL+source+'.zip',member=entry.filename,size=entry.file_size,
                transfer=entry.compress_size,crc=entry.CRC,sha=checksum(path))


def main():
    DATA.mkdir(parents=True,exist_ok=True)
    specs=[('rosbags',14326517368,'rosbags'),('semantic2d_data',1445584162,'point_labels')]
    archives={}
    for key,size,folder in specs:
        tail=get(key,size,size-65536,65536)
        with zipfile.ZipFile(io.BytesIO(tail)) as z:
            archives[key]={Path(p.filename).stem:p for p in z.infolist() if p.filename.endswith('.zip')}
    with ThreadPoolExecutor(6) as pool,ThreadPoolExecutor(3) as workers:
        def scene(code,name):
            home=DATA/name
            home.mkdir(exist_ok=True)
            files={folder:member(pool,key,size,archives[key][name],name,folder) for key,size,folder in specs}
            write_json(home/'download.json',dict(code=code,sequence=name,files=files))
            print('Verified',code,name,flush=True)
        jobs=[workers.submit(scene,k,v) for k,v in SCENES.items()]
        for job in as_completed(jobs):
            job.result()


if __name__=='__main__':
    main()
