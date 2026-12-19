"""Download only two Semantic2D segmentation ZIPs for post-hoc beam class audits."""
import concurrent.futures
import io
import struct
import time
import zipfile
import zlib

import requests
from jrdb_alternatives import REVISIONS
from real_data import BASE, checksum, write_json
from run_semantic2d_floor_visual import FLOORS

SIZE = 1445584162
FOLDER = BASE/'datasets/TempleRAIL/semantic2d/point_labels'
URL = 'https://huggingface.co/datasets/TempleRAIL/semantic2d/resolve/'+REVISIONS['TempleRAIL/semantic2d']+'/dataset/semantic2d_data.zip'


def get(bounds):
    lo, hi = bounds
    for k in range(5):
        try:
            headers = {'Range':f'bytes={lo}-{hi-1}','Accept-Encoding':'identity'}
            with requests.get(URL,headers=headers,stream=True,timeout=(15,90)) as r:
                if r.status_code!=206 or r.headers.get('Content-Range')!=f'bytes {lo}-{hi-1}/{SIZE}':
                    raise ValueError(r.status_code)
                b=r.content
                if len(b)!=hi-lo:
                    raise ValueError('Short range')
                return b
        except (ValueError,requests.RequestException):
            if k==4:
                raise
            time.sleep(2**k)


def main():
    FOLDER.mkdir(parents=True,exist_ok=True)
    tail=get((SIZE-65536,SIZE))
    with zipfile.ZipFile(io.BytesIO(tail)) as z:
        for floor in (8,4):
            seq=FLOORS[floor][0]
            entry=z.getinfo('semantic2d_data/'+seq+'.zip')
            start=entry.header_offset+SIZE-len(tail)
            target=FOLDER/(seq+'.zip')
            if not target.exists():
                h=get((start,start+256))
                if h[:4]!=b'PK\x03\x04' or entry.compress_type!=8 or h[30:30+len(entry.filename)]!=entry.filename.encode():
                    raise ValueError('Unexpected member')
                start+=30+sum(struct.unpack_from('<HH',h,26))
                end=start+entry.compress_size
                step=8*1024*1024
                decoder=zlib.decompressobj(-15)
                tmp=target.with_suffix('.partial')
                with concurrent.futures.ThreadPoolExecutor(4) as pool, tmp.open('wb') as fp:
                    for chunk in pool.map(get,[(p,min(p+step,end)) for p in range(start,end,step)]):
                        fp.write(decoder.decompress(chunk))
                        print(floor,fp.tell(),flush=True)
                    fp.write(decoder.flush())
                if (not decoder.eof or decoder.unused_data or tmp.stat().st_size!=entry.file_size or
                        zlib.crc32(tmp.read_bytes())!=entry.CRC):
                    raise ValueError('Transfer failed')
                tmp.rename(target)
            if target.stat().st_size!=entry.file_size or zlib.crc32(target.read_bytes())!=entry.CRC:
                raise ValueError(target)
            with zipfile.ZipFile(target) as data:
                print(seq,len(data.namelist()),data.namelist()[:3])
            write_json(target.with_suffix('.json'),dict(url=URL,member=entry.filename,crc=entry.CRC,sha256=checksum(target)))
            print('Verified',target,flush=True)


if __name__=='__main__':
    main()
