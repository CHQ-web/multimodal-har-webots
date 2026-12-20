"""Source RGB subset, checksums from the public Kaggle ZIP, no credentials saved."""
from real_data import BASE,checksum,write_json
import zipfile,requests,time,re,zlib,struct,io,sys
from concurrent.futures import ThreadPoolExecutor
URL='https://www.kaggle.com/api/v1/datasets/download/mdmofazzalhossain789/msrdailyactivity3d-rgb-videos-only'
SIZE=2395266216
DIR=BASE/'datasets/MSRDailyActivity3D_RGB'
def get(url,x,y):
    for retry in range(5):
        try:
            with requests.get(url,headers={'Range':f'bytes={x}-{y}'},stream=True,timeout=(12,80)) as r:
                if r.status_code!=206 or r.headers.get('Content-Range')!=f'bytes {x}-{y}/{SIZE}': raise ValueError(r.status_code)
                data=r.content
                if len(data)!=y-x+1: raise ValueError('incomplete')
                return data,r.url
        except (ValueError,requests.RequestException) as e:
            if retry>=4: raise RuntimeError((x,y,type(e).__name__)) from None
            time.sleep(2**retry)
def fetch():
    DIR.mkdir(parents=True,exist_ok=True)
    tail,url=get(URL,SIZE-65536,SIZE-1)
    with zipfile.ZipFile(io.BytesIO(tail)) as z:
        infos={p.filename.split('/')[-1]:p for p in z.infolist() if p.filename.endswith('.avi')}
    print('Entries',len(infos),sorted(set(p.filename.split('/')[0] for p in infos.values())))
    write_json(DIR/'inventory.json',dict(url=URL,files={k:dict(name=p.filename,size=p.file_size,crc=p.CRC) for k,p in infos.items()}))
    def video(k):
        path=DIR/k
        p=infos[k]
        if not path.exists():
            start=p.header_offset+SIZE-65536
            b=get(url,start,start+p.compress_size+255)[0]
            n=30+sum(struct.unpack_from('<HH',b,26))
            if b[:4]!=b'PK\x03\x04' or not b[30:].startswith(p.filename.encode()) or p.compress_type!=8: raise ValueError(k)
            data=zlib.decompress(b[n:n+p.compress_size],-15)
            if len(data)!=p.file_size or zlib.crc32(data)!=p.CRC: raise ValueError(k)
            tmp=path.with_suffix('.partial')
            tmp.write_bytes(data)
            tmp.replace(path)
        if zlib.crc32(path.read_bytes())!=p.CRC: raise ValueError(k)
    chosen=[k for k in infos if re.fullmatch('a[0-9]{2}_s[0-9]{2}_e02_rgb.avi',k)]
    chosen.sort(key=lambda k:(int(k[1:3]) not in (1,2,4,5,6,10,12,13,14),k))
    if '--pilot' in sys.argv: chosen=[k for k in infos if '_s01_' in k and k[:3] in ('a01','a04','a10','a14')]
    if '--first' in sys.argv: chosen=[k.replace('_e02','_e01') for k in chosen]
    with ThreadPoolExecutor(5) as pool:
        for i,_ in enumerate(pool.map(video,chosen),1):
            if i%10==0 or i==len(chosen): print(i,len(chosen),flush=True)
if __name__=='__main__':fetch()
