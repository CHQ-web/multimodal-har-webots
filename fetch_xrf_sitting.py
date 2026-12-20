"""Select public XRF55 RGB videos by ZIP directory and verify every CRC."""
import fetch_msr_sitting as src
from real_data import BASE,write_json
from concurrent.futures import ThreadPoolExecutor
import io,zipfile,re,zlib,struct,sys
ROOT=BASE/'datasets/XRF55_Sitting'
URL='https://www.kaggle.com/api/v1/datasets/download/airslab2020/xrf55-rgb-depth-ir'
SIZE=43290588549
def run():
    if not 1<=int(sys.argv[1])<=14: raise ValueError('Only train takes 01-14')
    src.SIZE=SIZE
    root=ROOT/'scene1'
    root.mkdir(exist_ok=True,parents=True)
    base=SIZE-4700000
    tail,url=src.get(URL,base,SIZE-1)
    with zipfile.ZipFile(io.BytesIO(tail)) as z:
        allfiles=[p for p in z.infolist() if '/scene1/' in p.filename and p.filename.endswith('.mkv')]
    files={p.filename.split('/')[-1]:p for p in allfiles}
    assert len(files)==len(allfiles) and files
    print(len(files),sorted(set(k.split('_')[0] for k in files)))
    def get(k):
        p=files[k]
        assert re.fullmatch(r'[0-9]+_[0-9]+_[0-9]+\.mkv',k)
        path=root/k
        if not path.exists():
            x=p.header_offset+base
            data=src.get(url,x,x+p.compress_size+300)[0]
            start=30+sum(struct.unpack_from('<HH',data,26))
            assert data[:4]==b'PK\x03\x04' and data[30:].startswith(p.filename.encode()) and p.compress_type==8
            raw=zlib.decompress(data[start:start+p.compress_size],-15)
            assert len(raw)==p.file_size and zlib.crc32(raw)==p.CRC
            tmp=path.with_suffix('.partial')
            tmp.write_bytes(raw)
            tmp.replace(path)
        if zlib.crc32(path.read_bytes())!=p.CRC: raise ValueError(k)
    write_json(ROOT/'inventory.json',dict(url=URL,files={k:dict(name=p.filename,size=p.file_size,crc=p.CRC) for k,p in files.items()}))
    def key(k):
        s,a,r=map(int,k[:-4].split('_'))
        return r,a,s
    acts=[36,37] if '--music' not in sys.argv else [42,43,44]
    if '--rise' in sys.argv: acts=[37]
    chosen=sorted([k for k in files if key(k)[1] in acts and 1<=key(k)[0]<=int(sys.argv[1])],key=key)
    print('chosen',len(chosen))
    with ThreadPoolExecutor(6) as pool:
        for i,_ in enumerate(pool.map(get,chosen),1):
            if i%30==0 or i==len(chosen): print(i)
if __name__=='__main__':run()
