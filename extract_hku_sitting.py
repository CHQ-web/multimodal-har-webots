"""Decode complete ROS chunks from the HKU sofa interval. This is not a complete ZIP."""
from fetch_sitting_round2 import ROOT,HK,checksum,write_json
import numpy as np
import cv2,json,struct,zlib,re
from pathlib import Path

def recover(d):
    parts=json.loads((d/'source.json').read_text())['parts']
    blocks=bytearray()
    for p in parts:
        src=d/(str(p['offset'])+'.range')
        if p['offset']!=parts[0]['offset']+len(blocks) or checksum(src)!=p['sha']: raise ValueError('range')
        blocks.extend(src.read_bytes())
    # Stored DEFLATE block header from the pinned release, then the inner bag stream.
    start,n,inner_start={7740000000:(7621,16391,32796),11839000000:(11138,16395,4802)}[parts[0]['offset']]
    if struct.unpack_from('<HH',blocks,start)!=(n,65535-n): raise ValueError('range start')
    inner=zlib.decompressobj(-15).decompress(memoryview(blocks)[start-1:])
    del blocks
    # Discard every byte that can depend on pre-range history, comparing two opposite dictionaries.
    def segment(x):
        return zlib.decompressobj(-15,zdict=bytes([x])*32768).decompress(memoryview(inner)[inner_start:])
    r,q=segment(0),segment(255)
    if len(r)!=len(q) or memoryview(r)[131072:]!=memoryview(q)[131072:]: raise ValueError('Unresolved DEFLATE history')
    return r

def extract(tail=False):
    d=ROOT/(HK+'_end' if tail else HK)
    r=recover(d)
    prefix=b')\0\0\0\x10\0\0\0compression=none\x04\0\0\0op=\x05\x09\0\0\0size='
    frames=[]; scans={17:[],20:[]}; n=0
    with (d/'images.tmp').open('wb') as f:
        for m in re.compile(re.escape(prefix)).finditer(r,131072):
            x=m.end()
            s,t=struct.unpack_from('<II',r,x)
            if s!=t: raise ValueError('chunk size')
            x+=8; end=x+s
            if end>len(r): break
            n+=1
            while x<end:
                length=struct.unpack_from('<I',r,x)[0]
                header=r[x+4:x+4+length]
                sz=struct.unpack_from('<I',r,x+4+length)[0]
                x+=8+length
                payload=r[x:x+sz]
                x+=sz
                if x>end: raise ValueError('record overrun')
                if b'op=\x02' not in header: continue
                con=struct.unpack_from('<I',header,header.index(b'conn=')+5)[0]
                if con not in (10,17,20): continue
                sec,ns=struct.unpack_from('<II',header,header.index(b'time=')+5)
                arrival=sec*10**9+ns
                seq,sec,ns,L=struct.unpack_from('<IIII',payload)
                when=sec*10**9+ns; pos=16+L
                if con==10:
                    fmt=struct.unpack_from('<I',payload,pos)[0]
                    pos+=4+fmt
                    size=struct.unpack_from('<I',payload,pos)[0]
                    b=payload[pos+4:]
                    if len(b)!=size or not b.endswith(b'\xff\xd9') or cv2.imdecode(np.frombuffer(b,np.uint8),1).shape!=(480,640,3):
                        raise ValueError('RGB payload')
                    frames.append([when,arrival,f.tell(),size,seq])
                    f.write(b)
                else:
                    params=struct.unpack_from('<7fI',payload,pos)
                    beams=params[-1]
                    ranges=np.frombuffer(payload,'<f4',beams,pos+32)
                    scans[con].append(((when,arrival,seq),params,ranges.copy()))
    images=np.array(frames,np.int64)
    arrays={'images':images}
    for con,items in scans.items():
        key='wj716' if con==20 else 'rplidar'
        times,params,ranges=zip(*items)
        arrays[key+'_times']=np.array(times,np.int64)
        arrays[key+'_params']=np.array(params)
        arrays[key+'_scans']=np.vstack(ranges)
    if (np.diff(images[:,0])<=0).any() or (np.diff(images[:,4])<=0).any(): raise ValueError('time')
    (d/'images.tmp').replace(d/'images.bin')
    np.savez(d/'data.npz',**arrays)
    meta=dict(scope='partial; complete uncompressed ROS chunks only',chunks=n,frames=len(images),
              first=int(images[0,4]),last=int(images[-1,4]),seconds=float(np.ptp(images[:,0])/1e9),
              wj716=len(scans[20]),rplidar=len(scans[17]),hashes={name:checksum(d/name) for name in ['images.bin','data.npz','source.json']})
    write_json(d/'export.json',meta)
    print(meta)
if __name__=='__main__':
    import sys
    extract('--tail' in sys.argv)
