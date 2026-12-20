"""Stream two complete HKU bags using the local ROS interpreter."""
import sys
from pathlib import Path
import numpy as np
from semantic2d_ros_export import stamp,AnyReader
from real_data import BASE,checksum,write_json
def run(name):
    d=BASE/'processed/sitting_round3'/name
    bag=d/(name+'.bag')
    rgb='/camera/color/image_raw/compressed'
    channels={'/wj716/scan':'wj716','/rplidar/scan':'rplidar'}
    scans={k:[] for k in channels}
    frames=[]
    with AnyReader([bag]) as reader,(d/'images.tmp').open('wb') as f:
        selected=[c for c in reader.connections if c.topic==rgb or c.topic in channels]
        for con,arrival,b in reader.messages(connections=selected):
            msg=reader.deserialize(b,con.msgtype)
            if con.topic==rgb:
                frames.append([stamp(msg),arrival,f.tell(),len(msg.data),msg.header.seq])
                f.write(msg.data.tobytes())
            else:
                scans[con.topic].append(([stamp(msg),arrival,msg.header.seq],msg.ranges))
    images=np.array(frames,np.int64)
    if np.any(np.diff(images[:,0])<=0): raise ValueError('RGB time')
    fields=dict(images=images)
    for channel,key in channels.items():
        clock,raw=zip(*scans[channel])
        fields[key+'_times']=np.asarray(clock,np.int64)
        fields[key+'_scans']=np.stack(raw)
    (d/'images.tmp').replace(d/'images.bin')
    np.savez(d/'data.npz',**fields)
    meta=dict(sequence=name,frames=len(images),scans={k:len(v) for k,v in scans.items()},
              bag=checksum(bag),hashes={k:checksum(d/k) for k in ['images.bin','data.npz']})
    write_json(d/'export.json',meta)
    print(meta)
if __name__=='__main__': run(sys.argv[1])
