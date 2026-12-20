"""ROS interpreter only. Retain both header and receipt times for causal replay."""
import json
from pathlib import Path
import numpy as np
from semantic2d_ros_export import AnyReader,stamp
from real_data import BASE,checksum,write_json

def main():
    name='2025-07-08-13-32-08'
    d=BASE/'processed/semantic2d_screen_v1'/name
    bag=d/(name+'.bag')
    meta=json.loads((d/'export.json').read_text(encoding='utf8'))
    if checksum(bag)!=meta['hashes'][bag.name]: raise ValueError('bag changed')
    stamps,poses,frames=[],[],set()
    with AnyReader([bag]) as reader:
        chosen=[c for c in reader.connections if c.topic=='/odometry/filtered']
        if not chosen: raise ValueError('no odometry')
        for con,arrival,b in reader.messages(connections=chosen):
            m=reader.deserialize(b,con.msgtype)
            frames.add((m.header.frame_id,m.child_frame_id))
            v,q=m.pose.pose.position,m.pose.pose.orientation
            stamps.append([stamp(m),arrival])
            poses.append([v.x,v.y,v.z,q.x,q.y,q.z,q.w])
    stamps=np.array(stamps,np.int64)
    print(len(stamps),frames,'min clock increments',np.diff(stamps,axis=0).min(0))
    if len(frames)!=1 or (np.diff(stamps,axis=0)<0).any(): raise ValueError('odometry check')
    root=BASE/'processed/serc_l14_v1'
    root.mkdir(exist_ok=True,parents=True)
    out=root/'odom.npz'
    np.savez(out,clocks=stamps,poses=np.asarray(poses))
    write_json(root/'odom.json',dict(frames=sorted(frames),sha=checksum(out),bag=checksum(bag),script=checksum(Path(__file__))))

if __name__=='__main__': main()
