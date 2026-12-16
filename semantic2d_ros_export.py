"""Read ROS1 metadata and deterministic RGB samples using the separate rosbags interpreter."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from rosbags.highlevel import AnyReader

from real_data import checksum, write_json


def stamp(msg):
    return msg.header.stamp.sec*10**9 + msg.header.stamp.nanosec


def camera(msg):
    return dict(frame=msg.header.frame_id,width=msg.width,height=msg.height,
                model=msg.distortion_model,K=msg.K.tolist(),D=msg.D.tolist(),
                P=msg.P.tolist(),R=msg.R.tolist())


def export(source, dest, stride):
    import json
    meta=json.loads((source.parent/"manifest.json").read_text(encoding="utf8"))["semantic2d"]
    bag=source/(meta["sequence"]+".bag")
    rgb=meta["rgb_topic"]
    cam=rgb.split("/image_raw_color/")[0]+"/camera_info"
    topics=[rgb,cam,"/tf_static",meta["scan_topic"],"/odometry/filtered"]
    pairs=np.loadtxt(source/"pairs.csv",delimiter=",",skiprows=1,usecols=(0,1,2,3),dtype=np.int64)
    with np.load(source/"scans.npz") as data:
        stamps,arrivals=data["stamp_ns"],data["arrival_ns"]
    (dest/"samples").mkdir(parents=True,exist_ok=True)
    transforms=[]
    models=[]
    counts=Counter()
    geometry=None
    rgb_frame=None
    odo=[]
    camera_times=set()
    with AnyReader([bag]) as reader:
        chosen=[c for c in reader.connections if c.topic in topics]
        for con,arrival,raw in reader.messages(connections=chosen):
            msg=reader.deserialize(raw,con.msgtype)
            topic=con.topic
            i=counts[topic]
            counts[topic]+=1
            if topic=="/tf_static":
                for tf in msg.transforms:
                    v=tf.transform.translation
                    q=tf.transform.rotation
                    transforms.append(dict(parent=tf.header.frame_id,child=tf.child_frame_id,
                                           xyz=[v.x,v.y,v.z],xyzw=[q.x,q.y,q.z,q.w]))
            elif topic==cam:
                c=camera(msg)
                if c not in models:
                    models.append(c)
                camera_times.add(stamp(msg))
            elif topic==rgb:
                if not np.array_equal(pairs[i,:3],[i,stamp(msg),arrival]):
                    raise ValueError("RGB timing differs from paired development data")
                if rgb_frame and msg.header.frame_id!=rgb_frame:
                    raise ValueError("RGB frame changed")
                rgb_frame=msg.header.frame_id
                if i%stride==0:
                    (dest/"samples"/f"{i:06d}.jpg").write_bytes(msg.data.tobytes())
            elif topic=="/odometry/filtered":
                twist=msg.twist.twist
                p=msg.pose.pose.position
                q=msg.pose.pose.orientation
                odo.append((stamp(msg),p.x,p.y,p.z,q.x,q.y,q.z,q.w,
                            np.hypot(twist.linear.x,twist.linear.y),twist.angular.z))
            else:
                g=dict(frame=msg.header.frame_id,angle_min=msg.angle_min,
                       angle_increment=msg.angle_increment,beams=len(msg.ranges),
                       time_increment=msg.time_increment,scan_time=msg.scan_time,
                       range_min=msg.range_min,range_max=msg.range_max)
                if geometry and geometry!=g:
                    raise ValueError("Scan geometry changed")
                geometry=g
                if stamps[i]!=stamp(msg) or arrivals[i]!=arrival:
                    raise ValueError("Scan timing changed")
            if sum(counts.values())%30000==0:
                print("ROS messages",dict(counts),flush=True)
    if counts[rgb]!=len(pairs) or counts[meta["scan_topic"]]!=len(stamps) or not odo:
        raise ValueError("Incomplete sensor export")
    if len(models)!=1 or models[0]["frame"]!=rgb_frame:
        raise ValueError(f"Inconsistent CameraInfo: {models}")
    if any(geometry[k]!=meta[k] for k in ("beams","angle_min","angle_increment","range_min","range_max")):
        raise ValueError("LaserScan and cached ranges use different geometry")
    np.savez_compressed(dest/"odom.npz",times=np.array([r[0] for r in odo],dtype=np.int64),
                        values=np.asarray([r[1:] for r in odo],dtype=np.float64))
    write_json(dest/"sensors.json",dict(sequence=meta["sequence"],camera=models[0],scan=geometry,
               tf_static=transforms,counts=dict(counts),rgb_topic=rgb,camera_topic=cam,stride=stride,
               rgb_with_camera_info=sum(int(t) in camera_times for t in pairs[:,1]),
               hashes={f.name:checksum(f) for f in (bag,source/"pairs.csv",source/"scans.npz",Path(__file__))}))
    print("ROS export complete",dict(counts),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("source",type=Path)
    parser.add_argument("dest",type=Path)
    parser.add_argument("--stride",type=int,default=10)
    args=parser.parse_args()
    export(args.source,args.dest,args.stride)
