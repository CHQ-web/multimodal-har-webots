"""Geometry and timing checks for the Semantic2D lobby, independent of the tracker."""
import argparse
from bisect import bisect_right
import csv
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from real_data import BASE, checksum, write_json


EXPORTER=Path(__file__).with_name("semantic2d_ros_export.py")
VARIANTS=("bag_plumb_bob","tf_pinhole","vertical_candidate")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def transform_to_root(transforms, frame):
    by_child={t["child"]:t for t in transforms}
    if len(by_child)!=len(transforms):
        raise ValueError("Ambiguous TF tree")
    names=[]
    mat=np.eye(4)
    while frame in by_child:
        if frame in names:
            raise ValueError("TF cycle")
        names.append(frame)
        edge=by_child[frame]
        step=np.eye(4)
        step[:3,:3]=Rotation.from_quat(edge["xyzw"]).as_matrix()
        step[:3,3]=edge["xyz"]
        mat=step@mat
        frame=edge["parent"]
    return mat,names+[frame]


def pair_scans(rgb, received, stamps, arrivals, duration_ns, max_age_ns=50_000_000):
    if any(np.any(np.diff(x)<0) for x in (stamps,arrivals)):
        raise ValueError("Unordered laser stream")
    idx=np.minimum(np.searchsorted(stamps,rgb-duration_ns,side="right"),
                   np.searchsorted(arrivals,received,side="right"))-1
    idx[(idx<0)|(rgb-stamps[idx.clip(min=0)]>max_age_ns)]=-1
    return idx


def load_samples(cache, meta, count):
    width,height=meta["camera"]["width"],meta["camera"]["height"]
    for i in range(0,count,meta["stride"]):
        image=cv2.imread(str(cache/"samples"/f"{i:06d}.jpg"))
        if image is None or image.shape[:2]!=(height,width):
            raise ValueError(f"Missing or mismatched frame {i}")
        yield i,image


def vertical_residual(x, points):
    # Empirical inverse radial map on normalized distorted coordinates, not OpenCV D.
    slope_z,roll,k1,k2=x
    r2=(points*points).sum(axis=2,keepdims=True)
    u,v=(points*(1+k1*r2+k2*r2*r2)).transpose(2,0,1)
    slope=(u[:,1]-u[:,0])/(v[:,1]-v[:,0]+1e-12)
    return slope-(slope_z*u.mean(1)+roll)/(1+slope_z*v.mean(1))


def vertical_fit(cache,meta,K,slow_turn,split):
    detector=cv2.createLineSegmentDetector()
    lines=[]
    for i,image in load_samples(cache,meta,len(slow_turn)):
        if not slow_turn[i]:
            continue
        segments=detector.detect(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY))[0]
        if segments is None:
            continue
        v=segments.reshape(-1,4)
        dx,dy=v[:,2]-v[:,0],v[:,3]-v[:,1]
        keep=(abs(dy)>62)&(abs(dx)<.48*abs(dy))
        lines.extend((i,*row) for row in v[keep])
    arr=np.array(lines)
    if len(arr)<100:
        raise ValueError("Insufficient vertical segments")
    norm=(arr[:,1:].reshape(-1,2,2)-K[:2,2])/K[[0,1],[0,1]]
    first=arr[:,0]<split
    def fit(points):
        if len(points)<50:
            raise ValueError("Insufficient lines in time block")
        return least_squares(vertical_residual,np.zeros(4),args=(points,),loss="cauchy",
                            f_scale=.02,bounds=([-.5,-.3,-.15,-.2],[.5,.3,.4,.2])).x
    x=fit(norm[first])
    check=fit(norm[~first])
    return x,check,norm[~first],int(first.sum())


def direction(x):
    up=np.array([-x[1],-1.,x[0]])
    return up/np.linalg.norm(up)


def elevation(up):
    return float(np.degrees(np.arcsin(up[2])))


def candidate_transform(T, original_up, x):
    # Minimal change of optical attitude about camera center, preserving the TF baseline.
    rot,_=Rotation.align_vectors(direction(x)[None,:],original_up[None,:])
    result=T.copy()
    result[:3]=rot.as_matrix()@T[:3]
    return result


def lens_table(x):
    rd=np.linspace(0,2,5001)
    ru=rd*(1+x[2]*rd**2+x[3]*rd**4)
    if np.any(np.diff(ru)<=0):
        raise ValueError("Non-invertible candidate lens")
    return ru,rd


def project(points,T,K,model=None):
    cam=points@T[:3,:3].T+T[:3,3]
    uv=np.full((len(cam),2),np.nan)
    front=cam[:,2]>.1
    xy=cam[front,:2]/cam[front,2:3]
    if len(xy)==0:
        return uv
    if isinstance(model,tuple):
        ru=np.linalg.norm(xy,axis=1)
        rd=np.interp(ru,*model,right=np.nan)
        xy=xy*np.divide(rd,ru,out=np.ones_like(ru),where=ru>0)[:,None]
    elif model is not None:
        uv[front]=cv2.projectPoints(cam[front],np.zeros(3),np.zeros(3),K,model)[0].reshape(-1,2)
        return uv
    uv[front]=xy*K[[0,1],[0,1]]+K[:2,2]
    return uv


def inside(uv,w,h,margin=0):
    return np.isfinite(uv).all(1)&(uv[:,0]>=margin)&(uv[:,0]<w-margin)&(uv[:,1]>=margin)&(uv[:,1]<h-margin)


def jump_ends(r,valid):
    # Choose supported foreground endpoints, rejecting isolated speckle and saturation.
    usable=valid&(r>=.5)&(r<=12)
    good=valid[:-1]&valid[1:]
    connected=good&(np.abs(r[1:]-r[:-1])<.15)
    near=np.zeros(len(r),bool)
    near[:-1]|=good&(r[1:]-r[:-1]>.5)&np.r_[False,connected[:-1]]
    near[1:]|=good&(r[:-1]-r[1:]>.5)&np.r_[connected[1:],False]
    return near&usable


def edge_distance(image):
    gray=cv2.GaussianBlur(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),(5,5),1)
    gx=cv2.Sobel(gray,cv2.CV_32F,1,0)
    gy=cv2.Sobel(gray,cv2.CV_32F,0,1)
    edges=(cv2.Canny(gray,45,110)>0)&(abs(gx)>1.3*abs(gy))
    return cv2.distanceTransform((~edges).astype(np.uint8),cv2.DIST_L2,5)


def edge_errors(image,projections,ends):
    # Same supported laser discontinuities and same image area for both projections.
    h,w=image.shape[:2]
    keep=ends.copy()
    for uv in projections[1:]:
        keep&=inside(uv,w,h,26)
    if not keep.any():
        return np.empty((0,4))
    dist=edge_distance(image)
    a,b=[np.rint(uv[keep]).astype(int) for uv in projections[1:]]
    return np.column_stack((dist[a[:,1],a[:,0]],dist[b[:,1],b[:,0]],
                            dist[b[:,1],b[:,0]-24],dist[b[:,1],b[:,0]+24]))


def metrics(values):
    if len(values)==0:
        return {"n":0}
    return dict(n=len(values),median_px=float(np.median(values)),within_5px_pct=float(100*np.mean(values<=5)))


def camera_test(K,D,w,h):
    y,x=np.mgrid[0:h:10,0:w:10]
    xy=(np.column_stack([x.ravel(),y.ravel()])-K[:2,2])/K[[0,1],[0,1]]
    pts=np.column_stack((xy,np.ones(len(xy))))
    raw=project(pts,np.eye(4),K,D)
    du=project(pts+[1e-5,0,0],np.eye(4),K,D)-raw
    dv=project(pts+[0,1e-5,0],np.eye(4),K,D)-raw
    fold=(du[:,0]*dv[:,1]-du[:,1]*dv[:,0])<=0
    return dict(grid_rays=len(pts),nonpositive_jacobian=int(fold.sum()),
                rays_still_in_image=int(inside(raw,w,h).sum()))


def overlay(image,uv,valid,ranges,ends,heading):
    h,w=image.shape[:2]
    mask=valid&inside(uv,w,h)&(ranges<=12)
    out=cv2.resize(image,(2*w,2*h))
    for xy,r in zip(np.rint(2*uv[mask]).astype(int),ranges[mask]):
        c=(118,245,92) if r<2.5 else (30,213,255) if r<5 else (245,112,236)
        cv2.circle(out,tuple(xy),3,c,-1,cv2.LINE_AA)
    for xy in np.rint(2*uv[mask&ends]).astype(int):
        cv2.circle(out,tuple(xy),7,(10,10,10),3,cv2.LINE_AA)
        cv2.circle(out,tuple(xy),7,(255,255,255),2,cv2.LINE_AA)
    small=cv2.resize(out,(w,h),interpolation=cv2.INTER_AREA)
    card=np.full((h+40,w,3),(36,28,20),np.uint8)
    card[40:]=small
    cv2.putText(card,heading,(12,27),0,.61,(247,247,247),1,cv2.LINE_AA)
    return card


def analyze(source,cache,out):
    cv2.setNumThreads(1)
    meta=read(cache/"sensors.json")
    g=meta["scan"]
    c=meta["camera"]
    K,D=np.array(c["K"]).reshape(3,3),np.array(c["D"])
    w,h=c["width"],c["height"]
    if c["model"]!="plumb_bob" or len(D)!=5 or not np.isfinite(K).all() or np.min(K.diagonal())<=0:
        raise ValueError("Unexpected calibration model")
    cam,cam_path=transform_to_root(meta["tf_static"],c["frame"])
    laser,laser_path=transform_to_root(meta["tf_static"],g["frame"])
    if cam_path[-1]!=laser_path[-1] or len(cam_path)<2 or len(laser_path)<2:
        raise ValueError("No common TF root")
    T=np.linalg.inv(cam)@laser
    if not np.allclose(T[:3,:3].T@T[:3,:3],np.eye(3)) or not np.isclose(np.linalg.det(T[:3,:3]),1):
        raise ValueError("Nonrigid transform")
    pairs=np.loadtxt(source/"pairs.csv",delimiter=",",skiprows=1,usecols=(0,1,2,3),dtype=np.int64)
    ids,ts,arrival,prev=pairs.T
    with np.load(source/"scans.npz") as z:
        r,st,sa=z["raw"],z["stamp_ns"],z["arrival_ns"]
        valid=z["valid"] & (r<g["range_max"])
    duration=round(g["time_increment"]*(g["beams"]-1)*1e9)
    if not np.array_equal(pair_scans(ts,arrival,st,sa,0),prev):
        raise ValueError("Original header-time pairing not reproducible")
    idx=pair_scans(ts,arrival,st,sa,duration)
    ok=idx>=0
    with np.load(cache/"odom.npz") as od:
        times=od["times"]
        values=od["values"]
    j=np.searchsorted(times,ts).clip(1,len(times)-1)
    j-=np.abs(times[j-1]-ts)<np.abs(times[j]-ts)
    linear,angular=values[j,-2],values[j,-1]
    near=np.abs(times[j]-ts)<=30_000_000
    stationary=near&(linear<.05)&(np.abs(angular)<.05)
    with (out/"pairs_scan_end.csv").open("w",encoding="utf8",newline="") as fp:
        writer=csv.writer(fp)
        writer.writerow(["rgb_index","rgb_ns","arrival_ns","old_scan","scan_index","start_age_ms",
                         "last_beam_age_ms","speed_mps","yaw_rate_rad_s","low_motion"])
        for i,k in enumerate(idx):
            writer.writerow([i,ts[i],arrival[i],prev[i],k,(ts[i]-st[k])/1e6 if k>=0 else "",
                             (ts[i]-st[k]-duration)/1e6 if k>=0 else "",linear[i],angular[i],int(stationary[i])])
    print("Scan-end pairs",int(ok.sum()),"/",len(ts),flush=True)
    split=len(ts)//2
    x,check,holdout,nfit=vertical_fit(cache,meta,K,near&(abs(angular)<.15),split)
    up=cam[2,:3]
    nominal=np.array([-up[2]/up[1],up[0]/up[1],0,0])
    adjusted=candidate_transform(T,up,x)
    table=lens_table(x)
    print("Optical elevation (degrees): TF, fit, check",elevation(up),elevation(direction(x)),
          elevation(direction(check)),flush=True)
    variants=[(T,D),(T,None),(adjusted,table)]
    ang=g["angle_min"]+np.arange(g["beams"])*g["angle_increment"]
    rays=np.column_stack((np.cos(ang),np.sin(ang),ang*0))
    counts=[]
    results={"early":[],"late":[]}
    montages=[]
    shots=(10,1800,3600,4500,7200,9000,11700,12600)
    (out/"overlays").mkdir(exist_ok=True)
    with (out/"sample_audit.csv").open("w",encoding="utf8",newline="") as fp:
        writer=csv.writer(fp)
        writer.writerow(["frame","scan","low_motion",*VARIANTS,"common_jumps","pinhole_hits_5px","candidate_hits_5px"])
        for i,image in load_samples(cache,meta,len(ts)):
            k=idx[i]
            if k<0:
                continue
            ranges=r[k].astype(float)
            usable=valid[k]
            points=rays*np.where(usable,ranges,0.)[:,None]
            uv=[project(points,t,K,m) for t,m in variants]
            n=[int((inside(z,w,h)&usable&(ranges<=12)).sum()) for z in uv]
            counts.append(n)
            ends=jump_ends(ranges,usable)
            errors=edge_errors(image,uv,ends) if stationary[i] else np.empty((0,4))
            if len(errors):
                results["early" if i<split else "late"].append(errors)
            writer.writerow([i,k,int(stationary[i]),*n,len(errors),*(errors[:,:2]<=5).sum(axis=0)])
            if i in shots:
                titles=["A   Bag TF + declared distortion","B   Bag TF + pinhole","C   Vertical-line candidate"]
                panels=[overlay(image,z,usable,ranges,ends,t) for z,t in zip(uv,titles)]
                panels[0][:40,445:]=[36,28,20]
                cv2.putText(panels[0],f"Frame {i}",(475,27),0,.60,(170,240,255),1,cv2.LINE_AA)
                strip=np.hstack(panels)
                if not cv2.imwrite(str(out/"overlays"/f"frame_{i:06d}.png"),strip):
                    raise OSError("Cannot write projection preview")
                if i in (10,4500,12600):
                    montages.append(strip)
    if montages:
        foot=np.full((54,3*w,3),(36,28,20),np.uint8)
        for pos,label,col in [(20,"Green < 2.5 m",(118,245,92)),(270,"Amber 2.5 to < 5 m",(30,213,255)),
                              (605,"Pink 5 to 12 m",(245,112,236)),(870,"Rings: range jumps",(250,250,250)),
                              (1250,"Diagnostic only  /  No calibration target",(240,240,240))]:
            cv2.putText(foot,label,(pos,34),0,.73,col,2,cv2.LINE_AA)
        if not cv2.imwrite(str(out/"projection_comparison.png"),np.vstack(montages+[foot])):
            raise OSError("Cannot write comparison")
    errors={}
    for split_name,parts in results.items():
        if not parts:
            raise ValueError("No usable depth boundaries")
        merged=np.vstack(parts)
        errors[split_name]=dict(low_motion_frames_with_edges=len(parts),
            pinhole=metrics(merged[:,0]),candidate=metrics(merged[:,1]),
            shifted_minus24=metrics(merged[:,2]),shifted_plus24=metrics(merged[:,3]))
    summary=dict(status="diagnostic_only",verified_for_fusion=False,sequence=meta["sequence"],
        raw_intrinsics=c,scan=g,camera_path=cam_path,laser_path=laser_path,T_camera_from_laser=T.tolist(),
        rotation_det=float(np.linalg.det(T[:3,:3])),lens_grid=camera_test(K,D,w,h),
        rgb=len(ids),camera_info_matches=meta["rgb_with_camera_info"],scans=len(r),scan_duration_ms=duration/1e6,
        scan_arrival_before_nominal_end=int((sa-st<duration).sum()),
        paired=int(ok.sum()),changed_pairs=int(np.sum(prev!=idx)),unpaired=ids[~ok].tolist(),
        last_beam_age_ms_p50_p95=np.percentile((ts[ok]-st[idx[ok]]-duration)/1e6,[50,95]).tolist(),
        range_max_excluded=int((r==g["range_max"]).sum()),sampled_pairs=len(counts),
        median_points_in_view=dict(zip(VARIANTS,np.median(counts,axis=0).tolist())),
        vertical_lines=dict(first_frame_second_block=split,fit_count=nfit,check_count=len(holdout),
            elevation_deg_tf=elevation(up),elevation_deg_fit=elevation(direction(x)),
            elevation_deg_second_fit=elevation(direction(check)),
            check_median_abs_slope_tf=float(np.median(abs(vertical_residual(nominal,holdout)))),
            check_median_abs_slope_candidate=float(np.median(abs(vertical_residual(x,holdout))))),
        exploratory_model=dict(T_camera_from_laser=adjusted.tolist(),inverse_radial_coeffs=x[2:].tolist(),
              equation="xy_u = xy_d * (1 + a*r_d^2 + b*r_d^4); not OpenCV coefficients"),
        edge_proximity=errors,source_hashes=meta["hashes"])
    print("Late time block",errors["late"],flush=True)
    write_json(out/"summary.json",summary)
    files=[out/"summary.json",out/"pairs_scan_end.csv",out/"sample_audit.csv",out/"projection_comparison.png"]
    files.extend(sorted((out/"overlays").glob("frame_*.png")))
    write_json(out/"receipt.json",{str(f.relative_to(out)):checksum(f) for f in files})
    return summary


def verify_pairs(source, out, scan):
    """Independently check every assignment against both clocks with integer nanoseconds."""
    original = np.loadtxt(source/"pairs.csv", delimiter=",", skiprows=1,
                          usecols=(0, 1, 2, 3), dtype=np.int64)
    with np.load(source/"scans.npz") as z:
        starts = z["stamp_ns"].tolist()
        arrivals = z["arrival_ns"].tolist()
    if starts != sorted(starts) or arrivals != sorted(arrivals) or len(starts) != len(arrivals):
        raise ValueError("Invalid scan stream")
    duration = round((scan["beams"] - 1) * scan["time_increment"] * 1e9)
    missing = []
    count = 0
    with (out/"pairs_scan_end.csv").open(encoding="utf8", newline="") as fp:
        for i, row in enumerate(csv.DictReader(fp)):
            record = [int(row[k]) for k in ("rgb_index", "rgb_ns", "arrival_ns", "old_scan")]
            if i >= len(original) or record[0] != i or record != original[i].tolist():
                raise ValueError(f"RGB record mismatch at {i}")
            _, rgb, received, _ = record
            j = bisect_right(starts, rgb - duration) - 1
            while j >= 0 and arrivals[j] > received:
                j -= 1
            if j < 0 or rgb - starts[j] > 50_000_000:
                j = -1
                missing.append(i)
                if row["start_age_ms"] or row["last_beam_age_ms"]:
                    raise ValueError(f"Unexpected ages at {i}")
            else:
                age = rgb - starts[j]
                if (round(float(row["start_age_ms"]) * 1e6) != age or
                        round(float(row["last_beam_age_ms"]) * 1e6) != age - duration):
                    raise ValueError(f"Age mismatch at {i}")
            if int(row["scan_index"]) != j:
                raise ValueError(f"Wrong scan index at {i}")
            count += 1
    summary = read(out/"summary.json")
    if (count != len(original) or count != summary["rgb"] or missing != summary["unpaired"]
            or count - len(missing) != summary["paired"]):
        raise ValueError("Pair totals disagree")
    print(f"Verified {count - len(missing)}/{count} pairs. Unpaired RGB indices: {missing}")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=BASE)
    parser.add_argument("--ros-python",type=Path)
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    root=args.root
    source=root/"processed/jrdb_alternative_pilot_v1/semantic2d"
    cache=root/"processed/semantic2d_calibration_v1"
    out=root/"results/semantic2d_calibration_v1"
    if not (cache/"sensors.json").exists() and not args.verify:
        ros=args.ros_python or root/"tools/ros/Scripts/python.exe"
        subprocess.run([str(ros),"-B","-u",str(EXPORTER),str(source),str(cache)],check=True)
    for name,digest in read(cache/"sensors.json")["hashes"].items():
        if checksum(EXPORTER if name==EXPORTER.name else source/name)!=digest:
            raise ValueError("Stale ROS cache: "+name)
    if args.verify:
        for file,h in read(out/"receipt.json").items():
            if checksum(out/file)!=h:
                raise ValueError("Changed output: "+file)
        verify_pairs(source, out, read(cache/"sensors.json")["scan"])
        print("PASS output integrity and timing only. Physical calibration is unverified.")
    else:
        out.mkdir(parents=True,exist_ok=True)
        analyze(source,cache,out)
    print(out)


if __name__=="__main__":
    main()
