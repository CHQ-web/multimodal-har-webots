"""Batch-one detector outputs, with no access to per-frame labels or test sequences."""
import argparse
import csv
import os
from pathlib import Path
import sys
from time import perf_counter_ns

import cv2
import numpy as np
import torch

from extract_mot import SEQUENCES, inspect_inputs, decode
from real_data import BASE, checksum, write_json

HERE = Path(__file__).resolve().parent
OUT = HERE/"results/mot_detector_v1"
WEIGHTS = {
    "yolo11n":"0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1",
    "yolo26n":"9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef",
    "rf_nano":"d8d6b9ee57d4d0ed2b1f305163624712a0532cb7bce0c747317984fc5457440d",
}
ARMS = [("yolo11n",640),("yolo26n",640),("yolo11n",384),("yolo26n",384),("rf_nano",384)]


def load(name, side):
    if name=="rf_nano":
        from rfdetr import RFDETRNano
        import importlib.metadata
        path = Path.home()/".roboflow/models/rf-detr-nano.pth"
        if checksum(path)!=WEIGHTS[name] or side!=384:
            raise ValueError("Wrong RF model")
        model = RFDETRNano(device="cuda",pretrain_weights=str(path))
        def predict(im):
            result = model.predict(cv2.cvtColor(im,cv2.COLOR_BGR2RGB),threshold=.1)
            keep = result.class_id==1
            return np.column_stack((result.xyxy[keep],result.confidence[keep]))
        return predict, importlib.metadata.version("rfdetr")
    os.environ.update(YOLO_OFFLINE="true",YOLO_AUTOINSTALL="false",
                      YOLO_CONFIG_DIR=str(HERE/"results/ultralytics_config"))
    sys.path.insert(0,str(HERE/".venv-detector-compare"))
    import ultralytics
    path = HERE/"results/detector_weights"/(name+".pt")
    if checksum(path)!=WEIGHTS[name]:
        raise ValueError("Wrong YOLO weights")
    model = ultralytics.YOLO(str(path))
    if model.names[0]!="person":
        raise ValueError("Unexpected classes")
    def predict(im):
        r = model.predict(im,imgsz=side,device=0,verbose=False,conf=.1,iou=.7,rect=False,
                          max_det=300,half=False,save=False,augment=False)[0].boxes.data.cpu().numpy()
        return r[r[:,5]==0,:5]
    return predict, ultralytics.__version__


def collect(root, out, name, side):
    arm = out/f"{name}_{side}"
    arm.mkdir(parents=True,exist_ok=True)
    predict, version = load(name, side)
    first = True
    for seq in SEQUENCES:
        file = arm/(seq+".csv")
        meta = arm/(seq+".json")
        archive,index,rows,_ = inspect_inputs(root,seq)
        config = dict(sequence=seq,frames=len(rows),archive=checksum(archive),index=checksum(index),
                      name=name,side=side,weights=WEIGHTS[name],version=version,torch=str(torch.__version__),
                      device=torch.cuda.get_device_name(),threshold=.1,script=checksum(Path(__file__)))
        if meta.exists():
            import json
            previous = json.loads(meta.read_text(encoding="utf8"))
            if previous["config"]!=config or checksum(file)!=previous["csv"]:
                raise ValueError("Changed cache, use a fresh output")
            continue
        times,counts = [],[]
        with archive.open("rb") as stream, file.with_suffix(".tmp").open("w",newline="") as f:
            writer = csv.writer(f)
            writer.writerow(("frame","confidence","x1","y1","x2","y2"))
            for i,row in enumerate(rows):
                image = decode(stream,row)
                if first:
                    for _ in range(15):
                        predict(image)
                    first = False
                    print(arm.name,"ready",version,flush=True)
                torch.cuda.synchronize()
                start = perf_counter_ns()
                values = predict(image)
                torch.cuda.synchronize()
                times.append((perf_counter_ns()-start)/1e6)
                if not np.isfinite(values).all():
                    raise ValueError("Invalid detection")
                counts.append(len(values))
                writer.writerows((i,float(c),float(x),float(y),float(u),float(v)) for x,y,u,v,c in values)
        file.with_suffix(".tmp").replace(file)
        write_json(meta,dict(config=config,csv=checksum(file),counts=counts,ms=times))
        print(arm.name,seq,len(rows),sum(counts),"median ms",round(np.median(times),2),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=BASE)
    p.add_argument("--output",type=Path,default=OUT)
    p.add_argument("--family",choices=["all","yolo","rf"],default="all")
    a=p.parse_args()
    for name,side in ARMS:
        if a.family=="all" or name.startswith(a.family):
            collect(a.root,a.output,name,side)
            torch.cuda.empty_cache()


if __name__=="__main__":
    main()
