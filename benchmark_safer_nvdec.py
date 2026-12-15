"""Compare H.264 decoding and 720p BGR preparation on two SAFER development clips.

Run in the main environment. Requires PyAV 17.1 with CUDA support, OpenCV,
NumPy and CUDA PyTorch. No training, model inference or transcoding.
"""
import argparse
import hashlib
import json
import platform
from pathlib import Path
from statistics import median
from time import perf_counter

import av
from av.codec.hwaccel import HWAccel
from av.video.reformatter import VideoReformatter
import cv2
import numpy as np
import torch

from real_data import BASE, checksum, safe_child, write_json


MODES = ("cpu_decode", "nvdec_device", "nvdec_host", "opencv_bgr", "cpu_bgr", "nvdec_bgr")
CACHED_MODES = ("opencv_bgr", "cpu_cached_bgr", "nvdec_cached_bgr")


def read_av(path, mode):
    gpu = mode.startswith("nvdec")
    device_only = mode == "nvdec_device"
    accel = HWAccel("cuda", device="0", allow_software_fallback=False,
                    options={"primary_ctx": "1"}, is_hw_owned=device_only) if gpu else None
    with av.open(str(path), hwaccel=accel) as container:
        stream = container.streams.video[0]
        if stream.codec_context.name != "h264" or stream.average_rate != 25:
            raise ValueError("Expected the 25 Hz H.264 pilot")
        if not gpu:
            stream.thread_type = "AUTO"
        planar, color = VideoReformatter(), VideoReformatter()
        for frame in container.decode(video=0):
            if bool(stream.codec_context.is_hwaccel) != gpu:
                raise RuntimeError("Decoder mismatch")
            expected = ("cuda" if device_only else "nv12") if gpu else "yuv420p"
            if frame.format.name != expected:
                raise RuntimeError(f"Expected {expected}, got {frame.format.name}")
            ms = float((frame.pts - stream.start_time) * frame.time_base) * 1000
            image = None
            if mode.endswith("_bgr"):
                # Match OpenCV's planar conversion, including chroma rounding.
                if mode.endswith("_cached_bgr"):
                    # Reuse conversion contexts and avoid launching new worker pools per frame.
                    if gpu:
                        frame = planar.reformat(frame,format="yuv420p",threads=1)
                    bgr = color.reformat(frame,format="bgr24",threads=1).to_ndarray()
                else:
                    bgr = frame.reformat(format="yuv420p").to_ndarray(format="bgr24")
                image = cv2.resize(bgr, (1280, 720))
            yield ms, image


def read_opencv(path):
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG,
                           [cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_NONE])
    try:
        if not cap.isOpened():
            raise RuntimeError("OpenCV cannot open clip")
        while cap.grab():
            ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            ok, bgr = cap.retrieve()
            if not ok:
                raise RuntimeError("OpenCV frame retrieval failed")
            yield ms, cv2.resize(bgr, (1280, 720))
    finally:
        cap.release()


def trial(path, mode, warmup, count, verify=False):
    frames = read_opencv(path) if mode == "opencv_bgr" else read_av(path, mode)
    digest = hashlib.sha256()
    try:
        for _ in range(warmup):
            next(frames)
        if mode == "nvdec_device":
            torch.cuda.synchronize(0)
        start = perf_counter()
        for i in range(count):
            ms, image = next(frames)
            if abs(ms - 40*(warmup+i)) > 0.01:
                raise ValueError(f"{mode} unexpected timestamp {ms} at sample {i}")
            if verify:
                digest.update(image)
        if mode == "nvdec_device":
            torch.cuda.synchronize(0)
        elapsed = perf_counter() - start
        return digest.hexdigest() if verify else elapsed
    finally:
        frames.close()


def benchmark(root, numbers, frames, repeats, output, modes=MODES):
    manifest = root / "manifests/safer_pilot.json"
    plan = json.loads(manifest.read_text(encoding="utf8"))["videos"]
    if frames < 1 or repeats < 1:
        raise ValueError("Frames and repeats must be positive")
    torch.cuda.init()
    info = dict(gpu=torch.cuda.get_device_name(0), python=platform.python_version(),
                av=av.__version__, opencv=cv2.__version__, torch=torch.__version__,
                manifest_sha256=checksum(manifest), frames=frames, repeats=repeats,
                scope="Warm sequential decoding or dense 1280x720 BGR, no inference",
                clips=[])
    print(info, flush=True)
    for number in numbers:
        if not 1 <= number <= len(plan):
            raise ValueError("Clip outside manifest")
        sample = plan[number-1]
        if sample["split"] != "train" or not sample["available"]:
            raise ValueError("Only verified training clips are permitted")
        path = safe_child(root / "datasets/SAFER_Activities", sample["video"])
        start, stop, _ = sample["intervals"][0]
        warmup = max(32, (start+39)//40)
        if (warmup + frames - 1)*40 >= stop:
            raise ValueError("Select a shorter benchmark within the first labelled interval")
        with av.open(str(path)) as src:
            stream = src.streams.video[0]
            size = [stream.width, stream.height]
        times = {key: [] for key in modes}
        print("Clip", number, size, "warmup", warmup, flush=True)
        for rep in range(repeats):
            order = modes[rep % len(modes):] + modes[:rep % len(modes)]
            for mode in (order if rep % 2 == 0 else reversed(order)):
                sec = trial(path, mode, warmup, frames)
                times[mode].append(sec)
                print(number, rep+1, mode, round(frames/sec, 2), "fps", flush=True)
        # Outside the timed runs, validate every prepared image on the same interval.
        hashes = {m: trial(path,m,warmup,frames,True) for m in modes if m.endswith("_bgr")}
        fps = {k:frames/median(t) for k,t in times.items()}
        row = dict(number=number,resolution=size,warmup=warmup,seconds=times,median_fps=fps,
                   bgr_sha256=hashes,exact_match=len(set(hashes.values()))==1)
        print(json.dumps(row),flush=True)
        info["clips"].append(row)
        write_json(output,info)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=BASE)
    parser.add_argument("--clips",type=int,nargs="+",default=[3,21])
    parser.add_argument("--frames",type=int,default=120)
    parser.add_argument("--repeats",type=int,default=3)
    parser.add_argument("--cached",action="store_true",help="Test reusable single-thread colour converters")
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    filename="safer_nvdec_cached.json" if args.cached else "safer_nvdec.json"
    benchmark(args.root,args.clips,args.frames,args.repeats,
              args.output or Path(__file__).parent/"results"/filename,
              CACHED_MODES if args.cached else MODES)
