"""Read-only progress viewer for an already running SAFER extraction on Windows."""
import argparse
import ctypes as ct
import json
import os
import time
from datetime import datetime
from pathlib import Path

from real_data import BASE, checksum, pose_root, safe_child


def other_readers(path):
    """Ask Windows which processes hold this video open, excluding this viewer."""
    import msvcrt
    query = ct.WinDLL("ntdll").NtQueryInformationFile
    query.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_ulong, ct.c_int]
    status = (ct.c_size_t * 2)()
    # FILE_PROCESS_IDS_USING_FILE_INFORMATION: count then aligned ULONG_PTR IDs.
    data = (ct.c_size_t * 256)()
    with path.open("rb") as stream:
        handle = msvcrt.get_osfhandle(stream.fileno())
        rc = query(handle, status, data, ct.sizeof(data), 47)
    if rc:
        raise OSError("当前文件系统不支持查询视频占用情况")
    return set(data[1:1 + data[0]]) - {os.getpid()}


def progress_lines(progress):
    age=max(0,int(time.time()-progress["updated"]))
    count,total=progress["processed"],progress["total"]
    rate=count/max(.001,progress["elapsed"])
    lines=[f"第 {progress['index']} / {progress['files']} 段  {progress['video']}",
           f"本段已处理 {progress['frames']} / {progress['planned']} 个计划帧",
           f"总体 {count} / {total}（{count/total:.2%}）  平均 {rate:.2f} 帧/秒  {age} 秒前更新"]
    if age>60:
        lines.append("超过一分钟未更新，可能在读取长间隔或进程已停止，请检查终端。")
    elif progress["elapsed"]>=60 and rate>0:
        minutes=round(max(0,total-count)/rate/60)
        lines.append(f"按当前平均速度估计还需 {minutes//60} 小时 {minutes%60} 分钟")
    return lines


def snapshot(root, pid=None, pose_device="cpu"):
    manifest = root / "manifests/safer_pilot.json"
    plan = json.loads(manifest.read_text(encoding="utf-8"))["videos"]
    folder = pose_root(root,pose_device) / checksum(manifest)[:16]
    for entry in sorted(folder.glob("tmp*/progress.json"),key=lambda p:p.stat().st_mtime,reverse=True):
        progress=json.loads(entry.read_text(encoding="utf-8"))
        if pid is None or pid==progress["pid"]:
            return progress_lines(progress),False
    frames = list(folder.glob("tmp*/frame.png"))
    output = folder / "windows.json"
    if not frames and output.exists() and all((folder / f"{s}.npz").exists()
                                               for s in ("train", "validation")):
        splits = json.loads(output.read_text(encoding="utf-8"))["splits"]
        return [f"已生成全部窗口文件，训练 {splits['train']['samples']} 个，"
                f"验证 {splits['validation']['samples']} 个。", str(folder)], True
    if not frames:
        return ["暂无临时帧。可能正在初始化、保存结果或任务已停止。"], False
    timestamp = max(f.stat().st_mtime for f in frames)
    age = max(0, int(time.time() - timestamp))
    lines = [f"最近一次骨架输入帧更新  {datetime.fromtimestamp(timestamp):%H:%M:%S}（{age} 秒前）"]
    if age > 60:
        lines.append("超过一分钟未写入新帧，请检查后台日志。没有检测到人时也可能暂停写帧。")
    try:
        active = []
        for index, row in enumerate(plan, 1):
            path = safe_child(root / "datasets/SAFER_Activities", row["video"])
            readers = other_readers(path)
            if readers and (pid is None or pid in readers):
                active.append((index, path.name))
        if len(active) == 1 and len(frames) == 1 and age <= 60:
            index, name = active[0]
            lines.extend([f"当前视频（推测）  第 {index} / {len(plan)} 段   {name}",
                          f"按顺序估计已处理  {index-1} / {len(plan)} 段（按段数，非耗时比例）"])
        else:
            lines.append("无法确认当前视频，可能在切换片段或有多个文件打开。")
    except OSError as exc:
        lines.append(f"暂时无法读取视频序号  {exc}")
    return lines, False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=BASE)
    parser.add_argument("--pid", type=int, help="Only consider files open by this extractor")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--pose-device",choices=("cpu","cuda"),default="cpu")
    args = parser.parse_args()
    while True:
        start = time.monotonic()
        try:
            lines, done = snapshot(args.root.resolve(), args.pid, args.pose_device)
        except (OSError, ValueError, KeyError) as exc:
            lines, done = [f"暂时无法读取进度  {exc}"], False
        if not args.once and os.name == "nt" and os.isatty(1):
            os.system("cls")
        print(f"SAFER 骨架提取    {datetime.now():%H:%M:%S}", *lines, sep="\n", flush=True)
        if args.once or done:
            return
        print("每 5 秒刷新。按 Ctrl+C 退出查看，不会停止提取。", flush=True)
        time.sleep(max(1, 5 - (time.monotonic() - start)))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
