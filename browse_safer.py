"""Browse normalized RTMO training/validation windows offline. No model or video required."""
import argparse
import json
from time import monotonic
from pathlib import Path
import tkinter as tk
from tkinter import ttk

import numpy as np

from real_data import BASE, CLASSES, checksum, pose_root

EDGES = [(0,1),(0,2),(1,3),(2,4),(0,5),(0,6),(5,6),(5,7),(7,9),(6,8),
         (8,10),(5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16)]
NAMES = "鼻 左眼 右眼 左耳 右耳 左肩 右肩 左肘 右肘 左腕 右腕 左髋 右髋 左膝 右膝 左踝 右踝".split()
LABELS = ["行走 Walking", "站立 Standing", "坐姿 Sitting"]


def load_windows(base, device):
    digest = checksum(base / "manifests/safer_pilot.json")
    folder = pose_root(base,device) / digest[:16]
    report = json.loads((folder / "windows.json").read_text(encoding="utf8"))
    if (report["pilot_sha256"] != digest or tuple(report["classes"]) != CLASSES
            or report.get("pose_device","cpu") != device or report["test_used"]):
        raise ValueError("Unexpected SAFER development manifest")
    data = []
    for split in ("train","validation"):
        path = folder / f"{split}.npz"
        if checksum(path) != report["splits"][split]["sha256"]:
            raise ValueError(f"Checksum mismatch: {split}")
        with np.load(path, allow_pickle=False) as arrays:
            x,y = arrays["X"], arrays["y"]
            if x.shape != (len(y),32,17,4) or not np.isin(y,[0,1,2]).all():
                raise ValueError("Unexpected window format")
            data.append((x,y))
    return data


class Browser:
    def __init__(self, root, data):
        self.root, self.data, self.timer = root, data, None
        root.title("SAFER-Activities   ·   RTMO 骨架浏览")
        root.geometry("850x680")
        root.minsize(710,540)
        top = ttk.Frame(root,padding=12)
        top.pack(fill="x")
        self.split = ttk.Combobox(top,values=["训练集","验证集"],width=9,state="readonly")
        self.action = ttk.Combobox(top,values=["全部动作"]+LABELS,width=16,state="readonly")
        for cb in (self.split,self.action):
            cb.current(0)
            cb.pack(side="left",padx=4)
            cb.bind("<<ComboboxSelected>>",self.filter)
        ttk.Button(top,text="上一个",command=lambda:self.step(-1)).pack(side="left",padx=4)
        ttk.Button(top,text="下一个",command=lambda:self.step(1)).pack(side="left",padx=4)
        ttk.Label(top,text="样本索引").pack(side="left",padx=5)
        self.index = tk.StringVar()
        field = ttk.Entry(top,width=7,textvariable=self.index)
        field.pack(side="left")
        field.bind("<Return>",self.jump)
        ttk.Button(top,text="跳转",command=self.jump).pack(side="left",padx=4)
        self.detail = ttk.Label(root,anchor="center")
        self.detail.pack(fill="x",pady=(0,8))
        self.canvas = tk.Canvas(root,bg="#102033",highlightthickness=0)
        self.canvas.pack(fill="both",expand=True,padx=14)
        self.canvas.bind("<Configure>",self.paint)
        self.info = ttk.Label(root,anchor="center",wraplength=680)
        self.info.pack(fill="x",pady=5)
        row = ttk.Frame(root,padding=10)
        row.pack(fill="x")
        self.button = ttk.Button(row,text="播放",command=self.toggle)
        self.button.pack(side="left")
        self.frame = tk.IntVar(value=1)
        slider = tk.Scale(row,from_=1,to=32,orient="horizontal",variable=self.frame,
                          showvalue=False,command=self.paint)
        slider.pack(side="left",fill="x",expand=True,padx=10)
        slider.bind("<ButtonPress-1>",lambda e:self.stop())
        ttk.Label(row,text="25 FPS  ·  32 帧").pack(side="left")
        self.filter()

    def filter(self,*_):
        self.x,self.y = self.data[self.split.current()]
        label = self.action.current()-1
        self.indices = np.arange(len(self.y)) if label<0 else np.flatnonzero(self.y==label)
        self.position = 0
        self.step(0)

    def jump(self,*_):
        try:
            idx = int(self.index.get())
            if not 0<=idx<len(self.y):
                raise ValueError
        except ValueError:
            self.detail.config(text=f"请输入 0 至 {len(self.y)-1} 的样本索引")
            return
        self.action.current(0)
        self.indices = np.arange(len(self.y))
        self.position = idx
        self.step(0)

    def step(self,delta):
        self.stop()
        self.position = (self.position+delta)%len(self.indices)
        idx = self.indices[self.position]
        self.index.set(str(idx))
        self.clip = self.x[idx]
        coords = self.clip[self.clip[...,3]>.5,:2]
        self.span = max(1.08,2.2*float(np.abs(coords).max()))
        self.detail.config(text=f"{LABELS[self.y[idx]]}    ·    筛选结果 {self.position+1} / {len(self.indices)}    ·    人体框归一化坐标")
        self.frame.set(1)
        self.paint()

    def paint(self,*_):
        c = self.canvas
        w,h = c.winfo_width(),c.winfo_height()
        c.delete("all")
        f = self.clip[self.frame.get()-1]
        points = f[:,:2]*min(w,h)/self.span + [w/2,h/2]
        visible = f[:,3]>.5
        for a,b in EDGES:
            if visible[a] and visible[b]:
                c.create_line(*points[a],*points[b],fill="#8aaccb",width=3)
        for j,(x,y) in enumerate(points):
            if visible[j]:
                color = "#f8fafc" if not j else ("#52dfbe" if j%2 else "#ffb76a")
                c.create_oval(x-4,y-4,x+4,y+4,fill=color,outline="#102033")
        c.create_text(18,18,anchor="nw",text=f"帧  {self.frame.get():02d} / 32     有效关节  {visible.sum()} / 17",fill="#f8fafc")
        for j,(caption,color) in enumerate([("人体左侧","#52dfbe"),("人体右侧","#ffb76a")]):
            c.create_text(18,h-24-22*j,anchor="w",text=caption,fill=color)
        missing = "、".join(n for n,v in zip(NAMES,visible) if not v)
        self.info.config(text="缺失关节  "+missing if missing else "17 个关节均有效")

    def stop(self):
        if self.timer is not None:
            self.root.after_cancel(self.timer)
        self.timer = None
        self.button.config(text="播放")

    def tick(self):
        self.timer = None
        self.frame.set(min(32,self.frame.get()+1))
        self.paint()
        if self.frame.get()==32:
            self.stop()
        else:
            self.deadline += .04
            self.timer = self.root.after(max(1,round((self.deadline-monotonic())*1000)),self.tick)

    def toggle(self):
        if self.timer is not None:
            return self.stop()
        if self.frame.get()==32:
            self.frame.set(1)
            self.paint()
        self.button.config(text="暂停")
        self.deadline = monotonic()+.04
        self.timer = self.root.after(40,self.tick)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=BASE)
    parser.add_argument("--pose-device",choices=("cpu","cuda"),default="cuda")
    args=parser.parse_args()
    windows=load_windows(args.root.resolve(),args.pose_device)
    root=tk.Tk()
    Browser(root,windows)
    root.mainloop()
