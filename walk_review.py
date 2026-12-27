"""Local-only contact sheets and full-frame stepping for reviewed development windows."""
import base64
import json
import cv2
import numpy as np


def paint(im, target, mark):
    v=im.copy()
    x,y,X,Y=np.rint(target["box"]).astype(int)
    cv2.rectangle(v,(x,y),(X,Y),(245,220,0),1)
    pts=np.rint(target["keypoints"]).astype(int)
    for k in (11,12,13,14):
        if target["mask"][k] and target["mask"][k+2]:
            cv2.line(v,tuple(pts[k]),tuple(pts[k+2]),(75,255,120),1,cv2.LINE_AA)
    if mark is not None:
        pixels,uv=mark
        for q in pixels:
            cv2.circle(v,tuple(np.rint(q).astype(int)),1,(0,220,255),-1)
        cv2.circle(v,tuple(np.rint(uv).astype(int)),3,(0,0,255),1)
    return v


def render(out,name,ids,images,boxes,people,tid,marks):
    data,tiles=[],[]
    for i,(f,im,b,pp,mark) in enumerate(zip(ids,images,boxes,people,marks,strict=True)):
        p,=[p for p in pp if p["track_id"]==tid]
        v=paint(im,p,mark)
        def encode(img):
            ok,buf=cv2.imencode(".jpg",img,[cv2.IMWRITE_JPEG_QUALITY,94])
            if not ok:
                raise ValueError("Encoding")
            return base64.b64encode(buf).decode("ascii")
        data.append([int(f),encode(im),encode(v)])
        x,y,X,Y=np.rint(b).astype(int)
        h=int(1.19*(Y-y))
        canvas=cv2.copyMakeBorder(v,250,250,250,250,0)
        crop=cv2.getRectSubPix(canvas,(int(.95*h),h),((x+X)*.5+250,(y+Y)*.5+250))
        tile=cv2.resize(crop,(171,180))
        cv2.putText(tile,str(f),(4,16),0,.48,(0,245,255),1,16)
        tiles.append(tile)
    while len(tiles)%5:
        tiles.append(np.zeros_like(tiles[0]))
    sheet=np.vstack([np.hstack(tiles[j:j+5]) for j in range(0,len(tiles),5)])
    if not cv2.imwrite(str(out/(name+".jpg")),sheet):
        raise ValueError("Missing sheet")
    return dict(name=name,frames=data)


def page(out,cards):
    html="""<!doctype html><html lang="zh"><meta charset="utf-8"><title>行走窗口复核</title>
<style>body{background:#101c28;color:#e8f2f6;font:16px system-ui;max-width:1024px;margin:2em auto}
button,select{font:inherit;color:white;background:#234662;padding:8px;border:0;border-radius:6px}
img,input[type=range]{width:100%}p{color:#aed4da}b{padding:1em}</style>
<h2>Semantic2D · 10 个行走误判窗口</h2>
<p>列表依次标明场景、轨迹 ID 和起始帧。青框表示目标，绿线表示腿，黄点表示 L8 点簇，红圈表示选中光束。红圈不代表已确认人体归属。</p>
<select id="sel"></select> <button id="prev">上一帧</button> <button id="play">播放</button>
<button id="next">下一帧</button> <label><input type="checkbox" id="overlay" checked>显示标记</label>
<b id="count"></b><p></p><img id="photo" alt="所选原生帧"><input type="range" id="seek" min="0" value="0">
<p>可用左右键逐帧查看，播放速度为每秒 6 张原始采样图。此页仅供复核，不会更改标注。</p>
<script>const cards=DATA, el=id=>document.getElementById(id), s=el("sel"),p=el("seek");
cards.forEach((c,i)=>s.add(new Option(c.name,i)));let timer=null;
function draw(step=0){let a=cards[+s.value].frames;p.max=a.length-1;
p.value=(+p.value+step+a.length)%a.length;let r=a[+p.value];
el("photo").src="data:image/jpeg;base64,"+r[el("overlay").checked?2:1];
el("count").textContent="帧 "+r[0]+" · "+(+p.value+1)+"/"+a.length}
s.onchange=()=>{p.value=0;draw()};p.oninput=el("overlay").onchange=()=>draw();
el("prev").onclick=()=>draw(-1);el("next").onclick=()=>draw(1);
el("play").onclick=()=>{if(timer){clearInterval(timer);timer=null}else timer=setInterval(()=>draw(1),167);
el("play").textContent=timer?"暂停":"播放"};
document.onkeydown=e=>{if(["ArrowLeft","ArrowRight"].includes(e.key)){e.preventDefault();draw(e.key==="ArrowLeft"?-1:1)}};
draw()</script></html>"""
    (out/"index.html").write_text(html.replace("DATA",json.dumps(cards,separators=(",",":"))),encoding="utf8")
