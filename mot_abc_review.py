"""Build a standalone, offline results browser with per-frame disagreement bookmarks."""
import argparse
import csv
import json
from pathlib import Path

from extract_mot import SEQUENCES
from real_data import BASE


def build(out):
    clips=[]
    for name in SEQUENCES:
        stem=name+"_ABC"
        if not (out/(stem+".json")).is_file():
            continue
        meta=json.loads((out/(stem+".json")).read_text(encoding="utf8"))
        with (out/(stem+".csv")).open(encoding="utf8",newline="") as fp:
            rows=list(csv.DictReader(fp))
        events=[dict(index=int(r["index_0"]),id=int(r["focus_id"]),state=r["focus_decision"],
                     joints=[int(r["joints_"+g]) for g in "ABC"])
                for r in rows if r["focus_decision"] in ("alternative","filtered")]
        if len(rows)!=meta["input"]["frames"] or len(events)!=meta["bc_focus_frames"]:
            raise ValueError("Review index mismatch")
        clips.append(dict(name=name,frames=len(rows),fps=meta["input"]["fps"],
                          events=events,all_changes=[int(r["index_0"]) for r in rows if r["different_BC_ids"]],
                          thumbnail=meta["preview_frame_1"]-1))
    if not clips:
        raise SystemExit("Render the videos first.")
    doc=PAGE.replace("__CLIPS__",json.dumps(clips,ensure_ascii=False))
    (out/"index.html").write_text(doc,encoding="utf8")
    print(out/"index.html", len(clips),"videos", sum(len(c["events"]) for c in clips),"focus events")


PAGE="""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>MOT 骨架恢复对比</title>
<style>
*{box-sizing:border-box}body{background:#0f141b;color:#f2f7fc;font:15px/1.5 "Segoe UI","Microsoft YaHei",sans-serif;margin:0 auto;max-width:1800px;padding:20px 3vw}
header,nav,footer,.tools{display:flex;align-items:center;gap:10px;flex-wrap:wrap}header{justify-content:space-between}
h1{font-size:clamp(20px,2.2vw,32px);margin:0}small{display:block;font:bold 13px Consolas;color:#65ebbf;letter-spacing:.12em;margin-bottom:3px}
button,select{border:1px solid #364a5f;background:#182532;color:inherit;font:inherit;cursor:pointer;padding:7px 13px;border-radius:7px}
button:hover,select:hover{border-color:#72ebc3}button[aria-pressed=true]{background:#71efc3;color:#10221f;border-color:transparent;font-weight:700}
video{background:black;display:block;width:100%;aspect-ratio:16/9;max-height:70vh;margin:18px auto 14px}output{color:#70efc3;font:16px Consolas,monospace}
.tools{margin-bottom:12px}p,footer{color:#afc2d4;font-size:14px}p{margin:10px 0}a{color:#71efc3;text-decoration:none}a:hover{text-decoration:underline}
footer{border-top:1px solid #334254;padding-top:12px}footer span{margin-right:auto}select{max-width:100%}
</style></head><body>
<header><div><small>RF-DETR NANO  /  BYTETRACK  /  RTMO-S</small><h1>骨架恢复同帧对比</h1></div><nav></nav></header>
<video id="movie" controls playsinline preload="metadata"></video>
<div class="tools"><button id="prev">上一帧</button><button id="next">下一帧</button>
<button id="back">上个差异帧</button><button id="jump">下个差异帧</button><button id="example">示例帧</button>
<select id="events" aria-label="下排特写差异帧"></select>
<select id="rate" aria-label="播放速度"><option value="1">1×</option><option value="0.5">0.5×</option><option value="0.25">0.25×</option></select>
<output id="current"></output></div>
<p>A 为全图骨架，B 加入局部裁剪补检，C 再检查邻近人物框和重复骨架。上排为全景，下排放大同一轨迹。绿色表示全图骨架，黄色表示恢复，粉色表示有效关节少于 6 个。</p>
<p>差异帧按钮查找全景中任一 B、C 输出不同的帧。下拉菜单只列出放大轨迹的差异。方向键可逐帧查看，空格切换播放。覆盖率反映有效骨架的比例，不能用于判断身份归属是否正确。</p>
<footer><span id="note"></span><a id="direct">打开 MP4</a><a id="still">查看 PNG</a><a id="table">逐帧记录 CSV</a></footer>
<script>
const clips=__CLIPS__, $=s=>document.getElementById(s), v=$('movie'), menu=$('events');
let c, index=0;
const number=()=>Math.max(0,Math.min(c.frames-1,Math.floor(v.currentTime*c.fps+0.0001)));
function refresh(){index=number();$('current').textContent=(index+1)+' / '+c.frames}
function seek(i){v.pause();index=Math.max(0,Math.min(c.frames-1,i));v.currentTime=(index+0.3)/c.fps;refresh()}
function change(dir){
 const a=c.all_changes;
 if(!a.length)return;
 const i=dir>0?a.find(f=>f>index):[...a].reverse().find(f=>f<index);
 seek(i===undefined?(dir>0?a[0]:a[a.length-1]):i)
}
function selectClip(x){
 c=x;index=0;const stem=c.name+'_ABC';v.pause();v.poster=stem+'.png';v.src=stem+'.mp4';
 v.playbackRate=Number($('rate').value);$('direct').href=v.src;$('still').href=stem+'.png';$('table').href=stem+'.csv';
 menu.replaceChildren(new Option('跳到特写差异帧',''));
 for(const e of c.events)menu.add(new Option('第 '+(e.index+1)+' 帧 · ID '+e.id+' · '+(e.state==='filtered'?'舍弃':'换选')+' · '+e.joints.join(' / '),e.index));
 $('note').textContent=c.frames+' 帧 · '+c.fps+' FPS · 全景差异 '+c.all_changes.length+' 帧 · 特写差异 '+c.events.length+' 帧';
 document.querySelectorAll('nav button').forEach(b=>b.setAttribute('aria-pressed',String(b.textContent===c.name)));refresh()
}
for(const x of clips){const b=document.createElement('button');b.textContent=x.name;b.onclick=()=>selectClip(x);document.querySelector('nav').append(b)}
$('prev').onclick=()=>seek(index-1);$('next').onclick=()=>seek(index+1);
$('jump').onclick=()=>change(1);$('back').onclick=()=>change(-1);
$('example').onclick=()=>seek(c.thumbnail);
menu.onchange=()=>{if(menu.value!=='')seek(Number(menu.value));menu.selectedIndex=0};
$('rate').onchange=()=>v.playbackRate=Number($('rate').value);
v.onloadedmetadata=()=>{v.playbackRate=Number($('rate').value);refresh()};
v.ontimeupdate=refresh;v.onseeked=refresh;
document.addEventListener('keydown',e=>{
 if(e.target.tagName==='SELECT'||e.target.tagName==='VIDEO')return;
 if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();seek(index+(e.key==='ArrowLeft'?-1:1))}
 if(e.code==='Space'&&e.target.tagName!=='BUTTON'){e.preventDefault();v.paused?v.play():v.pause()}
});
selectClip(clips[0])
</script></body></html>"""


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=BASE/"results/mot_abc_videos")
    build(parser.parse_args().output)
