"""Build a local, server-free event index from the exported Semantic2D MP4 timelines."""
import argparse
import csv
import json
from pathlib import Path

from extract_semantic2d import BASE, checksum, read


def events(folder):
    with (folder/"review.csv").open(encoding="utf8") as fp:
        rows = list(csv.DictReader(fp))
    items = []
    seen = set()
    for row in rows:
        if row["focus_decision"] not in ("alternative", "filtered"):
            continue
        index, tid = int(row["rgb_index"]), int(row["focus_id"])
        if (index,tid) in seen or row["target_id"] != row["focus_id"]:
            raise ValueError("Repeated event or wrong focus")
        seen.add((index,tid))
        items.append(dict(frame=index, tid=tid, kind=row["focus_decision"],
                          review=int(row["pts_us"])/1e6, full=int(row["source_us"])/1e6,
                          joints=[int(row[f"joints_{g}"]) for g in "ABC"]))
    return sorted(items,key=lambda r:(r["frame"],r["tid"]))


PAGE = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Semantic2D · 同帧骨架复核</title>
<style>
*{box-sizing:border-box}body{background:#0f161e;color:#edf4fc;font:15px "Microsoft YaHei",sans-serif;margin:0}
main{max-width:1750px;margin:auto;padding:24px}header,nav,.filters{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
header{justify-content:space-between;margin-bottom:20px}h1{font-size:23px;margin:0}b{color:#70e1c9}
button,input,select{background:#202f40;border:1px solid #34495e;color:inherit;padding:10px 12px;border-radius:7px;font:inherit}
button{cursor:pointer}button:hover,button:focus-visible{border-color:#70e1c9}button.active{background:#70e1c9;color:#12212a}
.grid{display:grid;grid-template-columns:minmax(0,1fr) 321px;gap:18px}
video{width:100%;aspect-ratio:16/9;background:#0b1016;border-radius:9px;display:block}
aside{background:#172331;border-radius:9px;padding:15px;display:flex;flex-direction:column;gap:12px;min-height:0}
aside strong{font-size:17px}select{flex:1}input{width:100px}
#list{flex:1;overflow:auto;max-height:65vh;min-height:240px}
#list button{display:block;width:100%;text-align:left;margin:0 0 6px;font-size:14px}
#list button.selected{border-color:#f4b755;background:#3b3540}
em{font-style:normal;float:right;color:#ffcf79}small,p{color:#aec1d4;line-height:1.8}
#status{min-height:25px;color:#ffcf79;font-weight:bold}p{margin:10px 0}a{color:#70e1c9}
@media(max-width:950px){.grid{grid-template-columns:1fr}#list{max-height:320px}main{padding:12px}}
</style>
<main>
<header><h1><b>Semantic2D</b>　同帧骨架复核</h1><nav>
<button data-mode="highlights">示例短片</button><button data-mode="review">全部差异慢放</button>
<button data-mode="full">原速全片</button></nav></header>
<div class="grid"><section>
<video controls playsinline preload="metadata" src="highlights.mp4"></video>
<p id="status" aria-live="polite">示例短片 · 小目标恢复、拒绝补检、候选改选</p>
<p>A　原始全帧　　B　局部裁剪补检　　C　补检加空间约束</p>
<small>上排为同一张原图。下排放大同一个 ID。绿色表示全帧骨架，黄色表示裁剪补回，粉色表示不足 6 个有效关节。<br>
点击右侧记录时，播放器会暂停在对应画面。切换到原速全片可查看该帧前后的连续运动，全片特写可能跟随另一人。</small>
<p><a href="highlights.mp4">短片</a>　<a href="review.mp4">慢放</a>　<a href="full.mp4">全片</a>　<a href="review.csv">复核时间索引</a></p>
</section>
<aside><strong>按轨迹复核 B 与 C 的差异</strong>
<div class="filters"><select aria-label="类型"><option value="">全部类型</option>
<option value="alternative">改选候选</option><option value="filtered">拒绝补检</option></select>
<input aria-label="轨迹编号" type="search" placeholder="轨迹 ID"></div>
<small id="count"></small><div id="list"></div>
<small>记录数按帧和 ID 统计。同一原始时刻可出现多个 ID。差异本身不能判定哪组正确。</small></aside>
</div></main>
<script>
const events=EVENT_DATA;
const el=q=>document.querySelector(q), video=el('video'), list=el('#list'), nav=[...document.querySelectorAll('nav button')];
let current='highlights', selected=null;
const names={highlights:'示例短片',review:'全部差异慢放',full:'原速全片'};
function show(mode,entry){
  video.pause();
  if(current!==mode){video.src=mode+'.mp4';current=mode}
  nav.forEach(b=>b.classList.toggle('active',b.dataset.mode===current));
  selected=entry;
  video.currentTime=entry?entry[mode]+0.01:0;
  el('#status').textContent=entry?'RGB '+entry.frame+'　ID '+entry.tid+'　有效关节 A / B / C　'+entry.joints.join(' / '):names[mode];
  for(const b of list.children)b.classList.toggle('selected',events[Number(b.dataset.idx)]===selected);
}
nav.forEach(b=>b.onclick=()=>show(b.dataset.mode,b.dataset.mode==='highlights'?null:selected));
nav[0].classList.add('active');
function refresh(){
  const filter=el('select').value, id=el('input').value.trim();
  list.replaceChildren();
  events.forEach((e,i)=>{
    if((filter&&filter!==e.kind)||(id&&String(e.tid)!==id))return;
    const b=document.createElement('button'), tag=document.createElement('em');
    tag.textContent=e.kind==='alternative'?'改选':'拒绝';
    b.dataset.idx=i;b.append(tag,'帧 '+e.frame+'　ID '+e.tid);
    b.classList.toggle('selected',selected===e);
    b.onclick=()=>show('review',e);list.append(b)
  });
  el('#count').textContent='显示 '+list.childElementCount+' / '+events.length+' 条差异';
}
el('select').onchange=refresh;el('input').oninput=refresh;refresh();
</script></html>"""


def build(folder):
    rows = events(folder)
    review = read(folder/"review.json")
    for kind in ("review","highlights","full"):
        meta = read(folder/f"{kind}.json")
        if meta["input"] != review["input"]:
            raise ValueError("Mismatched sources")
        for name,h in meta["outputs"].items():
            if checksum(folder/name) != h:
                raise ValueError("Unexpected output: "+name)
    if len(rows) != sum(review["focus_changes"].values()):
        raise ValueError("Missing events")
    page = folder / "index.html"
    page.write_text(PAGE.replace("EVENT_DATA",json.dumps(rows,separators=(",",":"))), encoding="utf8")
    print(page, len(rows), "events")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=BASE/"results/semantic2d_abc_videos")
    build(parser.parse_args().output)
