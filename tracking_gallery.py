"""Static local-only index. No remote assets, collection or playback dependencies."""
import json
from pathlib import Path


def gallery(out):
    cards = []
    names = ["MOT17-02", "MOT17-11", "MOT20-01"]
    names += [f"SAFER_{item}_{n:02}" for item in ("Walking","Standing","Sitting","Transition")
              for n in range(1,4)]
    for name in names:
        if not all((out/(name+ext)).is_file() for ext in (".mp4",".json",".png")):
            continue
        data = json.loads((out/(name+".json")).read_text(encoding="utf8"))
        frames, fps = data["input"]["frames"], data["input"]["fps"]
        group = name.split("_")[1] if "_" in name else "MOT"
        label = {"Walking":"行走", "Standing":"站立", "Sitting":"坐姿", "Transition":"动作转换"}.get(group)
        title = (label+" "+name[-2:]) if label else name
        desc = "SAFER" if label else {"MOT17-02":"广场","MOT17-11":"商场","MOT20-01":"车站"}[name]
        cards.append(f'''<article data-group="{group}">
<video playsinline controls preload="none" poster="{name}.png" src="{name}.mp4" aria-label="{title}"></video>
<div><strong>{title}</strong><span>{desc}</span></div>
<footer>{frames} 帧 · {fps} FPS · {frames/fps:.2f} 秒
<a href="{name}.mp4">视频</a><a href="{name}.png">关键帧</a></footer></article>''')
    if not cards:
        raise ValueError("No finished videos yet")
    html = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>骨架跟踪视频集</title>
<style>
*{box-sizing:border-box}body{background:#0e151c;color:#eff5f8;max-width:1520px;margin:auto;padding:3vw 4vw;font:16px/1.6 "Segoe UI","Microsoft YaHei",sans-serif}
header{color:#69edbb;font:bold 14px Consolas,monospace;letter-spacing:.14em}h1{margin:12px 0 4px;font-size:clamp(26px,3vw,42px)}
p,footer,span{color:#b0c0cf}p{margin:0 0 24px}nav{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:24px}
button{border:1px solid #334556;border-radius:22px;background:transparent;color:#dae5ef;padding:8px 17px;cursor:pointer;font-size:15px}
button[aria-pressed=true]{background:#71efc3;color:#0b221b}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(375px,100%),1fr));gap:22px}
article{background:#17232f;border-radius:10px;overflow:hidden;border:1px solid #263746}video{display:block;background:black;width:100%;aspect-ratio:16/9}
div,footer{display:flex;align-items:center;padding:12px 16px 0;gap:14px}span{margin-left:auto;font-size:14px}
footer{font-size:14px;padding:3px 16px 16px}a{color:#71efc3;text-decoration:none}a:first-child{margin-left:auto}a:hover{text-decoration:underline}
small{display:block;color:#9ab0c2;margin-top:26px}</style>
<header>TRACK + POSE &nbsp; / &nbsp; COCO-17</header>
<h1>人体跟踪与骨架可视化</h1>
<p>MOT 展示多人跟踪。SAFER 的 Ground Truth 来自动作标注。绿点表示关节分数至少 0.50，黄点表示 0.30 至 0.50 之间，粉色 ID 标记表示有效关节不足 6 个。</p>
<nav><button aria-pressed="true" data-filter="all">全部</button>
<button data-filter="MOT">MOT17 / MOT20</button><button data-filter="Walking">行走</button>
<button data-filter="Standing">站立</button><button data-filter="Sitting">坐姿</button>
<button data-filter="Transition">动作转换</button></nav>
<main>'''+"".join(cards)+'''</main>
<small>开发集可视化 · 轨迹 ID 只在各片段内有效。示例经过筛选，不能用于估计全数据集准确率。</small>
<script>
const videos=[...document.querySelectorAll('video')];
videos.forEach(v=>v.onplay=()=>videos.forEach(x=>{if(x!==v)x.pause()}));
document.querySelectorAll('button').forEach(b=>b.onclick=()=>{
 document.querySelectorAll('button').forEach(x=>x.setAttribute('aria-pressed',String(b===x)));
 document.querySelectorAll('article').forEach(c=>{
  c.hidden=b.dataset.filter!=='all' && c.dataset.group!==b.dataset.filter;
  if(c.hidden)c.querySelector('video').pause()
 })
});
</script></html>'''
    path=Path(out)/"index.html"
    path.write_text(html,encoding="utf8")
    print("Local gallery",path,len(cards),"clips")
