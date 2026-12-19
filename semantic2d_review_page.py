"""Generate a local blind annotation page for these 48 cards, without showing predictions."""
from real_data import checksum
from safer_quality import read, require
from semantic2d_blind import ROOT
import json


def build(second=False):
    cards = ROOT/"blind/cards.json"
    data = read(cards)["cases"]
    clean = []
    for row in data:
        name = f"{row['id']:02d}.jpg"
        require(checksum(cards.parent/name)==row["sha256"],"Changed image")
        clean.append(dict(id=row["id"],file=name,keys=list(row["beams"])))
    path = cards.parent/("review_second.html" if second else "review.html")
    content = PAGE.replace("__CARDS__",json.dumps(clean)).replace("__HASH__",checksum(cards))
    if second:
        content = (content.replace('key="semantic2d_"', 'key="semantic2d_second_"')
                   .replace('semantic2d_human.csv', 'semantic2d_human_second.csv')
                   .replace("人物与雷达盲标", "第二位标注者独立盲标"))
    path.write_text(content, encoding="utf8")
    print(path)


PAGE = r"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Semantic2D · 人物与雷达盲标</title>
<style>
body{max-width:990px;margin:24px auto;padding:0 16px;font:16px/1.65 "Microsoft YaHei",sans-serif;background:#f4f7fb;color:#183349}
h1{font-size:25px;margin:0} header,nav,.row{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px}
#img{width:100%;border-radius:10px;display:block;margin:12px 0}small{color:#40647b} button{padding:9px 15px;border:1px solid #b3c7d7;border-radius:6px;background:white;color:inherit;cursor:pointer;font:inherit}
#opts{justify-content:flex-start;margin:14px 0}button.on,#save{background:#0b635c;color:white}
#jump{display:grid;grid-template-columns:repeat(12,1fr);gap:4px;margin:14px 0}
#jump button{font-size:14px;padding:4px}button.current{outline:3px solid #cc6507}
button:disabled{opacity:.4}p{margin:8px 0}details{margin-top:1em}
</style>
<header><h1>Semantic2D · 人物与雷达盲标</h1><b id="progress"></b></header>
<p><strong>每张图都按从左到右的顺序重新编号。</strong> 字母只表示这张图里的点簇位置，同一字母在不同图中可能对应人、物体或背景。</p>
<p>找到左图青框中的人。在右图中选择能够确认属于这位人物的所有彩色点簇。左右腿可多选。白点为其他回波。青色短线指示目标框的水平中心。</p>
<small>请只根据画面和距离判读。没有合适的彩色点簇选 N，无法确定选 U。未查看的卡片请留空。</small>
<img id="img" alt="当前盲标卡片">
<div id="opts" class="row"></div>
<nav><div><button id="back">上一张</button> <button id="next">下一张</button> <button id="clear">清除此张</button></div>
<button id="save">导出已标 CSV</button></nav>
<div id="jump"></div>
<small id="state">全部数据保留在本机。建议每完成一组就导出一次。导出的文件只包含已判读的卡片。</small>
<details><summary>评分与复核说明</summary>
<p>只有亲自判读的记录才可作为人工参考。N 表示展示的候选里没有可用点簇，不代表人物不存在。U 不参与精确率和召回率统计。多选表示任一选中点簇均可对应目标，请勿把不确定的备选项全部勾选。</p>
<p>在 PyCharm 中运行 run_semantic2d_lidar.py 并通过 --human 指定导出的 CSV 文件路径，可单独计算人工评分。</p></details>
<script>
const cards=__CARDS__, hash="__HASH__", key="semantic2d_"+hash, el=id=>document.getElementById(id)
let labels={}, pos=0
try{labels=JSON.parse(localStorage.getItem(key)||"{}")}catch{}
function button(text,style,fn){const b=document.createElement('button');b.textContent=text;b.className=style;b.onclick=fn;return b}
function render(){
 const c=cards[pos], value=labels[c.id]||""
 el("img").src=c.file
 el("progress").textContent="第 "+c.id+" 张 · 已标 "+Object.keys(labels).length+" / "+cards.length
 el("opts").replaceChildren()
 for(const k of [...c.keys,"N","U"]){
  el("opts").append(button(k=="N"?"N 无合适簇":k=="U"?"U 无法确定":k,value.includes(k)?"on":"",()=>{
   const v=(k=="N"||k=="U")?k:c.keys.filter(a=>a==k?!value.includes(a):value.includes(a)).join("")
   if(v)labels[c.id]=v;else delete labels[c.id];render()
  }))
 }
 el("jump").replaceChildren()
 cards.forEach((a,i)=>el("jump").append(button(a.id,(labels[a.id]?"on ":"")+(i===pos?"current":""),()=>{pos=i;render()})))
 el("back").disabled=pos===0;el("next").disabled=pos===cards.length-1
 el("save").disabled=!Object.keys(labels).length
 try{localStorage.setItem(key,JSON.stringify(labels))}catch{el("state").textContent="本机缓存不可用，关闭前请导出 CSV。"}
}
el("clear").onclick=()=>{delete labels[cards[pos].id];render()}
el("back").onclick=()=>{pos--;render()};el("next").onclick=()=>{pos++;render()}
el("save").onclick=()=>{
 const lines=["id,label,source,manifest",...cards.filter(c=>labels[c.id]).map(c=>[c.id,labels[c.id],"human",hash].join(","))]
 const a=document.createElement("a");a.href=URL.createObjectURL(new Blob(["\ufeff"+lines.join("\r\n")+"\r\n"],{type:"text/csv;charset=utf-8"}))
 a.download="semantic2d_human.csv";a.click();setTimeout(()=>URL.revokeObjectURL(a.href),5000)
}
render()
</script></html>"""


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--second", action="store_true", help="Separate page and storage for independent review")
    build(parser.parse_args().second)
