"""Build a private, self-contained comparison viewer from verified outputs."""
import json
from pathlib import Path
import sys
import numpy as np
from pool_continuous import read_audit,t,ARMS


def build(root,folders):
    proof=t.read(root/"verification.json")
    t.require([t.checksum(f/"verification.json") for f in folders]==proof["audit"],"Wrong inputs")
    data=[]
    for folder in folders:
        d=read_audit(folder)
        def encode(a):
            return "".join("-" if x<0 else str(int(x)) for x in a)
        data.append(dict(y=encode(d["y"]),seeds=d["proof"]["seeds"],
            pred=[[encode(a) for a in pred] for pred in d["pred"]],
            reason=encode(np.where(d["pred"][0,0]>=0,-1,np.where(d["count"]>1,1,np.where(d["count"]==0,0,2)))),
            rises=sorted(set(int(r["start"]) for r in d["events"] if r["old"]=="2" and r["target"]=="1"))))
    html=PAGE.replace("__DATA__",json.dumps(data)).replace("__ARMS__",json.dumps(ARMS))
    target=root/"timeline.html"
    target.write_text(html,encoding="utf8")
    print(target)


PAGE="""<!DOCTYPE html><html lang="zh"><meta charset="UTF-8"><title>连续动作回放</title>
<style>body{max-width:1160px;margin:5vh auto;padding:20px;font:16px system-ui;color:#163443;background:#f7fafb}
h1{font-size:26px}select,button{font:inherit;padding:6px;margin:6px;border:1px solid #bfd2db;border-radius:6px;background:white}button{cursor:pointer}
canvas{width:100%;background:white}input{width:100%}small{display:block;margin:12px 0;color:#456372}b{margin-right:14px}</style>
<h1>真人连续推理 · 四段录像</h1>
录像<select id="video"></select>种子<select id="seed"></select>视野<select id="span">
<option value="250">10 秒</option><option value="750" selected>30 秒</option><option value="3000">2 分钟</option><option value="20000">全片</option></select>
<div id="jumps"></div>
<p><b style="color:#007d81">■ Walking</b><b style="color:#3766c7">■ Standing</b><b style="color:#c5681a">■ Sitting</b>灰色为无三分类标签或无输出</p>
<canvas id="chart" width="2200" height="560"></canvas>
<input id="slider" type="range" min="0" value="0"><div id="detail"></div>
<small>拖动滑块浏览录像，鼠标移到轨道查看逐帧结果。虚线为起身后站立标注起点。缺口轨道中，红色表示多条轨迹，紫色表示等待积累 32 帧，黑色表示没有轨迹。时间按 25 Hz 网格显示。</small>
<script>
const data=__DATA__,arms=__ARMS__,el=id=>document.getElementById(id),ctx=el('chart').getContext('2d');
ctx.scale(2,2);
data.forEach((d,i)=>el('video').add(new Option('0'+(i+1),i)));
data[0].seeds.forEach((s,i)=>el('seed').add(new Option(s,i)));
const names=['Walking','Standing','Sitting'], colors=['#007d81','#3766c7','#c5681a'],gap=['无轨迹','多轨迹','等待窗口'];
let first,n,d,tracks;
function draw(){
 d=data[+el('video').value];n=Math.min(d.y.length,+el('span').value);
 el('slider').max=d.y.length-n;first=+el('slider').value;
 tracks=[d.y,...d.pred[+el('seed').value],d.reason];ctx.clearRect(0,0,1100,280);ctx.font='16px system-ui';
 tracks.forEach((s,i)=>{let y=38+i*47;ctx.fillStyle='#163443';ctx.fillText(['标注',...arms,'缺口'][i],16,y+22);
 for(let j=0;j<n;j++){const k=s[first+j];ctx.fillStyle=k=='-'?'#e5edf0':(i==4?['#101010','#ca3946','#8f4bb5']:colors)[k];ctx.fillRect(100+j*980/n,y,980/n+.3,32)}});
 ctx.fillStyle='#163443';for(let j=0;j<=5;j++)ctx.fillText(((first+n*j/5)/25).toFixed(1)+'s',82+j*196,24);
 for(let ms of d.rises){let x=100+(Math.ceil(ms/40)-first)*980/n;if(x<100||x>1080)continue;
 ctx.setLineDash([4,3]);ctx.strokeStyle='black';ctx.beginPath();ctx.moveTo(x,28);ctx.lineTo(x,267);ctx.stroke()}
 detail(first);
}
function detail(i){el('detail').textContent='帧 '+i+' · '+(i/25).toFixed(2)+' s  |  '+tracks.map((s,j)=>['标注',...arms,'缺口'][j]+' '+((j==4?gap:names)[s[i]]||'—')).join('  |  ')}
function init(){el('slider').value=0;draw();el('jumps').replaceChildren();for(let ms of d.rises){let b=document.createElement('button');b.textContent='起身 '+ms/1000+' s';b.onclick=()=>{el('span').value=250;draw();el('slider').value=Math.ceil(ms/40)-100;draw()};el('jumps').append(b)}}
el('video').onchange=init;el('seed').onchange=el('span').onchange=el('slider').oninput=draw;
el('chart').onmousemove=e=>{const x=e.offsetX*1100/e.target.clientWidth;if(x>=100&&x<1080)detail(first+Math.floor((x-100)*n/980))};init();
</script></html>"""


if __name__=="__main__":
    build(Path(sys.argv[1]),[Path(v) for v in sys.argv[2:]])
