"""Private offline frame scrubber. Keep the generated HTML with the local dataset."""
import sys
import json
import base64
from pathlib import Path
from run_event15 import t,LOCK,ROOT
from report_semantic_r import rows,table


def check(folder,task):
    t.require(folder.parent==ROOT.resolve(),"Folder")
    ref=t.read(folder/"verification.json")
    t.require(ref["status"]=="PASS" and not ref["test_used"] and ref["task"]==task and
              ref["reference"]==LOCK and ref["engine"]==t.REV,"Bad experiment")
    for s,h in ref["code"].items():
        t.checked(t.HERE/(s+".py"),h)
    for k,h in ref["files"].items():
        t.checked(folder/k,h)
    return ref


def build(src,a,b):
    first=check(a,"replay")
    t.require(a!=b and first==check(b,"replay"),"Replay not identical")
    rec=check(src,"source")
    t.require(first["source"]==rec["source"] and rec["frames"]==70 and rec["same_boxes"]==64
              and not rec["changed_joints"],"Different source")
    frames=rows(src/"frames.csv")
    moves=rows(a/"movement.csv")
    dec=[r for r in rows(a/"decisions.csv") if r["case"]=="original"]
    arms=rows(a/"interventions.csv")
    for i,r in enumerate(frames):
        step=str(i-38)
        t.require(r["step"]==step and float(r["max_pose_diff"])<1e-4,"Alignment")
        r["moves"]=next((u for u in moves if u["step"]==step),{})
        r["pred"]=[u for u in dec if u["step"]==step]
        t.require(len(r["pred"])==(5 if i>=37 else 0),"Labels")
    early=[u for u in dec if 0<=int(u["step"])<8]
    t.require(len(early)==40 and all((u["k3"]=="0")==(u["v5"]=="0") and
              u["v5_eligible"]=="0" and float(u["gait_gate"])==0 for u in early),"Attribution")
    sheets=[base64.b64encode((src/f"sheet_{i}.jpg").read_bytes()).decode() for i in range(7)]
    h="""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>第 15 号起身 · 逐帧复核</title>
    <style>
    body{font:16px/1.7 system-ui,'Microsoft YaHei',sans-serif;margin:32px auto;max-width:1080px;padding:0 20px;color:#152f46}
    small,a,b{color:#116b65} h1{line-height:1.25} h2{font-size:21px;border-top:2px solid #177873;padding-top:14px}
    button{font:inherit;padding:5px 10px;border:1px solid #aac6c8;background:#edf7f6;color:#12444b;cursor:pointer;border-radius:6px;margin:3px}
    input{width:100%;accent-color:#08786b} #photo{height:300px;width:300px;border-radius:8px;background-size:1500px 600px}
    section{display:flex;flex-wrap:wrap;gap:20px;align-items:center}#details{flex:1;min-width:280px}
    table{border-collapse:collapse;font-size:14px;display:block;overflow:auto;white-space:nowrap;margin:10px 0}
    td,th{padding:6px 11px;text-align:right;font-variant-numeric:tabular-nums}th{color:white;background:#1c4054}
    tr:nth-child(even){background:#edf6f6}tr:hover{background:#fff2db} #ticks{display:flex;gap:1px}
    #ticks button{flex:1;border:0;padding:0;margin:0;height:24px;border-radius:0}
    #ticks .hot{outline:2px solid #162e43;z-index:1}#status{font-weight:bold}
    </style><small>SAFER　/　开发集　/　仅限本地复核</small>
    <h1>第 15 号起身为何被判为行走？</h1>
    <p>前 8 步中，K3 与最终输出判走的位置完全重合，共 33/40。历史框纵向运动显著影响判断。桌面遮挡双踝，步态分支没有参与这 40 次判断。这里没有同步雷达。</p>
    <section><div id="photo"></div><div id="details"></div></section>
    <p><button onclick="go(n-1)">← 上一帧</button><button onclick="go(n+1)">下一帧 →</button>
    <button onclick="go(9)">框突跳 −29</button><button onclick="go(14)">框突跳 −24</button>
    <button onclick="go(17)">开始起身</button><button onclick="go(38)">首个站立样本</button>
    <button onclick="go(43)">方向分歧 +5</button><button onclick="go(50)">再误走 +12</button></p>
    <input type="range" id="slider" min="0" max="69" value="38" aria-label="选择帧">
    <div id="ticks"></div><small>灰色为历史未满 32 帧。橙色越深，5 个种子中判走越多。青色为无人判走。可点击或用左右键。</small>
    <h2>当前帧的判决过程</h2><div id="stages"></div>
    <p>差值为站立分数减行走分数。T4 先判断坐姿，再综合 N5、姿态、框运动和步态。V5 只在 T4 判坐时检查解除条件。方向得分为站立相对于行走的倾向，不表示地理方向。未启用时该分数不参与判决。</p>
    <h2>历史框跳变与真实起身</h2>
    <p>站立前第 30、29、26、24 步，框中心纵向变化约 +30、−84、+60、−60.5 px，同期肩髋纵向变化均不足 3 px。早期行走票集中在这些历史信息尚在窗口内时。仅屏蔽四个大跳变，误走仍有 21/40。</p>
    <p>站立标注开始于 510847 ms，首个可用站立样本在 510880 ms。下表采用原 V 组首样本起算，前 8 步对应 0–280 ms。真实标注起算需再加 33 ms。提前仅能观察 1 步。第 +5、+6 步 N2 给出较多站立票，但 N5 未连续积累够 3 票。</p>
    <h2>单事件反事实回放</h2><p>前四列均统计前 8 步判走数。后续列按最终分类和五种子的三步确认时间统计。去除信号仅用于归因，部分实验用到了离线标签边界，不能作为在线算法。</p>"""
    labels=dict(original="原始回放",outage="模拟缺失 8 步",past_dy="移除历史纵向位移",past_dx="移除历史横向位移",
                net_y="仅 K3 移除历史纵向位移",net_x="仅 K3 移除历史横向位移",jump_y="仅移除四次纵向突跳",
                slow_y="仅保留历史纵向突跳",no_gait="关闭 T4 步态证据",no_visual="关闭 T4 框运动证据",
                no_n5="以 N2 代替 N5",no_v5="直接使用 T4",smooth="因果骨架平滑",past_xy="移除历史二维位移")
    h+=table(["干预","K3","N2","N5","V5","站立","坐姿","均值 ms","严格达标 / 5"],
        [[labels[r["case"]],*[r[k] for k in ("k3","n2","n5","v5","stand","sit","mean_ms","strict")]]
         for r in arms if r["case"] in labels])
    h+='<p><a href="interventions.csv">全部干预</a> · <a href="decisions.csv">各层逐帧记录</a> · <a href="movement.csv">目标与背景位移</a> · <a href="../'+src.name+'/frames.csv">框及 17 关节</a></p>'
    h+='<script>const data='+json.dumps(frames)+',sheets='+json.dumps(sheets)+';'
    h+="""
    let n=38
    const get=id=>document.getElementById(id)
    const num=x=>(x===undefined||x===''||!Number.isFinite(+x))?'—':(+x).toFixed(3)
    const label=x=>['走','站','坐'][+x]
    data.forEach((r,i)=>{
      const btn=document.createElement('button'),w=r.pred.filter(u=>u.v5==='0').length
      btn.style.background=!r.pred.length?'#cdd7db':!w?'#43b7a0':'rgba(203,77,15,'+(.2+.16*w)+')'
      btn.title=r.step+' / '+r.label;btn.onclick=()=>go(i);get('ticks').appendChild(btn)
    })
    function go(i){
      n=Math.max(0,Math.min(69,i)); const r=data[n],m=r.moves,d=r.pred
      get('slider').value=n
      get('photo').style.backgroundImage='url(data:image/jpeg;base64,'+sheets[Math.floor(n/10)]+')'
      get('photo').style.backgroundPosition=(-300*(n%5))+'px '+(-300*Math.floor(n%10/5))+'px'
      Array.from(get('ticks').children).forEach((e,j)=>e.className=j===n?'hot':'')
      get('details').innerHTML='<b>第 '+r.step+' 步　'+r.label+'　相对标注 '+r.relative_ms+' ms</b><br>采样序号 '+r.tick+
        '　时间戳 '+num(r.pts_ms)+' ms<br>跟踪 ID '+(r.count==='1'?r.track:'无')+'　有效关节 '+r.visible+
        '/17　来源 '+r.replay_pose+'<br>框中心变化 Δx '+num(m.dx_px)+'　Δy '+num(m.dy_px)+' px<br>背景位移 '+num(m.camera_dx)+' / '+num(m.camera_dy)+
        ' px<br>膝置信度 '+num(r.j13_raw)+' / '+num(r.j14_raw)+'<br>踝置信度 '+num(r.j15_raw)+' / '+num(r.j16_raw)+
        '　阈值 0.30<br>'+(d.length?'窗口双髋双踝可用 '+d[0].bilateral+' 帧　步态权重 '+num(d[0].gait_gate):'尚无完整分类窗口')
      get('stages').innerHTML=d.length?'<table><tr>'+['种子','K3','K3 差值','M4','N2','N5','T4 差值','T4','V5 可介入','方向得分','最终'].map(x=>'<th>'+x+'</th>').join('')+'</tr>'+
        d.map(u=>'<tr>'+[u.seed,label(u.k3),num(u.k3_margin),label(u.m4),label(u.n2),label(u.n5),num(u.margin),label(u.t4),+u.v5_eligible?'是':'否',num(u.direction),label(u.v5)].map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</table>':'该帧用于检查历史输入，不计为预测。'
    }
    get('slider').oninput=e=>go(+e.target.value)
    document.onkeydown=e=>{if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();go(n+(e.key==='ArrowRight'?1:-1))}}
    go(38)
    </script></html>"""
    target=a/"index.html"
    target.write_text(h,encoding="utf-8")
    print("PASS",target)


if __name__=="__main__":
    build(*(Path(p).resolve() for p in sys.argv[1:]))
