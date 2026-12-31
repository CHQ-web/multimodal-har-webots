"""Paired development results and a separate, outcome-selected mechanism audit."""
from report_semantic_r import table,rows
from semantic_y_report import group
from train_safer_gcn_tcn import write_rows
from semantic_aa_policy import ARMS


def known_errors(data,diag):
    scores={(r["source"],r["clip"],r["seed"],r["arm"]):list(map(int,r["trace"].split()))
            for r in data if r["case"]=="pose" and r["action"]=="Sitting->Standing" and r["h"]==32}
    hits=[]
    for e in rows(diag/"paired.csv"):
        if e["comparison"]!="pose" or e["arm"]!="Z0":
            continue
        source,i,l,k=e["source"],int(e["clip"]),int(e["seed"]),int(e["tick"])
        predictions={a:scores[source,i,l,a][k] for a in ARMS}
        if predictions["AA0"]!=0 or int(e["final"])!=0:
            raise ValueError("Diagnostic baseline mismatch")
        hits.append(dict(source=source,clip=i,seed=l,tick=k,**predictions))
    if len(hits)!=47 or len({(r["source"],r["clip"],r["tick"],r["seed"]) for r in hits})!=47:
        raise ValueError("Unexpected diagnostic cohort")
    return hits


def paired(events):
    ref={(r["source"],r["case"],r["h"],r["clip"],r["seed"]):r for r in events if r["arm"]=="AA0"}
    out=[]
    for r in events:
        k=(r["source"],r["case"],r["h"],r["clip"],r["seed"])
        b=ref[k]
        out.append(dict(r,avoided=int(b["fixed_relapse"] and not r["fixed_relapse"]),
            induced=int(not b["fixed_relapse"] and r["fixed_relapse"]),
            prior_early=b["early3"],late_only=int(not b["early3"] and r["fixed_relapse"]),
            stable_new=int(not b["early3"] and not r["early3"] and r["stable300"]),
            delay_delta=r["ms"]-b["ms"]))
    return out


def report(out,events,controls,steps,diag):
    fields="confirmed within slower faster early3 eligible any_back stable300 relapse paired fixed_walk fixed_n fixed_relapse sustained rescued correct covered edited lost gain avoided induced prior_early late_only stable_new delay_delta".split()
    keys="source case h action arm".split()
    data=paired(events)
    summary=list(group(data,keys,fields))
    control=list(group([dict(r,role="direct" if r["source"]=="msr" and r["clip"]==3 else "stream")
        for r in controls],["source","case","arm","target","role"],"correct covered lost gain n".split()))
    hits=known_errors(data,diag)
    for name,rs in (("summary",summary),("subjects",list(group(data,keys+["person"],fields))),
                    ("seeds",list(group(data,keys+["seed"],fields))),("known_errors",hits),("walking",control)):
        write_rows(out/(name+".csv"),rs)
    html="""<!doctype html><html lang="zh"><meta charset="utf-8">
<title>AA0–AA5 步态连续性与动作识别</title>
<style>body{margin:4% auto;max-width:1180px;padding:0 3%;font:16px/1.7 Microsoft YaHei,sans-serif;color:#173249}
h2{margin-top:2em;color:#086662}table{border-collapse:collapse;font-size:14px;width:100%}
td,th{padding:6px;text-align:right;border-bottom:1px solid #d6e4e9}th{background:#183e56;color:white}
td:first-child,th:first-child{text-align:left}tr:nth-child(6n+1){background:#e1f3f1}p{max-width:92ch}</style>
<small>Open-ScientistTwo　/　固定五个种子　/　视觉开发集</small>
<h1>步态观测中断后，如何兼顾站立稳定和真实起步？</h1>
<p>AA0 为原始 T4。AA1 放宽至 480 ms，AA2 只取最近满足条件的连续段，AA3 固定保留四步证据，AA4 按可靠性衰减，AA5 增加真实运动放行条件。仅在出现长间隔且原步态无效时尝试恢复。</p>
<p>主观察期为 32 步。以 AA0 首次连续三步站立的末步对齐，之后出现行走票记为回退。另列各组按自身确认时间统计的任意回退。延迟是动作确认时间，未确认按窗口上限计。外部锚点为单次目视估计，五个种子反复使用相同人物。</p>"""
    for case,h in (("pose",32),("clean",32),("short",32),("long",32),("pose",20)):
        name={"pose":"缺失 8 步","short":"缺失 4 步","long":"缺失 12 步","clean":"原始输入"}[case]
        html+=f"<h2>{name} · 观察 {h} 步</h2>"+table(
            ["来源","组","回退/可评","避免","新增","误走步","自身误走回退","确认/总数","均值 ms","提前","变慢"],
            [[r["source"],r["arm"],f'{r["fixed_relapse"]}/{r["paired"]}',r["avoided"],r["induced"],
              r["fixed_walk"],r["relapse"],f'{r["confirmed"]}/{r["trials"]}',r["ms"],r["early3"],r["slower"]]
             for r in summary if (r["action"],r["case"],r["h"])==("Sitting->Standing",case,h)])
    html+="<h2>上轮 47 个已知错误步</h2><p>这些位置按上轮错误选取，来自九人、十二个源片段时间位置。仅作诊断，不代表总体准确率。另看上表的新增错误和完整窗口回退。</p>"
    html+=table(["组","恢复站立","仍为行走","转为坐姿"],[[a]+[sum(r[a]==v for r in hits)
                for v in (1,0,2)] for a in ARMS])
    html+="<h2>SAFER 真实起步 · 缺失 8 步</h2>"+table(["动作","组","回放","确认","≤300 ms","均值 ms","变慢","变快","损失步","新增步"],
       [[r[k] for k in "action arm trials confirmed within ms slower faster lost gain".split()] for r in summary
        if r["source"]=="SAFER" and r["case"]=="pose" and r["action"].endswith("Walking")])
    html+="<h2>真实行走区间</h2>"+table(["来源","条件","组","正确步","总步","覆盖","损失","新增"],
       [[r[k] for k in "source case arm correct n covered lost gain".split()] for r in control
        if r["target"]==0 and r["role"]=="stream" and r["case"] in ("clean","pose")])
    html+="<p>此处仅改变推理时的步态证据，未训练新模型。置零骨架保留了检测框和身份。20 步与 32 步不可相加。全部结果用于开发，未访问独立测试集。</p>"
    html+="<p>"+"　".join(f'<a href="{v}.csv">{v}</a>' for v in
              ("summary","known_errors","subjects","seeds","events","walking","controls","evidence"))+"</p></html>"
    (out/"index.html").write_text(html,encoding="utf-8")
