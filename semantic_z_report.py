"""Per-stage evidence for the same post-anchor observations, with fixed W4 follow-up."""
from collections import defaultdict
import numpy as np
from report_semantic_r import table
from semantic_y_report import group
from train_safer_gcn_tcn import write_rows


def stages(steps,events):
    def key(r):
        return tuple(r[k] for k in ("source","case","clip","seed"))
    refs={key(r):r for r in events if r["h"]==32 and r["arm"]=="Z0"}
    g=defaultdict(list)
    for r in steps:
        b=refs.get(key(r))
        if not b or r["tick"]<0 or r["case"]=="clean":
            continue
        k={"short":2,"pose":4,"long":6}[r["case"]]
        tick=r["tick"]
        part="prior" if tick==k-1 else "return" if tick==k else "next" if tick==k+1 else None
        if part:
            g[r["source"],r["case"],r["action"],r["arm"],part].append(r)
        if b["paired"] and tick>b["ms"]//40:
            g[r["source"],r["case"],r["action"],r["arm"],"post"].append(r)
    for (source,case,action,arm,part),rs in g.items():
        p=np.array([[r[k] for k in ("walk","stand","sit")] for r in rs])
        y=np.array([r["target"] for r in rs])
        raw=p.argmax(1)
        final=np.array([r["final"] for r in rs])
        n5=np.array([r["n5"] for r in rs])
        active=[r for r in rs if r["gap_joint_steps"]]
        yield dict(source=source,case=case,action=action,arm=arm,part=part,n=len(rs),
            **{k+"_walk":sum(r[k]==0 for r in rs) for k in ("raw","m4","n5","final")},
            raw_correct=int((raw==y).sum()),final_correct=int((final==y).sum()),
            raw_and_final=int(((raw==0)&(final==0)).sum()),late_only=int(((n5!=0)&(final==0)).sum()),
            margin=round(np.mean([r["margin"] for r in rs]),5),
            brier=round(np.mean(np.square(p-np.eye(3)[y]).sum(1)),6),
            confidence=round(p.max(1).mean(),5),
            alpha=round(np.mean([r["original_alpha"] for r in active]),5) if active else "",
            active=len(active),selected=sum(r["z5_selected"] for r in rs))


def paired(events):
    ref={(r["source"],r["case"],r["h"],r["clip"],r["seed"]):r for r in events if r["arm"]=="Z0"}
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


def report(out,events,controls,steps):
    fields="confirmed within slower faster early3 eligible any_back stable300 paired fixed_walk fixed_n fixed_relapse sustained rescued correct covered edited lost gain avoided induced prior_early late_only stable_new delay_delta".split()
    keys="source case h action arm".split()
    data=paired(events)
    summary=list(group(data,keys,fields))
    control=list(group([dict(r,role="direct" if r["source"]=="msr" and r["clip"]==3 else "stream")
        for r in controls],["source","case","arm","target","role"],"correct covered lost gain n".split()))
    stage=list(stages(steps,events))
    for name,rs in (("summary",summary),("subjects",list(group(data,keys+["person"],fields))),
                    ("seeds",list(group(data,keys+["seed"],fields))),("scores",stage),("walking",control)):
        write_rows(out/(name+".csv"),rs)
    html="""<!doctype html><html lang="zh"><meta charset="utf-8">
<title>Z0–Z5 关节记忆与恢复时的动作判决</title>
<style>body{margin:4% auto;max-width:1180px;padding:0 3%;font:16px/1.7 Microsoft YaHei,sans-serif;color:#173249}
h2{margin-top:2em;color:#086662}table{border-collapse:collapse;font-size:14px;width:100%}
td,th{padding:6px;text-align:right;border-bottom:1px solid #d6e4e9}th{background:#183e56;color:white}
td:first-child,th:first-child{text-align:left}tr:nth-child(6n+1){background:#e1f3f1}p{max-width:92ch}</style>
<small>Open-ScientistTwo　/　固定五个种子　/　视觉开发集</small>
<h1>骨架恢复时，记忆衰减会改变哪些动作判决？</h1>
<p>Z0 保留 J3。Z1 取消衰减。Z2 去掉关节历史补值。Z3 在恢复后清除缺口中的补值贡献。Z4 按缺失时长和恢复关节分数降低其权重。Z5 仅在原模型分差较小且没有持续位移时启用 Z4。</p>
<p>主观察期为 32 步。以 Z0 首次连续三步站立的末步对齐，之后出现行走票记为回退。另列各组按自身确认时间统计的任意回退。延迟是动作确认时间，未确认按窗口上限计。外部锚点为单次目视估计，五个种子反复使用相同人物。</p>"""
    for case,h in (("pose",32),("clean",32),("short",32),("long",32),("pose",20)):
        name={"pose":"缺失 8 步","short":"缺失 4 步","long":"缺失 12 步","clean":"原始输入"}[case]
        html+=f"<h2>{name} · 观察 {h} 步</h2>"+table(
            ["来源","组","回退/可评","避免","新增","误走步","自身任意回退","确认/总数","均值 ms","提前","变慢"],
            [[r["source"],r["arm"],f'{r["fixed_relapse"]}/{r["paired"]}',r["avoided"],r["induced"],
              r["fixed_walk"],r["any_back"],f'{r["confirmed"]}/{r["trials"]}',r["ms"],r["early3"],r["slower"]]
             for r in summary if (r["action"],r["case"],r["h"])==("Sitting->Standing",case,h)])
    html+="<h2>恢复首步的分类过程</h2><p>原始分类、M4、N5、最终判决分别列出误走次数。站减走为模型原始分数差，正值偏向站立。三分类 Brier 分数越低越好。它仅描述本组起身样本，不能代表总体校准表现。</p>"
    html+=table(["来源","组","回放","原始","M4","N5","最终","站减走","Brier"],
      [[r[k] for k in "source arm n raw_walk m4_walk n5_walk final_walk margin brier".split()]
       for r in stage if (r["action"],r["case"],r["part"])==("Sitting->Standing","pose","return")])
    html+="<h2>SAFER 真实起步 · 缺失 8 步</h2>"+table(["动作","组","回放","确认","≤300 ms","均值 ms","变慢","变快","损失步","新增步"],
       [[r[k] for k in "action arm trials confirmed within ms slower faster lost gain".split()] for r in summary
        if r["source"]=="SAFER" and r["case"]=="pose" and r["action"].endswith("Walking")])
    html+="<h2>真实行走区间</h2>"+table(["来源","条件","组","正确步","总步","覆盖","损失","新增"],
       [[r[k] for k in "source case arm correct n covered lost gain".split()] for r in control
        if r["target"]==0 and r["role"]=="stream" and r["case"] in ("clean","pose")])
    html+="<p>此处仅改变推理时的记忆计算，未训练新模型。置零骨架保留了检测框和身份。20 步与 32 步不可相加。全部结果用于开发，未访问独立测试集。</p>"
    html+="<p>"+"　".join(f'<a href="{v}.csv">{v}</a>' for v in
              ("summary","scores","subjects","seeds","events","walking","controls","stages"))+"</p></html>"
    (out/"index.html").write_text(html,encoding="utf-8")
