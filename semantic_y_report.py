"""Generate aggregate tables from matched, non-pooled replay arms."""
from collections import defaultdict
from statistics import mean
from report_semantic_r import table
from train_safer_gcn_tcn import write_rows


def group(data,keys,values):
    g=defaultdict(list)
    for r in data:
        g[tuple(r[k] for k in keys)].append(r)
    for key,rs in g.items():
        row=dict(zip(keys,key))
        row.update(people=len({r["person"] for r in rs}),clips=len({r["clip"] for r in rs}),
                   trials=len(rs),**{k:sum(r[k] for r in rs) for k in values})
        if "ms" in rs[0]:
            row.update(ms=round(mean(r["ms"] for r in rs),2),
                people_back=len({r["person"] for r in rs if r["fixed_relapse"]}),
                first_two=sum(0<=r["first_walk_tick"]-{"clean":0,"pose":4,"short":2,"long":6}[r["case"]]<2
                              for r in rs if r["case"]!="clean"),
                no_early_fast=sum(r["within"] and not r["early3"] for r in rs))
        yield row


def report(out,events,controls,cues):
    fields="confirmed within slower faster early3 eligible any_back stable300 paired fixed_walk fixed_n fixed_relapse sustained rescued correct covered edited lost gain".split()
    keys="source case h action arm".split()
    summary=list(group(events,keys,fields))
    seeds=list(group(events,keys+["seed"],fields))
    quality=[]
    for source in ("xrf","msr"):
        for case in ("short","pose","long"):
            clips={r["clip"] for r in events if r["source"]==source and r["case"]==case
                   and r["h"]==32 and r["action"]=="Sitting->Standing"}
            cs=[r for r in cues if r["source"]==source and r["case"]==case and r["clip"] in clips]
            quality.append(dict(source=source,case=case,clips=len(clips),returns=len(cs),
                weak=sum(r["weak"] for r in cs),shift=sum(r["shift"] for r in cs),
                min_conf=round(min(r["confidence"] for r in cs),4),
                max_jump=round(max(r["jump"] for r in cs if r["jump"] is not None),4),
                armed=sum(r["armed"] for r in cs),changes=sum(r["Y1"] for r in cs)))
    controls=[dict(r,role="direct" if r["source"]=="msr" and r["clip"]==3 else "stream") for r in controls]
    control=list(group(controls,["source","case","arm","target","role"],"correct covered lost gain n".split()))
    for name,rows in (("summary",summary),("seeds",seeds),("quality",quality),
                      ("subjects",list(group(events,keys+["person"],fields))),
                      ("walking",control)):
        write_rows(out/(name+".csv"),rows)
    html="""<!doctype html><html lang="zh"><meta charset="utf-8">
<title>Y0–Y5 骨架恢复与站立稳定性</title>
<style>body{margin:4% auto;max-width:1180px;padding:0 3%;font:16px/1.7 Microsoft YaHei,sans-serif;color:#173249}
h2{margin-top:2em;color:#086662}table{border-collapse:collapse;font-size:14px;width:100%}
td,th{padding:6px;text-align:right;border-bottom:1px solid #d6e4e9}th{background:#183e56;color:white}
td:first-child,th:first-child{text-align:left}tr:nth-child(6n+1){background:#e1f3f1}p{max-width:92ch}</style>
<small>Open-ScientistTwo　/　视觉分支　/　开发集对照</small>
<h1>骨架恢复时，哪些行走预测值得暂缓？</h1>
<p>Y0 沿用 W4。Y1 固定保护恢复的前两步。Y2 要求关节置信度低，Y3 要求姿态明显变化或共同关节不足，Y4 满足两者之一即可。Y5 在 Y4 的基础上遇到持续位移就解除保护。所有保护都要求恢复前连续三步判为站立。</p>
<p>每次起身用五个模型种子回放。以 W4 确认之后的同一时间段评分。回退指至少一次行走票，持续指连续至少三步误走。首两步统计首次误走落在设定的恢复时刻或下一步。均值按 40 ms 网格计算，未确认按观察上限计。外部锚点来自单次目视估计。提前表示锚点前紧邻三步已输出站立。</p>"""
    for h,c,title in [(32,"pose","连续缺失 8 步"),(32,"clean","原始输入"),(20,"pose","短片补充，缺失 8 步"),
                      (32,"short","连续缺失 4 步"),(32,"long","连续缺失 12 步")]:
        body=[]
        for r in summary:
            if (r["action"],r["case"],r["h"])!=("Sitting->Standing",c,h):
                continue
            body.append([r["source"],r["arm"],r["clips"],str(r["fixed_relapse"])+"/"+str(r["paired"]),
                         r["people_back"],r["first_two"] if c!="clean" else "—",r["sustained"],
                         r["fixed_walk"],r["any_back"],r["ms"],r["early3"],r["slower"]])
        html+=f"<h2>{title} · 观察 {h} 步</h2>"+table(
        ["来源","组","事件","回退","涉及人数","首两步","持续","误走步","任意回退","均值 ms","提前","变慢"],body)
    html+="<h2>恢复瞬间的触发证据</h2><p>仅列 32 步外部起身。分数取双肩、髋、膝、踝八个关节的平均值，缺失记零。跳变取恢复帧与缺失前最后一帧共有关键点的位移中位数，以框高归一化。姿态变化也可能来自真实起身。</p>"
    html+=table(["来源","缺失步数","起身","恢复","低分","跳变或点少","最低分","最大跳变","满足站立前提的回放","Y1 改判步"],
                [[r["source"],{"short":4,"pose":8,"long":12}[r["case"]],r["clips"],r["returns"],
                  r["weak"],r["shift"],r["min_conf"],r["max_jump"],r["armed"],r["changes"]] for r in quality])
    html+="<h2>真实行走区间</h2><p>未输出计错。SAFER 采用四段连续录像的原始输入。MSR 采用十段沙发后方行走录像，起身即走另列。长短观察窗互有重叠，不能相加。</p>"
    html+=table(["来源","条件","组","正确 / 总步","覆盖","损失","新增"],
       [[r["source"],r["case"],r["arm"],str(r["correct"])+"/"+str(r["n"]),
         r["covered"],r["lost"],r["gain"]] for r in control if r["target"]==0 and r["role"]=="stream"
         and r["case"] in ("clean","pose")])
    html+="<h2>真实起步延迟</h2>"
    html+=table(["来源","动作","条件","组","确认 / 总数","均值 ms","变慢","正确步损失"],
       [[r["source"],r["action"],r["case"],r["arm"],str(r["confirmed"])+"/"+str(r["trials"]),
         r["ms"],r["slower"],r["lost"]] for r in summary if r["action"].endswith("->Walking")
         and r["case"] in ("clean","pose")])
    html+="<p>本实验人为置零骨架，保留人物框与身份。四步和十二步仅作外部数据敏感性分析。未使用独立测试数据。</p>"
    html+="<p>"+"　".join(f'<a href="{v}.csv">{v}</a>' for v in
           ("summary","subjects","seeds","quality","events","walking","controls","recoveries"))+"</p></html>"
    (out/"index.html").write_text(html,encoding="utf-8")
