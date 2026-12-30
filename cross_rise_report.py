"""Aggregate paired comparisons without treating model seeds as independent people."""
from collections import defaultdict
import numpy as np
from report_semantic_r import table
from train_safer_gcn_tcn import write_rows

ARMS=("W4","X3","X5","X5+")


def scopes(r):
    if r["source"]=="msr" and r.get("action")=="Sitting->Standing" and r["person"]!=5:
        return ["msr","msr_sensitivity"]
    if r["source"]!="SAFER":
        return [r["source"] if r["role"]!="direct" else "direct"]
    role=r["role"]
    return ["all"]+(["others"] if role in ("other","reviewed") else [])+[role]


def reduce_events(data,person=False):
    groups=defaultdict(list)
    for r in data:
        for scope in ([r["person"]] if person else scopes(r)):
            groups[r["source"],scope,r["action"],r["h"],r["case"],r["shift"],r["arm"]].append(r)
    result=[]
    for key,rs in groups.items():
        row=dict(zip(("source","scope","action","h","case","shift","arm"),key))
        persons={r["person"] for r in rs}
        row.update(people=len(persons),events=len({r["clip"] for r in rs}),n=len(rs),
                   mean_ms=round(np.mean([r["ms"] for r in rs]),2),
                   median_ms=np.median([r["ms"] for r in rs]),
                   subject_ms=round(np.mean([np.mean([r["ms"] for r in rs if r["person"]==p])
                                            for p in persons]),2),
                   people_back=len({r["person"] for r in rs if r["fixed_relapse"]}),
                   events_back=len({r["clip"] for r in rs if r["fixed_relapse"]}))
        for k in ("confirmed","within","pre","early3","faster","slower","eligible","any_back",
                  "stable300","covered","correct","edited"):
            row[k]=sum(r[k] for r in rs)
        rise=row["action"]=="Sitting->Standing"
        for k in ("paired","fixed_walk","fixed_n","fixed_relapse","rescued","relapse","sustained"):
            row[k]=sum(r[k] for r in rs) if rise else ""
        if not rise:
            row["people_back"]=row["events_back"]=""
        result.append(row)
    return result


def reduce_walk(data):
    groups=defaultdict(list)
    for r in data:
        for s in scopes(r):
            groups[s,r["target"],r["arm"]].append(r)
    result=[]
    for (s,c,a),rs in groups.items():
        who={r["person"] for r in rs}
        sums={k:sum(r[k] for r in rs) for k in ("covered","n","correct","lost","gain")}
        macro=np.mean([sum(r["correct"] for r in rs if r["person"]==p)/
                       sum(r["n"] for r in rs if r["person"]==p) for p in who])
        result.append(dict(scope=s,arm=a,target=c,people=len(who),macro=round(macro,6),**sums))
    return result


def report(out,events,controls,quality):
    agg=reduce_events(events)
    walk=reduce_walk(controls)
    write_rows(out/"summary.csv",agg)
    write_rows(out/"subjects.csv",reduce_events(events,True))
    write_rows(out/"walking.csv",walk)
    def rises(scope,h,case):
        return [next(r for r in agg if r["scope"]==scope and r["arm"]==a and
                r["action"]=="Sitting->Standing" and r["h"]==h and r["case"]==case
                and r["shift"]==0) for a in ARMS]
    def ratio(a,b):
        return f"{a}/{b}" if b else "—"
    titles={"target":"第 15 号","same":"同人其他起身","others":"SAFER 其他人",
            "other":"SAFER 排除两人","xrf":"XRF55","msr":"MSR","direct":"起身即走","all":"SAFER 全部"}
    html="""<!doctype html><html lang="zh"><meta charset="utf-8">
<title>起身后站立稳定性 · 跨人物与场景</title>
<style>body{max-width:1140px;margin:4% auto;padding:0 3%;font:16px/1.65 "Microsoft YaHei",sans-serif;color:#173249}
h2{margin-top:2em;color:#086662}table{border-collapse:collapse;font-size:14px;width:100%}
td,th{padding:6px;text-align:right;border-bottom:1px solid #d6e4e9}th{background:#183e56;color:white}
td:first-child,th:first-child{text-align:left}tr:nth-child(4n+1){background:#e1f3f1}
small{color:#476474}p{max-width:92ch}</style>
<small>Open-ScientistTwo　/　冻结模型开发验证　/　视觉分支</small>
<h1>站稳后，模型还会把人判成行走吗？</h1>
<p>主分析按 W4 首次连续三次站立的末步对齐。分母只含确认后至少还有一步、余下输出完整的回放。任何一次行走票都记为回退。一次起身用五个种子重复，独立事件数按录像中的动作计。确认时延按 40 ms 网格计算，未确认按观察上限计。</p>"""
    titles["msr_sensitivity"]="MSR 排除调整脚步者"
    html+="<p>MSR 一名参与者站直后有调整脚步的动作。主表保留原记录，另列事后剔除此人的敏感性分析。原始和缺失条件均未观察到三种保护策略在外部起身录像中改变 W4 的输出。第 15 号的改善暂不能推广。</p>"
    for h,group in ((32,["target","same","others","other","xrf","msr","msr_sensitivity"]),(20,["xrf","msr"])):
        for c in ("clean","pose"):
            html+=f'<h2>{h} 步 · '+("原始骨架" if c=="clean" else "连续 8 步骨架置零")+"</h2>"
            body=[]
            for s in group:
                for r in rises(s,h,c):
                    body.append([titles[s],r["arm"],str(r["people"])+"/"+str(r["events"]),
                        ratio(r["confirmed"],r["n"]),ratio(r["fixed_relapse"],r["paired"]),
                        ratio(r["fixed_walk"],r["fixed_n"]),r["mean_ms"],
                        ratio(r["within"],r["n"]),r["early3"],r["sustained"],r["slower"],r["edited"]])
            html+=table(["范围","方法","人/事件","确认","回退回放","回退步","均值 ms","≤300 ms","提前","持续","变慢","改票"],body)
    html+="<p>提前表示锚点前紧邻三步已判为站立。持续表示确认后至少连续三步误判行走。外部片段经常在锚点前已站立投票，不能据此宣称满足 300 ms 响应目标。</p>"
    html+="""<h2>真实行走检查</h2><p>SAFER 使用长录像标注，MSR 使用原视频目视选出的行走区间。召回按全部标注步统计，缺失输出计错。损失和新增均与 W4 配对。</p>"""
    html+=table(["范围","方法","人数","正确/总步数","召回","人物宏平均","覆盖","损失","新增"],
      [[titles[s],a,r["people"],ratio(r["correct"],r["n"]),f'{r["correct"]/r["n"]:.2%}',
        f'{r["macro"]:.2%}',ratio(r["covered"],r["n"]),r["lost"],r["gain"]]
       for s in ("all","others","other","msr","direct") for a in ARMS for r in walk
       if r["scope"]==s and r["arm"]==a and r["target"]==0])
    html+="""<h2>解读范围</h2><p>第 15 号用于设计。SAFER 其他人含曾用于检查躯干约束的第 4 段，排除两人后仅保留第 2、3 段。两种外部场景来自 XRF55 和 MSR，人物与场景同时变化。20 步和 32 步有重叠。目视站直时刻为暂定标注，未经过第二人复核。相邻原始帧敏感性见 summary.csv。连续骨架置零保留了框和身份，不能代替真实遮挡或雷达融合验证。</p>"""
    html+="<h2>逐段检查</h2>"+table(["来源","片段序号","站直帧","后续步","轨迹 ID 数","有效输出","风险步","躯干约束步","X3/X5/X5+ 改票"],
        [[r["source"],r["clip"],r["anchor"] if r["anchor"] is not None else "行走","—" if r["anchor"] is None else r["follow"],
          r["ids"],ratio(r["outputs"],r["ticks"]),r["risk"],r["guard"],
          "/".join(str(r[k]) for k in ("edited_x3","edited_x5","edited_guard"))] for r in quality if r["case"]=="clean"])
    html+="<p>CSV 明细　"+"　".join(f'<a href="{v}.csv">{v}</a>' for v in
           ("summary","subjects","events","walking","controls","quality"))+"</p></html>"
    (out/"index.html").write_text(html,encoding="utf-8")
