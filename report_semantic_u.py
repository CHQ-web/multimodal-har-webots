"""Verify the U runs and build a local event-level speed and safety report."""
import sys
from pathlib import Path
import numpy as np
from run_semantic_u import ROOT,t
from semantic_u_eval import LOCK
from semantic_u_policy import ARMS
from report_semantic_r import rows,table
from train_safer_gcn_tcn import write_rows


def verify(path,task):
    t.require(path.parent==ROOT.resolve(),"Result directory")
    v=t.read(path/"verification.json")
    t.require(v["task"]==task and v["status"]=="PASS" and not v["test_used"] and
              v["reference"]==LOCK and v["engine"]==t.REV,"Receipt")
    for folder,key in ((path,"files"),(t.HERE,"code")):
        for name,h in v[key].items():
            t.checked(folder/name,h)
    return v


def event_metrics(group):
    delay=np.array([int(r["ms"]) for r in group])
    pre=np.array([int(r["any_pre"])>0 for r in group])
    fall=np.array([int(r["revert"])>0 for r in group])
    valid=(delay<=300)&~pre
    return dict(n=len(group),mean_ms=delay.mean(),median_ms=np.median(delay),p95_ms=np.percentile(delay,95),
                within_300=int((delay<=300).sum()),any_pre=int(pre.sum()),clean_hit=int(valid.sum()),
                stable_hit=int((valid&~fall).sum()),after_drop=int(fall.sum()),
                walk8=sum(int(r["walk8"]) for r in group),sit8=sum(int(r["sit8"]) for r in group),
                pre_ticks_min=min(len(r["pre"].split()) for r in group))


def build(first,second,timing):
    t.require(len({first,second,timing})==3,"Three separate runs required")
    a,b,c=[verify(p,task) for p,task in zip((first,second,timing),("full","full","timing"))]
    t.require(a==b and a["matched"]==755 and a["training"]==c["training"],"Replay changed")
    for k,h in c["files"].items():
        if not k.startswith("timing"):
            t.require(a["files"][k]==h,"Timing replay changed")
    data=rows(first/"summary.csv")
    switch=rows(first/"transition_details.csv")
    speed=rows(first/"transitions.csv")
    stable=rows(first/"controls.csv")
    times=rows(timing/"timing.csv")
    rises=[r for r in switch if r["action"]=="Sitting->Standing"]
    events=sorted({int(r["event"]) for r in rises})
    t.require(len(events)==6 and len(rises)==360,"Rise count")
    per,whole=[],[]
    for case in ("clean","pose"):
        for arm in ARMS:
            subset=[r for r in rises if r["arm"]==arm and r["case"]==case]
            whole.append(dict(case=case,arm=arm,**event_metrics(subset)))
            for event in events:
                items=[r for r in subset if int(r["event"])==event]
                t.require(len(set(r["seed"] for r in items))==5 and len(items)==5,"Seed count")
                per.append(dict(case=case,arm=arm,event=event,**event_metrics(items)))
    write_rows(first/"rise_by_event.csv",per)
    write_rows(first/"rise_checks.csv",whole)
    html=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>U0–U5 · 起身过渡验证</title><style>
    body{font:16px/1.65 system-ui,"Microsoft YaHei",sans-serif;color:#183246;margin:3% auto;max-width:1100px;padding:0 3%}
    h2{border-top:2px solid #24786f;padding-top:16px;margin-top:32px;font-size:21px}
    p{max-width:970px}table{border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums;white-space:nowrap;display:block;overflow:auto}
    td,th{padding:7px 12px;text-align:right}td:first-child,th:first-child{text-align:left}
    th{background:#15394f;color:white}tr:nth-child(even){background:#edf5f5}tr:hover td{background:#f8eddb}
    small,a{color:#17665e}b{color:#953d19}@media print{table{font-size:10px}td,th{padding:4px}}
    </style><small>OPEN-SCIENTISTTWO　 /　 DEVELOPMENT　 /　 U0–U5</small>
    <h1>起身过渡与坐姿解除</h1>
    <p><b>U2 的平均确认时间达到 300 ms 以内，部分起身仍有提前报站或走动误判。</b>
    U0 为 T4，U1 髋关节速度，U2 膝关节伸展，U3 躯干与框高度，U4 联合检测，U5 自适应解除。所有变体只重新检查 T4 的坐姿输出。</p>
    <p>SAFER 验证侧 4 人的 6 次起身 × 5 种子。起点为 Standing 标签首步，连续三步正确后确认。每步 40 ms，300 ms 内对应至多 280 ms。超时按 1280 ms。提前指标签前可用 1–6 步中曾输出站立。严格达标排除提前报站，持续达标再要求确认后至观察末无回退。</p>''']
    for case,name in (("clean","正常起身"),("pose","连续缺失 8 步")):
        html.append("<h2>"+name+" · 30 条预测序列</h2>")
        html.append(table(["组","均值 ms","中位 ms","P95 ms","≤300","提前","严格达标","持续达标","前 8 步误走 / 240"],
            [[u["arm"],*[f"{u[k]:.1f}" for k in ("mean_ms","median_ms","p95_ms")],
              *[u[k] for k in ("within_300","any_pre","clean_hit","stable_hit","walk8")]]
             for u in whole if u["case"]==case]))
        html.append("<p>每次起身的五种子平均确认时间，单位为毫秒。</p>")
        html.append(table(["事件",*ARMS],[[event,*[f"{u['mean_ms']:.0f}" for u in per
                  if u["case"]==case and u["event"]==event]] for event in events]))
    html.append("<h2>Semantic2D · 151 窗</h2><p>同窗同种子比较。坐姿损失是相对 T4 减少的正确坐姿预测数，覆盖固定。走站互判分母包含未输出。</p>")
    html.append(table(["组","走→站","站→走","互判","坐姿召回","覆盖率","Macro-F1","坐姿损失"],
        [[u["arm"],*[f"{float(u[k]):.2%}" for k in ("walk_stand","stand_walk","swap_rate","sit_recall","coverage","macro_f1")],
          u["sit_lost"]] for u in data if u["subset"]=="All"]))
    html.append("<h2>稳定对照与计算成本</h2><p>新增解除按相对 U0 的逐步变化统计。起身初段仅有 5 个可用片段。GPU 单窗计时不含检测、跟踪、姿态与雷达预处理。SAFER 无同步雷达。</p>")
    def count(arm,label):
        group=[r for r in stable if r["arm"]==arm and r["label"]==label]
        return str(sum(int(r["new_release"]) for r in group))+" / "+str(sum(int(r["total"]) for r in group))
    html.append(table(["组","稳定坐姿新增解除","起身初段新增解除","单窗中位 ms","P95 ms"],
       [[r["arm"],count(r["arm"],"Sitting->Sitting"),count(r["arm"],"getting_up"),
         f"{float(r['median_ms']):.2f}",f"{float(r['p95_ms']):.2f}"] for r in times]))
    html.append("<h2>正常起身逐步预测</h2><p>0 行走，1 站立，2 坐姿。每个数字代表 40 ms，右侧共 32 步。标签前的可用历史长度因轨迹连续性而异。</p>")
    html.append(table(["事件","组","种子","标签前","标签后","确认 ms"],
        [[r["event"],r["arm"],r["seed"],r["pre"],r["trace"],r["ms"]] for r in rises
          if r["case"]=="clean" and r["arm"] in ("U0","U2","U5")]))
    html.append('<p><a href="summary.csv">分类汇总</a> · <a href="rise_by_event.csv">逐事件</a> · <a href="transition_details.csv">全部转换</a> · <a href="controls.csv">稳定对照</a> · <a href="../'+timing.name+'/timing.csv">计算耗时</a></p></html>')
    target=first/"index.html"
    target.write_text("\n".join(html),encoding="utf-8")
    print("PASS",target)


if __name__=="__main__":
    build(*(Path(p).resolve() for p in sys.argv[1:]))
