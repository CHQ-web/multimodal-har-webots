"""Verify the V runs and build a local event-level speed and safety report."""
import sys
from pathlib import Path
import numpy as np
from run_semantic_v import ROOT,t
from semantic_v_eval import LOCK,REFERENCE
from semantic_v_policy import ARMS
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
    walks=[r["trace"].split()[:8].count("0") for r in group]
    t.require(all(w==int(r["walk8"]) for w,r in zip(walks,group)),"Walk count")
    t.require(all(("1" in r["pre"].split())==p for r,p in zip(group,pre)),"Pre count")
    return dict(walk_trials=sum(w>0 for w in walks),pre_walk=sum(r["pre"].split().count("0") for r in group),
                pre_steps=sum(len(r["pre"].split()) for r in group),n=len(group),mean_ms=delay.mean(),median_ms=np.median(delay),p95_ms=np.percentile(delay,95),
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
    t.require(len(switch)==3420 and len({(r["arm"],r["case"],r["event"],r["seed"]) for r in switch})==3420,"Switch keys")
    base={(r["case"],r["event"],r["seed"]):r for r in switch if r["arm"]=="V0"}
    src=t.read(t.checked(REFERENCE/"verification.json",LOCK))
    t4={(r["case"],r["event"],r["seed"]):r for r in rows(t.checked(
        REFERENCE/"transition_details.csv",src["files"]["transition_details.csv"])) if r["arm"]=="U0"}
    paired,ws=[],[]
    for r in switch:
        old=base[r["case"],r["event"],r["seed"]]
        if r["action"] in ("Walking->Standing","Standing->Walking"):
            orig=t4[r["case"],r["event"],r["seed"]]
            target="1" if r["action"]=="Walking->Standing" else "0"
            def diff(other):
                return sum(a!=b for a,b in zip(other["trace"].split(),r["trace"].split(),strict=True))
            ws.append(dict(case=r["case"],arm=r["arm"],event=r["event"],seed=r["seed"],
                      vs_v0=diff(old),vs_t4=diff(orig),delta_ms=int(r["ms"])-int(orig["ms"]),
                      correct_delta=r["trace"].split().count(target)-orig["trace"].split().count(target)))
        if r["action"]!="Sitting->Standing":
            continue
        def hit(e):
            return int(e["ms"])<=300 and int(e["any_pre"])==0
        paired.append(dict(case=r["case"],event=r["event"],seed=r["seed"],arm=r["arm"],
            hit_delta=int(hit(r))-int(hit(old)),ms_delta=int(r["ms"])-int(old["ms"]),
            walk8_delta=int(r["walk8"])-int(old["walk8"])))
    write_rows(first/"walk_stand_checks.csv",ws)
    write_rows(first/"paired.csv",paired)
    write_rows(first/"rise_by_event.csv",per)
    write_rows(first/"rise_checks.csv",whole)
    html=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>V0–V5 · 起身过渡验证</title><style>
    body{font:16px/1.65 system-ui,"Microsoft YaHei",sans-serif;color:#183246;margin:3% auto;max-width:1100px;padding:0 3%}
    h2{border-top:2px solid #24786f;padding-top:16px;margin-top:32px;font-size:21px}
    p{max-width:970px}table{border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums;white-space:nowrap;display:block;overflow:auto}
    td,th{padding:7px 12px;text-align:right}td:first-child,th:first-child{text-align:left}
    th{background:#15394f;color:white}tr:nth-child(even){background:#edf5f5}tr:hover td{background:#f8eddb}
    small,a{color:#17665e}b{color:#953d19}@media print{table{font-size:10px}td,th{padding:4px}}
    </style><small>OPEN-SCIENTISTTWO　 /　 DEVELOPMENT　 /　 V0–V5</small>
    <h1>起身稳定性与完成确认</h1>
    <p><b>主指标为未提前报站且在 300 ms 内确认 Standing 的比例。</b>
    V0 复现 U2，V1 连续三步，V2 双阈值，V3 初始行走限制，V4 双腿与方向融合，V5 自适应确认。只调整 T4 的坐姿输出。</p>
    <p>SAFER 验证侧 4 人的 6 次起身 × 5 种子。起点为 Standing 标签首步，连续三步正确后确认。每步 40 ms，300 ms 内对应至多 280 ms。超时按 1280 ms。提前指标签前可用 1–6 步中曾输出站立。严格达标排除提前报站，持续达标再要求确认后至观察末无回退。</p>''']
    for case,name in (("clean","正常起身"),("pose","连续缺失 8 步")):
        html.append("<h2>"+name+" · 30 条预测序列</h2>")
        html.append(table(["组","均值 ms","中位 ms","P95 ms","≤300","提前","严格达标","持续达标","前 8 步误走 / 240"],
            [[u["arm"],*[f"{u[k]:.1f}" for k in ("mean_ms","median_ms","p95_ms")],
              *[u[k] for k in ("within_300","any_pre","clean_hit","stable_hit","walk8")]]
             for u in whole if u["case"]==case]))
        html.append("<p>前 8 步为 Standing 标注后 0–280 ms。另列标注前、按事件及确认后的表现。持续达标要求观察期内不再离开站立。</p>")
        html.append(table(["组","严格达标率","标注前误走","前8步误走率","出现误走的序列","较 V0 新达标","较 V0 失去达标"],
            [[u["arm"],f"{u['clean_hit']/30:.1%}",f"{u['pre_walk']}/{u['pre_steps']}",f"{u['walk8']/240:.2%}",u["walk_trials"],
              *[sum(r["hit_delta"]==v for r in paired if r["case"]==case and r["arm"]==u["arm"]) for v in (1,-1)]]
             for u in whole if u["case"]==case]))
        html.append("<p>每次起身的严格达标数 / 5 及平均确认时间，单位为毫秒。</p>")
        html.append(table(["事件",*ARMS],[[event,*[f"{u['clean_hit']}/5 · {u['mean_ms']:.0f}" for u in per
                  if u["case"]==case and u["event"]==event]] for event in events]))
    html.append("<h2>走站互转 · 28 次 × 5 种子</h2><p>每个条件下有 4480 个标签后预测步。按相同事件和种子分别对照 T4 与 V0。</p>")
    html.append(table(["条件","组","与 T4 不同步数","与 V0 不同步数","较 T4 正确步数变化","较 T4 确认时间变化次数"],
        [[case,arm,*[sum(r[k] for r in group) for k in ("vs_t4","vs_v0","correct_delta")],
          sum(r["delta_ms"]!=0 for r in group)]
         for case in ("clean","pose") for arm in ARMS
         for group in [[r for r in ws if r["case"]==case and r["arm"]==arm]]]))
    html.append("<h2>起身直接行走 · 10 次 × 5 种子</h2><p>此处目标为 Walking。提前表示标签之前已经报走。</p>")
    html.append(table(["条件","组","平均 ms","≤300 / 50","提前 / 50","前 8 步误站 / 400"],
        [[r["case"],r["arm"],f"{float(r['mean_ms']):.1f}",r["within_300"],r["any_pre"],r["stand8"]]
         for r in speed if r["action"]=="Sitting->Walking"]))
    html.append("<h2>Semantic2D · 151 窗</h2><p>同窗同种子比较。坐姿损失是相对 T4 减少的正确坐姿预测数，覆盖固定。走站互判分母包含未输出。</p>")
    html.append(table(["组","走→站","站→走","互判","坐姿召回","覆盖率","Macro-F1","坐姿损失"],
        [[u["arm"],*[f"{float(u[k]):.2%}" for k in ("walk_stand","stand_walk","swap_rate","sit_recall","coverage","macro_f1")],
          u["sit_lost"]] for u in data if u["subset"]=="All"]))
    html.append("<h2>稳定对照与计算成本</h2><p>变化按相对 V0 的逐步差异统计。起身初段仅有 5 个可用片段。GPU 单窗计时不含检测、跟踪、姿态与雷达预处理。SAFER 无同步雷达。</p>")
    def count(arm,label):
        group=[r for r in stable if r["arm"]==arm and r["label"]==label]
        return str(sum(int(r["new_release"]) for r in group))+" / "+str(sum(int(r["total"]) for r in group))
    html.append(table(["组","稳定坐姿变化","起身初段变化","单窗中位 ms","P95 ms"],
       [[r["arm"],count(r["arm"],"Sitting->Sitting"),count(r["arm"],"getting_up"),
         f"{float(r['median_ms']):.2f}",f"{float(r['p95_ms']):.2f}"] for r in times]))
    html.append("<h2>正常起身逐步预测</h2><p>0 行走，1 站立，2 坐姿。每个数字代表 40 ms，右侧共 32 步。标签前的可用历史长度因轨迹连续性而异。</p>")
    html.append(table(["事件","组","种子","标签前","标签后","确认 ms"],
        [[r["event"],r["arm"],r["seed"],r["pre"],r["trace"],r["ms"]] for r in rises
          if r["case"]=="clean" and r["arm"] in ARMS]))
    html.append('<p><a href="paired.csv">配对变化</a> · <a href="rise_checks.csv">主指标</a> · <a href="summary.csv">分类汇总</a> · <a href="rise_by_event.csv">逐事件</a> · <a href="transition_details.csv">全部转换</a> · <a href="controls.csv">稳定对照</a> · <a href="../'+timing.name+'/timing.csv">计算耗时</a></p></html>')
    target=first/"index.html"
    target.write_text("\n".join(html),encoding="utf-8")
    print("PASS",target)


if __name__=="__main__":
    build(*(Path(p).resolve() for p in sys.argv[1:]))
