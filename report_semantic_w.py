"""Verify the W runs and build a local event-level speed and safety report."""
import sys
from pathlib import Path
import numpy as np
from run_semantic_w import ROOT,t
from semantic_w_eval import LOCK
from semantic_w_policy import ARMS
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


from report_semantic_v import event_metrics


def build(first,second):
    t.require(first!=second and verify(first,"full")==verify(second,"full"),"Replay changed")
    detail=rows(first/"transition_details.csv")
    flags=rows(first/"flags.csv")
    controls=rows(first/"controls.csv")
    keys={(r["case"],r["arm"],r["seed"],r["event"]) for r in detail}
    t.require(len(keys)==len(detail)==3420,"Incomplete transition pairs")
    refs={(r["case"],r["seed"],r["event"]):r for r in detail if r["arm"]=="W0"}
    summary,paired,events=[],[],[]
    for r in detail:
        old=refs[r["case"],r["seed"],r["event"]]
        y={"Walking":"0","Standing":"1","Sitting":"2"}[r["action"].split("->")[1]]
        a,b=old["trace"].split(),r["trace"].split()
        t.require(len(a)==len(b)==32 and r["action"]==old["action"],"Mismatched trial")
        paired.append(dict(case=r["case"],arm=r["arm"],seed=r["seed"],event=r["event"],action=r["action"],
            delay_delta=int(r["ms"])-int(old["ms"]),before_delta=int(r["any_pre"])-int(old["any_pre"]),
            changed=sum(s!=u for s,u in zip(a,b)),improved=sum(s!=y and u==y for s,u in zip(a,b)),
            worsened=sum(s==y and u!=y for s,u in zip(a,b))))
    write_rows(first/"paired.csv",paired)
    for case in ("clean","pose"):
        for arm in ARMS:
            subset=[r for r in detail if r["case"]==case and r["arm"]==arm]
            rise=[r for r in subset if r["action"]=="Sitting->Standing"]
            depart=[r for r in subset if r["action"]=="Sitting->Walking"]
            main=[r for r in rise if int(r["event"])==15]
            t.require(len(main)==5 and len(rise)==30 and len(depart)==50,"Bad cohort")
            local=[r for r in flags if r["case"]==case and r["arm"]==arm]
            anchor=[r for r in local if r["event"]=="15" and 0<=int(r["step"])<8]
            ontime=[int(r["step"]) for r in anchor if float(r["relative_ms"])<=300]
            t.require(ontime==list(range(7)),"Annotation clock changed")
            for event in sorted(set(int(r["event"]) for r in rise)):
                group=[r for r in rise if int(r["event"])==event]
                metrics=event_metrics(group)
                events.append(dict(case=case,arm=arm,event=event,**metrics,
                  annotated_hit=sum(bool(r["pts_ms"]) and float(r["pts_ms"])<=300 and r["any_pre"]=="0" for r in group)))
            m=event_metrics(main)
            all_rises=event_metrics(rise)
            walk=[r for r in controls if r["arm"]==arm and r["label"]=="Walking->Walking"]
            p=[r for r in paired if r["arm"]==arm and r["case"]==case and r["action"]=="Sitting->Walking"]
            summary.append(dict(case=case,arm=arm,**m,
                annotated_walk=sum(r["trace"].split()[:7].count("0") for r in main),
                annotated_mean=np.mean([float(r["pts_ms"]) for r in main]),
                annotated_hit=sum(float(r["pts_ms"])<=300 and r["any_pre"]=="0" for r in main),
                rise_hit=all_rises["clean_hit"],rise_stable=all_rises["stable_hit"],rise_ms=all_rises["mean_ms"],
                depart_ms=np.mean([int(r["ms"]) for r in depart]),
                depart_within=sum(int(r["ms"])<=300 for r in depart),
                depart_early=sum(int(r["any_pre"]) for r in depart),
                depart_later=sum(r["delay_delta"]>0 for r in p),
                depart_frames=sum(r["trace"].split().count("0") for r in depart),
                depart_losses=sum(r["worsened"] for r in p),
                stable_walk=sum(int(r["walking"]) for r in walk),stable_n=sum(int(r["total"]) for r in walk),
                modified=sum(int(r["modified"]) for r in local),
                filtered_events=len(set(r["event"] for r in local if int(r["modified"]))),
                overrides=sum(int(r["overrides"]) for r in local)))
    write_rows(first/"rise_by_event.csv",events)
    write_rows(first/"paired_summary.csv",summary)
    html=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>W0–W5 · 历史框运动</title><style>
    body{font:16px/1.65 system-ui,"Microsoft YaHei",sans-serif;color:#153449;margin:32px auto;max-width:1120px;padding:0 3%}
    h2{border-top:2px solid #227c73;padding-top:13px;margin-top:32px;font-size:22px}
    p{max-width:960px}table{border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums;white-space:nowrap;display:block;overflow:auto}
    td,th{padding:7px 10px;text-align:right}td:first-child,th:first-child{text-align:left}
    th{background:#15394f;color:white}tr:nth-child(even){background:#ecf4f4}tr:hover td{background:#faeed9}
    small,a{color:#13685e}b{color:#90391a} .step{display:inline-block;font-size:13px;text-align:center;width:21px;margin:1px;border-radius:3px}
    .c0{background:#ffd0aa}.c1{background:#bce8db}.c2{background:#dae0eb}.end{border-right:3px solid #15394f}
    </style><small>OPEN-SCIENTISTTWO　 /　 SAFER · UP-FALL · SEMANTIC2D</small>
    <h1>W0–W5　起身前的框运动如何影响站定？</h1>
    <p><b>W4 在正常回放中减少 18 次误走，仍有 4 个种子在确认后回退。</b> W5 的 5 次提前报站都发生在标签前 7 ms。该事件只提供一步有效的标签前历史。</p>
    <p>W0 复现 V5。W1 消除纵向突跳，W2 用肩髋运动核实突跳，W3 按可靠性融合，W4 在运动趋稳时衰减较早位移，W5 追加站定判决。未用动作边界或事件编号决定过滤。</p>
    <p>第 15 号只有一次真实起身。五次回放来自五个模型种子。以标签后首个样本计时，前 8 步为 0–280 ms。首个样本比标注晚 33 ms，按标注后 300 ms 截断只有 7 步。连续第三步正确才确认，提前报站者不计入严格达标。</p>''']
    for case,title in (("clean","原始观测"),("pose","边界前后各遮挡 4 步骨架")):
        subset=[r for r in summary if r["case"]==case]
        html.append("<h2>"+title+" · 第 15 号</h2>")
        html.append(table(["组","首8步误走","误走率","滞留坐姿","提前 / 5","平均 ms","严格达标 / 5","回退 / 5","标注后误走","标注达标 / 5"],
            [[r["arm"],str(r["walk8"])+"/40",f'{r["walk8"]/40:.1%}',r["sit8"],r["any_pre"],round(r["mean_ms"]),r["clean_hit"],r["after_drop"],
              str(r["annotated_walk"])+"/35",r["annotated_hit"]] for r in subset]))
        html.append("<h3>全部 6 次站定与 10 次直接起步</h3>")
        html.append(table(["组","站定均值 ms","严格 / 30","持续 / 30","起步均值 ms","按时 / 50","提前 / 50","比 W0 慢 / 50","判走步 / 1600","修改窗口","追加改判"],
            [[r["arm"],round(r["rise_ms"],1),*[r[k] for k in ("rise_hit","rise_stable","depart_ms","depart_within","depart_early","depart_later","depart_frames","modified","overrides")]] for r in subset]))
        html.append("<details><summary>展开第 15 号全部种子逐步输出</summary><p>分隔线为首 8 步结束。橙色为行走，绿色为站立，灰色为坐姿。</p>")
        for r in detail:
            if r["case"]!=case or r["event"]!="15":
                continue
            html.append('<div style="overflow:auto;white-space:nowrap">'+r["arm"]+' · '+r["seed"]+'　'+''.join(
                '<span class="step c'+u+(' end' if i==7 else '')+'">'+"走站坐"[int(u)]+'</span>' for i,u in enumerate(r["trace"].split()))+'</div>')
        html.append("</details>")
    html.append("<h2>稳定行走与多模态窗口</h2><p>SAFER 转换回放无雷达。稳定片段为原始观测。Semantic2D 保持雷达证据与轨迹资格不变。</p>")
    html.append(table(["组","稳定行走 / 1485","Walking 召回","Standing 召回","Sitting 召回","走站互判","覆盖率","Macro-F1"],
        [[r["arm"],summary[i]["stable_walk"],*[f"{float(r[k]):.2%}" for k in ("walk_recall","stand_recall","sit_recall","swap_rate","coverage","macro_f1")]]
         for i,r in enumerate(u for u in rows(first/"summary.csv") if u["subset"]=="All")]))
    html.append("<p>只在两次转换事件中实际修改过位移。第 36 号直接行走在一个种子中增加一次短暂误站，首次确认时间未变。整体稳定性提升仍需在未参与设计的样本上确认。</p>")
    html.append(' · '.join('<a href="'+f+'.csv">'+label+'</a>' for f,label in
                (("paired_summary","两种时钟"),("paired","配对变化"),("transition_details","逐帧预测"),
                 ("flags","触发记录"),("rise_by_event","起身事件"),("controls","稳定对照"),("summary","多模态分类"))))
    target=first/"index.html"
    target.write_text("\n".join(html)+"</html>",encoding="utf-8")
    print("PASS",target)


if __name__=="__main__":
    build(*(Path(p).resolve() for p in sys.argv[1:]))
