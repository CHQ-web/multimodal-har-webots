"""Verify paired X runs and report full sequences separately from event clips."""
import sys
from pathlib import Path
import numpy as np
from run_semantic_x import t,ROOT
from semantic_x_eval import LOCK
from semantic_x_policy import ARMS
from report_semantic_r import rows,table
from report_semantic_v import event_metrics
from train_safer_gcn_tcn import write_rows


def verify(folder,task):
    t.require(folder.parent==ROOT.resolve(),"Result directory")
    ref=t.read(folder/"verification.json")
    t.require(ref["engine"]==t.REV and ref["status"]=="PASS" and ref["task"]==task and
              not ref["test_used"] and ref["reference"]==LOCK,"Receipt")
    for k,h in ref["files"].items():
        t.checked(folder/k,h)
    for k,h in ref["code"].items():
        t.checked(t.HERE/k,h)
    return ref


def total(group,k):
    return sum(int(r[k]) for r in group)


def build(first,second,long,extra=None):
    a=verify(first,"full")
    t.require(first!=second and a==verify(second,"full"),"Replay not identical")
    b=verify(long,"stream")
    t.require(a["seeds"]==b["seeds"] and b["frames"]==51638,"Stream cohort")
    records=rows(first/"transition_details.csv")
    controls=rows(first/"controls.csv")
    base={(r["case"],r["seed"],r["event"]):r for r in records if r["arm"]=="X0"}
    t.require(len(records)==3420 and len(base)==570 and
              len({(r["case"],r["arm"],r["seed"],r["event"]) for r in records})==3420,"Trial count")
    paired=[]
    for r in records:
        key=r["case"],r["seed"],r["event"]
        old=base[key]
        y={"Walking":"0","Standing":"1","Sitting":"2"}[r["action"].split("->")[1]]
        p,q=old["trace"].split(),r["trace"].split()
        diffs=[k for k in range(32) if p[k]!=q[k]]
        t.require(all(p[k]=="0" and q[k]=="1" for k in diffs),"Invalid edit")
        if r["action"]=="Sitting->Standing" and r["arm"] in ("X3","X5"):
            t.require(old["ms"]==r["ms"] and old["pre"]==r["pre"],"Changed anchor")
        paired.append(dict(case=r["case"],seed=r["seed"],event=r["event"],arm=r["arm"],action=r["action"],
            delta_ms=int(r["ms"])-int(old["ms"]),edits=len(diffs),changed_steps=" ".join(map(str,diffs)),
            gained=sum(q[k]==y for k in diffs),lost=sum(p[k]==y for k in diffs)))
    write_rows(first/"paired.csv",paired)
    results=[]
    for case in ("clean","pose"):
        for arm in ARMS:
            def matching(data):
                return [r for r in data if r["arm"]==arm and r["case"]==case]
            g=matching(records)
            pp=matching(paired)
            rise=[r for r in g if r["action"]=="Sitting->Standing"]
            focus=[r for r in rise if int(r["event"])==15]
            t.require(len(focus)==5 and len(rise)==30,"Rise cohort")
            m=event_metrics(focus)
            rm=event_metrics(rise)
            obj=dict(case=case,arm=arm,**m,post_walk=total(focus,"ref_post_walk"),
                post_n=total(focus,"ref_post_n"),post_runs=total(focus,"post_walk_runs"),
                post_trials=sum(int(r["ref_post_walk"])>0 for r in focus),
                annotation_mean=np.mean([float(r["pts_ms"]) for r in focus]),
                annotation_hit=sum(float(r["pts_ms"])<=300 and r["any_pre"]=="0" for r in focus),
                rise_ms=rm["mean_ms"],rise_strict=rm["clean_hit"],rise_stable=rm["stable_hit"],
                rise_walk_back=total(rise,"walk_back"),rise_any_revert=total(rise,"revert"))
            for source,prefix in (("Sitting","direct"),("Standing","start")):
                action=source+"->Walking"
                items=[r for r in g if r["action"]==action]
                pairs=[r for r in pp if r["action"]==action]
                obj.update({prefix+"_ms":np.mean([int(r["ms"]) for r in items]),
                            prefix+"_frames":sum(r["trace"].split().count("0") for r in items),
                            prefix+"_slower":sum(int(r["delta_ms"])>0 for r in pairs),
                            prefix+"_miss":sum(int(r["ms"])==1280 for r in items)})
            w=[r for r in controls if r["arm"]==arm and r["label"]=="Walking->Walking"]
            obj.update(stable_walk=total(w,"walking"),stable_n=total(w,"total"),changed=total(pp,"edits"),
                       gained=total(pp,"gained"),lost=total(pp,"lost"))
            results.append(obj)
    write_rows(first/"stability.csv",results)
    cont=rows(long/"continuous.csv")
    ev=rows(long/"stream_events.csv")
    ref={(r["video"],r["seed"],r["start"]):r for r in ev if r["arm"]=="X0"}
    stream=[]
    for arm in ARMS:
        data=[r for r in cont if r["arm"]==arm]
        valid=[r for r in ev if r["arm"]==arm and r["complete"]=="1"]
        counts={k:total(data,k) for k in data[0] if k not in ("seed","arm","video")}
        for name,old in (("direct","2"),("start","1")):
            group=[r for r in valid if r["target"]=="0" and r["old"]==old]
            counts[name+"_n"]=len(group)
            counts[name+"_ms"]=np.mean([int(r["delay_ms"]) for r in group]) if group else None
            counts[name+"_slower"]=sum(int(r["delay_ms"])>int(ref[r["video"],r["seed"],r["start"]]["delay_ms"]) for r in group)
        counts["walk_rate"]=counts["correct_walk"]/counts["walk"]
        counts["stand_rate"]=counts["correct_stand"]/counts["stand"]
        counts["covered_accuracy"]=sum(counts["correct_"+k] for k in ("walk","stand","sit"))/counts["scored"]
        stream.append(dict(arm=arm,**counts))
    write_rows(first/"long_summary.csv",stream)
    html=render(records,results,stream,long)
    if extra is not None:
        c=t.read(extra/"verification.json")
        t.require(extra.parent==ROOT.resolve() and c["status"]=="PASS" and not c["test_used"]
            and c["task"]=="exploratory" and c["engine"]==t.REV
            and c["short"]==t.checksum(first/"verification.json")
            and c["stream"]==t.checksum(long/"verification.json"),"Check provenance")
        t.checked(t.HERE/"check_semantic_x.py",c["script"])
        for k,h in c["files"].items():
            t.checked(extra/k,h)
        cs=rows(extra/"stream_check.csv")
        short=rows(extra/"short_check.csv")
        t.require(len(cs)==20 and len(short)==570 and total(short,"vs_x5")==0,"Check mismatch")
        losses=total(cs,"losses")
        gains=total(cs,"gains")
        correct=total(cs,"correct_walk")
        n=stream[0]["walk"]
        more=f"""<h2>事后探索 · 增加躯干起身条件</h2>
        <p>看到第 4 段的误站后，另行要求 W4 已有的躯干上升与趋稳信号。
        全部 570 条短片段回放与 X5 逐步相同。长视频行走正确 {correct}/{n}，
        相对 X0 共纠正 {gains} 个有标签预测，新增错误 {losses} 个。此结果不能作为独立验证。</p>
        <a href="../{extra.name}/edits.csv">逐帧改判复核</a></html>"""
        html=html.replace("</html>",more)
    path=first/"index.html"
    path.write_text(html,encoding="utf-8")
    print("PASS",path)


def render(records,results,stream,long):
    h=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>X0–X5 · 确认后稳定性</title><style>
    body{font:16px/1.65 system-ui,"Microsoft YaHei",sans-serif;color:#153449;margin:32px auto;max-width:1120px;padding:0 3%}
    h2{border-top:2px solid #227c73;padding-top:13px;margin-top:32px;font-size:22px}
    p{max-width:960px}table{border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums;white-space:nowrap;display:block;overflow:auto}
    td,th{padding:7px 10px;text-align:right}td:first-child,th:first-child{text-align:left}
    th{background:#15394f;color:white}tr:nth-child(even){background:#ecf4f4}tr:hover td{background:#faeed9}
    small,a{color:#13685e}b{color:#90391a}.step{display:inline-block;font-size:13px;text-align:center;width:21px;margin:1px;border-radius:3px}
    .c0{background:#ffd0aa}.c1{background:#bce8db}.c2{background:#dae0eb}.end{border-right:3px solid #15394f}
    </style><small>OPEN-SCIENTISTTWO　 /　 SAFER · UP-FALL　/　开发集</small>
    <h1>站定后，系统还会把人判成行走吗？</h1>
    <p><b>第 15 号正常起身中，X3 和 X5 消除了 W4 确认后的 6 次误走，平均确认时间仍为 192 ms。</b>
    长视频中，两组各少识别了 6 个原本正确的行走帧与种子组合。短片段和长视频重复使用同一批人的录像。</p>
    <p>X0 复现 W4。X1、X2 全局容忍一或两步。X3 仅在 W4 提示历史位移不可靠时容忍两步。
    X4 全局按运动证据解除保持。X5 合并 X3 与 X4。只有原始连续 3 步站立才可启动，遇到坐姿、未输出或轨迹中断立即清空。</p>
    <p>起点为首个站立样本。连续三步正确时确认，未确认按 1280 ms。严格达标要求未提前且 300 ms 内确认，持续达标还要求后续 32 步观察期内不回退。
    第 15 号首样本晚于标注 33 ms，只有一步有效的标签前历史。回退步数统一从 X0 确认之后计数。</p>''']
    for case,title in (("clean","原始观测"),("pose","模拟连续 8 步骨架缺失")):
        items=[r for r in results if r["case"]==case]
        h.append("<h2>"+title+" · 第 15 号单次起身 × 5 种子</h2>")
        h.append(table(["组","回退 / 5","误走步 / 观察步","均值 ms","标注起算 ms","严格 / 5","按标注达标 / 5","持续 / 5"],
            [[r["arm"],r["post_trials"],f'{r["post_walk"]}/{r["post_n"]}',r["mean_ms"],r["annotation_mean"],r["clean_hit"],r["annotation_hit"],r["stable_hit"]] for r in items]))
        h.append("<details open><summary>逐步输出 · 橙色为行走，绿色为站立，竖线为连续第三次站立</summary>")
        for r in records:
            if r["case"]!=case or r["event"]!="15":
                continue
            h.append('<div style="overflow:auto;white-space:nowrap">'+r["arm"]+' · '+r["seed"]+'　'+''.join(
                '<span class="step c'+u+(' end' if i*40==int(r["ms"]) else '')+'">'+"走站坐"[int(u)]+'</span>' for i,u in enumerate(r["trace"].split()))+'</div>')
        h.append("</details><h3>全部起身与真实行走对照</h3>")
        h.append(table(["组","站定均值 ms","严格 / 30","持续 / 30","起身走 ms","变慢 / 50","站转走 ms","变慢 / 70","稳定行走 / 1485"],
           [[r["arm"],round(r["rise_ms"],1),r["rise_strict"],r["rise_stable"],round(r["direct_ms"],1),r["direct_slower"],
             round(r["start_ms"],1),r["start_slower"],r["stable_walk"]] for r in items]))
    h.append("<h2>四段长视频 · 51,638 帧</h2><p>连续回放不按动作边界重置。仅对已标注且有输出的帧计分，计数跨五个种子累加。稳定动作对照只用原始观测。Semantic2D 离散窗口仅复核 W4，不作为连续状态评估。</p>")
    h.append(table(["组","行走召回","站立召回","准确率","标签切换","纠正","新增错误","起身走变慢","站转走变慢"],
       [[r["arm"],*[f'{r[k]:.3%}' for k in ("walk_rate","stand_rate","covered_accuracy")],
         r["changes"],r["gains"],r["losses"],f'{r["direct_slower"]}/{r["direct_n"]}',f'{r["start_slower"]}/{r["start_n"]}'] for r in stream]))
    h.append('<p><a href="stability.csv">诊断汇总</a> · <a href="paired.csv">配对复核</a> · <a href="transition_details.csv">逐步预测</a> · <a href="long_summary.csv">连续统计</a> · <a href="../'+long.name+'/stream_events.csv">长视频事件</a></p></html>')
    return "\n".join(h)


if __name__=="__main__":
    build(*(Path(p).resolve() for p in sys.argv[1:]))
