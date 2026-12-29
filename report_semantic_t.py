"""Verify the T runs, bootstrap scene/track clusters and audit early rise decisions."""
import sys
from pathlib import Path
import numpy as np
from run_semantic_t import ROOT,t
from semantic_t_eval import LOCK
from semantic_t_policy import ARMS,CONTROL
from report_semantic_r import rows,table
from train_safer_gcn_tcn import write_rows


def check(path,task):
    t.require(path.parent==ROOT.resolve(),"Result path")
    v=t.read(path/"verification.json")
    t.require(v["task"]==task and v["status"]=="PASS" and not v["test_used"] and
              v["reference"]==LOCK and v["engine"]==t.REV,"Receipt")
    for folder,key in ((path,"files"),(t.HERE,"code")):
        for k,h in v[key].items():
            t.checked(folder/k,h)
    return v


def paired(d):
    # Keep every window and every model seed for each resampled scene/track.
    rng=np.random.default_rng(603)
    y,p=d["y"],d["pred"]
    who,scene=d["track"],d["scene"]
    draws=np.zeros((10000,len(y)),dtype=np.float64)
    for v in np.unique(scene):
        ix=scene==v
        keys,inv=np.unique(who[ix],return_inverse=True)
        draws[:,ix]=rng.multinomial(len(keys),np.ones(len(keys))/len(keys),len(draws))[:,inv]
    for ref,arm in ((0,2),(0,4),(2,3),(3,4),(6,4),(4,5)):
        for name,mask,err in (("swap",y<2,(p>=0)&(p<2)&(p!=y)),("upright_error",y<2,p!=y),
                              ("sit_recall",y==2,p==2),("correct",y>=0,p==y)):
            w=draws[:,mask]
            delta=err[arm][:,mask].mean(0)-err[ref][:,mask].mean(0)
            den=w.sum(1)
            vals=(w@delta)[den>0]/den[den>0]
            lo,hi=np.percentile(vals,[2.5,97.5])
            yield dict(reference=d["arms"][ref],arm=d["arms"][arm],metric=name,
                       delta_pp=100*delta.mean(),lower_pp=100*lo,upper_pp=100*hi,draws=len(vals))


def rises(first):
    data=rows(first/"transition_details.csv")
    for case in ("clean","pose"):
        for arm in ARMS+(CONTROL,):
            select=[r for r in data if r["arm"]==arm and r["action"]=="Sitting->Standing" and r["case"]==case]
            x=np.stack([np.fromstring(r["trace"],sep=" ",dtype=int) for r in select])
            t.require(x.shape==(30,32),"Rise cohort")
            v=x[:,:8]
            yield dict(case=case,arm=arm,ticks=v.size,walking=(v==0).sum(),standing=(v==1).sum(),
                sitting=(v==2).sum(),first_8_all_sitting=(v==2).all(1).sum(),
                mean_sit_run_ms=40*np.cumprod(x==2,axis=1).sum(1).mean())


def build(first,second,timing):
    t.require(len({first,second,timing})==3,"Separate runs required")
    a,b,c=[check(p,task) for p,task in zip((first,second,timing),("full","full","timing"))]
    t.require(a==b and a["matched"]==1510,"Repeat mismatch")
    for k,h in a["files"].items():
        if not k.startswith("transition"):
            t.require(c["files"][k]==h,"Timing cohort mismatch")
    with np.load(first/"predictions.npz") as d:
        intervals=list(paired(d))
        diff=[]
        for i in np.flatnonzero((d["pred"]!=d["pred"][0]).any((0,1))):
            diff.append([d["window"][i],d["y"][i],
                         *["".join(str(j) if j>=0 else "–" for j in p[:,i]) for p in d["pred"]]])
    hold=list(rises(first))
    write_rows(first/"track_bootstrap.csv",intervals)
    write_rows(first/"rise_audit.csv",hold)
    data=rows(first/"summary.csv")
    speed=rows(first/"transitions.csv")
    timing_data={r["arm"]:r for r in rows(timing/"timing.csv")}
    def delay(arm,case,action):
        v,=[r for r in speed if r["arm"]==arm and r["action"]==action and r["case"]==case]
        return f"{float(v['mean_ms']):.1f} / {v['miss']}"
    html=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>T0–T5 · Semantic2D</title><style>
    body{font:16px/1.65 system-ui,"Microsoft YaHei",sans-serif;color:#183246;margin:3% auto;max-width:1130px;padding:0 3%}
    h2{border-top:2px solid #24786f;padding-top:16px;margin-top:34px;font-size:21px}
    p{max-width:980px}table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums;white-space:nowrap;display:block;overflow:auto}
    td,th{padding:7px 12px;text-align:right}td:first-child,th:first-child{text-align:left}
    th{background:#15394f;color:white}tr:nth-child(even){background:#edf5f5}tr:hover td{background:#f8eddb}
    small,a{color:#17665e}b{color:#953d19}@media print{table{font-size:10px}td,th{padding:4px}}
    </style><small>OPEN-SCIENTISTTWO　 /　 SEMANTIC2D　 /　 DEVELOPMENT</small>
    <h1>分层动作识别与自适应步态门控</h1>
    <p><b>T4 的三分类 Macro-F1 最高，T2 保留了基线的起身响应。</b> 五个冻结种子复用同一批窗口。T4 相比 T3 只改变一个窗口，需在新场景验证。</p>
    <p>T0 原 M10，T1 固定步态分数，T2 保护原坐姿决定，T3 先判坐姿再判走站，T4 学习步态权重，T5 再调整雷达贡献。
    constant 使用训练侧平均步态权重。输出资格保持固定。走站互判率以全部真实走站窗口为分母。误报坐姿按五个种子累计。</p>''']
    for name,title in (("All","全部"),("Floors","工程楼"),("Lobby","大厅")):
        group=[u for u in data if u["subset"]==name]
        html.append(f"<h2>{title} · {group[0]['n']} 窗</h2>")
        keys="walk_stand stand_walk swap_rate sit_recall coverage macro_f1".split()
        html.append(table(["组","走→站","站→走","互判","坐姿召回","覆盖率","Macro-F1","误报坐姿","全部走站错误"],
            [[u["arm"],*[f"{float(u[k]):.2%}" for k in keys],u["sit_fp"],u["upright_errors"]] for u in group]))
    html.append("<h2>动作转换与计算开销</h2><p>SAFER 验证集 57 次动作切换、6 次起身，25 Hz。连续三次正确确认，未确认计 1280 ms。各转换列为均值毫秒 / 未确认次数。SAFER 无雷达，T5 回退到 T4。RTX 4050 的单窗计时不含检测、骨架和雷达预处理。</p>")
    html.append(table(["组","正常","起身","缺失 8 步","起身缺失 8 步","单窗中位 / P95 ms"],
        [[arm,*[delay(arm,case,act) for case in ("clean","pose") for act in ("all","Sitting->Standing")],
          " / ".join(f"{float(timing_data[arm][k]):.2f}" for k in ("median_ms","p95_ms"))] for arm in ARMS]))
    html.append("<h2>起身后前 8 步</h2><p>每组 6 次起身 × 5 个种子 × 8 步。末列表示 30 条序列中前八步均判为坐姿的条数。</p>")
    html.append(table(["条件","组","行走","站立","坐姿","持续坐姿"],
        [[u[k] for k in ("case","arm","walking","standing","sitting","first_8_all_sitting")] for u in hold]))
    html.append("<h2>走站互判率的配对变化</h2><p>按场景分层，以轨迹为单位有放回抽样一万次。保留整条轨迹的所有窗口及五个种子。单位为百分点，负值表示下降。区间只反映现有轨迹的抽样波动。</p>")
    html.append(table(["参照","组","变化","2.5%","97.5%"],
        [[u["reference"],u["arm"],*[f"{u[k]:.2f}" for k in ("delta_pp","lower_pp","upper_pp")]]
         for u in intervals if u["metric"]=="swap"]))
    html.append("<h2>有变化的窗口</h2><p>每个数字对应一个种子，0 行走，1 站立，2 坐姿，横线表示无输出。</p>")
    html.append(table(["窗口","标签",*ARMS,CONTROL],diff))
    html.append('<p><a href="summary.csv">指标</a> · <a href="paired.csv">配对变化</a> · <a href="reliability.csv">门控</a> · <a href="transitions.csv">切换</a> · <a href="../'+timing.name+'/timing.csv">耗时</a></p></html>')
    path=first/"index.html"
    path.write_text("\n".join(html),encoding="utf-8")
    print("PASS",path)


if __name__=="__main__":
    build(*(Path(p).resolve() for p in sys.argv[1:]))
