"""Verify independent runs and write a local, self-contained R report."""
import csv
import sys
from html import escape
from pathlib import Path
import numpy as np
from run_semantic_r import ROOT,ARMS,t,WSHA,RSHA


def check(folder,mode):
    t.require(folder.parent==ROOT.resolve(),"Result directory")
    v=t.read(folder/"verification.json")
    t.require(v["status"]=="PASS" and v["task"]==mode and not v["test_used"]
              and v["engine"]==t.REV and v["warning"]==WSHA and v["radar"]==RSHA,"Bad receipt")
    for k,h in v["files"].items():
        t.checked(folder/k,h)
    for k,h in v["code"].items():
        t.checked(t.HERE/k,h)
    return v


def rows(path):
    with path.open(encoding="utf-8-sig") as fp:
        return list(csv.DictReader(fp))


def table(head,body):
    def cells(tag,values):
        return "<tr>"+"".join(f"<{tag}>{escape(str(v))}</{tag}>" for v in values)+"</tr>"
    return "<table><thead>"+cells("th",head)+"</thead><tbody>"+"".join(cells("td",r) for r in body)+"</tbody></table>"


def build(first,second,timing):
    t.require(len({first,second,timing})==3,"Provide two distinct full runs and one timing run")
    a,b,c=[check(p,m) for p,m in zip((first,second,timing),("full","full","timing"))]
    t.require(a==b and a["matched"]==755,"Unstable replay")
    for k in ("summary.csv","per_seed.csv","by_window.csv","predictions.npz","confusion.json"):
        t.require(c["files"][k]==a["files"][k],"Timing cohort mismatch")
    with np.load(first/"predictions.npz") as f:
        y,p,r,edits=f["y"],f["pred"],f["risk"][:,-1],f["edits"].sum(1)
        err=((y<2)&(p[0]>=0)&(p[0]<2)&(p[0]!=y)).any(0)
        changed=(p!=p[0]).any(axis=(0,1))
        detail=[[f["window"][i],int(y[i]),f"{r[i]:.3f}",int(edits[i]),
                 " ".join(map(str,p[0,:,i]))," ".join(map(str,p[5,:,i]))] for i in np.flatnonzero(err|changed)]
    summary=rows(first/"summary.csv")
    times={r["arm"]:r for r in rows(timing/"timing.csv")}
    delays=rows(first/"transitions.csv")
    html=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>R0–R5 · Semantic2D</title><style>
    body{font:16px/1.65 system-ui,"Microsoft YaHei",sans-serif;color:#183246;margin:4% auto;max-width:1100px;padding:0 3%}
    h2{border-top:2px solid #21786d;padding-top:14px;margin-top:36px;font-size:21px}
    p{max-width:900px}table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums;white-space:nowrap;display:block;overflow:auto}
    td,th{padding:7px 13px;text-align:right}td:first-child,th:first-child{text-align:left}
    th{background:#15394f;color:white}tr:nth-child(even){background:#edf5f5}
    small,a{color:#17665e}b{color:#9b401d} @media print{table{font-size:10px}td,th{padding:4px}}
    </style><small>OPEN-SCIENTISTTWO　 /　 SEMANTIC2D　 /　 DEVELOPMENT</small>
    <h1>预测式视觉可靠性与多模态融合</h1>
    <p><b>保留 R0。</b> 本轮没有减少走站互判，坐姿召回下降集中在同一个窗口。151 个窗口，五个冻结种子。
    走站互判率按全部走站窗口计算，漏输出保留在分母。轨迹和输出条件固定。两次完整回放的文件哈希已核对。</p>
    <p>R0 为 M10。R1 用当前置信度降权，R2 用未来三帧骨架缺失风险降权。R3 加短期关节记忆，R4 加 Q1 优先、Q2 补缺的雷达替换，R5 两项都加。</p>''']
    for name,title in (("All","全部"),("Floors","四层与八层"),("Lobby","大厅")):
        group=[d for d in summary if d["subset"]==name]
        html.append(f"<h2>{title} · {group[0]['n']} 窗</h2>")
        keys="walk_stand stand_walk swap_rate sit_recall coverage macro_f1".split()
        html.append(table(["组","走→站","站→走","走站互判","坐姿召回","覆盖率","Macro-F1","纠正次数","损失次数"],
            [[d["arm"],*[f"{float(d[k]):.2%}" for k in keys],d["fixed"],d["lost"]] for d in group]))
    html.append("<h2>动作转换与计算开销</h2><p>转换来自 SAFER，缺少同步雷达。连续三步正确确认，未确认按 1280 ms 计。每个条件共 57 次转换 × 5 种子。右侧计时使用 RTX 4050 上缓存传感器特征的独立单窗，排除检测、跟踪、姿态和点云提取。</p>")
    def delay(arm,kind):
        d,=[u for u in delays if u["arm"]==arm and u["case"]==kind and u["action"]=="all"]
        return f"{float(d['mean_ms']):.1f} / {d['miss']}"
    html.append(table(["组","正常均值 ms / 未确认","遮挡 8 步均值 ms / 未确认","计算中位 ms","计算 P95 ms"],
        [[arm,delay(arm,"clean"),delay(arm,"pose"),*[f"{float(times[arm][k]):.2f}" for k in ("median_ms","p95_ms")]] for arm in ARMS]))
    html.append(f"""<h2>走站误判与预测变化明细</h2>
    <p>至少一个种子走站互判的 {err.sum()} 窗中，窗末风险超过 0.5 的有 {((r>.5)&err).sum()} 窗，关节记忆介入 {((edits>0)&err).sum()} 窗。
    风险分数未校准。0 行走，1 站立，2 坐姿，−1 无输出。干预数按关节和原始帧累计。</p>""")
    html.append(table(["窗口","真值","末步风险","干预数","R0 各种子","R5 各种子"],detail))
    html.append('<p><a href="summary.csv">指标</a> · <a href="by_window.csv">逐窗</a> · <a href="transitions.csv">转换</a> · <a href="../'+timing.name+'/timing.csv">计时</a> · <a href="verification.json">复核记录</a></p></html>')
    path=first/"index.html"
    path.write_text("\n".join(html),encoding="utf-8")
    print("PASS",path,second.name,timing.name)


if __name__=="__main__":
    build(*(Path(p).resolve() for p in sys.argv[1:]))
