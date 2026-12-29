"""Verify repeated S runs and generate a local result page."""
from pathlib import Path
import sys
import numpy as np
from run_semantic_s import ROOT,t
from semantic_s_policy import ARMS
from report_semantic_r import rows,table
from semantic_three_report import measure
from transition_metrics import confirm
from train_safer_gcn_tcn import write_rows


def restricted(ref,alt):
    """Post hoc control. Only allow a swap between two non-sitting outputs."""
    return np.where(np.isin(ref,[0,1])&np.isin(alt,[0,1]),alt,ref)


def sensitivity(path):
    with np.load(path/"predictions.npz") as d:
        y,ref,alt=d["y"],d["pred"][0],d["pred"][3]
        p=restricted(ref,alt)
        np.testing.assert_array_equal(p==2,ref==2)
        m=[measure(y,u,r)[0] for u,r in zip(p,ref)]
        write_rows(path/"exploratory_seeds.csv",[dict(seed=s,**v) for s,v in zip(d["seeds"],m)])
    paired={}
    for row in rows(path/"transition_details.csv"):
        if row["arm"] in ("S0","S3"):
            key=(row["case"],row["seed"],row["event"],row["action"])
            paired.setdefault(key,{})[row["arm"]]=np.fromstring(row["trace"],sep=" ",dtype=int)
    assert len(paired)==570
    groups={}
    for (case,seed,event,action),tr in paired.items():
        u=restricted(tr["S0"],tr["S3"])
        target=["Walking","Standing","Sitting"].index(action.split("->")[1])
        for name in ("all",action):
            groups.setdefault((case,name),[]).append(40*confirm(u,target,32))
    timing=[dict(case=case,action=name,mean_ms=np.mean(v),median_ms=np.median(v),
                 miss=v.count(1280),trials=len(v)) for (case,name),v in groups.items()]
    write_rows(path/"exploratory_delay.csv",timing)
    clean,pose=[r["mean_ms"] for r in timing if r["action"]=="all"]
    return ("<h2>事后复核 · 只允许走站互换</h2><p>仅在 S0 和 S3 都判为走或站时采用 S3。保留 S0 的所有坐姿与拒答。"
            "这项规则在查看六组结果后提出，尚未独立验证。坐姿召回由规则固定。</p>"+
            table(["互判","坐姿召回","Macro-F1","正常转换 ms","遮挡转换 ms"],
                [[*[f"{np.mean([r[k] for r in m]):.2%}" for k in ("swap_rate","sit_recall","macro_f1")],
                  f"{clean:.1f}",f"{pose:.1f}"]]))


def verify(path,task):
    t.require(path.parent==ROOT.resolve(),"Results directory")
    v=t.read(path/"verification.json")
    t.require(v["task"]==task and v["engine"]==t.REV and not v["test_used"] and
              v["status"]=="PASS","Invalid receipt")
    for k,h in v["code"].items():
        t.checked(t.HERE/k,h)
    for k,h in v["files"].items():
        t.checked(path/k,h)
    return v


def build(cache,first,second,timing):
    t.require(len({cache,first,second,timing})==4,"Four separate runs required")
    verify(cache,"motion")
    a,b,c=[verify(p,m) for p,m in zip((first,second,timing),("full","full","timing"))]
    t.require(a==b and a["matched"]==755 and a["cache"]==c["cache"]==t.checksum(cache/"verification.json"),
              "Replay changed")
    for k in ("summary.csv","per_seed.csv","predictions.npz","by_window.csv","confusion.json",
              "features.npz","heads.json"):
        t.require(a["files"][k]==c["files"][k],"Timing replay changed")
    data=rows(first/"summary.csv")
    times={r["arm"]:r for r in rows(timing/"timing.csv")}
    delays=rows(first/"transitions.csv")
    with np.load(first/"predictions.npz") as d:
        y,p=d["y"],d["pred"]
        a0=p[0]
        errors=(a0>=0)&(a0<2)&(y<2)&(a0!=y)
        changed=(p!=a0).any(axis=(0,1))
        use=changed|errors.any(0)
        detail=[[d["window"][i],int(y[i]),*[("".join(str(k) if k>=0 else "–" for k in arm[:,i]))
                 for arm in p]] for i in np.flatnonzero(use)]
        support=[]
        for label,name in enumerate(("行走","站立","坐姿")):
            m=y==label
            g,r=np.isfinite(d["swing"]),np.isfinite(d["robust"])
            support.append([name,m.sum(),(m&(d["flow_fraction"]>=.8)).sum(),(m&g).sum(),
                            (m&r).sum(),(m&g&r).sum()])
    html=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>S0–S5 · Semantic2D</title><style>
    body{font:16px/1.6 system-ui,"Microsoft YaHei",sans-serif;color:#173447;margin:4% auto;max-width:1120px;padding:0 3%}
    h2{border-top:2px solid #20857c;padding-top:14px;margin-top:36px;font-size:21px}
    p{max-width:920px}table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums;white-space:nowrap;display:block;overflow:auto}
    td,th{padding:7px 12px;text-align:right}td:first-child,th:first-child{text-align:left}
    th{background:#193a51;color:white}tr:nth-child(even){background:#edf5f5}tr:hover td{background:#f8edd9}
    small,a{color:#17665e}b{color:#a04820} @media print{table{font-size:10px}td,th{padding:4px}}
    </style><small>OPEN-SCIENTISTTWO　 /　 SEMANTIC2D　 /　 DEVELOPMENT</small>
    <h1>步态真实性与视觉运动可靠性</h1>
    <p>S0 为 M10。S1 平滑可见关节，S2 补偿人物框的背景运动，S3 检查双腿交替，S4 用多扫雷达回波估计世界坐标位移，S5 联合使用以上证据。坐姿参与三类竞争，P4 输出资格固定。</p>
    <p>151 个审核窗口 × 5 个种子。两次完整回放哈希一致。走站互判率按全部走站窗口计算，未输出保留在分母。纠正指原走站互判改为正确类别，转坐表示原互判转为另一类错误。新增指 S0 以外的走站互判。</p>''']
    for name,title in (("All","全部"),("Floors","工程楼"),("Lobby","大厅"),("Both","同时具备步态与稳健位移")):
        group=[d for d in data if d["subset"]==name]
        html.append(f"<h2>{title} · {group[0]['n']} 窗</h2>")
        keys="walk_stand stand_walk swap_rate sit_recall coverage macro_f1".split()
        html.append(table(["组","走→站","站→走","互判","坐姿召回","覆盖率","Macro-F1","纠正","转坐","新增"],
            [[d["arm"],*[f"{float(d[k]):.2%}" if d[k] else "—" for k in keys],d["fixed"],d["to_sit"],d["new_swaps"]] for d in group]))
    html.append("<h2>可观测性</h2>"+table(["动作","全部","光流","双腿","雷达","双腿与雷达"],support))
    ms=np.load(cache/"flow_ms.npy")
    html.append(f"""<h2>响应速度</h2><p>SAFER 共 57 次真实转换，缺少雷达，S4 回退 S0。连续三步确认，未确认计 1280 ms。右侧为 RTX 4050 单窗计算，
    不含检测、跟踪、骨架、光流或点云预处理。独立计时的背景光流每对图像和目标中位耗时 {np.median(ms[ms>0]):.2f} ms。</p>""")
    def delay(arm,case,action="all"):
        u,=[r for r in delays if r["case"]==case and r["arm"]==arm and r["action"]==action]
        return f"{float(u['mean_ms']):.1f} / {u['miss']}"
    html.append(table(["组","正常 ms / 未确认","走站 ms / 未确认","遮挡 ms / 未确认","计算中位 ms","计算 P95 ms"],
        [[arm,delay(arm,"clean"),delay(arm,"clean","walk_stand"),delay(arm,"pose"),
         *[f"{float(times[arm][k]):.2f}" for k in ("median_ms","p95_ms")]] for arm in ARMS]))
    html.append(sensitivity(first))
    html.append("<h2>原互判与预测有变化的窗口</h2><p>每个数字对应一个种子，0 行走，1 站立，2 坐姿，横线表示无输出。</p>")
    html.append(table(["窗口","标签",*ARMS],detail))
    html.append('<p><a href="summary.csv">全指标</a> · <a href="by_window.csv">逐窗口</a> · <a href="per_seed.csv">逐种子</a> · <a href="transitions.csv">动作转换</a> · <a href="../'+timing.name+'/timing.csv">计算耗时</a></p></html>')
    path=first/"index.html"
    path.write_text("\n".join(html),encoding="utf-8")
    print("PASS",path)


if __name__=="__main__":
    build(*(Path(p).resolve() for p in sys.argv[1:]))
