"""Verify counts independently from prediction tensors, then write a local HTML report."""
import csv
import sys
from html import escape
from pathlib import Path
import numpy as np
from evaluate_xrf_sitting import HERE, checked, read, require, RESULTS

NAMES = ["原图","灰度","亮度减半","对比度减半","CLAHE","高斯模糊","Gamma 提亮","锐化"]
JOINTS = "鼻 左眼 右眼 左耳 右耳 左肩 右肩 左肘 右肘 左腕 右腕 左髋 右髋 左膝 右膝 左踝 右踝".split()


def rows(file):
    with file.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def audit(folder):
    proof = read(folder/"verification.json")
    require(proof["status"]=="PASS" and not proof["test_used"] and proof["counts"]==[19,77,25],
            "Development cohort")
    for root,key in ((folder,"files"),(HERE,"code"),(folder.parent,"inputs")):
        for name,h in proof[key].items():
            checked(root/name,h)
    for arm,digest in read(folder.parent/"extraction.json").items():
        checked(folder.parent/(arm+".npz"),digest)
    summary = rows(folder/"summary.csv")
    cm = read(folder/"confusion.json")
    with np.load(folder/"predictions.npz") as f:
        y, preds = f["y"], f["pred"]
        require(list(f["arms"])==[r["arm"] for r in summary]==[f"V{i}" for i in range(8)]
                and preds.shape==(8,5,121) and np.isin(preds,[-1,0,1,2]).all(),"Shape")
        np.testing.assert_array_equal(np.bincount(y),proof["counts"])
        for i,(group,row) in enumerate(zip(preds,summary,strict=True)):
            require(int(row["corrected"])==int(((group==y)&(preds[0]!=y)).sum())
                    and int(row["lost"])==int(((group!=y)&(preds[0]==y)).sum()), "Pairing")
            f1 = []
            for seed,p in zip(f["seeds"],group,strict=True):
                m = np.array([[np.sum((y==a)&(p==b)) for b in range(3)] for a in range(3)])
                np.testing.assert_array_equal(m,cm[f"V{i}_{seed}"])
                f1.append(np.mean([2*np.sum((p==k)&(y==k))/((p==k).sum()+(y==k).sum()) for k in range(3)]))
            np.testing.assert_allclose(np.mean(f1),float(row["macro_f1"]),atol=1e-10)
            for key,a,b in (("walk_stand",0,1),("stand_walk",1,0),("sit_recall",2,2)):
                np.testing.assert_allclose((group[:,y==a]==b).mean(),float(row[key]))
    joints = rows(folder/"joints.csv")
    for row in summary:
        a = [j for j in joints if j["arm"]==row["arm"]]
        require(len(a)==17 and all(int(j["total"])==proof["person_frames"] for j in a),"Joint support")
        rates = np.asarray([int(j["observed"])/int(j["total"]) for j in a])
        np.testing.assert_allclose([rates.mean(),rates[13:15].mean(),rates[15:17].mean()],
                                   [float(row[k]) for k in ("joint","knee","ankle")])
    return summary,joints,proof


def table(labels,body):
    def tr(tag,items):
        return "<tr>"+"".join(f"<{tag}>{escape(str(v))}</{tag}>" for v in items)+"</tr>"
    return ('<div class="scroll"><table><thead>'+tr("th",labels)+"</thead><tbody>"+
            "".join(tr("td",r) for r in body)+"</tbody></table></div>")


def pct(value):
    return f"{100*float(value):.2f}%"


def delta(x,b):
    return f"{100*(float(x)-float(b)):+.2f}"


def render(folder):
    data, joints, proof = audit(folder)
    names = [f"V{i}  {label}" for i,label in enumerate(NAMES)]
    def grid(labels,keys):
        return table(["处理"]+labels,[[names[i]]+[pct(r[k]) for k in keys] for i,r in enumerate(data)])
    baseline = data[0]
    assert all(r["triples"]==baseline["triples"] for r in data)
    action = grid(["Macro-F1","走召回","站召回","坐召回","走→站","站→走","动作覆盖"],
                  ["macro_f1","walk_recall","stand_recall","sit_recall","walk_stand","stand_walk","action_coverage"])
    pose = grid(["整帧可用","恢复后可用","关节覆盖","膝覆盖","踝覆盖","双踝同时可见"],
                ["full_pose","pose","joint","knee","ankle","both_ankles"])
    changes = table(["处理","F1 变化¹","关节覆盖变化¹","改对","改错","改变的窗口","抖动²","分数³"],
        [[names[i],delta(r["macro_f1"],baseline["macro_f1"]),delta(r["joint"],baseline["joint"]),
          r["corrected"],r["lost"],r["changed_windows"],f"{float(r['jitter_pct']):.3f}%",
          f"{float(r['confidence_zero']):.3f}"] for i,r in enumerate(data)])
    rates = [[j["coverage"] for j in joints if j["arm"]==r["arm"]] for r in data]
    joint = table(["关节","V0 覆盖"]+[f"V{i} Δ" for i in range(1,8)],
        [[name,pct(rates[0][k])]+[delta(a[k],rates[0][k]) for a in rates[1:]] for k,name in enumerate(JOINTS)])
    subsets = rows(folder/"subsets.csv")
    details = ""
    for key,label in (("F4","工程楼四层"),("F8","工程楼八层"),("Walking","行走"),("Standing","站立"),("Sitting","坐姿")):
        part = [r for r in subsets if r["subset"]==key]
        details += f'<details><summary>{label} · {part[0]["windows"]} 窗</summary>'+table(
            ["处理","有效骨架","关节覆盖","膝覆盖","踝覆盖","动作正确占比"],
            [[names[i]]+[pct(r[k]) for k in ("pose","joint","knee","ankle","correct_share")]
             for i,r in enumerate(part)])+"</details>"
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RTMO 视觉特征依赖性消融</title>
<style>
body{{max-width:1060px;margin:0 auto;padding:4vw;background:#f4f7fa;color:#152f44;
font:16px/1.6 'Microsoft YaHei',sans-serif}} h1{{font-size:clamp(24px,4vw,34px);margin:8px 0}}
h2{{font-size:21px;margin:34px 0 10px}} b,summary{{color:#00665e}} summary{{cursor:pointer;font-weight:bold;padding:9px 0}}
.scroll{{overflow:auto;border:1px solid #d8e1e8;border-radius:10px}} table{{width:100%;border-collapse:collapse;
font-size:14px;background:white;font-variant-numeric:tabular-nums;white-space:nowrap}}
td,th{{padding:9px 12px;text-align:right}}td:first-child,th:first-child{{text-align:left;font-weight:bold}}
th{{background:#16364b;color:white}} tr:nth-child(even){{background:#edf3f6}}tr:hover{{background:#d2f2ea}}
p{{font-size:14px;color:#395365}} details{{border-bottom:1px solid #cedae2;padding:4px 0}}
@media print{{body{{padding:0}}td,th{{padding:3px}}.scroll{{break-inside:avoid}}}}</style>
<b>SEMANTIC2D　/　开发集　·　P4 + M10</b><h1>RTMO 对颜色、亮度与清晰度的依赖</h1>
<p>121 窗 · 行走 19 / 站立 77 / 坐姿 25 · {proof['frames']:,} 张画面 · {proof['person_frames']:,} 个人帧 · 5 个冻结模型</p>
<p>仅处理 RTMO 的图像输入。固定检测框、轨迹、P4 选择和分段、雷达及门控权重。V0 已复核 {proof['baseline_matched']} 次 M10 决策。</p>
<h2>01　动作识别</h2>{action}<p>五个种子的指标取均值。误判率按真实类别计算，未输出仍计在分母内。</p>
<h2>02　骨架可用性</h2>{pose}<p>17 个关节中至少 6 个分数达 0.30 即视为可用。覆盖率反映检出情况，缺少关节位置真值。</p>
<h2>03　相对原图的变化</h2>{changes}
<p>¹ 单位为百分点。改对和改错按窗口与种子组合计数。改变的窗口按窗口去重。<br>
² 取八组共同可见的 {int(baseline['triples']):,} 个关节三帧片段，报告中间帧插值残差中位数占框高比例，内含真实运动。<br>
³ 关节分数均值，未检出记零。</p>
<h2>04　分场景与类别查看</h2>{details}
<h2>05　逐关节覆盖</h2><details><summary>展开 17 个关节相对 V0 的变化（百分点）</summary>{joint}</details>
<p>本页为本地开发对照。相同窗口重复使用，五个种子共用画面。请勿据此推断独立测试集表现。</p></html>"""


if __name__=="__main__":
    folder = Path(sys.argv[1]).resolve()
    require(folder.parent.parent==(RESULTS/"visual_dependency").resolve(),"Unknown evaluation")
    html = render(folder)
    with (folder/"index.html").open("x",encoding="utf8") as f:
        f.write(html)
    print("PASS",folder/"index.html")
