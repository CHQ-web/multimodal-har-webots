"""Check two OST replays and render local, non-photographic MHI grids."""
import csv
import sys
from pathlib import Path
import numpy as np
from run_semantic_q import HERE, ROOT, REV, require, checksum
from evaluate_xrf_sitting import read,checked

LABELS = ("Walking","Standing","Sitting")


def verify(path,task):
    require(path.parent==ROOT.resolve(),"Wrong run folder")
    r = read(path/"verification.json")
    require(r["engine"]==REV and not r["test_used"] and r["task"]==task and r["status"]=="PASS","Source")
    for root,group in ((path,"files"),(HERE,"code")):
        for k,h in r[group].items():
            checked(root/k,h)
    return r


def records(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def pct(v):
    return f"{100*float(v):.1f}%" if v!="" else "—"


def table(labels,body):
    def row(items,tag):
        return "<tr>"+"".join(f"<{tag}>{v}</{tag}>" for v in items)+"</tr>"
    return "<section><table>"+row(labels,"th")+"".join(row(r,"td") for r in body)+"</table></section>"


def render(radar,warning):
    sep = records(radar/"separation.csv")
    warn = records(warning/"warning.csv")
    source = records(radar/"windows.csv")
    cases = []
    with np.load(radar/"mhi.npz") as f:
        images = f["image"]
        np.testing.assert_array_equal(f["window"],[r["window"] for r in source])
        np.testing.assert_array_equal(f["valid"],[r["Q3_ok"]=="1" for r in source])
    for r in sep:
        if r["split"]!="floor_reviewed" or r["subset"]!="available":
            continue
        arm = r["model"]
        group = [v for v in source if v["split"]=="floor_reviewed" and int(v["label"])<2
                 and v[arm+"_standing_logit"]!=""]
        hits = sum((float(v[arm+"_standing_logit"])>0)==int(v["label"]) for v in group)
        require(len(group)==int(r["covered"]) and hits==len(group)-int(r["walk_stand"])-int(r["stand_walk"]),
                "Inconsistent predictions")
    for k,label in enumerate(LABELS):
        cards = []
        for r,image in zip(source,images,strict=True):
            if r["split"]!="floor_reviewed" or int(r["label"])!=k or r["Q3_ok"]!="1":
                continue
            tiles = "".join(f'<rect x="{x}" y="{95-y}" width="1" height="1" opacity="{image[y,x]/255:.3f}"/>'
                            for y,x in zip(*np.nonzero(image)))
            guess = LABELS[int(float(r["Q3_standing_logit"])>0)] if k!=2 else "仅审查回波"
            color = "bad" if k!=2 and guess!=label else ""
            cards.append(f"""<article><b>{r['scene']} · ID {r['track']} · #{len(cards)+1}</b>
<svg viewBox="0 0 96 96" fill="#9affee" role="img" aria-label="{label} MHI">{tiles}</svg>
<div class="{color}">{guess}</div>有簇 {r['single']} · 双簇 {r['paired']}</article>""")
        cases.append(f'<details {"open" if k==0 else ""}><summary>{label} · {len(cards)} 窗</summary>'
                     +'<div class="cards">'+"".join(cards)+'</div></details>')
    main = table(["方法","输出窗","走→站","站→走","走召回","站召回","平衡准确率"],
        [[r["model"],r["covered"]+"/96",r["walk_stand"],r["stand_walk"],pct(r["walk_recall"]),
          pct(r["stand_recall"]),pct(r["ba"])] for r in sep
         if r["split"]=="floor_reviewed" and r["subset"] in ("available","Q1_first")])
    early = table(["楼层","输入","AUC","预警精确率","误报率","预警事件","提前 ≥100 ms","预警中位 ms"],
        [[r["held"],r["model"],f"{float(r['auc']):.3f}",pct(r["precision"]),pct(r["fpr"]),
          r["warned"]+"/"+r["events"],r["ahead100"],round(float(r["lead_ms"])) if r["lead_ms"] else "—"]
         for r in warn if r["target"]=="skeleton" and r["horizon"]=="3"])
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Semantic2D · 雷达运动历史及骨架缺失预警</title>
<style>body{{max-width:1100px;margin:auto;padding:4vw;color:#13324a;background:#f4f7fa;font:16px/1.7 'Microsoft YaHei',sans-serif}}
h1{{font-size:28px}}h2{{font-size:20px;margin-top:30px}}b,summary{{color:#076558}}summary{{cursor:pointer;padding:10px;font-weight:bold}}
.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px}}article{{background:white;padding:12px;font-size:14px}}
svg{{width:100%;display:block;background:#102738;margin:6px 0;shape-rendering:crispEdges}}.bad{{color:#b83c19;font-weight:bold}}
section{{overflow:auto}}table{{background:white;border-collapse:collapse;width:100%;white-space:nowrap;font-size:14px}}
th,td{{text-align:right;padding:8px}}th{{background:#15354d;color:white}}tr:nth-child(even){{background:#e7f0f5}}p{{font-size:14px}}</style>
<b>SEMANTIC2D　/　工程楼四层与八层　/　开发集</b>
<h1>从单点位移到腿部运动历史</h1><p>大厅训练，楼层验证。未改变 M10。Q1 和 Q3 共同覆盖的 34 窗中，Q1 判对 32 窗，Q3 判对 29 窗。</p>
{main}<p>表中召回率和平衡准确率只计各自能输出的窗口。midpoint 和 spacing 分别只用双簇中心与间距，occupancy 去掉时间强度。then 表示仅在 Q1 无结果时补充。</p>
<h2>逐窗查看运动历史图</h2><p>按人工动作分组，图下显示 Q3 判断，橙色表示错误。每格 4 cm，全图宽 3.84 m。亮色表示近期回波，暗色表示较早回波。
双簇数量按单窗不同扫描统计。使用视觉定位的候选点簇可能含家具。Sitting 只检查覆盖，不参与二分类。</p>
{''.join(cases)}
<h2>提前预警未来三帧内的骨架缺失</h2>{early}
<p>按楼层交叉验证。pose 使用当前和历史骨架，combined 再加入图像和人物框。strict 表示按训练楼层正常样本的第 99 百分位设阈值，其他组用第 90 百分位。
精确率和误报率按帧统计。事件按轨迹和首次失效帧去重，提前量取首次预警到缺失的时间，未扣除推理耗时。</p></html>"""


if __name__=="__main__":
    a,b,c,d = (Path(s).resolve() for s in sys.argv[1:])
    for x,y,task in ((a,b,"radar"),(c,d,"warning")):
        require(x!=y and verify(x,task)==verify(y,task),"Replay mismatch")
    html = render(a,c)
    with (a/"index.html").open("x",encoding="utf8") as fp:
        fp.write(html)
    print("PASS",a/"index.html",checksum(a/"index.html"))
