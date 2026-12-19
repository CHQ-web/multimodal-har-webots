"""Show exactly why mixed parent clusters fail on ID 41. Labels used only for display."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from report_semantic2d_floor_l9 import DEST,read,loadrows,checksum,RESULTS,FLOORS,CLASSES

plt.rcParams.update({"font.family":"Microsoft YaHei","font.size":10,"text.color":"#17324d",
                     "axes.spines.top":False,"axes.spines.right":False,"axes.unicode_minus":False})
colors={'Table':'#db6934','Chair':'#9062bc','Person':'#008764'}


def main():
    src=read(DEST/'sources.json')
    if any(checksum(DEST/k)!=v for k,v in src['products'].items()):
        raise ValueError("Changed products")
    source=src['runs']['8']
    scan=read(Path(source['l9'])/'snapshot/config.json')['files']['scans']
    lab=RESULTS/FLOORS[8][0]/'point_labels/reference.npz'
    if checksum(Path(scan['path']))!=scan['sha'] or checksum(lab)!=source['l8']['labels']:
        raise ValueError('Changed data')
    with np.load(scan['path']) as z:
        raw=z['raw']
    with np.load(lab) as z:
        labels=z['labels']
    sub=[r for r in loadrows(DEST/'id41_trace.csv') if r['person_beam_ids']]
    parts=[r for r in loadrows(DEST/'floor8_children.csv') if r['track_id']=='41']
    fig,axes=plt.subplots(len(sub),1,figsize=(11,8.5),squeeze=False)
    fig.subplots_adjust(left=.105,right=.965,top=.795,bottom=.11,hspace=.72)
    fig.text(.045,.94,'工程楼八层 ID 41   /   人体回波在哪一步被排除？',fontsize=17,weight='bold')
    fig.text(.045,.895,'按原始束号显示 L5 候选内部的实测距离。浅蓝区域为含人体标签的子簇，虚线为 L9 切分位置。',fontsize=10)
    items=[Line2D([],[],marker='o',color=c,ls='',label=l) for c,l in zip(colors.values(),['桌子','椅子','人体'])]
    items.extend([Line2D([],[],marker=m,color='#102f4b',mfc='none',ls='',ms=10,label=l)
                  for m,l in [('s','父簇中心'),('o','L9 选中')]])
    fig.legend(handles=items,frameon=False,ncol=5,loc='upper left',bbox_to_anchor=(.035,.88))
    for ax,r in zip(axes[:,0],sub):
        j,a,b,k=map(int,[r['scan'],r['start_beam'],r['end_beam'],r['beam']])
        idx=np.arange(a,b+1)
        z=raw[j,idx]
        cc=[x for x in parts if x['frame']==r['frame']]
        piece=next(x for x in cc if int(x['person_count'])>0)
        if piece['state']!='width':
            raise ValueError('Review updated findings')
        ax.axvspan(int(piece['start'])-.5,int(piece['end'])+.5,color='#eaf3fa')
        for cut in cc[1:]:
            ax.axvline(int(cut['start'])-.5,color='#82909c',ls='--',lw=1)
        ax.plot(idx,z,color='#8ca1ad',lw=1,zorder=2)
        ax.scatter(idx,z,c=[colors[CLASSES[v]] for v in labels[j,idx]],s=42,zorder=3)
        for key,m in [('beam','s'),('new_beam','o')]:
            if r[key]:
                q=int(r[key])
                ax.scatter(q,raw[j,q],s=160,marker=m,fc='none',ec='#102f4b',lw=1.7,zorder=4)
        ax.set_xticks(idx[::2])
        ax.set_xlim(a-.6,b+.6)
        ax.margins(y=.17)
        ax.set_ylabel('距离（米）')
        desc='拒绝关联' if not r['new_beam'] else f"选中第 {r['new_beam']} 束（桌子）"
        ax.set_title(f"帧 {r['frame']}     含人体束的子簇宽 {float(piece['span'])*100:.1f} cm，超过 24 cm 上限     /     {desc}",
                     loc='left',fontsize=11,weight='bold',pad=8)
    axes[-1,0].set_xlabel('雷达束号')
    fig.text(.045,.018,'人体标签仅表示该束的参考类别，无法确认是 ID 41 的腿部。子簇宽度按两端的平面距离计算。',fontsize=9)
    fig.savefig(DEST/'id41_mixed.png',dpi=135)
    plt.close(fig)


if __name__=='__main__':
    main()
