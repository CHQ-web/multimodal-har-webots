"""Plot matched coverage and the actual projected clusters for the ID 41 errors."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from report_semantic2d_floor_furniture import DEST, GROUPS, loadrows, read, checksum, load
from run_semantic2d_floor_visual import DATA, FLOORS
from ost_semantic2d.model import Geometry, project

plt.rcParams.update({"font.family":"Microsoft YaHei","text.color":"#18324b","axes.titlelocation":"left",
                     "axes.spines.top":False,"axes.spines.right":False,"axes.unicode_minus":False,
                     "axes.titlepad":14,"axes.titlesize":13,"axes.titleweight":"bold"})
teal,red,grey="#007c78","#cf522f","#bdcbd9"


def summary():
    rows=loadrows(DEST/'ablation.csv')
    fig,(a,b)=plt.subplots(1,2,figsize=(12,5.4))
    fig.subplots_adjust(top=.76,bottom=.17,left=.065,right=.97,wspace=.23)
    fig.text(.035,.91,'雷达关联消融   /   Engineering 4F + 8F',size=18,weight='bold')
    fig.text(.035,.84,'同一批 8,704 条轨迹观测     ·     代表束有唯一标签时才统计类别     ·     未标注关联单列',size=11)
    for ax,scope,title,fields,labels,colors in [
        (a,'Combined','两层合计   |   已标注的关联数',['person','furniture','other'],['人体','桌椅','其他'],[teal,red,grey]),
        (b,'F8_ID41','八层 ID 41   |   全部关联数',['furniture','unknown'],['桌椅','未标注'],[red,grey])]:
        sel=[r for r in rows if r['scope']==scope]
        start=np.zeros(8)
        for k,label,col in zip(fields,labels,colors):
            v=np.array([int(r[k]) for r in sel])
            ax.barh(GROUPS,v,left=start,color=col,height=.62,label=label)
            start+=v
        for i,n in enumerate(start):
            ax.text(n+max(start)*.02,i,str(int(n)),va='center',fontsize=10)
        ax.invert_yaxis()
        ax.set_xlim(0,max(start)*1.15)
        ax.set_title(title)
        ax.spines[['left','bottom']].set_visible(False)
        ax.tick_params(length=0)
        ax.set_xticks([])
        ax.legend(loc='upper left',bbox_to_anchor=(0,-.01),ncol=3,frameon=False)
    fig.text(.535,.035,'ID 41 的已标注关联中没有人体代表束。L7 全部拒绝。',size=10)
    fig.savefig(DEST/'ablation.png',dpi=140)
    plt.close(fig)


def cases():
    cfg,_,labels,_,_=load(8)
    p=cfg['files']
    g=Geometry(read(Path(p['model']['path'])))
    with np.load(p['scans']['path']) as a:
        raw=a['raw']
    rows=[r for r in loadrows(DEST/'id41_trace.csv') if r['L8']=='accept' and r['category']]
    if len(rows)!=3:
        raise ValueError("Review changed case selection")
    with Path(p['pose']['path']).open(encoding='utf8') as f:
        people={d['frame']:t for d in map(json.loads,f) for t in d['tracks'] if t['track_id']==41}
    fig,axes=plt.subplots(1,3,figsize=(12,5.8))
    fig.subplots_adjust(left=.025,right=.975,top=.78,bottom=.18,wspace=.08)
    fig.text(.035,.92,'八层 ID 41   /   L8 保留的三次可核验关联',size=18,weight='bold')
    fig.text(.035,.85,'青线为恢复的膝踝连线，白圈为选中的代表束。簇内橙色为桌子，紫色为椅子，绿色为人体。',size=11)
    for ax,r in zip(axes,rows):
        i,j=int(r['frame']),int(r['scan'])
        person=people[i]
        ax.imshow(plt.imread(DATA/FLOORS[8][0]/'semantic2d'/'rgb'/f'{i:06d}.jpg'))
        x,y,u,v=person['box']
        s=max(u-x,v-y)*.62
        cx,cy=(x+u)/2,(y+v)/2
        ax.set_xlim(cx-s,cx+s)
        ax.set_ylim(cy+s,cy-s)
        for k in (13,14):
            if person['mask'][k] and person['mask'][k+2]:
                a=np.array(person['keypoints'])[[k,k+2]]
                ax.plot(*a.T,'o-',color='#00f5fe',lw=2,ms=5)
        idx=np.arange(int(r['start_beam']),int(r['end_beam'])+1)
        xy=g.cs[idx]*raw[j,idx,None]
        uv=project(np.column_stack([xy,np.zeros(len(idx))]),*g.params)+[0,cfg['shift']]
        colors=[{1:'#cf8dfc',4:'#50ff68',7:'#ff842c'}[c] for c in labels[j,idx]]
        ax.scatter(*uv.T,c=colors,s=22,edgecolor='#101829',lw=.4,zorder=3)
        ax.scatter(float(r['u']),float(r['v']),s=145,facecolor='none',edgecolor='white',lw=2,zorder=4)
        ax.set_title(f"帧 {i}    /    束 {r['beam']}    /    {r['category']}",fontsize=11,pad=6)
        ax.axis('off')
        ax.text(0,-.095,f"簇宽 {float(r['span_m'])*100:.1f} cm     距小腿线 {float(r['shank_px']):.1f} px",transform=ax.transAxes)
    fig.text(.035,.035,'这三次均通过 L6、L8，均被 L7 的宽度约束拒绝。类别来自扫描标签，不能确认具体人物身份。',size=10)
    fig.savefig(DEST/'id41_cases.png',dpi=140)
    plt.close(fig)


if __name__=='__main__':
    if any(checksum(DEST/k)!=v for k,v in read(DEST/'sources.json')['outputs'].items()):
        raise ValueError('Changed report')
    summary()
    cases()
