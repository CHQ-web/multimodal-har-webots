"""Plot all 5 tagged person returns and matched furniture evidence after L10 scoring."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from report_semantic2d_floor_l10 import DEST,read,checksum,Path,loadrows,table,GROUPS
from ost_semantic2d.model import Geometry,project,HEIGHT
from ost_floor_l9.splitter import leg_metrics

plt.rcParams.update({'font.family':'Microsoft YaHei','axes.spines.top':False,
                     'axes.spines.right':False,'axes.unicode_minus':False,
                     'text.color':'#182b40','axes.titlelocation':'left','axes.titlepad':12})
navy,red,teal,grey='#39597e','#ca542b','#007971','#bfccd9'


def diagnose(src):
    cfg=read(Path(src['runs']['8']['run'])/'snapshot/config.json')
    files=cfg['files']
    for k in ('model','scans','pose'):
        if checksum(Path(files[k]['path']))!=files[k]['sha']:
            raise ValueError('Stale source')
    g=Geometry(read(Path(files['model']['path'])))
    with np.load(files['scans']['path']) as z:
        raw=z['raw']
    with open(files['pose']['path'],encoding='utf8') as f:
        persons={d['frame']:p for d in map(json.loads,f) for p in d['tracks'] if p['track_id']==41}
    diagnostics=[]
    for r in loadrows(DEST/'id41_beams.csv'):
        if r['group']!='L10-D' or r['category']!='Person':
            continue
        i,j,k=[int(r[x]) for x in ('frame','scan','beam')]
        p=persons[i]
        x,y,X,Y=p['box']
        xyz=np.array([[*(g.cs[k]*raw[j,k]),0.]])
        uv=project(xyz,*g.params)+[0,cfg['shift']]
        foot=project(xyz-[0.,0.,HEIGHT],*g.params)+[0,cfg['shift']]
        ds=.08*(Y-y)+3
        da=.14*(Y-y)+5
        legs=leg_metrics(uv,foot,p)
        near=min(legs,key=lambda q:q[1][0]) if legs else None
        ok=bool(x<=uv[0,0]<=X and y<=uv[0,1]<=Y)
        diagnostics.append(dict(frame=i,beam=k,inside=ok,valid_pairs=len(legs),
           shank_limit=ds,shank_min=float(near[1][0]) if near else None,
           ankle_limit=da,ankle_same_side=float(near[2][0]) if near else None,
           raw_scans=r['raw_near'],guided_scans=r['scans'],decision=r['reason']))
    table(DEST/'person_geometry.csv',diagnostics,list(diagnostics[0]))
    return diagnostics


def main():
    src=read(DEST/'sources.json')
    if any(checksum(DEST/k)!=v for k,v in src['products'].items()):
        raise ValueError('Changed table')
    diag=diagnose(src)
    metrics=[r for r in loadrows(DEST/'ablation.csv') if r['scope']=='F8_ID41']
    window=[r for r in loadrows(DEST/'id41_windows.csv') if r['window']=='10']
    fig,(a,b)=plt.subplots(1,2,figsize=(12,5.4))
    fig.subplots_adjust(left=.075,right=.96,top=.73,bottom=.22,wspace=.3)
    fig.text(.04,.9,'八层 ID 41   /   累积扫描增加了覆盖，仍未选中人体束',fontsize=17,weight='bold')
    fig.text(.04,.83,'左图统计整条轨迹的 207 次观测。右图为第 5694–5713 帧重采样后的 32 个时间点，同一观测可能重复。',fontsize=10)
    y=np.arange(len(GROUPS))
    base=np.zeros(len(y))
    for key,label,col in [('table','桌子',red),('unknown','未标注',grey)]:
        v=np.array([int(r[key]) for r in metrics])
        a.barh(y,v,left=base,color=col,label=label,height=.65)
        for i,num in enumerate(v):
            a.text(base[i]+num/2,i,str(num),ha='center',va='center',color='white' if key=='table' else '#17344e')
        base+=v
    a.set_title('接受的关联数',weight='bold')
    a.legend(frameon=False,ncol=2,loc='upper left',bbox_to_anchor=(0,-.095))
    a.set_xlim(0,19)
    a.set_xticks([0,5,10,15])
    hits=[int(r['radar_samples']) for r in window]
    b.barh(y,hits,color=navy,height=.65)
    for i,n in enumerate(hits):
        b.text(n-.6,i,str(n),va='center',ha='right',color='white')
    b.axvline(16,color=red,ls='--',lw=1.8,label='覆盖门槛 16/32')
    b.legend(frameon=False,loc='upper left',bbox_to_anchor=(0,-.095))
    b.set_title('第二个视觉合格窗口的雷达覆盖点数',weight='bold')
    b.set_xlim(0,32)
    b.set_xticks([0,8,16,24,32])
    for ax in [a,b]:
        ax.set_yticks(y,GROUPS)
        ax.invert_yaxis()
        ax.spines['left'].set_visible(False)
        ax.tick_params(length=0)
    fig.text(.04,.036,'四组 L10 均达到该窗口的覆盖门槛。去重后各组有 5–6 条关联可核验，全部标为桌子。',fontsize=10)
    fig.savefig(DEST/'id41_comparison.png',dpi=130)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4.9))
    fig.subplots_adjust(left=.22,right=.91,top=.72,bottom=.21)
    fig.text(.045,.89,'5 束人体回波为何被排除？',fontsize=16,weight='bold')
    fig.text(.045,.805,'L10-D 运动补偿后，每束均有 10 次邻近扫描支持。叠加当前膝踝投影约束后，支持次数均降为 0。',fontsize=10)
    ax.set_yticks(range(len(diag)),[f"帧 {r['frame']}   /   束 {r['beam']}" for r in diag])
    for i,r in enumerate(diag):
        ds=r['shank_min']
        if ds is None:
            ax.text(.4,i,'无有效同侧膝踝',va='center',color=navy)
            continue
        ax.barh(i,ds,color=red,height=.58)
        ax.plot([r['shank_limit']]*2,[i-.36,i+.36],color='#102941',lw=3)
        ax.text(ds+.3,i,f"{ds:.1f} px",va='center')
    ax.set_ylim(len(diag)-.5,-.5)
    ax.set_xlim(0,25)
    ax.spines['left'].set_visible(False)
    ax.tick_params(length=0)
    ax.set_xlabel('投影点至最近小腿线段的距离（像素）')
    fig.text(.045,.035,'黑线为各帧允许的距离上限。人体参考标签不包含人物身份或身体部位。',fontsize=10)
    fig.savefig(DEST/'id41_geometry.png',dpi=130)
    plt.close(fig)


if __name__=='__main__':
    main()
