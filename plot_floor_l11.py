"""Post-hoc diagnostic plots. No evaluation label is used for prediction."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from report_semantic2d_floor_l11 import DEST,read,loadrows,checksum,RESULTS,FLOORS,CLASSES,GROUPS,table

plt.rcParams.update({'font.family':'Microsoft YaHei','axes.spines.top':False,'axes.spines.right':False,
                     'axes.unicode_minus':False,'text.color':'#172e45','axes.titlelocation':'left',
                     'axes.titlesize':12,'axes.titlepad':12})
navy,orange,green,grey='#385a81','#c75122','#00836e','#c0ccdb'


def scores(src):
    meta=src['runs']['8']
    path=Path(meta['run'])
    evidence=path/'pass1/evidence.npz'
    ref=RESULTS/FLOORS[8][0]/'point_labels/reference.npz'
    if (checksum(path/'pass1/summary.json')!=meta['summary'] or
        checksum(evidence)!=read(path/'pass1/summary.json')['products'][evidence.name] or
        checksum(ref)!=meta['labels']):
        raise ValueError('Changed source')
    records=loadrows(DEST/'floor8_joined.csv')
    idx=next(i for i,r in enumerate(records) if (r['frame'],r['track_id'])==('5690','41'))
    r=records[idx]
    with np.load(ref) as z:
        labels=z['labels'][int(r['scan'])]
    with np.load(evidence) as ev:
        part=ev['row']==idx
        beams=ev['beam'][part]
        v=ev['metrics'][part,3]
        leg=ev['leg'][part,3]
        persist=ev['point_static'][part]
    audit=[dict(beam=int(k),reference=CLASSES[labels[k]],score=float(v[i,2]),selected=int(int(r['L11-D_beam'])==k),
                leg=float(leg[i]),support=float(v[i,1]),count=int(v[i,0]),static=float(persist[i]))
           for i,k in enumerate(beams)]
    table(DEST/'frame5690.csv',audit,list(audit[0]))
    return audit


def main():
    src=read(DEST/'sources.json')
    if any(checksum(DEST/k)!=v for k,v in src['products'].items()):
        raise ValueError('Changed tables')
    data=[r for r in loadrows(DEST/'ablation.csv') if r['scope']=='F8_ID41']
    audit=scores(src)
    fig,(a,b)=plt.subplots(1,2,figsize=(12.6,5.6),gridspec_kw={'width_ratios':[.85,1.35]})
    fig.subplots_adjust(left=.07,right=.97,top=.73,bottom=.25,wspace=.26)
    fig.text(.035,.90,'八层 ID 41   /   L11-D 仍然把桌子回波分给了坐姿人物',fontsize=17,weight='bold')
    fig.text(.035,.83,'左图统计 207 次人物观测，右图展示第 5690 帧同一候选簇内的逐束得分。参考类别仅用于事后核验。',fontsize=10)
    y=np.arange(len(GROUPS))
    left=np.zeros(len(y))
    for k,name,color in [('table','桌子',orange),('unknown','未标注',grey)]:
        values=np.array([int(r[k]) for r in data])
        a.barh(y,values,left=left,color=color,height=.64,label=name)
        for i,n in enumerate(values):
            a.text(left[i]+n/2,i,str(n),va='center',ha='center',color='white' if k=='table' else '#152940')
        left+=values
    a.set_yticks(y,GROUPS)
    a.invert_yaxis()
    a.set_xticks([0,5,10,15,20])
    a.spines['left'].set_visible(False)
    a.set_title('各组接受的关联数',weight='bold')
    a.legend(loc='upper left',bbox_to_anchor=(0,-.105),ncol=2,frameon=False)
    b.axhline(.55,color=navy,ls='--',lw=1.2)
    b.plot([r['beam'] for r in audit],[r['score'] for r in audit],lw=1,color=grey,zorder=1)
    for key,name,col in [('Person','人体',green),('Table','桌子',orange),('Chair','椅子','#9061b0')]:
        subset=[r for r in audit if r['reference']==key]
        b.scatter([r['beam'] for r in subset],[r['score'] for r in subset],s=28,zorder=3,c=col,label=name)
    for row in audit:
        if row['selected'] or row['beam']==450:
            x,z=row['beam'],row['score']
            b.scatter(x,z,s=120,facecolors='none',edgecolors='#18324b',lw=1.4,zorder=4)
            title='选中桌子' if row['selected'] else '人体'
            b.annotate(f"{title} {x} 束  {z:.3f}",(x,z),xytext=(-66,32) if row['selected'] else (-28,82),
                       textcoords='offset points',fontsize=9,arrowprops={'arrowstyle':'-','color':navy})
    b.set_title('第 5690 帧的 L11-D 选束得分',weight='bold')
    b.set_ylim(min(r['score'] for r in audit)-.06,max(r['score'] for r in audit)+.13)
    b.set_xticks(np.arange(446,478,4))
    b.set_xlabel('雷达束号')
    b.text(.98,.027,'虚线为接受门槛 0.55',ha='right',transform=b.transAxes,fontsize=9)
    b.legend(loc='upper center',bbox_to_anchor=(.5,-.19),ncol=3,frameon=False)
    fig.text(.035,.036,'第 450 束超过门槛，但第 470 束得分更高。仅降低门槛无法改变两者的排序。',fontsize=10)
    fig.savefig(DEST/'id41_l11.png',dpi=135)
    plt.close(fig)


if __name__=='__main__':
    main()
