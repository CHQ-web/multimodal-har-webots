"""Plot measured ranges, semantic classes and archived decisions without exporting RGB."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from report_sitting_observability import OUT, Path, verified, read, rows, checksum, FLOORS_ROOT
from real_data import table

PANELS = [(4,3,631,644,689,'两组都选中沙发', '沙发回波覆盖了小腿附近的投影区域'),
          (8,41,5690,440,477,'点簇内存在人体候选', '449、450 号束未通过严格小腿几何检查'),
          (8,57,7799,433,460,'人体候选在相邻簇', '444 号束通过小腿检查，L11-D 拒绝输出')]
COLORS = {1:'#cc691c',4:'#087a60',6:'#8258ac',7:'#2463ac'}
NAMES = {1:'椅子',4:'人体候选',6:'沙发',7:'桌子'}


def main():
    task = Path(read(OUT/'latest.json')['run'])
    cfg = verified(task)
    src = task/'report_d5d4bda80c64af06'
    receipt = read(src/'receipt.json')
    if checksum(src/'observations.csv')!=receipt['products']['observations.csv']:
        raise ValueError('Unverified report')
    observations = rows(src/'observations.csv')
    plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':10,'axes.unicode_minus':False,
                         'text.color':'#172d42','axes.labelcolor':'#405568','xtick.color':'#405568',
                         'ytick.color':'#405568','axes.spines.top':False,'axes.spines.right':False,
                         'axes.edgecolor':'#bac8d4'})
    fig,axes = plt.subplots(3,1,figsize=(11,10.6))
    fig.subplots_adjust(left=.1,right=.96,bottom=.10,top=.83,hspace=.80)
    fig.text(.055,.955,'坐姿人体回波在关联的哪一步丢失？',size=20,weight='bold')
    fig.text(.055,.919,'Semantic2D   /   原始测距与逐束语义参考   /   阴影表示 L5 交给后续算法的候选点簇',size=11)
    handles = [Line2D([],[],marker='o',linestyle='',color=COLORS[k],label=NAMES[k],ms=7) for k in (4,6,7,1)]
    handles.extend([Line2D([],[],marker='o',linestyle='',color='#84939e',label='其他'),
                    Patch(facecolor='#e6eff9',label='L5 点簇')])
    fig.legend(handles=handles,loc='center left',bbox_to_anchor=(.05,.88),ncol=6,frameon=False)
    detail = []
    for job in cfg['jobs']:
        no = job['floor']
        label = FLOORS_ROOT.parent/job['sequence']/'point_labels/reference.npz'
        path = Path(job['files']['scans']['path'])
        if checksum(label)!=receipt['labels'][str(no)] or checksum(path)!=job['files']['scans']['sha']:
            raise ValueError('Source changed')
        with np.load(path) as z:
            raw = z['raw']
        with np.load(label) as z:
            lab = z['labels']
        indexed = rows(task/f'pass1/observations{no}.csv')
        with np.load(task/f'pass1/masks{no}.npz') as z:
            bits = np.unpackbits(z['bits'],axis=1,count=int(z['width'])).astype(bool)
            fields = z['fields']
        for ax,(floor,tid,frame,lo,hi,title,sub) in zip(axes,PANELS):
            if floor!=no:
                continue
            i = next(i for i,r in enumerate(indexed) if r['mode']=='online' and
                     int(r['track'])==tid and int(r['frame'])==frame)
            r = indexed[i]
            j = int(r['scan'])
            mask = dict(zip(fields,bits[i].T))
            parent = np.flatnonzero(mask['parent'])
            ids = np.arange(lo,hi+1)
            ids = ids[mask['valid'][ids]]
            ax.axvspan(parent.min()-.5,parent.max()+.5,color='#e6eff9',zorder=0)
            for k in ids:
                detail.append(dict(floor=no,track=tid,frame=frame,scan=j,beam=k,range_m=raw[j,k],
                                   semantic=int(lab[j,k]),in_parent=int(mask['parent'][k]),
                                   leg=int(mask['leg'][k]),L8=int(k==int(r['L8'])),L11D=int(k==int(r['L11-D']))))
            y = raw[j,ids]
            ax.scatter(ids,y,c=[COLORS.get(k,'#84939e') for k in lab[j,ids]],s=39,
                       edgecolors='white',linewidths=.6,zorder=3)
            span = y.max()-y.min()
            ax.set_ylim(y.min()-.24*span,y.max()+.32*span)
            ax.set_xlim(lo-1,hi+1)
            ax.grid(axis='y',color='#dde5ea',linewidth=.7)
            ax.set_ylabel('距离（米）')
            ax.set_title(f'{floor} 层   ID {tid}    /    第 {frame} 帧     {title}',loc='left',weight='bold',pad=12)
            ax.text(1,1.09,sub,ha='right',va='bottom',transform=ax.transAxes,size=9,color='#445b68')
            for code,dx in [('L8',-21),('L11-D',22)]:
                k = int(r[code])
                if k>=0:
                    ax.annotate(f'{code}   {k}',(k,raw[j,k]),xytext=(dx,31),textcoords='offset points',
                                ha='center',size=9,weight='bold',arrowprops=dict(arrowstyle='->',color='#243b53'))
            person = ids[lab[j,ids]==4]
            if len(person):
                k = person[0]
                ax.annotate('人体 '+ '、'.join(map(str,person)),(k,raw[j,k]),xytext=(-10,23),textcoords='offset points',
                            ha='center',size=9,color=COLORS[4],weight='bold',arrowprops=dict(arrowstyle='->',color=COLORS[4]))
    axes[-1].set_xlabel('扫描束编号')
    fig.text(.055,.025,'各图截取目标附近的有效扫描束，纵轴范围不同。人体语义不包含身份。第 5690 帧来自已隔离的诊断窗口。',size=10)
    table(src/'plot_beams.csv',detail,list(detail[0]))
    fig.savefig(src/'sitting_beams.png',dpi=155)
    plt.close(fig)
    print(src/'sitting_beams.png')


if __name__=='__main__':
    main()
