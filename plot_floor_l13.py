"""Report figure from verified tables only. No photographs or per-subject media."""
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from report_semantic2d_floor_l13 import FEATURES,OUT,Path,ALL,rows,read,checksum


def plot():
    dest = OUT/Path(read(FEATURES/'latest.json')['run']).name/'report'
    if read(dest/'independent_check.json')['report']!=checksum(dest/'receipt.json'):
        raise ValueError('Rerun the independent check')
    for k,h in read(dest/'receipt.json')['products'].items():
        if checksum(dest/(k+'.csv'))!=h:
            raise ValueError('Changed results')
    s = {(r['scope'],r['group']):r for r in rows(dest/'summary.csv')}
    sample = [r for r in rows(dest/'sitting_points.csv') if r['floor']=='8' and
              r['track']=='57' and r['frame']=='7799' and 442<=int(r['beam'])<=453]
    sample.sort(key=lambda r:int(r['beam']))
    navy,gray,orange,green,blue = '#132f45','#546f82','#c06024','#00765d','#326298'
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':navy,
                         'xtick.color':gray,'ytick.color':gray,'axes.labelcolor':gray,
                         'axes.edgecolor':'#cbd8e1','axes.spines.top':False,'axes.spines.right':False})
    fig = plt.figure(figsize=(12,9))
    fig.text(.07,.942,'Can point-level scoring recover sitting returns?',size=20,weight='bold')
    fig.text(.07,.9,'Engineering floors 4 and 8   /   52 sitting windows   /   998 person-frames, 400 with reference labels',size=11)
    fig.text(.07,.84,'A    Sitting selections with a known class',weight='bold',size=12)
    a = fig.add_axes([.13,.54,.37,.27])
    y = np.arange(7)
    acc = np.zeros(7)
    for key,color,caption in [('person',green,'Person'),('furniture',orange,'Furniture'),('other','#92aaba','Other')]:
        val = np.array([int(s['sitting',g][key]) for g in ALL])
        a.barh(y,val,left=acc,height=.65,label=caption,color=color)
        acc+=val
    for i,g in enumerate(ALL):
        a.text(acc[i]+3,i,str(int(acc[i])),va='center')
    a.set_yticks(y,ALL)
    a.invert_yaxis()
    a.set_xlim(0,201)
    a.legend(ncol=3,loc='upper left',bbox_to_anchor=(-.04,-.12),frameon=False,handlelength=1)
    fig.text(.55,.84,'B    Furniture selections by target',weight='bold',size=12)
    b = fig.add_axes([.612,.55,.325,.25])
    matrix = np.array([[int(s[k+'_sitting',g]['furniture']) for k in ('F4_3','F8_41','F8_57')] for g in ALL])
    b.imshow(matrix,vmin=0,vmax=55,cmap='Blues',aspect='auto')
    b.set_xticks(range(3),['F4 / ID 3','F8 / ID 41','F8 / ID 57'])
    b.set_yticks(y,ALL)
    for (i,k),v in np.ndenumerate(matrix):
        b.text(k,i,str(v),ha='center',va='center',weight='bold',color='white' if v>30 else navy)
    fig.text(.555,.483,'None of the seven methods selected a labelled person',fontsize=10)
    fig.text(.555,.461,'in the reviewed sitting intervals for these three tracks.',fontsize=10)
    fig.text(.07,.396,'C    Floor 8, ID 57, frame 7799',size=12,weight='bold')
    fig.text(.07,.364,'The person beam cleared the 0.80 gate. A table beam won the final ranking.',size=11)
    c = fig.add_axes([.13,.129,.807,.197])
    palette = {'Person':green,'Chair':orange,'Table':blue}
    c.axhline(.8,color=gray,ls='--',lw=1)
    c.grid(axis='y',color='#e4ebf0')
    for r in sample:
        k,v = int(r['beam']),float(r['D_probability'])
        c.vlines(k,.5,v,color=palette[r['reference']],alpha=.38,lw=3)
        c.scatter(k,v,s=70,c=palette[r['reference']],zorder=3)
        if r['reference']=='Person' or 'L13-D' in r['chosen']:
            text = 'Selected table' if 'L13-D' in r['chosen'] else 'Person'
            c.annotate(f'{text}  {v:.3f}',(k,v),xytext=(0,15),textcoords='offset points',
                       color=palette[r['reference']],ha='center',weight='bold')
    c.set_xlim(441.5,453.5)
    c.set_ylim(.5,1.135)
    c.set_yticks([.5,.6,.7,.8,.9,1])
    c.set_xticks([int(r['beam']) for r in sample])
    c.set_xlabel('Beam index in the first-ranked cluster (partial view)')
    c.set_ylabel('MLP output')
    c.legend(handles=[Line2D([],[],marker='o',linestyle='',color=v,label=k) for k,v in palette.items()],
             loc='upper right',bbox_to_anchor=(1.02,1.46),ncol=3,frameon=False,handletextpad=.15,columnspacing=1)
    fig.text(.07,.025,'L13-D ranks eligible beams by 80% MLP output and 20% geometric score. Reference classes do not identify individuals.',
             color=gray,fontsize=9.5)
    fig.savefig(dest/'l13_sitting.png',dpi=140)
    fig.savefig(dest/'l13_sitting.pdf')
    plt.close(fig)
    print(dest)


if __name__=='__main__':
    plot()
