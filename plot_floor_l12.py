"""Plot the frozen sitting comparison and a measured range profile for case 57."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from report_semantic2d_floor_l12 import ALL,OUT,Path,read,checksum,verified,FLOORS_ROOT,rows
from real_data import table


def render():
    task = Path(read(OUT/'latest.json')['run'])
    cfg = verified(task)
    dest = task/'report'
    proof = read(dest/'receipt.json')
    for k,v in proof['products'].items():
        if checksum(dest/(k+'.csv'))!=v:
            raise ValueError('Report changed')
    summary = {(r['scope'],r['group']):r for r in rows(dest/'summary.csv')}
    case = next(r for r in rows(dest/'focus.csv') if r['track_id']=='57' and r['frame']=='7799')
    j = int(case['scan'])
    job = next(r for r in cfg['jobs'] if r['floor']==8)
    path = Path(job['files']['scans']['path'])
    lab = FLOORS_ROOT.parent/job['sequence']/'point_labels/reference.npz'
    if (checksum(path)!=job['files']['scans']['sha'] or
            checksum(lab)!=read(FLOORS_ROOT/'report/sources.json')['runs']['8']['labels']):
        raise ValueError('Source mismatch')
    with np.load(path) as z, np.load(lab) as k:
        ranges, labels = z['raw'][j], k['labels'][j]
    cluster = next(r for r in rows(task/'pass1/proposals8.csv') if r['track_id']=='57' and
                   r['frame']=='7799' and r['rank']=='1')
    colors = {4:'#087f67',7:'#356895',1:'#c36725'}
    names = {4:'Person',7:'Table',1:'Chair'}
    ks = np.arange(437,454)
    points = [dict(beam=k,range_m=ranges[k],semantic=names[labels[k]],
                   methods=' '.join(g for g in ALL if int(case[g])==k)) for k in ks]
    table(dest/'case7799.csv',points,list(points[0]))
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':'#192f46',
                         'axes.labelcolor':'#425873','xtick.color':'#425873','ytick.color':'#425873',
                         'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#c1cfda'})
    fig = plt.figure(figsize=(12.2,8.6))
    fig.text(.06,.944,'Sitting observations on Engineering floors 4 and 8',size=20,weight='bold')
    fig.text(.06,.901,'52 annotated windows   /   998 person-frames   /   400 with scan labels',size=12)
    left = fig.add_axes([.11,.565,.405,.249])
    right = fig.add_axes([.585,.565,.35,.249])
    y = np.arange(6)
    left.set_title('A    Accepted beams by reference class',loc='left',pad=16,weight='bold',size=12)
    acc = np.zeros(6)
    for key,col,title in [('person',colors[4],'Person'),('furniture','#c36725','Furniture'),
                          ('other','#73829c','Other'),('unknown','#d9e2eb','Unknown')]:
        cnt = np.array([int(summary['sitting',g][key]) for g in ALL])
        left.barh(y,cnt,left=acc,height=.63,color=col,label=title)
        acc += cnt
    for i,a in enumerate(acc):
        left.text(a+4,i,str(int(a)),va='center',size=9)
    left.set_yticks(y,ALL)
    left.set_xlim(0,350)
    left.invert_yaxis()
    left.legend(ncol=4,frameon=False,bbox_to_anchor=(-.06,-.11),loc='upper left',fontsize=9,
                handlelength=1,columnspacing=1.3)
    right.set_title('B    Furniture selections by track',loc='left',pad=16,weight='bold',size=12)
    grid = np.array([[int(summary[k+'_sitting',g]['furniture']) for k in ['F4_3','F8_41','F8_57']]
                     for g in ALL])
    right.imshow(grid,aspect='auto',cmap='Blues',vmin=0,vmax=57)
    right.set_xticks(range(3),['F4 / ID 3','F8 / ID 41','F8 / ID 57'])
    right.set_yticks(y,ALL)
    for (i,k),v in np.ndenumerate(grid):
        right.text(k,i,str(v),va='center',ha='center',color='white' if v>=32 else '#102c43',weight='bold')
    fig.text(.585,.502,'No confirmed person selections in these three sitting cases.',
             size=8.4,wrap=True)
    ax = fig.add_axes([.11,.15,.825,.234])
    ax.set_title('C    Floor 8, ID 57  /  frame 7799  /  scan 22092',loc='left',pad=16,size=12,weight='bold')
    ax.axvspan(int(cluster['start'])-.5,int(cluster['end'])+.5,color='#eef3fa')
    ax.scatter(ks,ranges[ks],c=[colors[k] for k in labels[ks]],s=68,zorder=3)
    ax.set_xlim(436.5,453.5)
    ax.set_ylim(2.65,3.72)
    ax.set_ylabel('Range (m)')
    ax.set_xticks(ks)
    ax.set_xlabel('Beam index')
    ax.grid(axis='y',color='#e1e7ed')
    for p in points:
        b = p['beam']
        if p['methods'] or p['semantic']=='Person':
            text = p['methods'].replace('L12-C L12-D','L12-C / D') or 'Person'
            offset = {439:(0,27),442:(-30,22),444:(0,26),445:(31,-40),449:(9,30)}[b]
            ax.annotate(text,(b,ranges[b]),xytext=offset,textcoords='offset points',ha='center',weight='bold',
                        arrowprops=dict(arrowstyle='->',color='#425873'))
    ax.legend(handles=[Line2D([],[],color=colors[k],marker='o',linestyle='',label=v) for k,v in names.items()],
              loc='upper right',bbox_to_anchor=(1.01,1.25),frameon=False,ncol=3,handletextpad=.3)
    fig.text(.06,.045,'Shading marks the first-ranked cluster (442–471), shown in part. L11-D abstained. Beam labels do not identify individuals.',size=10)
    fig.savefig(dest/'l12_sitting.png',dpi=150)
    fig.savefig(dest/'l12_sitting.pdf')
    plt.close(fig)


if __name__=='__main__':
    render()
