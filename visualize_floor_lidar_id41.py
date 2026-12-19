"""Visual audit only. Read semantic labels after the L1-L5 decisions are fixed."""
import json
from pathlib import Path
from fractions import Fraction

import av
import cv2
import numpy as np
from report_semantic2d_floor_lidar import DEST, load, loadrows
from run_semantic2d_floor_visual import DATA, FLOORS, read, checksum, write_json
from ost_semantic2d.model import Geometry, project
from tracking_video import text, BG, WHITE, MUTED, MINT, GOLD, ROSE

COLORS={1:(65,179,255),7:(255,145,200),4:(99,244,101)}
TURQ=(255,235,49)


def draw(f,person,img,row,geom,raw,valid,ref,shift):
    out=np.full((730,1480,3),BG,np.uint8)
    text(out,'Semantic2D   /   Floor 8   /   ID 41',26,47,30)
    text(out,'Frame '+str(f)+'    |    Scan '+str(row['scan']),1450,45,22,MUTED,'mono',True)
    text(out,'RGB  +  knee and ankle estimates',26,97,23,MINT)
    text(out,'LiDAR projection  /  reference classes',514,97,23,MINT)
    text(out,'L5 decision',1030,97,23,MINT)
    j=int(row['scan'])
    x,y,u,v=person['box']
    side=min(360,max(222,int(max(u-x,v-y)*1.19)))
    left=int(np.clip((x+u-side)/2,0,640-side))
    top=int(np.clip((y+v-side)/2,0,360-side))
    def pt(p):
        return tuple(np.rint((np.array(p)-[left,top])*464/side).astype(int))
    small=cv2.resize(img[top:top+side,left:left+side],(464,464),interpolation=cv2.INTER_CUBIC)
    cv2.rectangle(small,pt([x,y]),pt([u,v]),MUTED,1,cv2.LINE_AA)
    a=small.copy()
    b=(small*.66).astype(np.uint8)
    for screen in (a,b):
        for knee,ankle in [(13,15),(14,16)]:
            if person['mask'][knee] and person['mask'][ankle]:
                p,q=[pt(person['keypoints'][i]) for i in (knee,ankle)]
                cv2.line(screen,p,q,BG,7,cv2.LINE_AA)
                cv2.line(screen,p,q,TURQ,3,cv2.LINE_AA)
                for point in (p,q):
                    cv2.circle(screen,point,7,BG,-1,cv2.LINE_AA)
                    cv2.circle(screen,point,5,TURQ,-1,cv2.LINE_AA)
    inds=np.flatnonzero(valid[j])
    xyz=np.column_stack([geom.cs[inds]*raw[j,inds,None],np.zeros(len(inds))])
    uv=project(xyz,*geom.params)+[0,shift]
    take=((uv>=[x,y])&(uv<=[u,v])).all(1)
    for k,p in zip(inds[take],uv[take]):
        cv2.circle(b,pt(p),5,BG,-1,cv2.LINE_AA)
        cv2.circle(b,pt(p),3,COLORS.get(int(ref[j,k]),MUTED),-1,cv2.LINE_AA)
    hit=row['L5']=='accept'
    if hit:
        p=pt([float(row['u']),float(row['v'])])
        cv2.circle(b,p,12,BG,6,cv2.LINE_AA)
        cv2.circle(b,p,12,WHITE,3,cv2.LINE_AA)
        cv2.circle(b,p,4,COLORS.get(int(ref[j,int(row['beam'])]),MUTED),-1,cv2.LINE_AA)
    out[120:584,26:490]=a
    out[120:584,514:978]=b
    text(out,'Accepted' if hit else 'Abstained',1030,161,32,GOLD if hit else MUTED)
    text(out,'Beam class (official label)',1030,213,20,MUTED,'reg')
    text(out,(row['category'] or 'Unlabeled') if hit else 'No selection',1030,255,30,WHITE)
    for i,(name,key,unit) in enumerate([('Range','range_m','m'),('To knee','knee_px','px'),('To ankle','ankle_px','px'),('To shank','shank_px','px'),('L5 score','L5_score','')]):
        value=f"{float(row[key]):.3f} {unit}" if hit and row[key] else '-'
        text(out,name,1030,320+i*50,21,MUTED,'reg')
        text(out,value,1445,320+i*50,22,WHITE,'mono',True)
    text(out,'C pose   /   '+row['joints']+' joints',26,624,21,WHITE)
    text(out,'L1 - L5',514,624,20,MUTED)
    for i in range(1,6):
        key='L'+str(i)
        yes=row[key]=='accept'
        text(out,key+('  yes' if yes else '  no'),550+i*90,624,18,MINT if yes else ROSE)
    for x1,label,col in [(28,'Shank',TURQ),(200,'Person',COLORS[4]),(397,'Chair',COLORS[1]),(570,'Table',COLORS[7]),(750,'Other / unknown',MUTED),(1060,'Selected beam',WHITE)]:
        cv2.circle(out,(x1+6,680),7,col,2 if col==WHITE else -1,cv2.LINE_AA)
        text(out,label,x1+25,687,19,WHITE,'reg')
    return out


def main():
    cfg,_,labels,_,_=load(8)
    p=cfg['files']
    geom=Geometry(read(Path(p['model']['path'])))
    with np.load(p['scans']['path']) as a:
        raw,valid=a['raw'],a['valid']
    rows={int(r['frame']):r for r in loadrows(DEST/'id41_observations.csv')}
    path=DEST/'id41_lidar.mp4'
    pts=[]
    with av.open(str(path),'w',options={'movflags':'+faststart'}) as mux, Path(p['pose']['path']).open() as file:
        stream=mux.add_stream('libx264',rate=15)
        stream.width,stream.height,stream.pix_fmt=1480,730,'yuv420p'
        stream.codec_context.time_base=stream.time_base=Fraction(1,1000000)
        stream.options={'crf':'17','preset':'veryfast','bf':'0'}
        stream.thread_count=4
        for f,line in enumerate(file):
            if f<5514 or f>5723:
                continue
            obj=json.loads(line)
            if f==5514:
                start=obj['rgb_ns']
            im=cv2.imread(str(DATA/FLOORS[8][0]/'semantic2d'/'rgb'/f'{f:06d}.jpg'))
            if f in rows:
                t=next(t for t in obj['tracks'] if t['track_id']==41)
                screen=draw(f,t,im,rows[f],geom,raw,valid,labels,cfg['shift'])
            else:
                screen=np.full((730,1480,3),BG,np.uint8)
                screen[110:650,260:1220]=cv2.resize(im,(960,540))
                text(screen,f'Frame {f}   /   ID 41 absent',260,82,28)
            if f in [5562,5625,5706]:
                if not cv2.imwrite(str(DEST/f'case_{f}.jpg'),screen,[cv2.IMWRITE_JPEG_QUALITY,96]):
                    raise OSError(f)
            fr=av.VideoFrame.from_ndarray(screen,format='bgr24')
            fr.time_base=Fraction(1,1000000)
            fr.pts=round((obj['rgb_ns']-start)/1000)
            pts.append(fr.pts)
            for pkt in stream.encode(fr):
                mux.mux(pkt)
        for pkt in stream.encode():
            mux.mux(pkt)
    with av.open(str(path)) as test:
        for fr,expected in zip(test.decode(video=0),pts,strict=True):
            if abs(float(fr.time_base*fr.pts)*1e6-expected)>1:
                raise ValueError('Clock mismatch')
    if len(pts)!=210:
        raise ValueError('Timeline incomplete')
    write_json(DEST/'receipt.json',dict(verified_frames=len(pts),files={f.name:checksum(f) for f in DEST.iterdir()
               if f.is_file() and f.name!='receipt.json'}))
    print('Verified',len(pts),path)


if __name__=='__main__':
    main()
