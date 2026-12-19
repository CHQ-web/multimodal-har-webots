"""Generate a local, scene-aware viewer for unlabelled Engineering floors only."""
from pathlib import Path
import base64,json
from collections import defaultdict
import numpy as np
from run_semantic2d_joint_lobby import ROOT,verified,read,checksum,write_json
from semantic2d_action_review import csvrows
from contextlib import ExitStack


def generate(task):
    cfg=verified(task)
    src=task/'pass1'
    dest=task/'floor_annotation'
    clips=dest/'clips'
    clips.mkdir(exist_ok=True,parents=True)
    digest=checksum(src/'windows.npz')
    pending=list(csvrows(task/'development/pending_review.csv'))
    events=defaultdict(set)
    for r in csvrows(src/'identity_events.csv'):
        events[r['window_id']].add(int(r['step']))
    items=[]
    records={}
    with ExitStack() as stack, np.load(src/'windows.npz',allow_pickle=False) as z:
        a=dict(z)
        for scene in cfg['scenes'][1:]:
            paths=scene['files']
            code=scene['code']
            index=list(csvrows(Path(paths['index']['path'])))
            archive=stack.enter_context(Path(paths['archive']['path']).open('rb'))
            records[code]=(index,archive)
        for num,row in enumerate(pending):
            i=int(row['array_index'])
            key=row['window_id']
            code=row['scene']
            if a['window_id'][i]!=key or code not in records:
                raise ValueError('Invalid annotation queue')
            index,archive=records[code]
            frames=a['frame'][i]
            unique,inverse=np.unique(frames,return_inverse=True)
            content=[]
            for f in unique:
                r=index[f]
                archive.seek(int(r['offset']))
                payload=archive.read(int(r['size']))
                import hashlib
                if not np.all(a['jpeg_sha'][i,frames==f]==hashlib.sha256(payload).hexdigest()):
                    raise ValueError('Frame changed')
                content.append(base64.b64encode(payload).decode('ascii'))
            boxes=a['boxes'][i]
            joints=a['X'][i]
            center=(boxes[:,:2]+boxes[:,2:])*.5
            points=np.rint(joints[:,:,:2]*(boxes[:,3]-boxes[:,1])[:,None,None]+center[:,None,:]).astype(int)
            clip=dict(id=key,images=content,idx=inverse.reshape(-1).tolist(),frames=frames.tolist(),
                      box=boxes.round(1).tolist(),pose=[[pt.tolist() if v else None for pt,v in zip(ps,mask)]
                                                for ps,mask in zip(points,joints[:,:,3])])
            (clips/f'{num}.js').write_text('receive('+json.dumps(clip,separators=(',',':'))+');',encoding='ascii')
            items.append(dict(id=key,i=num,scene=code,track=int(row['track_id']),first=int(frames[0]),
                last=int(frames[-1]),n=len(unique),good=int(row['good_pose_steps']),qc=bool(a['pose_qc'][i]),
                risks=row['risks'].split('|') if row['risks'] else [],steps=sorted(events[key]),
                counts=[int(row[k+'_steps']) for k in a['groups']]))
    t=Path(__file__).with_name('semantic2d_action.html').read_text(encoding='utf8')
    for before,after in [('工程楼大厅','工程楼四层与八层'),('五组均覆盖','两组均覆盖'),
         ('["L1","L2","L3","L4","L5"]','["L8","L11-D"]'),
         ('"轨迹 "+c.track','c.scene+"　轨迹 "+c.track'),('+"　ID "+c.track','+"　"+c.scene+" ID "+c.track'),
         ('String(c.track)!==track','c.scene+"-"+c.track!==track'),
         ('items.map(c=>c.track)','items.map(c=>c.scene+"-"+c.track)'),
         ('semantic2d_actions.csv','semantic2d_floor_actions.csv'),('semantic2d_action_v1_','semantic2d_joint_floor_'),
         ('__DIGEST__',digest),('__ITEMS__',json.dumps(items,separators=(',',':')))]:
        if before not in t:
            raise ValueError('Template changed: '+before)
        t=t.replace(before,after)
    (dest/'index.html').write_text(t,encoding='utf8')
    write_json(dest/'receipt.json',dict(manifest=digest,html=checksum(dest/'index.html'),
              clips={p.name:checksum(p) for p in sorted(clips.glob('*.js'))}))
    print('Clips',len(items),dest/'index.html')


if __name__=='__main__':
    generate(Path(read(ROOT/'latest.json')['run']))
