"""Freeze the three scenes for matched M1-M6 window construction."""
from run_semantic2d_joint_lobby import (ROOT,LOBBY,NAME,BASE,WINDOWS,FLOORS_ROOT,FLOORS,
                                      Path,read,verified,execute,lock,frozen)


def scene(code,src,rgb):
    task=Path(read(src/'latest.json')['run'])
    cfg=verified(task)
    data=cfg['files']
    files={k:data[k] for k in ('pose','sensors','scans')}
    if code!='Lobby':
        files['gate']=data['gates']
    files['decisions']=frozen(task/'pass1/decisions.csv')
    meta=read(rgb/'manifest.json')
    for k,f,h in [('index','frames.csv','index_sha256'),('archive','images.bin','archive_sha256')]:
        files[k]=dict(path=str(rgb/f),sha=meta[h])
    if cfg['sequence']!=meta['sequence'] or cfg['frames']!=meta['frames']:
        raise ValueError('Wrong scene')
    return dict(code=code,name=cfg['sequence'],frames=cfg['frames'],rows=cfg['rows'],files=files)


def run():
    verified(WINDOWS)
    scenes=[scene('Lobby',LOBBY,BASE/'processed/semantic2d_rgb_v1')]
    for no,(name,n) in FLOORS.items():
        folder=BASE/'processed/semantic2d_floors_v1'/name/'processed/semantic2d_rgb_v1'
        scenes.append(scene('F'+str(no),FLOORS_ROOT/name,folder))
    if [s['name'] for s in scenes]!=[NAME,FLOORS[4][0],FLOORS[8][0]]:
        raise ValueError('Scene order')
    cfg=dict(scenes=scenes,original=frozen(WINDOWS/'pass1/windows.npz'))
    src=[('ost_semantic_joint/eval.py','eval.py'),('ost_semantic_windows/model.py','model.py'),
         ('real_data.py','real_data.py')]
    with lock(ROOT):
        execute(ROOT,'Semantic2D paired multimodal windows',cfg,src,'windows')


if __name__=='__main__':
    run()
