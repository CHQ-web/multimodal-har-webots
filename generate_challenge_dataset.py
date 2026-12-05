"""Generate an independent, paired-resolution Webots challenge dataset.

Each family has exactly the same geometry, camera, actor identities and motion
at 360, 720 and 1080 beams. Families, not resolution variants, define splits.
Original webots/scenarios and data/simulation remain untouched.
"""
import argparse
import json
from pathlib import Path
import random

from generate_webots_dataset import actor, world_text

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / 'webots/challenge_scenarios'
WORLDS = ROOT / 'webots/worlds'
DATA = ROOT / 'data/challenge_simulation'
RESOLUTIONS = (360,720,1080)
CASES = ('crowded_crossing','partial_occlusion','degraded_lidar')
SPLIT_REPLICATES = {'train':2,'validation':1,'test':1}
SPLITS = {'train':1,'validation':2,'test':3}
COLORS = ([43,117,210],[210,78,43],[80,175,65],[157,75,185],[224,177,35])


def chair(x,y):
    parts=[((x-.12,y,.435),(.52,.55,.08),(.30,.26,.20)),((x-.38,y,.72),(.07,.55,.52),(.30,.26,.20))]
    for dx in (-.32,.08):
        for dy in (-.21,.21):
            parts.append(((x+dx,y+dy,.20),(.065,.065,.40),(.28,.23,.18)))
    return parts


def make_challenge(case, split, replicate, resolution):
    k=SPLITS[split]; idx=CASES.index(case)
    seed=20340000 + k*10000 + idx*100 + replicate
    rng=random.Random(seed)
    family=f'challenge_{split}_{case}_{replicate:03d}'
    shift=rng.uniform(-.14,.14)+.10*(k-1)
    cam=[rng.uniform(-.25,.25),-5.65-.12*k,1.27+rng.uniform(-.04,.04)]
    lidar=[1.6+rng.uniform(-.22,.22),-4.90-.13*k,.79+rng.uniform(-.05,.05)]
    room=[11.0+rng.uniform(0.,.5),13.3+rng.uniform(0.,.4)]
    palette=[list(c) for c in COLORS]; rng.shuffle(palette)
    sign=rng.choice((-1,1))
    def walk(n,lane,heading):
        direction=heading*sign
        x=(-2.05 if direction==1 else 2.05)+rng.uniform(-.15,.15)
        speed=rng.uniform(.85,1.12)
        return actor(n,'Walking',x,lane+shift,palette[n-1],direction=direction,speed=speed,path_length=speed*4+.23)
    objects=[]
    if case=='crowded_crossing':
        actors=[walk(1,.00,1),walk(2,.66,-1),walk(3,1.32,-1),walk(4,1.98,1)]
        # Same chair context across scenario types; no use of actor annotations in the algorithm.
        objects.extend(chair(2.7,2.45+shift))
    else:
        actors=[walk(1,.10,1),walk(2,.85,-1)]
        if case=='degraded_lidar':
            actors.append(walk(3,1.56,1))
        n=len(actors)+1
        x_stand=-1.18+ rng.uniform(-.18,.18)
        actors.append(actor(n,'Standing',x_stand,2.2+shift,palette[n-1],direction=sign))
        n+=1; x_sit=1.35+rng.uniform(-.18,.18); y_sit=2.35+shift
        actors.append(actor(n,'Sitting',x_sit,y_sit,palette[n-1]))
        objects.extend(chair(x_sit,y_sit))
        # Two lower-body blockers in the camera view. The laterally displaced
        # laser has a different line of sight; actual visibility is measured by QA.
        objects.extend([((-0.84+rng.uniform(-.15,.15),-1.15+shift,.57),(.83,.38,1.14),(.35,.40,.44)),
                        ((0.90+rng.uniform(-.15,.15),-1.45+shift,.60),(.78,.42,1.20),(.45,.40,.34))])
    objects.append(((3.5,2.65+shift,.5),(.7,.65,1.0),(.42,.47,.51)))
    dropout={'random_probability':0.,'full_scan_frames':[],'range_noise_std_m':0.}
    if case=='degraded_lidar':
        dropout={'random_probability':.22,'full_scan_frames':list(range(44,57)),'range_noise_std_m':.02}
    return {'scene':f'{family}_r{resolution:04d}','case':case,'split':split,'seed':seed,'frames':100,
            'fps':25,'width':1280,'height':720,'actors':actors,'objects':objects,'room':room,
            'camera_position':cam,'lidar_position':lidar,'lidar_beams':resolution,'camera_fov':1.1,
            'dropout':dropout,'motion_family':family,'resolution_family':family,
            'sensor_condition':'degraded' if case=='degraded_lidar' else 'clean'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--split',choices=('all',*SPLITS),default='all')
    args=p.parse_args()
    CONFIG.mkdir(parents=True,exist_ok=True); WORLDS.mkdir(parents=True,exist_ok=True)
    count=0; paired_count=0
    for split in SPLITS if args.split=='all' else (args.split,):
        for rep in range(1,SPLIT_REPLICATES[split]+1):
            for case in CASES:
                for resolution in RESOLUTIONS:
                    config=make_challenge(case,split,rep,resolution)
                    name=config['scene']; cfg=CONFIG/f'{name}.json'; world=WORLDS/f'{name}.wbt'
                    content=json.dumps(config,indent=2)+'\n'
                    # All resolution siblings use the same explicit simulation seed.
                    w=world_text(config).replace('WorldInfo { basicTimeStep 10 }',f'WorldInfo {{ basicTimeStep 10 randomSeed {config["seed"]} }}')
                    for path,value in ((cfg,content),(world,w)):
                        if path.exists() and path.read_text(encoding='utf-8')!=value:
                            raise FileExistsError(f'Existing configuration differs: {path}')
                        if not path.exists(): path.write_text(value,encoding='utf-8')
                    count+=1
                # Native simultaneous scan sensors share a single RGB and GT
                # capture. Each sensor uses its own actual Webots resolution.
                base=make_challenge(case,split,rep,360)
                family=base['resolution_family']; paired=WORLDS/f'{family}_paired.wbt'
                w=world_text(base).replace('WorldInfo { basicTimeStep 10 }',f'WorldInfo {{ basicTimeStep 10 randomSeed {base["seed"]} }}')
                w=w.replace(f'controllerArgs [ "{base["scene"]}" ]',f'controllerArgs [ "{base["scene"]}" "paired" ]')
                start=w.index('    DEF LASER Lidar {'); end=w.index('    }',start)+len('    }')
                block=w[start:end]
                extra='\n'.join(block.replace('DEF LASER Lidar',f'DEF LASER_R{r} Lidar').replace('name "lidar"',f'name "lidar_{r}"').replace('horizontalResolution 360',f'horizontalResolution {r}') for r in (720,1080))
                w=w[:end]+'\n'+extra+w[end:]
                if paired.exists() and paired.read_text(encoding='utf-8')!=w: raise FileExistsError(f'Existing paired world differs: {paired}')
                if not paired.exists(): paired.write_text(w,encoding='utf-8')
                paired_count+=1
    print(f'Generated or verified {count} challenge worlds and {paired_count} simultaneous-sensor worlds in {CONFIG}',flush=True)


if __name__=='__main__': main()
