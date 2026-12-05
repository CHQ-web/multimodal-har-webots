"""Verify paired-resolution captures and measure development-only scan coverage.

Ground truth actor centers are used exclusively in the descriptive coverage
diagnostic, not as tracker input. Test frames are only checked structurally.
"""
import argparse
import json
from collections import Counter, defaultdict

import cv2
import numpy as np

from generate_challenge_dataset import ROOT, DATA, CONFIG, RESOLUTIONS, SPLIT_REPLICATES, CASES
from baseline_eval_common import sha256, rows
from association_variants import cluster_sequence
from webots_lidar_geometry import associate


def check_pair(family, entries):
    if {e['lidar_resolution'] for e in entries}!=set(RESOLUTIONS) or len(entries)!=3:
        raise RuntimeError(f'Incomplete resolution family: {family}')
    configs=[]
    for e in entries:
        cfg=json.loads((ROOT/e['config']).read_text(encoding='utf-8'))
        configs.append({k:v for k,v in cfg.items() if k not in ('scene','lidar_beams')})
    if any(c!=configs[0] for c in configs[1:]): raise RuntimeError(f'Non-resolution config difference: {family}')
    first=entries[0]; ref=ROOT/first['data']
    meta=json.loads((ref/'metadata.json').read_text(encoding='utf-8'))
    identical_video=True; identical_rgb=True; identical_masks=True
    for e in entries[1:]:
        d=ROOT/e['data']; other=json.loads((d/'metadata.json').read_text(encoding='utf-8'))
        for k in ('camera_position','camera_rotation_matrix','camera_fov','lidar_position','lidar_rotation_matrix','fps','width','height','actors'):
            if other[k]!=meta[k]: raise RuntimeError(f'Non-resolution calibration difference: {family}/{k}')
        # Exactly equal trajectory, labels, visible bboxes and joints.
        for name in ('ground_truth.csv','joints_gt.csv'):
            if sha256(ref/name)!=sha256(d/name): raise RuntimeError(f'Nonidentical GT across resolution variants: {family}/{name}')
        identical_video &= first['summary']['sha256']['video.mp4']==e['summary']['sha256']['video.mp4']
        for frame in range(1,meta['frames']+1):
            for folder in ('rgb','masks'):
                name=f'{folder}/{frame:04d}.png'
                same=sha256(ref/name)==sha256(d/name)
                if not same:
                    # PNG serialization may vary; compare decoded pixels.
                    a=cv2.imread(str(ref/name),cv2.IMREAD_UNCHANGED); b=cv2.imread(str(d/name),cv2.IMREAD_UNCHANGED)
                    same=np.array_equal(a,b)
                if folder=='rgb': identical_rgb &= same
                else: identical_masks &= same
    if not identical_rgb or not identical_masks:
        raise RuntimeError(f'Paired visual observations differ: {family}')
    return {'family':family,'split':first['split'],'case':first['case'],'resolutions':sorted(RESOLUTIONS),
            'gt_and_joints_identical':True,'rgb_pixels_identical':True,'mask_pixels_identical':True,'encoded_video_hash_identical':bool(identical_video)}


def development_coverage(entry):
    if entry['split']=='test': raise RuntimeError('No test diagnostic')
    folder=ROOT/entry['data']; meta=json.loads((folder/'metadata.json').read_text(encoding='utf-8'))
    clusters=cluster_sequence(rows(folder/'lidar.csv'),meta)
    gt=defaultdict(list)
    for r in rows(folder/'ground_truth.csv'):
        if r['visible']=='1': gt[int(r['frame'])].append(np.array([float(r['x']),float(r['y'])]))
    distances=[]; matched=0; visible=0; support=[]; cluster_count=0
    for frame in range(1,meta['frames']+1):
        points=gt[frame]; cs=clusters.get(frame,[]); visible+=len(points); cluster_count+=len(cs)
        if cs:
            distances.extend(float(min(np.linalg.norm(p-c['center']) for c in cs)) for p in points)
        pairs=associate(points,cs,.8); matched+=len(pairs)
        support.extend(cs[k]['point_count'] for k,dist in pairs.values())
    return {'family':entry['resolution_family'],'split':entry['split'],'case':entry['case'],'resolution':entry['lidar_resolution'],
            'visible_actor_frames':visible,'nearby_unique_matches':matched,'coverage':matched/visible if visible else 0,
            'cluster_count':cluster_count,'mean_points_per_matched_cluster':float(np.mean(support)) if support else None,
            'median_nearest_cluster_distance_m':float(np.median(distances)) if distances else None,
            'valid_returns':entry['qa']['valid_lidar_returns'],'scan_rows':entry['qa']['lidar_rows']}


def figures(groups, entries, output_prefix):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    x=np.arange(len(RESOLUTIONS)); w=.25
    fig,axes=plt.subplots(1,2,figsize=(11,4.6))
    for j,(condition,color) in enumerate((('all','#326C96'),('clean','#349880'),('degraded','#D78451'))):
        keys=[f'{r}_{condition}' for r in RESOLUTIONS]
        if not all(k in groups for k in keys): continue
        cov=[100*groups[k]['coverage'] for k in keys]; support=[groups[k]['mean_points_per_matched_cluster'] or 0 for k in keys]
        a=axes[0].bar(x+(j-1)*w,cov,w,label=condition,color=color); axes[0].bar_label(a,fmt='%.1f',padding=2,fontsize=7)
        b=axes[1].bar(x+(j-1)*w,support,w,label=condition,color=color); axes[1].bar_label(b,fmt='%.1f',padding=2,fontsize=7)
    axes[0].set(ylim=(0,112),ylabel='Nearby cluster coverage (%)',title='One-to-one GT-centre geometry proxy')
    axes[1].set(ylabel='Mean points per matched cluster',title='Cluster support')
    for a in axes: a.set(xticks=x,xticklabels=RESOLUTIONS,xlabel='Native LiDAR beams'); a.legend(fontsize=8)
    fig.suptitle('Development families: paired LiDAR resolution comparison'); fig.tight_layout()
    fig.savefig(DATA/f'{output_prefix}_resolution_comparison.png',dpi=180,bbox_inches='tight'); plt.close(fig)
    # One train preview per scenario type; no held-out visual inspection.
    tiles=[]
    for case in CASES:
        e=next((r for r in entries if r['split']=='train' and r['case']==case and r['lidar_resolution']==360),None)
        if e is not None:
            tile=cv2.imread(str(ROOT/e['data']/'annotated_preview.png'))
            if tile is not None: tiles.append(tile)
    if tiles: cv2.imwrite(str(DATA/f'{output_prefix}_train_preview.png'),np.vstack(tiles))


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--development-only',action='store_true',help='Summarize completed train/validation families without opening test captures')
    args=p.parse_args()
    manifest_path=DATA/'challenge_manifest.json'
    entries=json.loads(manifest_path.read_text(encoding='utf-8'))['sequences']
    if args.development_only: entries=[e for e in entries if e['split']!='test']
    if any(e['state']!='structural_QA_pass' for e in entries): raise RuntimeError('Not all requested scenes passed QA')
    family_map=defaultdict(list); info=defaultdict(Counter); labels=defaultdict(Counter)
    seeds={}; video_hashes={}; pair_checks=[]
    for e in entries:
        folder=ROOT/e['data']; family=e['resolution_family']; split=e['split']
        family_map[family].append(e)
        if seeds.setdefault(e['seed'],family)!=family: raise RuntimeError('Seed reused across families')
        if video_hashes.setdefault(e['summary']['sha256']['video.mp4'],family)!=family: raise RuntimeError('Video duplicated across families')
        if sha256(ROOT/e['config'])!=e['config_sha256']: raise RuntimeError('Config changed')
        for f,digest in e['summary']['sha256'].items():
            if sha256(folder/f)!=digest: raise RuntimeError(f'Changed capture: {folder}/{f}')
        q=e['qa']; c=info[split]; c.update({'captures':1,'frames':q['frames'],'actor_frames':q['actor_frames'],'visible_actor_frames':sum(q['actor_visible_frames'].values()),'lidar_rows':q['lidar_rows'],'valid_lidar_returns':q['valid_lidar_returns'],'bytes':sum(p.stat().st_size for p in folder.rglob('*') if p.is_file())})
        if e['lidar_resolution']==360:
            c.update({'independent_families':1,'unique_rgb_frames':q['frames'],'unique_actor_frames':q['actor_frames'],'frames_with_box_overlap_ge_020':q['frames_with_pair_iou_ge_020'],'frames_with_3plus_visible_actors':q['frames_with_3plus_visible_actors'],'actor_frames_below_half_sequence_max_pixels':q['actor_frames_below_half_sequence_max_pixels'],'invisible_actor_frames':q['invisible_actor_frames']})
            labels[split].update(r['activity'] for r in rows(folder/'ground_truth.csv'))
    for family, es in sorted(family_map.items()):
        if len({e['split'] for e in es})!=1: raise RuntimeError('Cross-split paired family leakage')
        pair_checks.append(check_pair(family,es)); print('PAIRED QA PASS',family,flush=True)
    dev=[development_coverage(e) for e in entries if e['split'] in ('train','validation')]
    groups={}
    for r in RESOLUTIONS:
        for cond in ('all','clean','degraded'):
            v=[s for s in dev if s['resolution']==r and (cond=='all' or (s['case']=='degraded_lidar')==(cond=='degraded'))]
            if not v: continue
            total=sum(s['visible_actor_frames'] for s in v); matched=sum(s['nearby_unique_matches'] for s in v)
            # Weight cluster support across all associated actor-frame pairs.
            support=sum((s['mean_points_per_matched_cluster'] or 0)*s['nearby_unique_matches'] for s in v)
            groups[f'{r}_{cond}']={'captures':len(v),'visible_actor_frames':total,'nearby_unique_matches':matched,'coverage':matched/total if total else None,'mean_points_per_matched_cluster':support/matched if matched else None,'valid_returns':sum(s['valid_returns'] for s in v),'scan_rows':sum(s['scan_rows'] for s in v)}
    report={'scope':'Development-only geometry; all requested scenes structural QA and pair equivalence only. No test tracking inference.','splits':{s:{**dict(c),'unique_actor_frame_labels':dict(labels[s])} for s,c in info.items()},'pair_checks':pair_checks,'development_coverage_by_resolution':groups,'development_scene_coverage':dev,
            'notes':['Resolution variants share identical RGB and GT; do not count them as independent training clips.','One-to-one closeness to annotated actor centers with 0.8 m gate is a geometry proxy, not human-return identity or tracking accuracy.','Degraded scans use the same full-dropout schedule and fixed per-beam noise/drop probability; differing resolution means individual random beam draws are not paired.']}
    dest=DATA/('challenge_development_overview.json' if args.development_only else 'challenge_overview.json')
    dest.write_text(json.dumps(report,indent=2),encoding='utf-8')
    figures(groups,entries,dest.stem)
    print(json.dumps({'splits':report['splits'],'development_coverage_by_resolution':groups},indent=2),flush=True)
    print('Report:',dest)


if __name__=='__main__': main()
