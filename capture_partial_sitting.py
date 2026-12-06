"""Capture independent development scenes with a partially visible seated person."""
import argparse
import json
import os
import random
import subprocess
from collections import defaultdict

import cv2

from challenge_round2_common import ROOT, read_json, rows, sha256, write_json
from generate_challenge_dataset import chair, COLORS
from generate_webots_dataset import actor, world_text
from run_webots_dataset import DEFAULT_EXECUTABLE
from validate_webots_dataset import validate

DATA = ROOT / 'data/recovery_simulation'
OUT = ROOT / 'results/masked_recovery'
CONFIG = ROOT / 'webots/recovery_scenarios'


def scenarios():
    for split, seeds in [('train', (8411, 3752, 9233, 5846)), ('validation', (1974, 6185, 7493))]:
        for seed in seeds:
            rng = random.Random(seed)
            name = f'recovery_{split}_partial_sitting_{seed}'
            x, y = rng.uniform(-.65, .65), rng.uniform(.05, .8)
            cx, cy = rng.uniform(-.30, .30), rng.uniform(-5.6, -5.1)
            palette = rng.sample(COLORS, 3)
            direction = 1 if seed % 2 else -1
            people = [actor(1, 'Sitting', x, y, palette[0]),
                      actor(2, 'Walking', -2.6 * direction, y + rng.uniform(.85, 1.4),
                            palette[1], direction=direction, speed=rng.uniform(.90, 1.12), path_length=6.1),
                      actor(3, 'Standing', -1.55 * direction, y - .15, palette[2], direction=-direction)]
            # Move the taller panel toward the hips while leaving the knees visible.
            hip_panel = seed in (5846, 7493)
            by = y - .75
            target_x = x + (.02 if hip_panel else .37)
            bx = cx + (target_x - cx) * (by - cy) / (y - cy)
            height = .87 if hip_panel else .46
            furniture = chair(x, y) + [((bx, by, height/2), (.30, .18, height), (.40, .46, .50))]
            yield dict(scene=name, case='partial_sitting', split=split, seed=seed, frames=128,
                       fps=25, width=1280, height=720, actors=people, objects=furniture,
                       room=[11, 13.5], camera_position=[cx, cy, rng.uniform(1.18, 1.30)],
                       lidar_position=[rng.uniform(1., 1.8), cy + .65, .77], lidar_beams=1080,
                       camera_fov=1.1, motion_family=name,
                       dropout=dict(random_probability=0., full_scan_frames=[], range_noise_std_m=0.))


def capture(spec):
    name = spec['scene']
    config = CONFIG / f'{name}.json'
    world = ROOT / 'webots/worlds' / f'{name}.wbt'
    folder = DATA / name
    if config.exists() and read_json(config) != json.loads(json.dumps(spec)):
        raise ValueError(f'Scenario changed: {name}. Use a fresh scene name.')
    write_json(config, spec)
    world_string = world_text(spec).replace('basicTimeStep 10 }', f'basicTimeStep 10 randomSeed {spec["seed"]} }}')
    world.write_text(world_string, encoding='utf-8')
    if not (folder / 'capture_summary.json').exists():
        if folder.exists():
            raise RuntimeError(f'Incomplete capture at {folder}. Preserve it before retrying.')
        env = os.environ.copy()
        env['PATH'] = str(ROOT / '.venv/Scripts') + os.pathsep + env['PATH']
        subprocess.run([str(DEFAULT_EXECUTABLE), '--mode=fast', '--batch', '--no-rendering',
                        '--minimize', '--stdout', '--stderr', '--port=1253', str(world)],
                       cwd=ROOT, env=env, check=True, timeout=300)
    summary = read_json(folder / 'capture_summary.json')
    for source, digest in summary['sha256'].items():
        if sha256(folder / source) != digest:
            raise ValueError(f'Capture mismatch: {source}')
    meta = read_json(folder / 'metadata.json')
    if meta['scenario_config_sha256'] != sha256(config) or meta['lidar_resolution'] != 1080:
        raise ValueError(f'Capture belongs to a different specification: {name}')
    qa, preview = validate(folder)
    anchors = defaultdict(set)
    for row in rows(folder / 'joints_gt.csv'):
        if row['person_id'] == 'P001' and int(row['visibility']) == 2:
            anchors[int(row['frame'])].add(int(row['joint_id']))
    counts = []
    for f in range(1, spec['frames'] + 1):
        joints = anchors[f]
        portion = 0 < len(joints) < 12
        counts.append(portion and bool(joints & {5, 6}) and bool(joints & {11, 12, 13, 14}))
    qa['partial_sitting_with_shoulder_and_hip_or_knee_frames'] = sum(counts)
    qa['frames_without_visible_sitting_anchor'] = sum(not v for v in anchors.values())
    if sum(counts) < 32 or qa['frames_without_visible_sitting_anchor']:
        raise ValueError(f'{name}: insufficient observed partial sitting: {sum(counts)} frames')
    cv2.imwrite(str(folder / 'annotated_preview.png'), preview)
    write_json(folder / 'qa_report.json', qa)
    return dict(scene=name, split=spec['split'], data=folder.relative_to(ROOT).as_posix(),
                resolution_family=name, frames=spec['frames'], summary=summary, qa=qa)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', action='store_true', required=True)
    parser.add_argument('--scene', action='append', choices=[s['scene'] for s in scenarios()])
    args = parser.parse_args()
    entries = []
    for scenario in scenarios():
        if args.scene and scenario['scene'] not in args.scene:
            continue
        item = capture(scenario)
        entries.append(item)
        print(item['scene'], item['qa']['partial_sitting_with_shoulder_and_hip_or_knee_frames'], flush=True)
    if args.scene:
        known = {item['scene']: item for item in entries}
        for spec in scenarios():
            name = spec['scene']
            if name in known:
                continue
            folder = DATA / name
            qa_file = folder / 'qa_report.json'
            if qa_file.exists() and read_json(qa_file).get('partial_sitting_with_shoulder_and_hip_or_knee_frames', 0) >= 32:
                known[name] = dict(scene=name, split=spec['split'], frames=spec['frames'],
                                   data=folder.relative_to(ROOT).as_posix(), resolution_family=name,
                                   summary=read_json(folder / 'capture_summary.json'), qa=read_json(qa_file))
        entries = [known[s['scene']] for s in scenarios() if s['scene'] in known]
    if len(entries) == len(list(scenarios())):
        write_json(DATA / 'manifest.json', {'sequences': entries})
