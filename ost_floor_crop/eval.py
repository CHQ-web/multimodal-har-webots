"""Frozen, paired A/B/C replay for a single development floor."""
import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys


def evaluate():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['full'], required=True)
    parser.add_argument('--split', choices=['validation'], required=True)
    parser.parse_args()
    cfg = json.loads(Path('config.json').read_text(encoding='utf8'))
    sys.path.insert(0, cfg['project'])
    from semantic2d_crop_ablation import replay
    from real_data import checksum
    from extract_semantic2d import read
    root, dest = Path(cfg['root']), Path(cfg['out'])
    for path, sha in cfg['hashes'].items():
        if checksum(Path(path)) != sha:
            raise ValueError('Changed input '+path)
    with redirect_stdout(sys.stderr):
        replay(root, dest, 0, verify=(dest/'summary.json').exists())
    result = read(dest/'summary.json')
    if result['sequence'] != cfg['sequence'] or result['frames'] != cfg['frames']:
        raise ValueError('Unexpected source')
    if result['sha256']['cache_hashes.json'] != checksum(dest/'cache_hashes.json'):
        raise ValueError('Cache hash changed')
    if read(dest/'cache_hashes.json') != cfg['crops']:
        raise ValueError('Unfrozen crops')
    return dict(c_coverage_pct=result['groups'][2]['coverage_pct'], groups=result['groups'],
                products=result['sha256'], summary=checksum(dest/'summary.json'))


if __name__ == '__main__':
    print(json.dumps(evaluate(),allow_nan=False))
