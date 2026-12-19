"""Open-ScientistTwo entry point for one new Semantic2D sequence."""
import argparse
from contextlib import redirect_stdout, redirect_stderr
import json
from pathlib import Path
import sys


def evaluate():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['full'], required=True)
    p.add_argument('--split', choices=['validation'], required=True)
    p.parse_args()
    config = json.loads(Path('config.json').read_text(encoding='utf8'))
    project = Path(config['project'])
    sys.path.insert(0, str(project))
    from real_data import checksum, write_json
    from extract_semantic2d import extract, read, lock
    from check_semantic2d_extraction import verify
    root = Path(config['root'])
    dst = root / 'processed/semantic2d_visual_v1'
    for name, digest in config['files'].items():
        if checksum(Path(name)) != digest:
            raise ValueError('Changed baseline input: '+name)
    with lock(dst), (dst/'inference.log').open('a', encoding='utf8', buffering=1) as log:
        with redirect_stdout(log), redirect_stderr(log):
            extract(root, dst, 0)
            cfg = read(dst/'config.json')
            if cfg['source']['sequence'] != config['sequence'] or cfg['frames'] != config['frames']:
                raise ValueError('Wrong scene or incomplete input')
            for k,v in config['baseline'].items():
                if cfg[k] != v:
                    raise ValueError('Lobby settings mismatch: '+k)
            report = verify(root, dst, 0)
            if report['paired_scan_frames'] != config['online']:
                raise ValueError('Wrong scan assignments')
            write_json(dst/'audit.json', report)
    return dict(sequence=config['sequence'], frames=report['frames'], ids=report['track_ids'],
                paired=report['paired_scan_frames'], stats=report['stats'],
                audit_sha256=checksum(dst/'audit.json'), products=report['source_products'])


if __name__ == '__main__':
    print(json.dumps(evaluate(), allow_nan=False))
