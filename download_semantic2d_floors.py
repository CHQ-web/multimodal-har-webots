"""Fetch two pinned Semantic2D recordings by byte range and verify both ZIP layers."""
import concurrent.futures as futures
from pathlib import Path
import shutil
import time
import zipfile
import zlib
import requests
from jrdb_alternatives import REVISIONS

ROOT = Path(r"D:\HAR_Research")
DIR = ROOT / "datasets/TempleRAIL/semantic2d/rosbags"
BASE = ROOT / "processed/semantic2d_floors_v1"
URL = 'https://huggingface.co/datasets/TempleRAIL/semantic2d/resolve/' + REVISIONS["TempleRAIL/semantic2d"] + '/dataset/rosbags.zip'
SCENES = {
    "2024-04-11-14-37-14": (1840168569, 278827384, 279142948, 3072273446),
    "2024-04-04-14-50-01": (1466900965, 373267495, 375158410, 859113523)
}


def block(arg):
    start, length, dst = arg
    if dst.exists() and dst.stat().st_size == length:
        return dst
    end = start + length - 1
    for retry in range(5):
        try:
            headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
            with requests.get(URL, headers=headers, stream=True, timeout=(15, 75)) as r:
                if r.status_code != 206 or r.headers.get('Content-Range') != f'bytes {start}-{end}/14326517368':
                    raise ValueError(f'Unexpected range {r.status_code}')
                data = r.content
                if len(data) != length:
                    raise ValueError('Incomplete range')
                dst.write_bytes(data)
                return dst
        except (requests.RequestException, ValueError) as e:
            print('retry', start, type(e).__name__, flush=True)
            if retry == 4:
                raise
            time.sleep(2 ** retry)


def valid(path, size, crc):
    if path.stat().st_size != size:
        raise ValueError(str(path))
    check = 0
    with path.open('rb') as f:
        for buf in iter(lambda: f.read(1048576), b''):
            check = zlib.crc32(buf, check)
    if check != crc:
        raise ValueError(f'CRC mismatch {path}')


def fetch(name):
    start, size, raw, crc = SCENES[name]
    DIR.mkdir(exist_ok=True, parents=True)
    target = DIR / (name+'.zip')
    if not target.exists():
        n = 16 * 1024 ** 2
        chunks = [(start+i, min(size-i, n), DIR / f'{name}.{i}.range') for i in range(0, size, n)]
        decoder = zlib.decompressobj(-15)
        tmp = target.with_suffix('.zip.partial')
        with futures.ThreadPoolExecutor(4) as pool, tmp.open('wb') as fp:
            for j, path in enumerate(pool.map(block, chunks)):
                fp.write(decoder.decompress(path.read_bytes()))
                print(name, j+1, '/', len(chunks), flush=True)
            fp.write(decoder.flush())
        if not decoder.eof or decoder.unused_data:
            raise ValueError('incomplete deflate')
        valid(tmp, raw, crc)
        tmp.rename(target)
        for _, _, p in chunks:
            p.unlink()
    valid(target, raw, crc)
    folder = BASE / name / 'semantic2d'
    folder.mkdir(exist_ok=True, parents=True)
    bag = folder / (name+'.bag')
    with zipfile.ZipFile(target) as z:
        info = z.getinfo(bag.name)
        if not bag.exists():
            tmp = bag.with_suffix('.bag.partial')
            with z.open(info) as src, tmp.open('wb') as fp:
                shutil.copyfileobj(src, fp, 1024**2)
            tmp.rename(bag)
        valid(bag, info.file_size, info.CRC)
    print('Verified', bag, bag.stat().st_size, flush=True)


if __name__ == '__main__':
    for sequence in SCENES:
        fetch(sequence)
