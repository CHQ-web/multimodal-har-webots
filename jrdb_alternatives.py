"""Plan, probe or fetch independent public development subsets. No HF token required."""

import argparse
import hashlib
import os
from pathlib import Path
import tempfile
import zipfile
import zlib

import requests


REVISIONS = {
    "trackbench/mot17": "8b0a3a906881b823d9060e62111276b1b7dfc20f",
    "trackbench/mot20": "49a247949cb9b9084d7011222b50ea5fd63da94f",
    "TempleRAIL/semantic2d": "d46530bc9090a65f31a9724fa170c8429824f932",
}
LOBBY = "2024-04-04-12-16-41"
# ZIP member of dataset/rosbags.zip at the pinned revision, raw DEFLATE.
# Offset = local header at byte 70 + 93 bytes header and extra fields.
OFFSET, PACKED, UNPACKED, CRC32 = 163, 705331227, 708638128, 3267413670
FILES = {
    "mot17": ("trackbench/mot17", {
        "frames/MOT17-02.tar": (106117120, "6dce44530e7ed464a5e09a8a19b2994d00eb385543ab016b9e41c6e6f64a9d54"),
        "frames/MOT17-11.tar": (128040960, "daa69aa17349f8c1d4740b5b375f283393a719ff31b12866e7bd20fab36100a3"),
        "annotations/boxes.parquet": (922651, "31e767182fae0635ae1dd058fe8d203d56e51b5d8681448fc3adf9f286989172"),
        "frames/index_full.parquet": (87668, "1a89103e6fa9c4a98f7b7654ff4ec0d773bb26ebd5c59ba4a635c2adee065cf8"),
        "sequences.parquet": (4162, "11d70a193eda7a10ded8ce4a37a7cf1a39401810feb106699a0b0140436e0f5c"),
        "splits.parquet": (2317, "39de01cffd92ea66a469e2f9eea98b45f8245712f86ba5b591d230a80c1fd93c"),
    }),
    "mot20": ("trackbench/mot20", {
        "frames/MOT20-01.tar": (182640640, "2fb3578a638b66bd175cec8b480fe8d592d1d34be2891b1f14f82025384fe6ec"),
        "annotations/boxes.parquet": (8604775, "b222f71452784dd58f852219131a26f088c537ad9cef2178e3c656d1f3bf28a8"),
        "frames/index_full.parquet": (104614, "069a46b329a368b635ca18e49ab5a62b048a5d3005d1b193b8b48c7f90bbdc78"),
        "sequences.parquet": (4091, "1c5ab786e6557f8bd34fe5f1f25ae23eecc2d38b4c0e3662f0e6e3f141f57acc"),
        "splits.parquet": (2234, "b8d717c10a79f1b5ea0ce0610ba326720327733bf87727bbad513bd33cc227cf"),
    }),
    "lobby": ("TempleRAIL/semantic2d", {"dataset/rosbags.zip": (PACKED, None)}),
    "points": ("TempleRAIL/semantic2d", {
        "dataset/semantic2d_data.zip": (1445584162, "2322818ddbebebe371f8937961b13ac227abd03ffb029ae3dc21625f6b0f856d"),
    }),
}


def verify(path, sha):
    if sha:
        digest = hashlib.sha256()
        with path.open("rb") as fp:
            for block in iter(lambda: fp.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != sha:
            raise ValueError(f"SHA-256 mismatch: {path}")
    else:
        crc = 0
        with path.open("rb") as fp:
            for block in iter(lambda: fp.read(1024 * 1024), b""):
                crc = zlib.crc32(block, crc)
        if path.stat().st_size != UNPACKED or crc != CRC32:
            raise ValueError(f"Lobby ZIP integrity mismatch: {path}")
        with zipfile.ZipFile(path) as archive:
            if LOBBY + ".bag" not in archive.namelist():
                raise ValueError("Lobby bag missing")


def transfer(repo, name, size, sha, path, probe):
    lobby = sha is None
    if not probe and path.exists():
        verify(path, sha)
        print("Already verified", path)
        return
    url = f"https://huggingface.co/datasets/{repo}/resolve/{REVISIONS[repo]}/{name}"
    start = OFFSET if lobby else 0
    length = min(4096, size) if probe else size
    headers = {"Accept-Encoding": "identity"}
    if probe or lobby:
        headers["Range"] = f"bytes={start}-{start + length - 1}"
    with requests.get(url, stream=True, timeout=(15, 90), headers=headers) as response:
        if probe or lobby:
            expected = f"bytes {start}-{start + length - 1}/"
            if response.status_code != 206 or not response.headers.get("Content-Range", "").startswith(expected):
                raise RuntimeError(f"Range unavailable for {name} (HTTP {response.status_code}). Stopped.")
        elif response.status_code != 200:
            raise RuntimeError(f"HTTP {response.status_code} for {name}")
        if probe:
            data = response.raw.read(length)
            if len(data) != length:
                raise ValueError(f"Short response for {name}")
            if lobby and not zlib.decompressobj(-15).decompress(data, 128).startswith(b"PK"):
                raise ValueError("Unexpected lobby header")
            if name.endswith(".parquet") and not data.startswith(b"PAR1"):
                raise ValueError("Unexpected Parquet header")
            print("Range OK", repo, name)
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            target = Path(tmp) / path.name
            decoder = zlib.decompressobj(-15) if lobby else None
            received = 0
            with target.open("xb") as fp:
                for block in response.iter_content(1024 * 1024):
                    received += len(block)
                    if received > size:
                        raise ValueError("Transfer exceeded declared size")
                    fp.write(decoder.decompress(block) if decoder else block)
                    if received % (32 * 1024 * 1024) == 0:
                        print(path.name, f"{received / size:.0%}", flush=True)
                if decoder:
                    fp.write(decoder.flush())
                    if not decoder.eof or decoder.unused_data:
                        raise ValueError("Incomplete or unexpected ZIP member")
            if received != size:
                raise ValueError("Incomplete transfer")
            verify(target, sha)
            target.rename(path)
            print("Verified", path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", choices=["plan", "probe", "fetch"], default="plan")
    parser.add_argument("--groups", nargs="+", choices=list(FILES), default=["mot17", "mot20", "lobby"])
    parser.add_argument("--root", type=Path, default=Path(os.getenv("HAR_DATA_ROOT", r"D:\HAR_Research")))
    args = parser.parse_args()
    total = 0
    for group in dict.fromkeys(args.groups):
        repo, files = FILES[group]
        for name, (size, sha) in files.items():
            relative = "rosbags/" + LOBBY + ".zip" if group == "lobby" else name
            path = args.root / "datasets" / repo / relative
            total += size
            if args.mode == "plan":
                print(f"{size:>12,}  {path}")
            else:
                transfer(repo, name, size, sha, path, args.mode == "probe")
    print(f"Selected archives and metadata: {total:,} bytes (full download budget)")


if __name__ == "__main__":
    main()
