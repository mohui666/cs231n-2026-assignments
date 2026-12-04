"""Fetch just the requested DAVIS 2017 validation sequence from the official ZIP."""

import argparse
from hashlib import md5
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen
from zipfile import ZipFile


URL = 'https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip'
TOTAL = 832766765
SPLIT = 'DAVIS/ImageSets/2017/val.txt'
BASE = Path(__file__).resolve().parent


def _sequence(validation, index):
    # TFDS hashes the example key "<video>480p" with the split name as salt.
    names = validation.splitlines()
    names.sort(key=lambda name: md5(f'validation{name}480p'.encode()).digest())
    return names[index]


def _archive_range(sparse, start, stop):
    request = Request(URL, headers={'Range': f'bytes={start}-{stop - 1}'})
    with urlopen(request, timeout=55) as response, sparse.open('r+b') as out:
        expected = f'bytes {start}-{stop - 1}/{TOTAL}'
        if response.status != 206 or response.headers.get('Content-Range') != expected:
            raise OSError('DAVIS archive did not return the expected HTTP range')
        out.seek(start)
        shutil.copyfileobj(response, out, length=1024 * 1024)
        if out.tell() != stop:
            raise OSError('DAVIS archive range was incomplete')


def _copy_members(archive, members):
    with ZipFile(archive) as data:
        for name in members:
            target = BASE / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with data.open(name) as source, target.open('wb') as out:
                shutil.copyfileobj(source, out)


def _ranges(index, names):
    info = sorted(index.infolist(), key=lambda member: member.header_offset)
    spans = []
    for i, member in enumerate(info):
        if member.filename in names:
            start = member.header_offset
            end = info[i + 1].header_offset if i + 1 < len(info) else index.start_dir
            if spans and spans[-1][1] == start:
                spans[-1] = (spans[-1][0], end)
            else:
                spans.append((start, end))
    return spans


def ensure_davis(index=7, archive=None):
    """Return the DAVIS root and the video at this TFDS validation index."""
    cached_split = BASE / SPLIT
    if cached_split.exists():
        seq = _sequence(cached_split.read_text(), index)
        frames = {p.stem for p in (BASE / 'DAVIS/JPEGImages/480p' / seq).glob('*.jpg') if p.stem.isdecimal()}
        masks = {p.stem for p in (BASE / 'DAVIS/Annotations/480p' / seq).glob('*.png') if p.stem.isdecimal()}
        if frames and frames == masks and (index != 7 or len(frames) == 99):
            return BASE / 'DAVIS', seq

    with TemporaryDirectory(prefix='davis-range-') as temporary:
        if archive is None:
            archive = Path(temporary) / 'davis.zip'
            archive.touch()
            _archive_range(archive, TOTAL - 4 * 1024 * 1024, TOTAL)
            with ZipFile(archive) as central:
                split_start, split_stop = _ranges(central, {SPLIT})[0]
            _archive_range(archive, split_start, split_stop)
            sparse = True
        else:
            sparse = False
        with ZipFile(archive) as data:
            seq = _sequence(data.read(SPLIT).decode(), index)
            members = {m for m in data.namelist() if f'/480p/{seq}/' in m and m.endswith(('.jpg', '.png'))}
            if not members:
                raise ValueError(f'DAVIS sequence {seq} was not found')
            spans = _ranges(data, members) if sparse else []
        for start, stop in spans:
            _archive_range(archive, start, stop)
        _copy_members(archive, members | {SPLIT})
    return BASE / 'DAVIS', seq


if __name__ == '__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('--archive', help='Use an existing official DAVIS archive.')
    options = args.parse_args()
    print(ensure_davis(archive=options.archive))
