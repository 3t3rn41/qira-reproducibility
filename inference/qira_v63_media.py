"""Resolve frozen image IDs to publisher originals and validate every decoded raster."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
from pathlib import Path, PurePosixPath
from threading import local
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED
import json
import struct
import time
import zlib

from PIL import Image
import requests


ROOT = Path('formal/rank_v63')
OLD = Path('formal/rank_v62')
TEXT_URL = 'https://dl.fbaipublicfiles.com/textvqa/images/train_val_images.zip'
TEXT_SIZE = 7072297970
TLS = local()


def read(path):
    return json.loads(path.read_bytes())


def write(path, obj):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf8')
    temp.replace(path)


class TextArchive:
    def __init__(self):
        self.position = 0

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = (0, self.position, TEXT_SIZE)[whence] + offset
        if self.position < 0:
            raise OSError('negative ZIP64 offset')
        return self.position

    def read(self, size=-1):
        first = self.position
        count = min(size if size >= 0 else TEXT_SIZE, TEXT_SIZE-first)
        if count <= 0:
            return b''
        assert count <= 16 * 2**20
        last = first + count - 1
        if not hasattr(TLS, 'http'):
            TLS.http = requests.Session()
        for attempt in range(5):
            try:
                with TLS.http.get(TEXT_URL, params={'v62_zip': f'{first}-{last}'}, timeout=(8, 22),
                                  headers={'Range': f'bytes={first}-{last}', 'Accept-Encoding': 'identity'}) as r:
                    assert r.status_code == 206 and r.headers.get('Content-Range') == f'bytes {first}-{last}/{TEXT_SIZE}'
                    data = r.content
                assert len(data) == count
                self.position += count
                return data
            except (requests.RequestException, AssertionError):
                if attempt == 4:
                    raise
                time.sleep(attempt + 1)


def text_original(info):
    stream = TextArchive()
    stream.seek(info.header_offset)
    block = stream.read(info._end_offset - info.header_offset)
    header = struct.unpack('<IHHHHHIIIHH', block[:30])
    assert header[0] == 0x04034b50 and not header[2] & 1
    start = 30 + header[-2] + header[-1]
    data = block[start:start+info.compress_size]
    if info.compress_type == ZIP_DEFLATED:
        data = zlib.decompress(data, -15)
    else:
        assert info.compress_type == ZIP_STORED
    assert len(data) == info.file_size and zlib.crc32(data) == info.CRC
    return data


def cached_zip(name):
    if not hasattr(TLS, 'zips'):
        TLS.zips = {}
    if name not in TLS.zips:
        TLS.zips[name] = ZipFile(name)
    return TLS.zips[name]


def loader(entries):
    sources = {v['source'] for v in entries.values()}
    text = viz = None
    if 'textvqa' in sources:
        with ZipFile(TextArchive()) as z:
            text = {PurePosixPath(f.filename).stem: f for f in z.infolist() if f.filename.lower().endswith('.jpg')}
    if 'vizwiz' in sources:
        viz = read(Path('formal/rank_v6/VIZWIZ_ZIP_INDEX.json'))

    def place(item):
        ident, origin = item
        out = (ROOT if '_qual' in ident or '_extra_' in ident else OLD)/'images'/f'{ident}.jpg'
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.is_file():
            with Image.open(out) as img:
                img.load()
                assert img.width and img.height
            return 'retained_readable_original'
        source = origin['source']
        path, *member = origin['asset']
        if source == 'textvqa':
            data = text_original(text[origin['image_id']])
            route = 'publisher_TextVQA_ZIP64'
        elif source == 'chartqa':
            purpose = '_formal' if '_formal_reserve_' in ident else '_fit' if '_fit_' in ident else ''
            chart_relay = ROOT/'media'/f'chartqa{purpose}_relay.zip'
            data = cached_zip(str(chart_relay)).read(f'{ident}.jpg')
            route = 'publisher_ChartQA_relay'
        elif source == 'vizwiz' and not Path(path).is_file():
            from qira_v6_zip_index import download_member
            data = download_member(origin['split'], viz[origin['split']][origin['image_id']])
            route = 'publisher_VizWiz_range'
        elif not member:
            original = Path(path).resolve(strict=True)
            with Image.open(original) as img:
                img.load()
                assert img.width and img.height
            out.symlink_to(original)
            return 'retained_official_Visual7W'
        else:
            data = cached_zip(path).read(member[0])
            route = 'publisher_local_ZIP'
        with Image.open(BytesIO(data)) as img:
            img.load()
            assert img.width and img.height
        temp = out.with_suffix('.pending')
        temp.write_bytes(data)
        temp.replace(out)
        return route

    return place


def manifest(name, selected=None):
    if '_qual' in name:
        return {k: v for k, v in read(ROOT/'media/new_qualification.json').items() if k.startswith(name+'_')}
    entries = read(ROOT/'media'/f'{name}.json')
    if selected is None:
        return entries
    assert set(selected) <= entries.keys()
    return {k: entries[k] for k in selected}


def materialize(name, workers, early_count=None):
    selected = None
    if name.endswith('_formal_reserve'):
        if early_count:
            assert early_count in (256, 512, 768, 1024, 1536)
            source = name.removesuffix('_common_formal_reserve')
            design = read(ROOT/'R1_PILOT_DESIGN.json')['formal_selected']['sources']
            [chosen] = [r['n'] for r in design if r['source'] == source]
            assert chosen == early_count
            selected = list(manifest(name))[:early_count]
        else:
            lock = read(ROOT/'FORMAL_LOCK.json')
            selected = list(dict.fromkeys(k for ids in lock['selected_ids'][name].values() for k in ids))
    entries = manifest(name, selected)
    assert entries
    counts, failed = Counter(), {}
    place = loader(entries)
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(place, item): item[0] for item in entries.items()}
        for i, job in enumerate(as_completed(jobs), 1):
            try:
                counts[job.result()] += 1
            except (OSError, requests.RequestException, AssertionError, KeyError) as err:
                failed[jobs[job]] = f'{type(err).__name__}: {err}'[:280]
            if i % 64 == 0:
                print('MEDIA', name, i, len(entries), len(failed), flush=True)
    out = {'status': 'PASS' if not failed else 'PARTIAL', 'requested': len(entries), 'readable': sum(counts.values()),
           'routes': counts, 'failed': failed, 'wall_seconds': time.monotonic()-start}
    suffix = '_QA.json' if not failed else '_ERROR.json'
    if early_count and name.startswith('textvqa'):
        suffix = '_early'+suffix
    write(ROOT/'media'/f'{name}{suffix}', out)
    print('MEDIA_COMPLETE', name, out['status'], out['readable'], len(failed), flush=True)
    if failed:
        first = list(failed.items())[:3]
        raise RuntimeError(first)


def chart_bundle(request, official_zip, destination):
    entries = {}
    for path in request:
        entries.update({k: v for k, v in read(path).items() if v['source'] == 'chartqa'})
    assert entries
    temp = destination.with_suffix('.partial')
    with ZipFile(official_zip) as source, ZipFile(temp, 'w') as out:
        for tag, origin in entries.items():
            out.writestr(f'{tag}.jpg', source.read(origin['asset'][1]))
    with ZipFile(temp) as out:
        assert out.testzip() is None and len(out.namelist()) == len(entries)
    temp.replace(destination)
    print('CHART_ORIGINALS', len(entries), destination.stat().st_size, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='action', required=True)
    stage = sub.add_parser('materialize')
    stage.add_argument('names', nargs='+')
    stage.add_argument('--workers', type=int, default=16)
    stage.add_argument('--r1-early-count', type=int)
    chart = sub.add_parser('chart')
    chart.add_argument('official_zip', type=Path)
    chart.add_argument('destination', type=Path)
    chart.add_argument('request', nargs='+', type=Path)
    args = parser.parse_args()
    if args.action == 'chart':
        chart_bundle(args.request, args.official_zip, args.destination)
    else:
        for name in args.names:
            materialize(name, args.workers, args.r1_early_count)
