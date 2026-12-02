"""Stage exact public checkpoint revisions in a bounded, task-owned cache."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
import json
import os
from pathlib import Path
import shutil
import time
from types import SimpleNamespace

from huggingface_hub import snapshot_download
import requests
from safetensors import safe_open

from range_download import fetch_models


ROOT = Path('formal/rank_v6')
RAM = Path('/dev/shm/qira_v6_checkpoints')
MIRROR = 'https://hf-mirror.com'


def read(p):
    return json.loads(p.read_text(encoding='utf8'))


def save(p, x):
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_suffix('.tmp')
    t.write_text(json.dumps(x, indent=2, ensure_ascii=False), encoding='utf8')
    t.replace(p)


def range_header(lo,hi,size,response):
    assert response.status_code==206 and response.headers.get('Content-Range')==f'bytes {lo}-{hi}/{size}',(
        lo,hi,size,response.status_code,response.headers.get('Content-Range'))


def matched_range(url, fd, marker, lo, hi, total):
    if marker.exists() and marker.read_text()==f'{lo}:{hi}:{total}':
        return
    pos=lo
    for attempt in range(6):
        if pos==hi+1:
            marker.write_text(f'{lo}:{hi}:{total}')
            return
        try:
            with requests.get(url,headers={'Range':f'bytes={pos}-{hi}','Accept-Encoding':'identity'},
                              stream=True,timeout=(10,40)) as response:
                range_header(pos,hi,total,response)
                for payload in response.iter_content(2**20):
                    if pos+len(payload)>hi+1:
                        raise ValueError(f'Response exceeds byte range {lo}-{hi}')
                    assert os.pwrite(fd,payload,pos)==len(payload)
                    pos+=len(payload)
        except (OSError,requests.RequestException,AssertionError) as exc:
            print('retry segment',marker.name,attempt+1,repr(exc),flush=True)
        if pos!=hi+1:
            time.sleep(min(attempt+1,3))
    raise RuntimeError(f'Incomplete checkpoint segment: {marker}')


def exact_checkpoint(path, wanted):
    with path.open('rb') as f:
        return file_digest(f,'sha256').hexdigest()==wanted


def matched_modelscope(target,name,size,mirror,digest):
    from urllib.parse import urlencode

    out = target/name
    if out.is_file() and out.stat().st_size == size:
        return
    ranges = target/'.verified_ranges'/name
    ranges.mkdir(parents=True, exist_ok=True)
    width = 24*2**20
    query = urlencode({'Revision':'master','FilePath':name})
    url = f"https://modelscope.cn/api/v1/models/{mirror['repo']}/repo?{query}"
    print(name, 'ModelScope matched official LFS object', size, flush=True)
    stage=out.with_suffix('.safetensors.ranged')
    if not stage.exists():
        assert not any(ranges.iterdir())
    fd=os.open(stage,os.O_RDWR|os.O_CREAT,0o600)
    os.ftruncate(fd,size)
    try:
        from concurrent.futures import as_completed
        with ThreadPoolExecutor(max_workers=24) as pool:
            parts = [pool.submit(matched_range,url,fd,ranges/str(s),s,min(s+width,size)-1,size)
                     for s in range(0,size,width)]
            for i,future in enumerate(as_completed(parts),1):
                future.result()
                if i%25==0 or i==len(parts):
                    print(name,i,len(parts),flush=True)
    finally:
        os.close(fd)
    assert stage.stat().st_size==size and exact_checkpoint(stage,digest), f'Official LFS content mismatch: {name}'
    with safe_open(stage, framework='numpy') as f:
        assert f.keys()
    stage.replace(out)
    print(name,'ready and official LFS content verified',size,flush=True)


def model(key,storage=RAM):
    entry = read(ROOT/'NEW_MODEL_REVISIONS.json')[key]
    files = {name:n for name,n in entry['files'].items() if '/' not in name}
    sizes = {name:n for name,n in files.items() if name.endswith('.safetensors')}
    assert sizes and all(isinstance(n,int) and n>0 for n in sizes.values())
    target = storage/key
    target.mkdir(parents=True, exist_ok=True)
    map_path=ROOT/'MIRROR_SOURCE_MATCH.json'
    mirror=read(map_path).get(key) if map_path.exists() else None
    digests=read(ROOT/'CHECKPOINT_OFFICIAL_DIGESTS.json')[key]
    def missing(name,n):
        if (target/name).is_file():
            return max(0,n-(target/name).stat().st_size)
        progress=target/name.replace('.safetensors','.safetensors.ranged')
        return n-progress.stat().st_blocks*512 if progress.is_file() else n
    need = sum(missing(name,n) for name,n in sizes.items())
    scratch = 0 if mirror else max((n for name,n in sizes.items() if not (target/name).is_file()), default=0)
    assert shutil.disk_usage(target).free >= need+scratch+256*2**20, (key,need,scratch,shutil.disk_usage(target).free)
    ancillary=[n for n in files if n not in sizes and
               (not (target/n).is_file() or (target/n).stat().st_size!=files[n])]
    if ancillary:
        snapshot_download(entry['repo'],revision=entry['revision'],allow_patterns=ancillary,
                          local_dir=target,endpoint=MIRROR,max_workers=4)
    assert all((target/n).stat().st_size==s for n,s in files.items() if n not in sizes)
    for name, size in sorted(sizes.items()):
        print(entry['repo'],name,'starting',flush=True)
        if mirror and mirror['hf_revision']==entry['revision'] and mirror['files'].get(name)==size:
            matched_modelscope(target,name,size,mirror,digests[name])
        else:
            one = SimpleNamespace(rfilename=name,size=size)
            fetch_models(entry['repo'],entry['revision'],target,[one],workers=8)
            assert exact_checkpoint(target/name,digests[name]), name
        assert (target/name).stat().st_size==size
        with safe_open(target/name, framework='numpy') as f:
            assert len(f.keys())>0
    config=read(target/'config.json')
    save(ROOT/'models'/f'{key}.json', {'status':'READY','repo':entry['repo'],'revision':entry['revision'],
         'path':str(target),'files':sizes,'model_type':config.get('model_type'),'architectures':config.get('architectures')})


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('model',choices=('qwen8','smol','intern8'))
    parser.add_argument('--storage',type=Path,default=RAM)
    args=parser.parse_args()
    model(args.model,args.storage)
