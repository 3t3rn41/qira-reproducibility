"""Read the index and individual members of the publisher's original VizWiz ZIPs."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO, SEEK_CUR, SEEK_END, SEEK_SET
import argparse
from http.client import IncompleteRead
import json
from pathlib import Path
import struct
import time
from urllib.request import Request, urlopen
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED
from zlib import crc32, decompress


URL='https://vizwiz.cs.colorado.edu/VizWiz_final/images/'
LENGTH={'train':11298421598,'val':3488913457}


def ranged(split, start, end):
    result=bytearray()
    for _ in range(8):
        current=start+len(result)
        req=Request(f'{URL}{split}.zip',headers={'Range':f'bytes={current}-{end-1}','Accept-Encoding':'identity'})
        with urlopen(req,timeout=22) as r:
            assert r.status==206 and r.headers['Content-Range']==f'bytes {current}-{end-1}/{LENGTH[split]}'
            try:
                result.extend(r.read())
            except IncompleteRead as e:
                result.extend(e.partial)
        if len(result)==end-start:
            return bytes(result)
        assert len(result)<end-start
    raise OSError(f'Incomplete official ZIP range {split}:{start}-{end}')


class Seekable:
    def __init__(self,split):
        self.split=split
        self.length=LENGTH[split]
        self.pos=0

    def seek(self,offset,whence=SEEK_SET):
        base={SEEK_SET:0,SEEK_CUR:self.pos,SEEK_END:self.length}[whence]
        if base+offset<0:
            raise OSError('Negative seek')
        self.pos=base+offset
        return self.pos

    def read(self,n=-1):
        stop=self.length if n<0 else min(self.pos+n,self.length)
        if stop<=self.pos:
            return b''
        data=ranged(self.split,self.pos,stop)
        self.pos=stop
        return data

    def tell(self):
        return self.pos

    def seekable(self):
        return True


def index(split):
    with ZipFile(Seekable(split)) as z:
        items=z.infolist()
    result={}
    for item in items:
        if item.filename.endswith('.jpg') and not item.filename.startswith('__MACOSX'):
            name=Path(item.filename).name
            assert name not in result
            result[name]=[item.filename,item.header_offset,item.compress_size,item.file_size,item.CRC,item.compress_type]
    return split,result


def image_from_block(row, head_and_data):
    member,offset,packed,n,check,codec=row
    assert head_and_data[:4]==b'PK\x03\x04' and len(head_and_data)>=30
    size,extra=struct.unpack_from('<HH',head_and_data,26)
    assert head_and_data[30:30+size].decode()==member
    raw=head_and_data[30+size+extra:30+size+extra+packed]
    assert len(raw)==packed
    if codec==ZIP_STORED:
        data=raw
    else:
        assert codec==ZIP_DEFLATED
        data=decompress(raw,-15)
    assert len(data)==n and crc32(data)==check
    return data


def download_member(split, info):
    _,offset,length,*_=info
    for attempt in range(5):
        try:
            tail=min(LENGTH[split],offset+length+4096)
            return image_from_block(info,ranged(split,offset,tail))
        except (OSError,AssertionError,TimeoutError,IncompleteRead):
            if attempt==4:
                raise
            time.sleep(attempt+1)


def collect(index_path,required_path,destination):
    from PIL import Image,ImageOps
    import numpy as np

    source=json.loads(index_path.read_text(encoding='utf8'))
    ids=json.loads(required_path.read_text(encoding='utf8'))
    destination.mkdir(parents=True,exist_ok=True)
    cache=destination/'images'
    cache.mkdir(exist_ok=True)
    compressed_limits=3_700_000_000-sum(p.stat().st_size for p in cache.glob('*.jpg'))
    pending=[]
    for split,items in ids.items():
        for name in items:
            thumb=destination/(name+'.rgb')
            if not thumb.is_file():
                expected=source[split][name]
                use_cache=compressed_limits>=expected[2]
                if use_cache:
                    compressed_limits-=expected[2]
                pending.append((split,name,expected,use_cache))
    def one(job):
        split,name,expected,use_cache=job
        image_path=cache/name
        body=image_path.read_bytes() if image_path.is_file() else download_member(split,expected)
        with Image.open(BytesIO(body)) as image:
            small=ImageOps.exif_transpose(image).convert('RGB').resize((8,8),Image.Resampling.BOX).tobytes()
        assert len(small)==192
        if use_cache and not image_path.is_file():
            tmp=image_path.with_suffix('.partial')
            tmp.write_bytes(body)
            tmp.replace(image_path)
        small_path=destination/(name+'.rgb')
        temp=small_path.with_suffix('.partial')
        temp.write_bytes(small)
        temp.replace(small_path)
        return len(body)
    failures=[]
    with ThreadPoolExecutor(max_workers=64) as e:
        tasks={e.submit(one,job):job for job in pending}
        transferred=0
        for i,result in enumerate(as_completed(tasks),1):
            try:
                transferred+=result.result()
            except Exception as exc:
                item=tasks[result][1]
                failures.append((item,repr(exc)))
                print('MEMBER_FAILED',item,repr(exc),flush=True)
            if i%128==0 or i==len(tasks):
                print('VIZWIZ_THUMBNAILS',i,len(tasks),transferred,flush=True)
    if failures:
        raise RuntimeError(f'{len(failures)} images need retry')
    names=[n for rows in ids.values() for n in rows]
    result=np.asarray([np.frombuffer((destination/(name+'.rgb')).read_bytes(),dtype=np.uint8) for name in names])
    np.save(destination/'vizwiz_thumbs.npy',result)
    (destination/'vizwiz_names.json').write_text(json.dumps(names,separators=(',',':')),encoding='utf8')
    print('VIZWIZ_THUMBNAILS_READY',result.shape,flush=True)


def materialize(root,formal_n=None):
    import os
    from pathlib import Path

    archive_index=json.loads((root/'VIZWIZ_ZIP_INDEX.json').read_text(encoding='utf8'))
    selected=json.loads((root/'VIZWIZ_SELECTED_IMAGES.json').read_text(encoding='utf8'))
    images=root/'images'
    width=12*2**20
    local_bundle=root/'assets'/'vizwiz_cached_pilot.zip'
    jobs=[]
    for ident,row in selected.items():
        formal='_formal_' in ident
        if (formal_n is None and formal) or (formal_n is not None and (not formal or int(ident.rsplit('_',1)[-1])>=formal_n)):
            continue
        s=row['split']; info=archive_index[s][row['image_id']]
        jobs.append((ident,s,info))
    def one(job):
        ident,split,info=job
        output=images/(ident+'.jpg')
        name,offset,payload,size,crc,_=info
        if output.is_file():
            data=output.read_bytes()
            assert len(data)==size and crc32(data)==crc, output
            return 'existing'
        base=root/'assets'
        partial=(Path('/dev/shm/qira_v6_datasets') if split=='train' else base)/f'vizwiz_{split}.ranged'
        upper=min(offset+payload+4096,LENGTH[split])
        required=list(range(offset//width*width,((upper-1)//width+1)*width,width))
        done=partial.with_suffix('.blocks')
        copied=None
        if formal_n is None and local_bundle.is_file():
            with ZipFile(local_bundle) as z:
                try:
                    copied=z.read(f'{ident}.jpg')
                except KeyError:
                    pass
        if copied is not None:
            data=copied
            route='verified_local_original'
        elif (complete:=base/f'vizwiz_{split}.zip').is_file():
            with ZipFile(complete) as z:
                data=z.read(name)
            route='full_archive'
        elif partial.is_file() and all((done/str(k)).exists() for k in required):
            try:
                fd=os.open(partial,os.O_RDONLY)
            except FileNotFoundError:
                return one(job)
            try:
                data=image_from_block(info,os.pread(fd,upper-offset,offset))
            finally:
                os.close(fd)
            route='cached_archive_range'
        else:
            data=download_member(split,info)
            route='official_range'
        assert len(data)==size and crc32(data)==crc
        partial_output=output.with_suffix('.stage')
        partial_output.write_bytes(data)
        partial_output.replace(output)
        return route
    from collections import Counter
    counts=Counter()
    with ThreadPoolExecutor(max_workers=32) as e:
        pending={e.submit(one,job):job for job in jobs}
        errors=[]
        for i,finished in enumerate(as_completed(pending),1):
            try:
                counts[finished.result()]+=1
            except Exception as error:
                errors.append(pending[finished][0])
                print('SELECTED_MEMBER_RETRY',errors[-1],repr(error),flush=True)
            if i%32==0 or i==len(pending):
                print('SELECTED_IMAGES',len(pending),dict(counts),flush=True)
    assert not errors,len(errors)
    ready='VIZWIZ_IMAGES_READY.json' if formal_n is None else 'VIZWIZ_FORMAL_IMAGES_READY.json'
    pending=root/(ready+'.partial')
    pending.write_text(json.dumps({'count':sum(counts.values()),'routes':counts,'formal_n':formal_n}),encoding='utf8')
    pending.replace(root/ready)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('destination',type=Path)
    p.add_argument('--collect',nargs=2,type=Path,metavar=('INDEX','REQUIRED'))
    p.add_argument('--materialize',action='store_true')
    p.add_argument('--formal-n',type=int,choices=(1024,1536,2048))
    args=p.parse_args()
    if args.collect:
        collect(*args.collect,args.destination)
        raise SystemExit
    if args.materialize:
        materialize(args.destination,args.formal_n)
        raise SystemExit
    with ThreadPoolExecutor(max_workers=2) as e:
        rows=dict(e.map(index,LENGTH))
    assert all(rows.values())
    args.destination.write_text(json.dumps(rows,separators=(',',':')),encoding='utf8')
    print('OFFICIAL_ZIP_INDEX',[(key,len(data)) for key,data in rows.items()],flush=True)
