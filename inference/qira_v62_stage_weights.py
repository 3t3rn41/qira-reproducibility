"""Stage the two pinned v6.2 checkpoints from their publishers' ModelScope repositories."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import shutil
import struct
import time

import requests


ROOT=Path('formal/rank_v62')
MODELS=ROOT/'models'
MANIFEST=Path('V62_MODEL_SOURCE_PLAN.json')
BLOCK=64*2**20


def save(path,value):
    temporary=path.with_suffix('.new')
    temporary.write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')
    temporary.replace(path)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def verified_read(repo,name,revision,output,start,stop,total):
    expected=stop-start
    for trial in range(6):
        offset=output.stat().st_size if output.exists() else 0
        assert 0<=offset<=expected
        if offset==expected:
            return
        headers={'Range':f'bytes={start+offset}-{stop-1}','Accept-Encoding':'identity'}
        url=f'https://modelscope.cn/api/v1/models/{repo}/repo'
        params={'Revision':revision,'FilePath':name}
        try:
            with requests.get(url,params=params,headers=headers,timeout=(12,40),stream=True) as response:
                response.raise_for_status()
                if response.status_code==206:
                    assert response.headers['Content-Range']==f'bytes {start+offset}-{stop-1}/{total}'
                else:
                    assert response.status_code==200 and start==0 and stop==total and offset==0
                with output.open('ab') as f:
                    for block in response.iter_content(1024*1024):
                        f.write(block)
            assert output.stat().st_size==expected
            return
        except (requests.RequestException,OSError,AssertionError) as error:
            if trial==5:
                raise
            print('RANGE_RETRY',name,start,trial+1,type(error).__name__,flush=True)
            time.sleep(2+trial)


def file_packet(repo,key,name,spec,worker_pool):
    path=MODELS/key/name
    length=spec['bytes']
    if path.is_file():
        assert path.stat().st_size==length
        return
    parts=path.with_suffix(path.suffix+'.ranges')
    parts.mkdir(exist_ok=True)
    records=[(i,min(i+BLOCK,length),parts/f'{i:013d}.part') for i in range(0,length,BLOCK)]
    if not records:
        path.touch()
        parts.rmdir()
        return
    jobs=[worker_pool.submit(verified_read,repo,name,spec['file_revision'],temporary,i,z,length)
          for i,z,temporary in records]
    for count,job in enumerate(as_completed(jobs),1):
        job.result()
        if count%8==0 or count==len(jobs):
            print('MODEL_CHUNKS',key,name,count,len(jobs),flush=True)
    pending=path.with_suffix(path.suffix+'.assembly')
    with pending.open('wb') as stream:
        for _,_,part in records:
            with part.open('rb') as block:
                shutil.copyfileobj(block,stream,2**20)
    assert pending.stat().st_size==length
    pending.replace(path)
    for _,_,part in records:
        part.unlink()
    parts.rmdir()
    print('MODEL_FILE',key,name,length,flush=True)


def safetensors(path):
    with path.open('rb') as f:
        ns=struct.unpack('<Q',f.read(8))[0]
        assert 0<ns<8*2**20
        pairs=json.loads(f.read(ns))
        result={k:v for k,v in pairs.items() if k!='__metadata__'}
    length=path.stat().st_size-ns-8
    offsets=sorted(x['data_offsets'] for x in result.values())
    assert offsets[0][0]==0 and offsets[-1][1]==length
    assert all(u[1]==v[0] for u,v in zip(offsets,offsets[1:]))
    return result


def run(manifest,model_keys,receipt):
    plan=read(manifest)
    assert set(plan)==set(model_keys)
    report={}
    with ThreadPoolExecutor(max_workers=14) as ranges:
        for key in model_keys:
            model=plan[key]
            assert all(x=='same_provider_digest' for x in model['integrity_metadata'].values())
            files=model['files']
            folder=MODELS/key
            folder.mkdir(parents=True,exist_ok=True)
            missing=sum(v['bytes'] for k,v in files.items() if not (folder/k).is_file())
            need=missing+max(n['bytes'] for n in files.values())+2**30
            assert shutil.disk_usage(folder).free>=need, (key,need,shutil.disk_usage(folder).free)
            order=sorted(files,key=lambda n:(n.endswith('.safetensors'),n))
            for name in order:
                assert Path(name).name==name
                file_packet(model['provider_repo'],key,name,files[name],ranges)
            index=read(folder/'model.safetensors.index.json')['weight_map']
            actual={}
            types={}
            for keyfile in sorted(set(index.values())):
                assert keyfile in files
                for tensor,record in safetensors(folder/keyfile).items():
                    assert tensor not in actual
                    actual[tensor]=keyfile
                    typ=record['dtype']
                    types[typ]=types.get(typ,0)+1
            assert actual==index
            config=read(folder/'config.json')
            assert config['model_type']=={'gemma4b':'gemma3','idefics2':'idefics2','qwen8':'qwen3_vl'}[key]
            report[key]={'status':'PINNED_FILES_AND_TENSOR_INDEX_PASS','repo':model['provider_repo'],
                         'official_revision':model['official_comparison_revision'],'bytes':sum(x['bytes'] for x in files.values()),
                         'tensor_count':len(actual),'dtypes':types,'model_type':config['model_type']}
            save(ROOT/receipt,report)
            print('MODEL_READY',key,report[key],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--manifest',type=Path,default=MANIFEST)
    p.add_argument('--models',nargs='+',choices=('gemma4b','idefics2','qwen8'),default=('gemma4b','idefics2'))
    p.add_argument('--receipt',default='V62_MODEL_STAGE_QA.json')
    a=p.parse_args()
    run(a.manifest,a.models,a.receipt)
