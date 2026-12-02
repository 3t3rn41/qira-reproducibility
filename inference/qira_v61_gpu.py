"""Run blind v6.1 shards with the qualified v6 engines and resume manifests."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import torch

from qira_v61_lock import CORE,EXTRA,LARGE,LAYOUTS,MODELS,PRIMARY,ROOT,V6,VOTES,read,roster,save
from qira_v6_gpu import Reader


def partition(stage,src,lock):
    m=lock['source'][src]
    if stage in ('A','matrix','B_formal'):
        old='formal'
        ids=m[stage] if stage!='B_formal' else m['B'][:read(ROOT/'B_RELEASE.json')['n']]
    elif stage=='B_direction':
        old='power'
        ids=m['B_direction']
    else:
        assert stage=='B_fit'
        old='fit'
        ids=m['B_fit']
    files=ROOT/'blind'/f'{src}_{stage}.json'
    rows=read(files) if files.is_file() else roster(V6,src,old)
    picks=[rows[i] for i in ids]
    for row in picks:
        assert set(row)=={'sample_id','image_group_id','image','question','options','views'}
        assert Path(row['image']).is_file(),row['image']
    return [(row,view) for row in picks for view in (LAYOUTS if stage.startswith('B_') else ('R',))]


def cells(stage):
    if stage.startswith('B_'):
        return [(m,a,s) for m in LARGE for a in CORE for s in PRIMARY]
    if stage=='A':
        return [(m,a,s) for m in MODELS for a in CORE for s in VOTES]
    return [(m,a,s) for m in MODELS for a in CORE+EXTRA.get(m,())
            for s in (('visual4',) if a in CORE else ('visual4',*VOTES))]


def output(m,a,s,stage):
    return ROOT/'scores'/m/s/stage/a


def replay(reader,sources):
    results={}
    for s in sources:
        base=V6/'scores'/reader.key/s/'engineering'/reader.arm/'000000.json'
        record=read(base)
        assert (record['revision'],record['path'])==(reader.rev,reader.qual_path)
        old=record['rows'][0]
        row=roster(V6,s,'engineering')[old['sample_id']]
        prepared=reader.prepare(row,'R')
        before=perf_counter()
        again=[reader.score(row,'R',prepared) for _ in range(2)]
        measured=(perf_counter()-before)/2
        fields=('tokens','printed_logits','semantic_logits','letter_map')
        assert all(v[k]==old[k] for v in again for k in fields),(reader.key,reader.arm,s)
        results[s]={'sample_id':row['sample_id'],'two_bitwise_replays':True,
                    'target_linear_calls':again[0]['quantized_layers_called'],'forward_wall_seconds':measured}
    return results


def scored(reader,stage,s,selection):
    folder=output(reader.key,reader.arm,s,stage)
    n=len(selection)
    resumed=0
    counted=0
    wall=0
    with ThreadPoolExecutor(max_workers=1) as worker:
        for start in range(0,n,32):
            block=selection[start:start+32]
            file=folder/f'{start:06d}.json'
            if file.is_file():
                d=read(file)
                assert d['revision']==reader.rev and d['path']==reader.qual_path
                assert [(x['sample_id'],x['view']) for x in d['rows']]==[(r['sample_id'],v) for r,v in block]
                resumed+=len(block)
            else:
                torch.cuda.reset_peak_memory_stats()
                tick=perf_counter()
                pending=worker.submit(reader.prepare,*block[0])
                rows=[]
                for j,(r,v) in enumerate(block):
                    prepared=pending.result()
                    if j+1<len(block):
                        pending=worker.submit(reader.prepare,*block[j+1])
                    rows.append(reader.score(r,v,prepared))
                d={'revision':reader.rev,'path':reader.qual_path,'rows':rows,
                   'wall_seconds':perf_counter()-tick,'peak_allocated':torch.cuda.max_memory_allocated()}
                save(file,d)
            counted+=len(d['rows'])
            wall+=d['wall_seconds']
            print('SCORED',reader.key,reader.arm,stage,s,counted,n,flush=True)
    assert counted==n
    # Re-read the first shard after the run exactly as a resumed invocation would.
    d=read(folder/'000000.json')
    assert [(x['sample_id'],x['view']) for x in d['rows']]==[(r['sample_id'],v) for r,v in selection[:32]]
    save(folder/'COMPLETE.json',{'endpoints':n,'wall_seconds':wall,'resumed_endpoints':resumed,
                                'read_back_ok':True,'revision':reader.rev,'path':reader.qual_path})


def main():
    p=argparse.ArgumentParser()
    p.add_argument('m',choices=MODELS)
    p.add_argument('arm')
    p.add_argument('stages',nargs='+')
    a=p.parse_args()
    lock=read(ROOT/'V61_LOCK.json')
    assert read(ROOT/'CPU_REVIEW.json')['A_release']
    if 'B_fit' in a.stages:
        assert read(ROOT/'B_DIRECTION.json')['release_fit']
    if 'B_formal' in a.stages:
        assert read(ROOT/'B_RELEASE.json')['status']=='RELEASED'
    old=read(V6/'qualification'/f'{a.m}_{a.arm}.json')
    expected=lock['checkpoints'][f'{a.m}.{a.arm}']
    assert old['status']==expected['status']=='PASS'
    work=[(stage,s) for stage in a.stages for m,arm,s in cells(stage) if (m,arm)==(a.m,a.arm)
          and not (output(m,arm,s,stage)/'COMPLETE.json').is_file()]
    if not work:
        return
    torch.set_num_threads(3)
    r=Reader(a.m)
    r.convert(a.arm,False)
    assert (r.rev,r.qual_path)==(expected['revision'],expected['path'])
    r.reuse_vision=r.key=='intern8'
    src=sorted({s for _,s in work})
    rec=replay(r,src)
    save(ROOT/'engineering'/f'{a.m}_{a.arm}_{"_".join(a.stages)}.json',{'status':'PASS','sources':rec,**expected})
    for stage,s in work:
        r.vision_persist=r.reuse_vision and stage in ('B_direction','B_fit')
        scored(r,stage,s,partition(stage,s,lock))


if __name__=='__main__':
    main()
