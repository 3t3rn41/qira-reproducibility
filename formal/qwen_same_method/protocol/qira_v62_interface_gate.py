"""Score the frozen lookup and engineering inputs while keeping keys out of the scorer."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from transformers import AutoModelForImageTextToText

import qira_v6_gpu
from qira_v6_assets import read,save
from qira_v6_gpu import Reader as PreviousReader
from qira_v62_model_probe import NewReader


ROOT=Path('formal/rank_v62')
CORE=('BF16','RTN4','RTN8')
NEW={'gemma4b','idefics2'}
LAYOUT={'qwen8','intern8','idefics2'}


def legacy_space_boundary(tokenizer,text):
    prefix=tokenizer(text,add_special_tokens=False).input_ids
    encoded=[tokenizer(text+' '+a,add_special_tokens=False).input_ids for a in 'ABCD']
    if not all(len(x)==len(prefix)+1 and x[:-1]==prefix for x in encoded):
        raise ValueError('The registered space template cannot preserve four single option tokens')
    ids=[x[-1] for x in encoded]
    assert len(set(ids))==4
    return ids,prefix[-8:]


def stage_reader(model,arm,space):
    if model in NEW:
        verified=read(ROOT/'V62_MODEL_STAGE_QA.json')[model]
        assert verified['status']=='PINNED_FILES_AND_TENSOR_INDEX_PASS'
        raw=AutoModelForImageTextToText.from_pretrained(ROOT/'models'/model,dtype=torch.bfloat16,device_map={'':'cuda'},
                attn_implementation='sdpa',local_files_only=True).eval()
        engine=NewReader(model,raw)
        if space:
            engine.template_mark=' '
        pack=engine.convert(int(arm[-1])) if arm!='BF16' else {}
        return engine,verified['official_revision'],pack
    if space:
        qira_v6_gpu.to_tokens=legacy_space_boundary
    if model=='qwen8':
        old_path=Path(read(Path('formal/rank_v6/models/qwen8.json'))['path'])
        qwen=read(ROOT/'V62_QWEN_STAGE_QA.json')['qwen8']
        assert qwen['official_revision']==read(Path('formal/rank_v6/models/qwen8.json'))['revision']
        if not old_path.exists():
            old_path.parent.mkdir(parents=True,exist_ok=True)
            old_path.symlink_to((ROOT/'models/qwen8').resolve(strict=True),target_is_directory=True)
        else:
            assert old_path.resolve()==(ROOT/'models/qwen8').resolve()
    engine=PreviousReader(model)
    if model=='intern8':
        engine.reuse_vision=True
    engine.convert(arm,engineering=False)
    return engine,engine.rev,engine.runtime


def prepare(engine,row,view):
    start=perf_counter()
    if isinstance(engine,NewReader):
        candidate=row|{'views':row['views']|{'R':row['views'][view]}}
        data=engine.prepare(candidate,move_to_device=False)
    else:
        data=engine.prepare(row,view)
    return data,perf_counter()-start


def score(engine,row,view,arm,repeats,prepared=None):
    start=perf_counter()
    if isinstance(engine,NewReader):
        candidate=row|{'views':row['views']|{'R':row['views'][view]}}
        output=engine.score(candidate,arm,repeats=repeats,prepared=prepared)
    else:
        if prepared is None:
            prepared=engine.prepare(row,view)
        output=engine.score(row,view,prepared)
        for _ in range(repeats-1):
            again=engine.score(row,view,prepared)
            assert all(again[key]==output[key] for key in ('semantic_logits','tokens','letter_map'))
    return output|{'view':view,'scored_repeats':repeats,'end_to_end_seconds':perf_counter()-start}


def scored_cell(engine,roster,tier,role,arm,verify):
    ordered=[]
    for i,row in enumerate(roster):
        assert set(row)=={'sample_id','image_group_id','image','question','options','views'}
        views=[v for v in row['views'] if (v=='R')==(tier=='common')]
        ordered.extend((row,v,2 if role=='engineering' and i<4 else 1) for v in views)
    output=[]
    start=perf_counter()
    with ThreadPoolExecutor(max_workers=1) as cpu:
        pending=cpu.submit(prepare,engine,*ordered[0][:2])
        for i,(row,view,repeats) in enumerate(ordered):
            prepared,elapsed=pending.result()
            verify_first=verify and i==0
            if not verify_first and i+1<len(ordered):
                pending=cpu.submit(prepare,engine,*ordered[i+1][:2])
            actual=score(engine,row,view,arm,repeats,prepared=prepared)
            if verify_first:
                direct=score(engine,row,view,arm,1)
                for field in ('tokens','semantic_logits','sample_id','view'):
                    assert actual[field]==direct[field],(arm,row['sample_id'],field)
                actual['prefetch_direct_replay_exact']=True
                if i+1<len(ordered):
                    pending=cpu.submit(prepare,engine,*ordered[i+1][:2])
            actual['cpu_prepare_seconds']=elapsed
            actual['end_to_end_seconds']+=elapsed
            output.append(actual)
    return output,perf_counter()-start


def compare_lookup(rows,keys):
    result=defaultdict(list)
    for row in rows:
        gold=keys[row['sample_id']]['gold']
        scores=row['semantic_logits']
        best=max(scores)
        result[row['view']].append(scores.count(best)==1 and scores.index(best)==gold)
    assert all(len(x)==16 for x in result.values())
    return {view:sum(vals) for view,vals in result.items()}


@torch.inference_mode()
def run(model,arm,space):
    assert read(ROOT/'V62_ENGINEERING_ORIGINALS_QA.json')['status']=='PASS'
    roles=read(ROOT/'V62_ROLE_LOCK.json')
    assert roles['status']=='ROLE_RESERVES_FROZEN'
    torch.cuda.reset_peak_memory_stats()
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=False
    engine,revision,layer_receipt=stage_reader(model,arm,space)
    root=ROOT/'interface'/model/(arm+('_space' if space else ''))
    report={}
    verified=False
    for src,phases in roles['phase_counts'].items():
        for tier in ('common','layout'):
            if tier=='layout' and model not in LAYOUT:
                continue
            for role in ('lookup','engineering'):
                stage=f'{tier}_{role}'
                if stage not in phases:
                    continue
                name=f'{src}_{stage}'
                target=root/(name+'_blind.json')
                roster=read(ROOT/'rosters'/(name+'.json'))['rows']
                assert len(roster)==(16 if role=='lookup' else 32)
                if target.exists():
                    out=read(target)
                    pipeline_wall=None
                else:
                    out,pipeline_wall=scored_cell(engine,roster,tier,role,arm,verify=not verified)
                    save(target,out)
                verified|=any(r.get('prefetch_direct_replay_exact',False) for r in out)
                expected={r['sample_id'] for r in roster}
                assert {r['sample_id'] for r in out}==expected
                checks={}
                if role=='lookup':
                    received=read(ROOT/'private'/(name+'_keys.json'))
                    assert set(received)==expected
                    checks=compare_lookup(out,received)
                    print('NEW_LOOKUP',model,arm,name,checks,flush=True)
                report[name]={'unique_scores':len(out),'actual_forwards':sum(r['scored_repeats'] for r in out),
                              'lookup_unique_correct':checks,'cell_pipeline_wall_seconds':pipeline_wall,
                              'engineering_prefetch_replay_forwards':sum(bool(r.get('prefetch_direct_replay_exact')) for r in out),
                              'median_preparation_plus_scoring_seconds':median(r['end_to_end_seconds'] for r in out)}
    passed=all(n>=15 for d in report.values() for n in d['lookup_unique_correct'].values())
    final={'status':'PASS_INTERFACE_AND_ENGINEERING' if passed else 'HOLD_INTERFACE',
           'stage':'fresh v6.2 engineering roles','revision':revision,'model':model,'arm':arm,
           'cells':report,'native_layer_receipt':layer_receipt,'gpu_peak_bytes':torch.cuda.max_memory_allocated(),
           'cpu_prefetch_binary_replay_ok':verified}
    save(root/'STATUS.json',final)
    flags=[(key,v['lookup_unique_correct']) for key,v in report.items() if v['lookup_unique_correct'] and min(v['lookup_unique_correct'].values())<15]
    print('V62_ENGINEERING_GATE',model,arm,final['status'],flags,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('model',choices=('qwen8','phi','intern8','gemma4b','idefics2'))
    parser.add_argument('arm',choices=CORE)
    parser.add_argument('--space-template',action='store_true')
    a=parser.parse_args()
    run(a.model,a.arm,a.space_template)
