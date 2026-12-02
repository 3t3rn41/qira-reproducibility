"""Execute the frozen v6.4 GPU paths and write validated resumable score shards."""
import argparse
import os
from pathlib import Path
from statistics import median
from time import perf_counter, sleep

import torch

from qira_v62_interface_gate import scored_cell, stage_reader
from qira_v62_model_probe import NewReader
from qira_v63_gpu import score_control
from qira_v63_interfaces import ALTERNATE, ORIGINAL
from qira_v63_roles import OLD, read, save, verify_control
from qira_v64_roles import ARMS, METHODS, ROOT, ROUTES, SOURCES, V63, get_roster


def path_for(stage, model, arm, name, offset=0):
    return ROOT/'scores'/stage/model/arm/f'{name}_{offset:05}.json'


def readiness(rows, wait=720):
    limit = perf_counter()+wait
    while not all(Path(r['image']).is_file() for r in rows):
        if perf_counter() > limit:
            raise RuntimeError(f'Missing original media at {rows[0]["sample_id"]}')
        sleep(2)


def records(engine, model, arm, stage, name, rows, begin=0, role='score', validate=False):
    destination = path_for(stage, model, arm, name, begin)
    layout = '_layout_' in name
    expected = [(r['sample_id'], v) for r in rows for v in r['views'] if (v != 'R') == layout]
    if destination.is_file():
        packet = read(destination)
    else:
        readiness(rows)
        predicted, duration = scored_cell(engine, rows, 'layout' if layout else 'common', role, arm, verify=validate)
        for r in predicted:
            z = r['semantic_logits']
            r['top_semantic'] = [i for i,x in enumerate(z) if x == max(z)]
            if isinstance(engine, NewReader):
                r['quantized_layers_called'] = 0 if arm == 'BF16' else len(engine.names)
            assert r['quantized_layers_called'] == (0 if arm=='BF16' else len(engine.names))
        packet = {'rows': predicted, 'seconds': duration, 'peak_gpu_allocated': torch.cuda.max_memory_allocated(),
                  'median_prepare_and_score': median(r['end_to_end_seconds'] for r in predicted)}
        save(destination, packet)
    assert [(r['sample_id'], r['view']) for r in packet['rows']] == expected
    for r in packet['rows']:
        assert len(set(r['tokens'])) == 4 and set(r['letter_map'].values()) == set(range(4))
        assert all(r['semantic_logits'][r['letter_map'][a]] == x for a,x in zip('ABCD',r['printed_logits']))
    print('SCORED', stage, model, arm, name, begin, len(expected), flush=True)
    return packet['rows']


def fixed_alternate(engine):
    processor = engine.processor
    render = processor.apply_chat_template

    def prompt(messages, **options):
        body = messages[0]['content'][-1]
        assert body['text'].endswith(ORIGINAL)
        body['text'] = body['text'][:-len(ORIGINAL)]+ALTERNATE
        return render(messages, **options)

    processor.apply_chat_template = prompt


def old_replay(engine, model, arm, source):
    name = f'{source}_common_engineering'
    baseline = OLD/'interface'/model/arm/f'{name}_blind.json'
    if model == 'phi' and source == 'textvqa' and arm != 'BF16':
        baseline = V63/'scores/qualification'/model/arm/f'{name}.json'
    if model == 'gemma4b' or not baseline.is_file():
        rows = records(engine, model, arm, 'qualification', name, get_roster(name), role='engineering', validate=True)
        return {'natural_images': len(rows), 'repeat_count': sum(r['scored_repeats']-1 for r in rows), 'pass': True}
    loaded = read(baseline)
    prior = loaded if isinstance(loaded,list) else loaded['rows']
    current = records(engine, model, arm, 'qualification', name, get_roster(name)[:4], validate=True)
    fields = ('sample_id','view','letter_map','tokens','printed_logits','semantic_logits','quantized_layers_called')
    exact = sum(all(a.get(k,0)==b.get(k,0) for k in fields) for a,b in zip(current,prior))
    return {'exact_replays': exact, 'pass': exact==4}


def qualify(engine, revision, layer_receipt, model, arm):
    design = read(ROOT/'ROLE_LOCK.json')
    sources = ROUTES[model] if model in ROUTES else SOURCES
    control = {}
    if arm in METHODS:
        comparison=read(ROOT/'native'/arm/'REPLAY.json')
        parent=read(V63/'native'/arm/'RESULT.json')
        assert comparison['status']=='PASS'
        control={s:{'pass':s in parent['qualified_sources'] and comparison['sources'][s]['exact']==32,
                    'old':comparison['sources'][s], 'blocks':parent['source_controls'][s],
                    'lookup_origin':'v6.3 on the identical replayed native recipe'} for s in sources}
        packet={'revision':revision,'target_layers':len(engine.names),'layer_receipt':layer_receipt,
                'frozen_prompt':'direct','sources':control,'peak_gpu_allocated_bytes':torch.cuda.max_memory_allocated()}
        save(ROOT/'qualification'/model/f'{arm}.json',packet)
        return packet
    for source in sources:
        old = old_replay(engine, model, arm, source)
        blocks = {}
        for panel in design['fresh_controls'][source]:
            rows = get_roster(panel)
            if isinstance(engine, NewReader):
                assert all(Path(r['image']).is_file() for r in rows) or readiness(rows) is None
            pred = records(engine, model, arm, 'qualification', panel, rows, role='lookup')
            blocks[panel] = score_control(pred, verify_control(rows))['R']
        control[source] = {'old': old, 'blocks': blocks,
                           'pass': old['pass'] and all(x['correct']>=15 for x in blocks.values())}
    result = {'revision': revision, 'target_layers': len(engine.names), 'layer_receipt': layer_receipt,
              'frozen_prompt': 'alternate' if model=='gemma4b' else 'direct', 'sources': control,
              'peak_gpu_allocated_bytes': torch.cuda.max_memory_allocated()}
    save(ROOT/'qualification'/model/f'{arm}.json', result)
    print('QUAL',model,arm,{s:[x['correct'] for x in r['blocks'].values()] for s,r in control.items()}, flush=True)
    return result


def qualified(model, arm, source):
    p = ROOT/'qualification'/model/f'{arm}.json'
    return p.is_file() and read(p)['sources'].get(source, {}).get('pass',False)


def pilots(engine, model, arm):
    if model == 'qwen8' and arm in METHODS:
        names = [f'{s}_common_pilot' for s in SOURCES]
    elif model == 'qwen8':
        names = ['vqa_v2_layout_pilot', 'vqa_v2_layout_fit']
    else:
        if not all(qualified(model,a,s) for a in ARMS for s in ROUTES[model]):
            return
        names = [f'{s}_common_pilot' for s in ROUTES[model] if model != 'phi' or s != 'textvqa']
    for name in names:
        rows=get_roster(name)
        for i in range(0, len(rows), 32):
            records(engine,model,arm,'development',name,rows[i:i+32],i,validate=(i==0))


def formal(engine, model, arm):
    lock = read(ROOT/'FORMAL_LOCK.json')
    assert not (ROOT/'KEY_RELEASE.json').exists() and lock['status']=='READY_FOR_SCORING'
    cohort = []
    for name, entries in lock['predictions'].items():
        ids = entries.get(model, {}).get(arm, [])
        if not ids:
            continue
        index = {r['sample_id']:r for r in get_roster(name)}
        for start in range(0, len(ids), 32):
            cohort.append((name,start,[index[k] for k in ids[start:start+32]]))
    while cohort:
        i = next((i for i,(_,_,rs) in enumerate(cohort) if all(Path(r['image']).is_file() for r in rs)), None)
        if i is None:
            readiness(cohort[0][2])
            i=0
        name, start, rows = cohort.pop(i)
        records(engine,model,arm,'formal',name,rows,start,validate=(start==0))


def verify_phi_sources(cache, engine, arm):
    fields=('tokens','letter_map','printed_logits','semantic_logits','quantized_layers_called')
    checks={}
    for source in ('vqa_v2','vizwiz'):
        checks[source]=[]
        for row in get_roster(f'{source}_common_engineering')[:4]:
            prepared=engine.prepare(row,'R')
            cache.enabled=False
            direct=engine.score(row,'R',prepared)
            cache.enabled=True
            if not (cache.path/f'{row["sample_id"]}.safetensors').is_file():
                engine.score(row,'R',prepared)
            prior_hits=cache.hits
            again=engine.score(row,'R',prepared)
            assert cache.hits==prior_hits+1 and all(direct[k]==again[k] for k in fields), row['sample_id']
            checks[source].append(row['sample_id'])
    save(ROOT/'cache_qa'/f'{arm}_SOURCE_REPLAY.json',{'status':'PASS_EXACT','engine':engine.rev,'sources':checks})


def verify_restored_native(engine,arm):
    fields=('sample_id','view','tokens','letter_map','printed_logits','semantic_logits','quantized_layers_called')
    equivalence={}
    for source in SOURCES:
        prior=read(ROOT/'native'/arm/f'REPLAY_{source}.json')['rows'][:4]
        rows=get_roster(f'{source}_common_engineering')[:4]
        live=records(engine,'qwen8',arm,'restore_check',f'{source}_common_engineering',rows)
        exact=sum(all(a[k]==b[k] for k in fields) for a,b in zip(live,prior))
        equivalence[source]=exact
        assert exact==4, (arm,source,exact)
    save(ROOT/'native'/arm/'RESTORE_QA.json',{'status':'PASS_EXACT','sources':equivalence,'revision':engine.rev})


@torch.inference_mode()
def run(model, arm, stage):
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()
    if arm in METHODS:
        from qira_v64_native import build, restore
        stored=ROOT/'native'/arm/'PACKED_STORAGE.json'
        engine=restore(arm) if stored.is_file() else build(arm)
        layers, revision = engine.runtime, engine.rev
        if read(ROOT/'native'/arm/'REPLAY.json')['status'] != 'PASS':
            return
    else:
        engine, revision, layers = stage_reader(model,arm,False)
    if model=='gemma4b':
        fixed_alternate(engine)
    if stage in ('qualification','prepare'):
        qualify(engine,revision,layers,model,arm)
    if stage in ('development','prepare'):
        pilots(engine,model,arm)
    if stage=='formal':
        if arm in METHODS:
            verify_restored_native(engine,arm)
        cache=None
        if model=='phi' and os.environ.get('QIRA_V64_PHI_CACHE')=='1':
            import qira_v63_phi_cache as phi_cache
            phi_cache.ROOT=ROOT
            try:
                cache=phi_cache.ImageEmbeddingCache(engine)
                cache.path=Path('/dev/shm/qira_v64_phi_embeddings')/revision
                cache.path.mkdir(parents=True,exist_ok=True)
                cache.verify(arm)
                if cache.enabled:
                    verify_phi_sources(cache,engine,arm)
            except (AssertionError,OSError,RuntimeError,ValueError,TypeError,AttributeError) as err:
                if cache is not None:
                    cache.enabled=False
                save(ROOT/'cache_qa'/f'{arm}.json',{'status':'HOLD_CACHE_USE_ORIGINAL','arm':arm,'error':str(err)})
        formal(engine,model,arm)
        if cache is not None:
            cache.finish(arm)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',choices=('qwen8','phi','gemma4b'))
    p.add_argument('arm',choices=(*ARMS,*METHODS))
    p.add_argument('stage',choices=('qualification','development','prepare','formal'))
    a=p.parse_args()
    run(a.model,a.arm,a.stage)
