"""Score fresh controls and the missing matched pilot cells using frozen weights."""
from functools import lru_cache
import argparse
import torch

import qira_v64_gpu as scoring
from qira_v62_interface_gate import stage_reader
from qira_v63_gpu import score_control
from qira_v63_roles import freeze,read,verify_control
from qira_v67_native import resume
from qira_v68_roles import ALL, CORE, MODELS, ROOT, SOURCES, V65,V67


def path(model,arm,source):
    return ROOT/'qualification'/model/arm/f'{source}.json'


def open_engine(model,arm):
    native=arm not in CORE
    reader,revision,evidence=stage_reader(model,'BF16' if native else arm,False)
    previous=read(V65/'FORMAL_LOCK.json')['qualified_configs'][model]
    if native:
        assert model=='gemma4b'
        for a in CORE:
            assert previous[a]['revision']==revision and previous[a]['target_names']==reader.names
        source=V67/'native'/model/arm
        evidence=read(source/'PACKED_QUALIFICATION.json')
        assert evidence['status']=='PACKED_ALL_GEMMA_TARGET_LAYERS' and evidence['group']==128 and evidence['activation']=='BF16'
        reader,revision,evidence=resume(reader,revision,arm,source/'packed',evidence)
    else:
        assert previous[arm]['revision']==revision and previous[arm]['target_names']==reader.names
    scoring.fixed_alternate(reader)
    return reader,revision,evidence


def roster(tag):
    return read(ROOT/'rosters'/f'{tag}.json')['rows']


def qualify(engine,revision,evidence,model,arm,source,spec):
    receipt=path(model,arm,source)
    if receipt.exists():
        return
    detail={}
    for name in spec['controls']:
        rows=roster(name)
        pred=scoring.records(engine,model,arm,'qualification',name,rows,role='lookup')
        detail[name]=score_control(pred,verify_control(rows))['R']
    passed=all(x['correct']>=15 for x in detail.values())
    natural={}
    if passed and arm not in CORE:
        name=spec['engineering_panel']
        rows=roster(name)
        try:
            pred=scoring.records(engine,model,arm,'qualification',name,rows,role='engineering',validate=True)
            repeats=sum(r['scored_repeats']>=2 for r in pred)
            assert len(pred)==32 and repeats>=4 and pred[0]['prefetch_direct_replay_exact']
            natural={'n':len(pred),'exact_replay_images':repeats}
        except AssertionError:
            natural={'repeat_gate':'HOLD_QUALIFICATION'}
            passed=False
    native=None if arm in CORE else {'source_packed_receipt':str(V67/'native'/model/arm/'PACKED_QUALIFICATION.json'),
                   'verified_layer_count':len(evidence['layers']),'group':evidence['group'],
                   'activation':evidence['activation'],'kernel_shape_checks':evidence['shapes']}
    freeze(receipt,{'status':'PASS' if passed else 'HOLD_QUALIFICATION','source':source,'model':model,
         'arm':arm,'revision':revision,'target_names':engine.names,'prompt':'v6.4 registered alternate',
         'controls':detail,'natural':natural,'native_reuse':native,
         'peak_gpu_bytes':torch.cuda.max_memory_allocated()})
    print('QUAL',model,arm,source,passed,[x['correct'] for x in detail.values()],flush=True)


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=('qualification','pilot','formal'))
    p.add_argument('model',choices=MODELS)
    p.add_argument('arm',choices=ALL)
    a=p.parse_args()
    if a.stage=='qualification' and all(path(a.model,a.arm,s).exists() for s in SOURCES):
        return
    scoring.ROOT=ROOT
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.cuda.reset_peak_memory_stats()
    engine,revision,evidence=open_engine(a.model,a.arm)
    roles=read(ROOT/'V68_ROLE_LOCK.json')['sources']
    for source,spec in roles.items():
        if a.stage=='qualification':
            qualify(engine,revision,evidence,a.model,a.arm,source,spec)
            continue
        q=read(path(a.model,a.arm,source))
        assert q['status']=='PASS' and q['revision']==revision and q['target_names']==engine.names
        if a.stage=='formal':
            sealed=read(ROOT/'V68_FORMAL_LOCK.json')
            assert not (ROOT/'V68_FORMAL_KEY_RELEASE.json').exists()
            assert a.arm in sealed['cells'][a.model]
            count=sealed['cells'][a.model][a.arm]
            sample=sealed['sources'][source]
            tag=sample['panel']
            rows=roster(tag)[:count]
            assert [r['sample_id'] for r in rows]==sample['ids'][:count]
        else:
            tag=spec['pilot_panel']
            rows=roster(tag)
            assert len(rows)==128
        for i in range(0,len(rows),32):
            scoring.records(engine,a.model,a.arm,a.stage,tag,rows[i:i+32],begin=i,validate=i==0)


if __name__=='__main__':
    main()
