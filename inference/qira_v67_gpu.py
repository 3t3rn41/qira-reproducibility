"""Run the fixed v6.7 score paths and qualification checks."""
from itertools import combinations
import argparse
import torch

import qira_v64_gpu as gpu
from qira_v62_interface_gate import stage_reader
from qira_v63_roles import freeze,read,verify_control
from qira_v63_gpu import score_control
from qira_v67_roles import CORE, E2, METHODS, ROOT, V65

PROMPT='v6.4 registered alternate'
PAIRS=list(combinations(range(4),2))


def load(model,arm):
    if arm in ('GPTQ4','AWQ4'):
        from qira_v67_native import build
        return build(arm)
    engine,revision,receipt=stage_reader(model,arm,False)
    expected=read(V65/'FORMAL_LOCK.json')['qualified_configs'][model][arm]
    assert revision==expected['revision'] and engine.names==expected['target_names']
    gpu.fixed_alternate(engine)
    return engine,revision,receipt


def roster(name):
    return read(ROOT/'rosters'/f'{name}.json')['rows']


def samples(engine,model,arm,phase,tag,rows,qualification=False):
    values=[]
    for i in range(0,len(rows),32):
        values+=gpu.records(engine,model,arm,phase,tag,rows[i:i+32],begin=i,
                            role='engineering' if qualification else 'score',validate=qualification and i==0)
    return values


def qfile(branch,model,arm,source):
    return ROOT/'qualification'/branch/model/arm/f'{source}.json'


def qualify(engine,revision,layer,branch,model,arm,source,case):
    dest=qfile(branch,model,arm,source)
    if dest.exists():
        previous=read(dest)
        assert previous['revision']==revision and previous['target_names']==engine.names
        return
    controls={}
    for p in case['controls']:
        rows=roster(p)
        score=gpu.records(engine,model,arm,'qualification',p,rows,role='lookup')
        controls[p]=score_control(score,verify_control(rows))['R']
    natural={}
    passed=all(v['correct']>=15 for v in controls.values())
    if passed:
        tag=case['engineering']['panel']
        rows=roster(tag)
        assert len(rows)==32
        if branch=='e4':
            first=samples(engine,model,arm,'repeat_first',tag,rows)
            second=samples(engine,model,arm,'repeat_second',tag,rows)
            drift=[]
            for x,y in zip(first,second):
                a,b=x['semantic_logits'],y['semantic_logits']
                delta=max(abs(p-q) for p,q in zip(a,b))
                signs=[int(a[u]>a[v])-int(a[u]<a[v]) for u,v in PAIRS]
                other=[int(b[u]>b[v])-int(b[u]<b[v]) for u,v in PAIRS]
                mx=lambda z:[i for i,x in enumerate(z) if x==max(z)]
                same=x['sample_id']==y['sample_id'] and x['tokens']==y['tokens'] and x['letter_map']==y['letter_map']
                calls=x['quantized_layers_called']==y['quantized_layers_called']==(0 if arm=='BF16' else len(engine.names))
                drift.append({'sample_id':x['sample_id'],'max_absolute_difference':delta,'token_mapping_exact':same,
                              'ranking_exact':signs==other,'top1_exact':mx(a)==mx(b),'layer_calls_exact':calls})
            passed=all(d['max_absolute_difference']==0 and all(d[k] for k in
                       ('token_mapping_exact','ranking_exact','top1_exact','layer_calls_exact')) for d in drift)
            natural={'n':len(drift),'exact_count':sum(d['max_absolute_difference']==0 for d in drift),
                     'per_image':drift,'tolerance_absolute':0.0,'independent_reprepared_passes':2}
        else:
            try:
                scores=samples(engine,model,arm,'qualification',tag,rows,qualification=True)
                repeats=sum(s['scored_repeats']>=2 for s in scores)
                assert repeats>=4 and scores[0]['prefetch_direct_replay_exact']
                natural={'n':len(scores),'repeat_images':repeats,'full_mapping_exact':True}
            except AssertionError as exc:
                passed=False
                natural={'status':'HOLD_QUALIFICATION','failure':'natural engineering repeated-score or native-path check',
                         'detail':str(exc)}
    result={'status':'PASS' if passed else 'HOLD_QUALIFICATION','source':source,'model':model,'arm':arm,
            'branch':branch,'revision':revision,'target_names':engine.names,'prompt':PROMPT,
            'control_blocks':controls,'natural':natural,'native_evidence':layer,
            'peak_gpu_bytes':torch.cuda.max_memory_allocated()}
    freeze(dest,result)
    print('QUAL',branch,model,arm,source,result['status'],[x['correct'] for x in controls.values()],
          natural.get('exact_count',natural.get('repeat_images')),flush=True)


@torch.inference_mode()
def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('branch',choices=('e1','e2','e4','bridge'))
    cli.add_argument('stage',choices=('qual','pilot','formal','build'))
    cli.add_argument('arm',choices=METHODS)
    cli.add_argument('sources',nargs='*')
    a=cli.parse_args()
    model='qwen8' if a.branch in ('e4','bridge') else 'gemma4b'
    branch='e1' if a.branch=='bridge' else a.branch
    if a.stage=='qual' and all(qfile(branch,model,a.arm,source).exists() for source in a.sources):
        return
    gpu.ROOT=ROOT
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.cuda.reset_peak_memory_stats()
    engine,revision,layer=load(model,a.arm)
    if a.stage=='build':
        return
    roles=read(ROOT/'V67_ROLE_LOCK.json')['branches'][branch]
    for source in a.sources:
        cell=roles[source]
        if a.stage=='qual':
            qualify(engine,revision,layer,branch,model,a.arm,source,cell)
        else:
            qualification_branch='e4' if a.branch=='bridge' else branch
            q=read(qfile(qualification_branch,model,a.arm,source))
            assert q['status']=='PASS' and q['revision']==revision and q['target_names']==engine.names
            if a.stage=='formal':
                target=read(ROOT/f'{branch.upper()}_FORMAL_LOCK.json')['sources'][source]
                assert not (ROOT/f'{branch.upper()}_KEY_RELEASE.json').exists() or a.branch=='bridge'
                tag=target['panel']
                rows=roster(tag)[:target['n']]
                assert target['ids']==[r['sample_id'] for r in rows]
            else:
                tag=cell['pilot']['panel']
                rows=roster(tag)
            samples(engine,model,a.arm,a.stage,tag,rows)


if __name__=='__main__':
    main()
