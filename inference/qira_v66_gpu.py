"""Score v6.6 only through the registered model and native-quantization paths."""
from functools import wraps
from pathlib import Path
import argparse

import torch
import qira_v64_gpu as gpu
from qira_v62_interface_gate import stage_reader
from qira_v63_gpu import score_control
from qira_v63_roles import OLD, freeze, read, save, verify_control
from qira_v65_phi import restore
from qira_v66_roles import CORE, METHODS, ROOT, V65

ORIGINAL='Answer with a single uppercase option letter.'
PHI_PROMPT=('Match the answer text to one of the four listed choices. '
            'Reply with only the single uppercase letter printed at the start of that choice: A, B, C, or D.')
E1_MODELS=('gemma4b','qwen8')
E3_SOURCES=('vqa_v2','textvqa','chartqa')


def registered_prompt(engine):
    render=engine.text

    @wraps(render)
    def changed(row,letter_map):
        prompt=render(row,letter_map)
        assert prompt.count(ORIGINAL+'<|end|>')==1
        return prompt.replace(ORIGINAL+'<|end|>',PHI_PROMPT+'<|end|>')

    engine.text=changed


def load(model,arm):
    if arm in ('GPTQ4','AWQ4'):
        assert model=='phi'
        root=V65/'native/phi'/arm
        base,revision,_=stage_reader(model,'BF16',False)
        receipt=read(root/'PACKED_QUALIFICATION.json')
        assert receipt['revision']==revision and receipt['status']=='PACKED_ALL_PHI_TARGET_LAYERS'
        engine,revision,layers=restore(base,root/'packed',receipt)
    else:
        engine,revision,layers=stage_reader(model,arm,False)
    if model in E1_MODELS:
        gpu.fixed_alternate(engine)
    else:
        registered_prompt(engine)
    return engine,revision,layers


def roster(name):
    return read(ROOT/'rosters'/f'{name}.json')['rows']


def description(branch,source):
    if branch=='e1' and source=='scienceqa':
        audit=read(ROOT/'V66_SCIENCE_ROLES.json')
        assert audit['status']=='ROLES_FROZEN'
        return audit['roles']
    return read(ROOT/'V66_LEGACY_ROLES.json')[branch][source]


def qual_path(model,arm,source):
    return ROOT/'qualification'/model/arm/f'{source}.json'


def repeat_diagnostic(engine,rows):
    items=[]
    for row in rows[:4]:
        batch=engine.prepare(row,'R')
        logged=[engine.score(row,'R',batch) for _ in range(4)]
        first=logged[0]
        exact=all(x['semantic_logits']==first['semantic_logits'] and x['tokens']==first['tokens']
                  and x['letter_map']==first['letter_map'] for x in logged[1:])
        items.append({'sample_id':row['sample_id'],'exact_all_four_repeats':exact,
                      'semantic_logits':[x['semantic_logits'] for x in logged],
                      'top_semantics':[x['top_semantic'] for x in logged],
                      'tokens_exact':all(x['tokens']==first['tokens'] for x in logged),
                      'mappings_exact':all(x['letter_map']==first['letter_map'] for x in logged)})
    return items


def qual(engine,revision,layers,model,arm,source):
    branch='e2' if model=='phi' else 'e1'
    registered=description(branch,source)
    path=qual_path(model,arm,source)
    if path.exists():
        payload=read(path)
        assert payload['revision']==revision and payload['target_names']==engine.names
        return
    checks={}
    for name in registered['controls']:
        rows=roster(name)
        outputs=gpu.records(engine,model,arm,'qualification',name,rows,role='lookup')
        checks[name]=score_control(outputs,verify_control(rows))['R']
    outcome={'model':model,'arm':arm,'source':source,'revision':revision,'target_names':engine.names,
             'prompt':'v6.4 alternate' if model!='phi' else PHI_PROMPT,'blocks':checks}
    if arm in ('GPTQ4','AWQ4'):
        outcome['packed_config']={'packing_receipt':f'v6.5/native/phi/{arm}/PACKED_QUALIFICATION.json',
                                  'layers':len(layers['layers']),'shapes':layers['shapes']}
    if all(t['correct']>=15 for t in checks.values()):
        panel=registered['engineering']['panel']
        rows=roster(panel)
        assert len(rows)==32
        failure_path=ROOT/'E1_REPEAT_FAILURE.json'
        recorded_failures=read(failure_path) if failure_path.exists() else {}
        previous=f'{model}/{arm}/{source}' in recorded_failures
        try:
            assert not previous
            scores=gpu.records(engine,model,arm,'qualification',panel,rows,role='engineering',validate=True)
            repeated=sum(r['scored_repeats']>=2 for r in scores)
            assert repeated>=4 and scores[0]['prefetch_direct_replay_exact']
        except AssertionError:
            if model!='qwen8' or arm=='BF16':
                raise
            outcome['status']='HOLD_QUALIFICATION'
            outcome['failure_stage']='natural_score_repeat_replay'
            outcome['first_attempt_failure_preserved']=previous
            outcome['repeat_diagnostic']=repeat_diagnostic(engine,rows)
        else:
            outcome['natural']={'n':len(scores),'repeat_images':repeated}
            outcome['status']='PASS'
    else:
        outcome['status']='HOLD_QUALIFICATION'
    outcome['peak_gpu_bytes']=torch.cuda.max_memory_allocated()
    save(path,outcome)
    print('QUAL',model,arm,source,outcome['status'],[x['correct'] for x in checks.values()],flush=True)


def phi_development(engine,revision):
    # The sole candidate is fixed before this historical development run.
    config={'prompt':PHI_PROMPT,'model':'phi','candidate_count':1,
            'development_origin':'v6.5 TextVQA control rosters, fresh v6.6 control labels unopened',
            'selection_basis':'explicitly anchor the answer letter to the printed choice',
            'old_prompt':ORIGINAL}
    freeze(ROOT/'PHI_PROMPT_CANDIDATE.json',config)
    results={}
    for q in (1,2):
        old=f'textvqa_common_65qual{q}'
        rows=read(V65/'rosters'/f'{old}.json')['rows']
        pred=gpu.records(engine,'phi','BF16','prompt_development',old,rows,role='lookup')
        results[old]=score_control(pred,verify_control(rows))['R']['correct']
    freeze(ROOT/'PHI_PROMPT_LOCK.json',config|{'development_correct_in_each_16':results,'revision':revision})
    print('PHI_PROMPT_FROZEN',results,flush=True)


def score_cell(engine,revision,model,arm,source,stage):
    if stage=='donor':
        assert model=='qwen8' and source in E3_SOURCES and arm in ('BF16','RTN4')
        original=f'{source}_common_pilot'
        rows=read(OLD/'rosters'/f'{original}.json')['rows']
        assert len(rows)==128
        name=original
    else:
        branch='e2' if model=='phi' else 'e1'
        qualified=read(qual_path(model,arm,source))
        assert qualified['status']=='PASS' and qualified['revision']==revision
        if stage=='formal':
            plan=read(ROOT/f'{branch.upper()}_FORMAL_LOCK.json')['sources'][source]
            assert not (ROOT/f'{branch.upper()}_KEY_RELEASE.json').exists()
            rows=roster(plan['panel'])[:plan['n']]
            assert [r['sample_id'] for r in rows]==plan['ids']
            name=plan['panel']
        else:
            plan=description(branch,source)['pilot']
            name=plan['panel']
            rows=roster(name)
    assert rows
    for i in range(0,len(rows),32):
        gpu.records(engine,model,arm,stage,name,rows[i:i+32],begin=i,validate=i==0)


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=('qual','phi-dev','pilot','formal','donor'))
    parser.add_argument('model',choices=(*E1_MODELS,'phi'))
    parser.add_argument('arm',choices=METHODS)
    parser.add_argument('sources',nargs='*')
    cfg=parser.parse_args()
    gpu.ROOT=ROOT
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.cuda.reset_peak_memory_stats()
    engine,revision,layers=load(cfg.model,cfg.arm)
    if cfg.stage=='donor':
        prior=read(V65/'FORMAL_LOCK.json')['qualified_configs'][cfg.model][cfg.arm]
        assert revision==prior['revision'] and engine.names==prior['target_names']
        freeze(ROOT/'donor_config'/cfg.model/f'{cfg.arm}.json',
               {'revision':revision,'target_names':engine.names,'prompt':'v6.4 registered alternate'})
    if cfg.stage=='phi-dev':
        assert cfg.model=='phi' and cfg.arm=='BF16'
        phi_development(engine,revision)
    else:
        if cfg.model=='phi':
            assert read(ROOT/'PHI_PROMPT_LOCK.json')['prompt']==PHI_PROMPT
        for source in cfg.sources:
            if cfg.stage=='qual':
                qual(engine,revision,layers,cfg.model,cfg.arm,source)
            else:
                score_cell(engine,revision,cfg.model,cfg.arm,source,cfg.stage)


if __name__=='__main__':
    main()
