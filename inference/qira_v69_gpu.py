"""Score fixed v6.9 model cells and inspect repeatable native execution."""
import argparse
from pathlib import Path
import torch

import qira_v64_gpu as gpu
from qira_v63_gpu import score_control
from qira_v63_roles import freeze,read,verify_control
from qira_v68_gpu import open_engine
from qira_v69_roles import CORE,ROOT

METHODS=('BF16','RTN4','GPTQ4','AWQ4')


def qfile(arm,source):
    return ROOT/'qualification'/'gemma4b'/arm/f'{source}.json'


def qualified(arm,source):
    p=qfile(arm,source)
    return p.is_file() and read(p)['status']=='PASS'


def roster(spec,n=None):
    rows=read(ROOT/'rosters'/f"{spec['panel']}.json")['rows']
    if n is not None:
        rows=rows[:n]
    assert [r['sample_id'] for r in rows]==spec['ids'][:len(rows)]
    return rows


def packets(engine,m,a,phase,spec,n=None):
    rows=roster(spec,n)
    for start in range(0,len(rows),32):
        gpu.records(engine,m,a,phase,spec['panel'],rows[start:start+32],
                    begin=start,validate=start==0)


def qualification(engine,m,a,rev,evidence,sources):
    for s,sp in sources.items():
        if a=='RTN4' and s=='chartqa':
            continue
        p=qfile(a,s)
        if p.is_file():
            continue
        counts={}
        for tag in sp['controls']:
            rows=read(ROOT/'rosters'/f'{tag}.json')['rows']
            pred=gpu.records(engine,m,a,'qualification',tag,rows,role='lookup')
            counts[tag]=score_control(pred,verify_control(rows))['R']
        natural=sp['engineering']
        r=[]
        repeat_error=None
        try:
            r=gpu.records(engine,m,a,'qualification',natural['panel'],roster(natural),
                          role='engineering',validate=True)
        except AssertionError as error:
            repeat_error=str(error)
        exact=sum(x['scored_repeats']>=2 for x in r)
        direct=bool(r and r[0].get('prefetch_direct_replay_exact',False))
        good=all(x['correct']>=15 for x in counts.values()) and len(r)==32 and exact>=4 and direct
        packed=None
        if a in ('GPTQ4','AWQ4'):
            packed={'group':evidence['group'],'activation':evidence['activation'],
                    'shapes':evidence['shapes'],'layers':len(evidence['layers']),
                    'all_layer_packs_restored':True}
            assert packed['group']==128 and packed['activation']=='BF16' and packed['layers']==238
            assert all(x['kernels'] and x['exact_zero_input_bias'] and max(x['relative_error'].values())<=.02
                       for x in packed['shapes'].values())
        freeze(p,{'model':m,'arm':a,'source':s,'revision':rev,'status':'PASS' if good else 'HOLD_QUALIFICATION',
             'controls':counts,'n_natural':len(r),'exact_repeats':exact,'direct_replay_exact':direct,
             'repeat_error':repeat_error,'target_names':engine.names,
             'packed':packed,'prompt':'v6.4 registered alternate'})
        print('QUAL',a,s,good,[x['correct'] for x in counts.values()],exact,flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=('qualification','prediction-prep','recipe-pilot','prediction-formal','recipe-formal'))
    parser.add_argument('arm',choices=(*CORE,*METHODS[2:]))
    a=parser.parse_args()
    plan=read(ROOT/'V69_ROLE_LOCK.json')
    model='qwen8' if a.stage.startswith('prediction') else 'gemma4b'
    gpu.ROOT=ROOT
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=False
    with torch.inference_mode():
        engine,rev,evidence=open_engine(model,a.arm)
        if a.stage=='qualification':
            assert a.arm in METHODS
            qualification(engine,model,a.arm,rev,evidence,plan['recipes'])
        elif a.stage=='prediction-prep':
            assert a.arm in CORE[:2]
            for _,s in plan['prediction'].items():
                if not s['reuse_qwen_donor']:
                    packets(engine,model,a.arm,'prediction_donor',s['donor'])
                packets(engine,model,a.arm,'prediction_development',s['development'])
            freeze(ROOT/'predictor_configs'/f'{a.arm}.json',{'revision':rev,
                    'target_names':engine.names,'prompt':'v6.4 registered alternate'})
        elif a.stage=='recipe-pilot':
            p=read(ROOT/'V69_RECIPE_READY.json')
            for s,arms in p['routes'].items():
                if a.arm in arms:
                    packets(engine,model,a.arm,'recipe_pilot',plan['recipes'][s]['pilot'])
        else:
            branch='E1' if a.stage=='prediction-formal' else 'E2'
            p=read(ROOT/f'V69_{branch}_FORMAL_LOCK.json')
            assert not (ROOT/f'V69_{branch}_KEY_RELEASE.json').exists()
            if branch=='E1':
                predicted=(ROOT/'V69_E1_PREDICTION_LOCK.json').is_file()
                assert predicted if a.arm!='BF16' else not predicted
            for s in p['sources'].values():
                if a.arm in s['arms']:
                    packets(engine,model,a.arm,a.stage.replace('-','_'),s,s['n'])


if __name__=='__main__':
    main()
