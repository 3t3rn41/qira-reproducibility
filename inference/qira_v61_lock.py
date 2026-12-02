"""Assign blind v6.1 branches using the plan's fixed PCG64 seeds."""
import argparse
import json
from pathlib import Path

import numpy as np


SOURCES=('visual4','vqa_v2','vizwiz')
PRIMARY=SOURCES[:2]
VOTES=SOURCES[1:]
MODELS=('qwen','phi','qwen8','intern8')
LARGE=MODELS[-2:]
CORE=('BF16','RTN4','RTN8')
EXTRA={'qwen8':('GPTQ4','AWQ4','NF4','GPTQ3'),'intern8':('GPTQ4','AWQ4','NF4')}
LAYOUTS=('D_last','D_inner','K_last','K_inner')
ROOT=Path('formal/rank_v61')
V6=Path('formal/rank_v6')


def read(p):
    return json.loads(Path(p).read_text(encoding='utf8'))


def save(p,obj):
    p=Path(p)
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    tmp.replace(p)


def roster(base,src,role):
    return {r['sample_id']:r for r in read(base/'rosters'/f'{src}_{role}.json')['rows']}


def lock(base):
    memberships={}
    for seed,src in enumerate(SOURCES,61101):
        all_ids=sorted(roster(base,src,'formal'))
        assert len(all_ids)==2048
        order=np.random.Generator(np.random.PCG64(seed)).permutation(all_ids).tolist()
        memberships[src]={'seed':seed,'backup_order':order}
        if src=='visual4':
            memberships[src].update(B=order[:1024],matrix=order[1024:1280])
        elif src=='vqa_v2':
            memberships[src].update(A=order[:768],A_reserve=order[768:1024],B=order[1024:],matrix=order[:256])
        else:
            memberships[src].update(A=order[:768],A_reserve=order[768:],matrix=order[:256])
        p=memberships[src]
        assert set(p.get('A',[])).isdisjoint(p.get('B',[]))
        if src in PRIMARY:
            old=read(base/'rosters'/f'{src}_subsets.json')['power_layouts']
            other=sorted(set(roster(base,src,'power'))-set(old))
            assert len(old)==len(other)==64
            p.update(B_seen_layouts=sorted(old),B_direction=other,B_fit=sorted(roster(base,src,'fit')))
    return {'status':'FROZEN_IDS','source':memberships,'A_n':768,'B_grid':[256,512,768,1024],
            'alpha_per_branch':.025,'minimum_power':.80,'A_models':list(MODELS),
            'checkpoints':{f'{m}.{a}':{k:d[k] for k in ('revision','path','status')}
                           for m in MODELS for a in CORE+EXTRA.get(m,())
                           if (d:=read(base/'qualification'/f'{m}_{a}.json'))['status']=='PASS'}}


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('v6',type=Path)
    p.add_argument('dest',type=Path)
    a=p.parse_args()
    save(a.dest,lock(a.v6))
