"""Freeze the common E1/E2 reserve and new source-balanced controls."""
from collections import Counter
from itertools import combinations
from pathlib import Path
import argparse
import random

import qira_v66_roles as shared
import qira_v67_roles as prior
from qira_v63_roles import OLD,describe,freeze,identity,read

ROOT=Path('formal/rank_v68')
V67=Path('formal/rank_v67')
V66=Path('formal/rank_v66')
V65=Path('formal/rank_v65')
SOURCES=('vqa_v2','textvqa')
CORE=('BF16','RTN4','RTN8')
ALL=(*CORE,'GPTQ4','AWQ4')
MODELS=('gemma4b','qwen8')
NEW_SEED=2026112168
shared.ROOT=ROOT


def exposed_ids():
    out=set()
    for v in (63,64,65,66,67):
        for f in (Path(f'formal/rank_v{v}')/'scores/formal').rglob('*.json'):
            data=read(f)
            out.update(x['sample_id'] for x in data.get('rows',[]))
    return out


def lock():
    allocations=read(V67/'V67_ROLE_LOCK.json')
    protected=set()
    for src,rec in allocations['e3_target_reserve'].items():
        origin=read(OLD/'provenance'/f"{rec['panel']}.json")
        for ident in rec['eligible_ids']:
            protected.update(identity(origin[ident]))
    previous=prior.occupied_set()
    for p in (V67/'media').glob('*.json'):
        state=read(p)
        for k,x in state.items():
            if isinstance(x,dict) and 'component_upstream_ids' in x:
                previous.update(identity(x))
    exposed=exposed_ids()
    used=set()
    result={}
    for i,s in enumerate(SOURCES):
        rng=random.Random(NEW_SEED+i)
        avail=prior.raw_pool(s,previous|used)
        rng.shuffle(avail)
        control=[]
        for _ in range(32):
            row=avail.pop()
            pool=identity(row)
            assert pool and pool.isdisjoint(used|previous)
            used.update(pool)
            origin=rng.choice(row['rows'])|{'component_upstream_ids':sorted(pool)}
            control.append(describe(origin,s))
        labels=shared.controls(s,'shared',rng,control)
        spec=allocations['branches']['e2'][s]['formal']
        p=spec['panel']
        media=read(V67/'media'/f'{p}.json')
        rows=read(V67/'rosters'/f'{p}.json')['rows']
        ids=spec['ids']
        assert ids==[r['sample_id'] for r in rows] and len(ids)==len(set(ids))
        assert ids==list(media) and set(ids).isdisjoint(exposed)
        formal_aliases=set()
        for d in media.values():
            scope=identity(d)
            assert scope and formal_aliases.isdisjoint(scope|protected|used)
            formal_aliases.update(scope)
        used.update(formal_aliases)
        tag=f'shared_{s}_formal'
        shared.store(tag,rows,media)
        engineering=read(OLD/'rosters'/f'{s}_common_engineering.json')['rows']
        pilot=read(OLD/'rosters'/f'{s}_common_pilot.json')['rows']
        shared.store(f'shared_{s}_engineering',engineering,None)
        shared.store(f'shared_{s}_pilot',pilot,None)
        for role in ('pilot','engineering'):
            pp=read(OLD/'provenance'/f'{s}_common_{role}.json')
            assert formal_aliases.isdisjoint({a for origin in pp.values() for a in identity(origin)})
        result[s]={'controls':labels,'pilot_panel':f'shared_{s}_pilot',
                   'engineering_panel':f'shared_{s}_engineering',
                   'formal':spec|{'panel':tag,'v67_media_panel':p}}
    freeze(ROOT/'V68_ROLE_LOCK.json',{'sources':result,'seed':NEW_SEED,
       'historically_scored_ids_checked':len(exposed),'no_shared_formal_prior_components':True,
       'protected_v67_prospective_roles_disjoint':True,'protected_prospective_role_count':
       {s:d['n'] for s,d in allocations['e3_target_reserve'].items()},'formal_keys_read':0})
    print('ROLES', {s:d['formal']['split_counts'] for s,d in result.items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=('lock','media'))
    p.add_argument('panel',nargs='?')
    a=p.parse_args()
    if a.action=='lock': lock()
    else: shared.materialize(a.panel)
