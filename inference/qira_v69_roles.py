"""Lock source rosters and original media before scoring."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
import random
from PIL import Image

import qira_v64_media as assets
import qira_v66_roles as shared
import qira_v67_roles as previous
import qira_v68_roles as v68
from qira_v62_roles import arrange,draw
from qira_v63_roles import OLD,describe,freeze,identity,read

ROOT=Path('formal/rank_v69')
V68=v68.ROOT
V67,V66,V65=v68.V67,v68.V66,v68.V65
PRIMARY=('textvqa','vizwiz')
RECIPES=('vqa_v2','textvqa','chartqa')
CORE=v68.CORE
SEED=2026112169
shared.ROOT=ROOT


def old_role(s,role):
    tag=f'{s}_common_{role}'
    return (read(OLD/'rosters'/f'{tag}.json')['rows'],
            {i:describe(x,s) for i,x in read(OLD/'provenance'/f'{tag}.json').items()})


def collect(rows,origin,ids):
    index={x['sample_id']:x for x in rows}
    return [(index[i],origin[i]) for i in ids]


def keep(tag,entries,underlying=None):
    rows=[row for row,_ in entries]
    origin={row['sample_id']:meta for row,meta in entries}
    assert len(rows)==len(origin)
    known=set()
    for meta in origin.values():
        aliases=identity(meta)
        assert aliases and known.isdisjoint(aliases)
        known.update(aliases)
    shared.store(tag,rows,origin)
    return {'panel':tag,'ids':list(origin),'source_counts':dict(Counter(q['split'] for q in origin.values())),
            'key_panels':underlying or {},'count':len(rows)},known


def extra(s,used,needed,seed):
    groups=read(OLD/'joined'/f'{s}.json')
    available=[g for g in groups if g['official_holdout'] and identity(g).isdisjoint(used)]
    rng=random.Random(seed)
    rng.shuffle(available)
    entries=[]
    keys={}
    for j,g in enumerate(available[:needed]):
        allowed=[r for r in g['rows'] if r['split'] in ('val','test')]
        raw=rng.choice(allowed)|{'component_upstream_ids':sorted(identity(g))}
        i=f'v69_{s}_extra_{j:04}'
        row,k,meta=arrange(raw,i,'common','formal_reserve',draw(69,s,j))
        entries.append((shared.set_path(row,i),describe(meta,s)))
        keys[i]=k
    if keys:
        freeze(ROOT/'private'/f'extra_{s}.json',keys)
    return entries


def lock():
    prior=read(V68/'V68_ROLE_LOCK.json')
    old=read(V67/'V67_ROLE_LOCK.json')
    exposed=v68.exposed_ids()
    new_target=read(V68/'V68_E3_TARGET_LOCK.json')
    exposed.update(i for x in new_target['sources'].values() for i in x['ids'])
    occupied=previous.occupied_set()
    for version in (V66,V67,V68):
        for path in (version/'media').glob('*.json'):
            for row in read(path).values():
                if isinstance(row,dict) and 'component_upstream_ids' in row:
                    occupied.update(identity(row))
    ai=read(OLD/'AI2D_RESERVE.json')
    ai_join=read(OLD/'joined/ai2d.json')
    ai_test=[g for g in ai_join if g['official_holdout']]
    unallocated=sum(identity(g).isdisjoint(occupied) for g in ai_test)
    a_rows,a_origin=old_role('ai2d','formal_reserve')
    unused=sum(v['split']=='test' and i not in exposed for i,v in a_origin.items())
    assert len(ai_test)==ai['candidate_components']['with_official_test']==85
    ai_report={'all_deduplicated_official_components':len(ai_test),
               'unscored_official_components':unused+unallocated,'required':256,
               'status':'HOLD_QUALIFICATION' if unused+unallocated<256 else 'ELIGIBLE'}
    assert ai_report['status']=='HOLD_QUALIFICATION'
    state={'ai2d':ai_report,'prediction':{},'recipes':{},'controls':{},'seed':SEED,
           'prior_exposed_ids_checked':len(exposed),'formal_keys_opened_by_evaluator':0}
    aliases=set()
    for j,s in enumerate(PRIMARY):
        donor,donor_original=old_role(s,'pilot')
        engineering,eng_original=old_role(s,'engineering')
        fit,fit_original=old_role(s,'fit')
        development=collect(engineering,eng_original,list(eng_original))+collect(fit,fit_original,list(fit_original)[:32])
        dev_keys={'engineering':list(eng_original),'fit':list(fit_original)[:32]}
        d,da=keep(f'e1_{s}_donor',collect(donor,donor_original,list(donor_original)))
        p,pa=keep(f'e1_{s}_dev',development,dev_keys)
        assert d['count']==128 and p['count']==64 and da.isdisjoint(pa|aliases) and pa.isdisjoint(aliases)
        aliases.update(da|pa)
        if s=='textvqa':
            p0=prior['sources'][s]['formal']['panel']
            rr=read(V68/'rosters'/f'{p0}.json')['rows']
            mm=read(V68/'media'/f'{p0}.json')
            ids=[i for i,v in mm.items() if v['split']=='val' and i not in exposed]
        else:
            rr,mm=old_role(s,'formal_reserve')
            prefer=old['e3_target_reserve'][s]['eligible_ids']
            ids=[i for i in dict.fromkeys(prefer+list(mm)) if mm[i]['split']=='val' and i not in exposed]
        pairs=collect(rr,mm,ids[:768])
        if len(pairs)<768:
            pairs+=extra(s,occupied|aliases,768-len(pairs),SEED+j)
        formal,fa=keep(f'e1_{s}_target',pairs)
        assert aliases.isdisjoint(fa) and formal['count']>=256
        assert set(formal['ids']).isdisjoint(exposed)
        aliases.update(fa)
        state['prediction'][s]={'donor':d,'development':p,'formal':formal,
                   'reuse_qwen_donor':s=='textvqa','donor_media_or_config_verified_by_stage':True}
    for j,s in enumerate(RECIPES):
        rng=random.Random(SEED+100+j)
        if s=='chartqa':
            p=old['branches']['e2'][s]['formal']['panel']
            chart=read(V67/'media'/f'{p}.json')
            names=[i for i in chart if i not in exposed][-32:]
            assert len(names)==32
            choices=[chart[i]|{'chart_archive_member':i+'.jpg'} for i in names]
        else:
            pool=previous.raw_pool(s,occupied|aliases)
            rng.shuffle(pool)
            choices=[describe(rng.choice(g['rows'])|{'component_upstream_ids':sorted(identity(g))},s) for g in pool[:32]]
        for c in choices:
            x=identity(c)
            assert aliases.isdisjoint(x)
            aliases.update(x)
        controls=shared.controls(s,'recipe',rng,choices)
        engineering,m=old_role(s,'engineering')
        p,_=keep(f'recipe_{s}_natural',collect(engineering,m,list(m)))
        spec={'controls':controls,'engineering':p}
        if s in ('vqa_v2','textvqa'):
            pilot,m=old_role(s,'pilot')
            spec['pilot'],_=keep(f'recipe_{s}_pilot',collect(pilot,m,list(m)))
            p0=prior['sources'][s]['formal']['panel']
            rr=read(V68/'rosters'/f'{p0}.json')['rows']
            mm=read(V68/'media'/f'{p0}.json')
            ids=[i for i,v in mm.items() if v['split']=='val' and i not in exposed][:256]
            spec['formal'],fa=keep(f'recipe_{s}_target',collect(rr,mm,ids))
            assert spec['formal']['count']==256
            if s=='vqa_v2':
                assert aliases.isdisjoint(fa)
        state['recipes'][s]=spec
    for panel in (ROOT/'media').glob('*_qual?.json'):
        for row in read(panel).values():
            assert identity(row)
    freeze(ROOT/'V69_ROLE_LOCK.json',state)
    print('ROLES',ai_report,{s:x['formal']['source_counts'] for s,x in state['prediction'].items()},flush=True)


def materialize(tag,n=None):
    rows=read(ROOT/'rosters'/f'{tag}.json')['rows']
    if n is not None:
        rows=rows[:n]
    origins=read(ROOT/'media'/f'{tag}.json')
    receipt=ROOT/'media'/f'{tag}_QA_{len(rows)}.json'
    if receipt.is_file():
        assert all(Path(row['image']).is_file() for row in rows)
        return
    assets.ROOT=ROOT
    pending={r['sample_id']:origins[r['sample_id']] for r in rows if not Path(r['image']).is_file()}
    ordinary={i:v for i,v in pending.items() if 'chart_archive_member' not in v}
    load=assets.loader(ordinary) if ordinary else None
    def get(row):
        p=Path(row['image'])
        i=row['sample_id']
        if p.is_file():
            with Image.open(p) as im: im.load()
            return 'retained_publisher_raster'
        origin=origins[i]
        if 'chart_archive_member' in origin:
            data=assets.cached_zip(str(V67/'media/chart_formal.zip')).read(origin['chart_archive_member'])
            with Image.open(BytesIO(data)) as im: im.load()
            p.parent.mkdir(parents=True,exist_ok=True)
            q=p.with_suffix('.partial')
            q.write_bytes(data)
            q.replace(p)
            return 'official_chartqa_relay'
        if '_qual' in tag:
            alias='_64qual_'+i
            route=load((alias,origin))
            (ROOT/'images'/f'{alias}.jpg').replace(p)
        else:
            route=load((i,origin))
        assert p.is_file(),p
        return route
    with ThreadPoolExecutor(max_workers=18) as pool:
        count=Counter(pool.map(get,rows))
    freeze(receipt,{'count':len(rows),'routes':dict(count)})
    print('MEDIA',tag,dict(count),flush=True)


def media_jobs(group):
    state=read(ROOT/'V69_ROLE_LOCK.json')
    tasks=[]
    if group=='prediction':
        for s,p in state['prediction'].items():
            tasks.append(p['development']['panel'])
            if not p['reuse_qwen_donor']:
                tasks.append(p['donor']['panel'])
    else:
        for s,p in state['recipes'].items():
            tasks.extend(p['controls'])
            tasks.append(p['engineering']['panel'])
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(materialize,tasks))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=('lock','media','media-jobs'))
    p.add_argument('panel',nargs='?')
    p.add_argument('n',type=int,nargs='?')
    a=p.parse_args()
    if a.action=='lock': lock()
    elif a.action=='media-jobs': media_jobs(a.panel)
    else: materialize(a.panel,a.n)
