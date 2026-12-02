"""Freeze new roles and source media before model evaluation."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
import argparse
import random

from PIL import Image
import qira_v64_media as media
import qira_v66_roles as old
from qira_v62_roles import arrange,draw
from qira_v63_roles import OLD,describe,freeze,identity,read

ROOT=Path('formal/rank_v67')
V66=Path('formal/rank_v66')
V65=Path('formal/rank_v65')
CORE=('BF16','RTN4','RTN8')
METHODS=(*CORE,'GPTQ4','AWQ4')
E2=('vqa_v2','textvqa','chartqa')
SEED=2026112167
old.ROOT=ROOT


def occupied_set():
    used=old.reserved_aliases()
    for path in sorted((V66/'media').glob('*_qual[12].json')):
        for origin in read(path).values():
            aliases=identity(origin)
            assert aliases and used.isdisjoint(aliases),path
            used.update(aliases)
    return used


def inherited(source,name,role):
    p=f'{source}_common_{role}'
    rows=read(OLD/'rosters'/f'{p}.json')['rows']
    old.store(name,rows,None)
    return {'panel':name,'old_private_key_panel':p,'n':len(rows)}


def raw_pool(source,used):
    groups=read(OLD/'joined'/f'{source}.json')
    return [g for g in groups if identity(g).isdisjoint(used) and not g['official_holdout']
            and all(x['split']=='train' for x in g['rows'])]


def freeze_sources():
    used=occupied_set()
    added={}
    thawed=read(V65/'FORMAL_LOCK.json')['predictions']
    prev=read(V66/'V66_LEGACY_ROLES.json')
    assert not any((V66/f'{b}_KEY_RELEASE.json').exists() for b in ('E1','E2'))
    for i,source in enumerate(('vizwiz',*E2)):
        rng=random.Random(SEED+i)
        pool=raw_pool(source,used)
        rng.shuffle(pool)
        for branch in (('e1','e4') if source=='vizwiz' else ('e2',)):
            picked=[]
            for j in range(32):
                g=pool.pop()
                aliases=identity(g)
                assert used.isdisjoint(aliases)
                used.update(aliases)
                origin=rng.choice(g['rows'])|{'component_upstream_ids':sorted(aliases)}
                picked.append(describe(origin,source))
            q=old.controls(source,branch,rng,picked)
            cell={'controls':q}
            added.setdefault(branch,{})[source]=cell
            name=f'{branch}_{source}_engineering'
            if branch=='e4':
                rows,origins={},{}
                for j in range(32):
                    g=pool.pop()
                    aliases=identity(g)
                    assert used.isdisjoint(aliases)
                    used.update(aliases)
                    origin=rng.choice(g['rows'])|{'component_upstream_ids':sorted(aliases)}
                    ident=f'{name}_{j:03}'
                    row,_,_=arrange(origin,ident,'common','engineering',draw(67,i,j))
                    rows[ident]=old.set_path(row,ident)
                    origins[ident]=describe(origin,source)
                old.store(name,list(rows.values()),origins)
                cell['engineering']={'panel':name,'n':len(rows),'new_originals':True}
            else:
                cell['engineering']=inherited(source,name,'engineering')
                cell['pilot']=inherited(source,f'{branch}_{source}_pilot','pilot')
    reserved={}
    e1=prev['e1']['vizwiz']['formal']
    p=e1['panel']
    for key in ('rosters','media'):
        freeze(ROOT/key/f'{p}.json',read(V66/key/f'{p}.json'))
    added['e1']['vizwiz']['formal']=e1
    reserved['e1/vizwiz']=e1['ids']
    for i,source in enumerate(E2):
        name=f'e2_{source}_formal'
        upstream=f'{source}_common_formal_reserve'
        prov=read(OLD/'provenance'/f'{upstream}.json')
        roster=read(OLD/'rosters'/f'{upstream}.json')['rows']
        if source=='chartqa':
            prior=set(thawed[upstream]['gemma4b']['BF16'])
            ids=[key for key,v in prov.items() if v['split']=='train' and key not in prior][:512]
        else:
            previous=prev['e2'][source]['formal']
            ids=list(previous['ids'])
            if source=='textvqa':
                ext=read(V65/'media/textvqa_extension.json')
                prov.update(ext)
                roster+=read(V65/'rosters/textvqa_extension.json')['rows']
        index={r['sample_id']:r for r in roster}
        supplemental={}
        if source=='textvqa' and len(ids)<512:
            eligible=[g for g in read(OLD/'joined/textvqa.json') if identity(g).isdisjoint(used)]
            rng=random.Random(SEED+120)
            rng.shuffle(eligible)
            official=[g for g in eligible if g['official_holdout'] and any(r['split']=='val' for r in g['rows'])]
            train=[g for g in eligible if not g['official_holdout'] and all(r['split']=='train' for r in g['rows'])]
            for j,g in enumerate((official+train)[:512-len(ids)]):
                aliases=identity(g)
                assert aliases and used.isdisjoint(aliases)
                used.update(aliases)
                choices=[r for r in g['rows'] if r['split']==('val' if g['official_holdout'] else 'train')]
                src=rng.choice(choices)|{'component_upstream_ids':sorted(aliases)}
                ident=f'e2_textvqa_supplement_{j:04}'
                row,key,orig=arrange(src,ident,'common','formal_reserve',draw(67,8,j))
                index[ident]=old.set_path(row,ident)
                prov[ident]=describe(orig,source)
                ids.append(ident)
                supplemental[ident]=key
        prior={j for m in thawed.get(upstream,{}).values() for I in m.values() for j in I}
        assert set(ids).isdisjoint(prior) and len(ids)==len(set(ids))
        old.store(name,[index[k] for k in ids],{k:describe(prov[k],source) for k in ids},supplemental or None)
        added['e2'][source]['formal']={'panel':name,'underlying_key_panel':upstream,'n':len(ids),'ids':ids,
                 'split_counts':dict(Counter(prov[k]['split'] for k in ids))}
        reserved[f'e2/{source}']=ids
    # Use a separate frozen target queue for the power-gated predictive branch.
    role_e3={}
    for source in ('vqa_v2','vizwiz'):
        panel=f'{source}_common_formal_reserve'
        prior={j for m in thawed.get(panel,{}).values() for I in m.values() for j in I}
        other=set(reserved['e2/vqa_v2' if source=='vqa_v2' else 'e1/vizwiz'])
        ids=[i for i in read(V65/'V65_ROLE_AUDIT.json')['sources'][source]['eligible_ids'] if i not in prior|other]
        origin=read(OLD/'provenance'/f'{panel}.json')
        aliases={a for i in ids for a in identity(origin[i])}
        assert len(ids)==len(set(ids)) and all(origin[i]['split']=='val' for i in ids)
        for tier in ('pilot','engineering'):
            role=read(OLD/'provenance'/f'{source}_common_{tier}.json')
            assert aliases.isdisjoint({a for d in role.values() for a in identity(d)})
        role_e3[source]={'panel':panel,'eligible_ids':ids,'n':len(ids),'opened_target_keys':0}
    print('ROLE_CAPACITY', {b:{s:x.get('formal',{}).get('n') for s,x in r.items()} for b,r in added.items()},
          {s:v['n'] for s,v in role_e3.items()},flush=True)
    freeze(ROOT/'V67_ROLE_LOCK.json',{'branches':added,'e3_target_reserve':role_e3,
            'random_seed':SEED,'formal_keys_read':0,'control_n':16,'control_block_count':2})


def media_panel(panel,limit=None):
    origin=read(ROOT/'media'/f'{panel}.json')
    rows=read(ROOT/'rosters'/f'{panel}.json')['rows']
    if limit:
        rows=rows[:limit]
    source=origin[rows[0]['sample_id']]['source']
    if source!='chartqa' and panel!='e4_vizwiz_engineering' and not any('_supplement_' in r['sample_id'] for r in rows):
        old.materialize(panel,limit)
        return
    media.ROOT=ROOT
    misses=[r for r in rows if not Path(r['image']).exists()]
    loader=media.loader({r['sample_id']:origin[r['sample_id']] for r in misses}) if misses and source!='chartqa' else None
    def one(row):
        path=Path(row['image'])
        if path.exists():
            with Image.open(path) as im: im.load()
            return 'retained'
        ident=row['sample_id']
        if source=='chartqa':
            archive=ROOT/'media'/('chart_formal.zip' if '_formal' in panel else 'chart_controls.zip')
            payload=media.cached_zip(str(archive)).read(ident+'.jpg')
            with Image.open(BytesIO(payload)) as im: im.load()
            path.parent.mkdir(parents=True,exist_ok=True)
            temp=path.with_suffix('.pending')
            temp.write_bytes(payload)
            temp.replace(path)
            return 'official_chartqa_relay'
        if path.parent==ROOT/'images':
            alias='_64qual_'+ident
            mode=loader((alias,origin[ident]))
            (ROOT/'images'/f'{alias}.jpg').replace(path)
            return mode
        return loader((ident,origin[ident]))
    with ThreadPoolExecutor(max_workers=16) as pool:
        counts=Counter(pool.map(one,rows))
    freeze(ROOT/'media'/f'{panel}_QA_{len(rows)}.json',{'count':len(rows),'routes':dict(counts)})
    print('MEDIA',panel,dict(counts),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=('lock','media'))
    p.add_argument('panel',nargs='?')
    p.add_argument('limit',nargs='?',type=int)
    a=p.parse_args()
    if a.action=='lock': freeze_sources()
    else: media_panel(a.panel,a.limit)
