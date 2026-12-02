"""Freeze v6.6 rosters and answer custody before scoring."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from itertools import groupby
from pathlib import Path
import argparse
import random
import re
from zipfile import ZipFile
import numpy as np
from PIL import Image

import qira_v64_media as media
import qira_v6_intake as historical
from qira_v62_join import ORDER, packet
from qira_v63_roles import OLD, block, describe, freeze, identity, read, verify_control
from qira_v62_roles import arrange, draw

ROOT=Path('formal/rank_v66')
V65=Path('formal/rank_v65')
V64=Path('formal/rank_v64')
V63=Path('formal/rank_v63')
SCI=Path('formal/rank_v53')
SEED=2026112166
SOURCES={'e1':('vizwiz','scienceqa'),'e2':('vqa_v2','vizwiz','textvqa')}
CORE=('BF16','RTN4','RTN8')
METHODS=(*CORE,'GPTQ4','AWQ4')
PIC=re.compile(r'^(?:[A-D]|[1-5])\.?$|\b(?:all|none|both) of the above\b',re.I)


def store(name,rows,origins,keys=None):
    freeze(ROOT/'rosters'/f'{name}.json',{'rows':rows})
    if origins is not None:
        freeze(ROOT/'media'/f'{name}.json',origins)
    if keys is not None:
        (ROOT/'private').mkdir(mode=0o700,parents=True,exist_ok=True)
        freeze(ROOT/'private'/f'{name}.json',keys)


def set_path(row,ident):
    return row|{'sample_id':ident,'image_group_id':ident,'image':str(ROOT/'images'/f'{ident}.jpg')}


def reserved_aliases():
    known=set()
    for path in sorted((OLD/'provenance').glob('*.json')):
        for row in read(path).values():
            aliases=identity(row)
            assert aliases and known.isdisjoint(aliases)
            known.update(aliases)
    for path in [V63/'media/new_qualification.json',V63/'media/textvqa_common_pilot_extra.json',
                 *sorted((V64/'media').glob('*_64qual[12].json')),
                 *sorted((V65/'media').glob('*_65qual[12].json')),
                 V65/'media/textvqa_extension.json']:
        for row in read(path).values():
            aliases=identity(row)
            assert aliases and known.isdisjoint(aliases),path
            known.update(aliases)
    return known


def controls(source,branch,rng,pool):
    origins,rows={},[]
    for j in (1,2):
        name=f'{branch}_{source}_qual{j}'
        _,items=block(source,'common',j,rng)
        for i,row in enumerate(items):
            ident=f'{name}_{i:03}'
            candidate=pool.pop()
            origins[ident]=candidate
            rows.append(set_path(row,ident))
        verify_control(rows[-16:])
    for j in (1,2):
        name=f'{branch}_{source}_qual{j}'
        items=rows[(j-1)*16:j*16]
        store(name,items,{r['sample_id']:origins[r['sample_id']] for r in items})
    return [f'{branch}_{source}_qual{x}' for x in (1,2)]


def inherited(source,branch,prior,state):
    panel=f'{source}_common_formal_reserve'
    initial=read(V65/'V65_ROLE_AUDIT.json')['sources'][source]['eligible_ids']
    exposed={i for a in prior['predictions'].get(panel,{}).values() for ids in a.values() for i in ids}
    ids=[i for i in initial if i not in exposed]
    if source=='vizwiz':
        ids=ids[:512] if branch=='e1' else ids[512:]
    origins=read(OLD/'provenance'/f'{panel}.json')
    base=read(OLD/'rosters'/f'{panel}.json')['rows']
    if source=='textvqa':
        extra=read(V65/'media/textvqa_extension.json')
        ids+=list(extra)
        origins.update(extra)
        base+=read(V65/'rosters/textvqa_extension.json')['rows']
    index={r['sample_id']:r for r in base}
    ids=ids[:512]
    assert len(ids)==len(set(ids)) and not exposed.intersection(ids)
    name=f'{branch}_{source}_formal'
    # Reuse original paths and semantic maps. The key service reads only after score validation.
    store(name,[index[i] for i in ids],{i:describe(origins[i],source) for i in ids})
    state['formal']={'panel':name,'underlying_key_panel':panel,'n':len(ids),
                     'ids':ids,'split_counts':dict(Counter(origins[i]['split'] for i in ids))}
    for tier in ('engineering','pilot'):
        filename=f'{source}_common_{tier}'
        rows=read(OLD/'rosters'/f'{filename}.json')['rows']
        assert len(rows)==(32 if tier=='engineering' else 128)
        target=f'{branch}_{source}_{tier}'
        store(target,rows,None)
        state[tier]={'panel':target,'underlying_key_panel':filename,'n':len(rows)}


def legacy():
    known=reserved_aliases()
    prior=read(V65/'FORMAL_LOCK.json')
    out={branch:{} for branch in SOURCES}
    for j,source in enumerate(SOURCES['e2']):
        rng=random.Random(SEED+j)
        origins=[]
        groups=read(OLD/'joined'/f'{source}.json')
        for g in groups:
            if not g['official_holdout'] and known.isdisjoint(identity(g)) and all(r['split']=='train' for r in g['rows']):
                origins.append(describe(g['rows'][0]|{'component_upstream_ids':sorted(identity(g))},source))
        rng.shuffle(origins)
        for branch in [k for k,v in SOURCES.items() if source in v]:
            entry={}
            out[branch][source]=entry
            entry['controls']=controls(source,branch,rng,origins)
            inherited(source,branch,prior,entry)
    freeze(ROOT/'V66_LEGACY_ROLES.json',out)
    print('LEGACY', {k:{s:v['formal']['n'] for s,v in d.items()} for k,d in out.items()},flush=True)


def science_rows(candidate_counts=(4,), include_preview=True):
    src=SCI/'intake'
    problems=read(src/'problems.json')
    member={}
    for split in ('train','val','test'):
        file=src/f'{split}.zip'
        with ZipFile(file) as z:
            member[split]=(str(file),set(z.namelist()))
    roles=set()
    files=[SCI/'scienceqa_formal.json',SCI/'scienceqa_engineering.json']
    if include_preview:
        files.extend((src/'science_preview/scienceqa_formal.json',src/'science_preview/scienceqa_engineering.json'))
    for old_file in files:
        for row in read(old_file)['rows']:
            roles.add(row['source_image_id'])
            roles.update(s.split(':',1)[1] for s in row['upstream_ids'] if s.startswith('scienceqa:'))
    anchors=[]
    candidates=[]
    counts=Counter()
    for pid,p in problems.items():
        if not p.get('image'):
            continue
        choices=p['choices']
        split=p['split']
        path,files=member[split]
        member_id=f"{split}/{pid}/{p['image']}"
        if member_id not in files:
            counts['missing_official_member']+=1
            continue
        title=p['question'].strip()
        if p.get('hint','').strip():
            title+='\nContext: '+p['hint'].strip()
        item={'source':'scienceqa','image_id':pid,'split':split,'asset':[path,member_id],
              'upstream_ids':[f'scienceqa:{pid}'],'component_upstream_ids':[f'scienceqa:{pid}'],
              'question':title}
        if pid in roles:
            anchors.append(item)
        if (len(choices) not in candidate_counts or len({t.strip().casefold() for t in choices})!=len(choices)
                or not all(t.strip() for t in choices) or any(PIC.search(t.strip()) for t in choices)):
            continue
        gold=int(p['answer'])
        assert title and 0<=gold<len(choices)
        item['choices']=[choices[gold],*(t for i,t in enumerate(choices) if i!=gold)]
        if pid in roles:
            item['vocab_only']=True
        candidates.append(item)
        counts[f'official_{len(choices)}_choices_{split}']+=1
    return candidates,anchors,counts


def thumb(item):
    p,member=item['asset']
    data=media.cached_zip(p).read(member)
    with Image.open(BytesIO(data)) as pic:
        rgb=pic.convert('RGB')
        low=np.asarray(rgb.resize((8,8),Image.Resampling.BILINEAR),dtype=np.uint8).reshape(-1)
        high=np.asarray(rgb.resize((32,32),Image.Resampling.BILINEAR),dtype=np.uint8).reshape(-1)
        return low,high


def science(broad=False):
    from qira_v62_reserve import prior
    aliases,signatures=prior()
    candidate_counts=(3,4,5) if broad else (4,)
    candidates,anchors,counts=science_rows(candidate_counts,include_preview=not broad)
    with ThreadPoolExecutor(max_workers=12) as workers:
        low,high=zip(*workers.map(thumb,candidates+anchors))
    px=np.stack(low)
    fine=np.asarray(high,dtype=np.int16)
    reference=np.load(historical.ROOT/'THUMBNAIL_PREMATCH.npz')['past']
    banks=[reference]
    occupied=reserved_aliases()
    # Compare against earlier allocated components at the registered coarse threshold.
    for source in ORDER:
        rows,pool=packet(source)
        used=[i for i,r in enumerate(rows['rows']) if occupied.intersection(r['upstream_ids'])]
        banks.append(pool[used])
    past=np.concatenate(banks)
    for row in candidates:
        if aliases.intersection(row['upstream_ids']) or historical.signature(row['question'],row['choices']) in signatures:
            row['vocab_only']=True
    a=px[:len(candidates)]
    internal=[]
    for i,group in groupby(historical.exact_pairs(a),key=lambda pair:pair[0]):
        neighbors=np.fromiter((j for _,j in group),dtype=int)
        difference=np.abs(fine[neighbors]-fine[i]).sum(1)
        internal.extend((i,int(j)) for j in neighbors[difference<=3*3072])
    historical_rows={i for i,_ in historical.exact_pairs(a,past)}
    for i,group in groupby(historical.exact_pairs(a,px[len(candidates):]),key=lambda pair:pair[0]):
        neighbors=np.fromiter((j for _,j in group),dtype=int)+len(candidates)
        if (np.abs(fine[neighbors]-fine[i]).sum(1)<=3*3072).any():
            historical_rows.add(i)
    groups,details=historical.cluster(candidates,a,past,[],cached={'prefix':len(candidates),
                                      'internal':internal,'old_rows':sorted(historical_rows)})
    rng=random.Random(SEED+42)
    sample=list(groups.values())
    rng.shuffle(sample)
    held,train=[],[]
    for group in sample:
        eligible=[r for r in group if r['split'] in ('val','test')]
        component=sorted({i for r in group for i in r['upstream_ids']})
        role=held if eligible else train
        selected=rng.choice(eligible or group)
        role.append(selected|{'component_upstream_ids':component})
    receipt={'counts':dict(counts),'cluster':details,'historical_pixel_records':len(past),
             'official_author_archive':str(SCI/'intake'),'held_after_dedup':len(held),
             'train_after_dedup':len(train),'natural_candidate_counts':candidate_counts,
             'historical_same_source_member_count':len(anchors),
             'within_science_rule':'8x8 candidate screening with 32x32 RGB mean-absolute pixel difference <=3 corroboration',
             'cross_source_rule':'v6.2 coarse screening against allocated components and historical anchors'}
    if broad:
        shape={split:Counter(len(r['choices']) for r in group) for split,group in [('held',held),('train',train)]}
        freeze(ROOT/'V66_SCIENCE_BROAD_AUDIT.json',receipt|{'counts_by_candidates_after_dedup':shape,
            'status':'ROLE_CAPACITY_AUDIT','science_preview_allowance':'only completed v5.3 engineering and formal components excluded by id'})
        print('SCIENCE_BROAD',receipt,shape,flush=True)
        return
    if len(train)<96:
        freeze(ROOT/'V66_SCIENCE_ROLES.json',receipt|{'status':'HOLD_SOURCE_CAPACITY'})
        print('SCIENCE_HOLD',receipt,flush=True)
        return
    control_pool=[describe(r,'scienceqa') for r in train[-32:]]
    state={'controls':controls('scienceqa','e1',rng,control_pool)}
    sizes={'engineering':train[:32],'pilot':train[32:-32][:128],'formal':held[:512]}
    for j,(role,items) in enumerate(sizes.items()):
        tag=f'e1_scienceqa_{role}'
        rows,origins,keys=[],{},{}
        seed=draw(66,j)
        for i,item in enumerate(items):
            ident=f'{tag}_{i:05}'
            row,key,_=arrange(item,ident,'common',role,seed)
            rows.append(set_path(row,ident))
            origins[ident]=describe(item,'scienceqa')
            keys[ident]=key
        store(tag,rows,origins,keys)
        state[role]={'panel':tag,'n':len(rows),'ids':list(origins),
                     'split_counts':dict(Counter(r['split'] for r in items))}
    freeze(ROOT/'V66_SCIENCE_ROLES.json',receipt|{'status':'ROLES_FROZEN','roles':state})
    print('SCIENCE',receipt,{r:v['n'] for r,v in state.items() if r!='controls'},flush=True)


def materialize(name,limit=None):
    origins=read(ROOT/'media'/f'{name}.json')
    rows=read(ROOT/'rosters'/f'{name}.json')['rows']
    if limit:
        rows=rows[:limit]
    if not rows:
        return
    source=next(iter(origins.values()))['source']
    media.ROOT=ROOT
    locate=None
    # Existing rosters use their historical media path. New controls live here.
    pending=[r for r in rows if not Path(r['image']).is_file()]
    if pending and source!='scienceqa':
        locate=media.loader({r['sample_id']:origins[r['sample_id']] for r in pending})
    def one(r):
        ident=r['sample_id']
        x=origins[ident]
        out=Path(r['image'])
        out.parent.mkdir(parents=True,exist_ok=True)
        if out.is_file():
            with Image.open(out) as img:
                img.load()
            return 'retained'
        if source=='scienceqa':
            data=media.cached_zip(x['asset'][0]).read(x['asset'][1])
            with Image.open(BytesIO(data)) as img:
                img.load()
            part=out.with_suffix('.partial')
            part.write_bytes(data)
            part.replace(out)
            return 'official_author_zip'
        if 'qual' in name:
            alias='_64qual_'+ident
            route=locate((alias,x))
            (ROOT/'images'/f'{alias}.jpg').replace(out)
            return route
        route=locate((ident,x))
        assert out.is_file(),out
        return route
    with ThreadPoolExecutor(max_workers=16) as workers:
        counts=Counter(workers.map(one,rows))
    freeze(ROOT/'media'/f'{name}_QA_{len(rows)}.json',{'count':len(rows),'routes':dict(counts)})
    print('MEDIA',name,dict(counts),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=('legacy','science','science-broad','media'))
    parser.add_argument('name',nargs='?')
    parser.add_argument('limit',nargs='?',type=int)
    cfg=parser.parse_args()
    if cfg.action=='media':
        materialize(cfg.name,cfg.limit)
    else:
        {'legacy':legacy,'science':science,'science-broad':lambda:science(True)}[cfg.action]()
