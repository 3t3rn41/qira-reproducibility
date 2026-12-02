"""Freeze fresh engineering controls and audit untouched v6.2 reserve capacity."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import random

import qira_v64_media as media
from qira_v63_roles import OLD, block, describe, freeze, identity, read, verify_control

ROOT = Path('formal/rank_v65')
PREV = Path('formal/rank_v64')
V63 = Path('formal/rank_v63')
SOURCES = ('vqa_v2', 'vizwiz', 'textvqa', 'chartqa')
ROUTES = {'gemma4b': ('vqa_v2', 'textvqa', 'chartqa'), 'phi': SOURCES[:3]}
SEED = 2026112165


def register():
    occupied = set()
    for path in sorted((OLD/'provenance').glob('*.json')):
        for row in read(path).values():
            aliases = identity(row)
            assert aliases and occupied.isdisjoint(aliases), path
            occupied.update(aliases)
    historical_controls = [V63/'media/new_qualification.json', V63/'media/textvqa_common_pilot_extra.json']
    historical_controls.extend(sorted((PREV/'media').glob('*_64qual[12].json')))
    for path in historical_controls:
        for row in read(path).values():
            aliases = identity(row)
            assert aliases and occupied.isdisjoint(aliases), path
            occupied.update(aliases)
    candidates, controls, chart = {}, {}, {}
    lock63 = read(V63/'FORMAL_LOCK.json')['selected_ids']
    lock64 = read(PREV/'FORMAL_LOCK.json')['predictions']
    for i, source in enumerate(SOURCES):
        pool = [g for g in read(OLD/'joined'/f'{source}.json') if not g['official_holdout']
                and all(r['split']=='train' for r in g['rows']) and occupied.isdisjoint(identity(g))]
        rng = random.Random(SEED+i)
        rng.shuffle(pool)
        controls[source] = []
        for j in (1, 2):
            name = f'{source}_common_65qual{j}'
            _, rows = block(source, 'common', j, rng)
            origins = {}
            for k, row in enumerate(rows):
                ident = f'{name}_{k:05}'
                row.update(sample_id=ident, image_group_id=ident, image=str(ROOT/'images'/f'{ident}.jpg'))
                group = pool.pop()
                aliases = identity(group)
                assert aliases and occupied.isdisjoint(aliases)
                occupied.update(aliases)
                origins[ident] = describe(rng.choice(group['rows']) | {'component_upstream_ids': sorted(aliases)}, source)
            verify_control(rows)
            freeze(ROOT/'rosters'/f'{name}.json', {'rows': rows})
            freeze(ROOT/'media'/f'{name}.json', origins)
            controls[source].append(name)
            if source == 'chartqa':
                chart.update(origins)
        panel = f'{source}_common_formal_reserve'
        provenance = read(OLD/'provenance'/f'{panel}.json')
        earlier = {s for values in lock63.get(panel, {}).values() for s in values}
        later = {s for arms in lock64.get(panel, {}).values() for values in arms.values() for s in values}
        scored = set()
        for previous in (V63, PREV):
            for path in (previous/'scores/formal').rglob(f'{panel}*.json'):
                packet = read(path)
                if isinstance(packet, dict) and 'rows' in packet:
                    scored.update(r['sample_id'] for r in packet['rows'])
        exposed = earlier | later | scored
        assert exposed <= provenance.keys()
        holdout = [k for k,row in provenance.items() if row['split'] in ('val','test')]
        eligible = [k for k in holdout if k not in exposed]
        candidates[source] = {'panel': panel, 'official_reserve': len(holdout), 'v63_locked': len(earlier),
                              'v64_locked': len(later), 'ever_scored': len(scored),
                              'remaining': len(eligible), 'eligible_ids': eligible}
    freeze(ROOT/'V65_ROLE_AUDIT.json', {'controls':controls,'sources':candidates,'seed':SEED,
                                         'formal_keys_read':0})
    freeze(ROOT/'media/chart_controls.json',chart)
    print({s:{k:v for k,v in x.items() if k!='eligible_ids'} for s,x in candidates.items()},flush=True)


def original(item):
    ident, origin = item
    dest = ROOT/'images'/f'{ident}.jpg'
    if origin['source']=='chartqa':
        data = media.cached_zip(str(ROOT/'media/chart_controls.zip')).read(f'{ident}.jpg')
        if not dest.exists():
            with media.Image.open(media.BytesIO(data)) as img:
                img.load()
            temp = dest.with_suffix('.pending')
            temp.write_bytes(data)
            temp.replace(dest)
        return 'publisher_ChartQA_relay'
    # The v6.4 loader uses OLD for IDs other than its controls. Override the
    # destination in this process only so new control inputs stay in v6.5.
    return ident


def materialize(source):
    entries = {}
    for j in (1,2):
        entries.update(read(ROOT/'media'/f'{source}_common_65qual{j}.json'))
    (ROOT/'images').mkdir(parents=True,exist_ok=True)
    if source=='chartqa':
        worker = original
    else:
        lookup = {k.replace('_65qual','_64qual'):v for k,v in entries.items()}
        media.ROOT = ROOT
        stage = media.loader(lookup)

        def worker(item):
            key, row = item
            alias = key.replace('_65qual','_64qual')
            dest = ROOT/'images'/f'{key}.jpg'
            if dest.exists():
                with media.Image.open(dest) as img:
                    img.load()
                return 'retained_readable_original'
            route = stage((alias,row))
            (ROOT/'images'/f'{alias}.jpg').replace(dest)
            return route

    with ThreadPoolExecutor(max_workers=12) as pool:
        count = Counter(pool.map(worker,entries.items()))
    assert sum(count.values())==32
    freeze(ROOT/'media'/f'{source}_QA.json', {'count':32, 'routes':dict(count)})
    print(source, count, flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('task', choices=('register',*SOURCES))
    args=parser.parse_args()
    register() if args.task=='register' else materialize(args.task)
