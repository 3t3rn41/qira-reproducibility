"""Register disjoint v6.4 controls and prefixes of the inherited blind reserves."""
from collections import Counter
from pathlib import Path
import random

from qira_v63_roles import OLD, block, describe, freeze, identity, read, verify_control


ROOT = Path('formal/rank_v64')
V63 = Path('formal/rank_v63')
SOURCES = ('vqa_v2', 'vizwiz', 'textvqa', 'chartqa')
ROUTES = {'gemma4b': ('vqa_v2', 'textvqa', 'chartqa'), 'phi': ('vqa_v2', 'vizwiz', 'textvqa')}
ARMS = ('BF16', 'RTN4', 'RTN8')
METHODS = ('GPTQ4', 'AWQ4')
GRID = (256, 384, 512)
LAYOUT_GRID = (256, 512, 768, 1024)
SEED = 2026112164


def count_for(source, n):
    return min(n, 256 if source == 'chartqa' else 512)


def get_roster(name):
    return read((ROOT if '_64qual' in name else OLD)/'rosters'/f'{name}.json')['rows']


def allowed_source(row):
    return row['split'] in ('test', 'val')


def prepare():
    prior = read(V63/'FORMAL_LOCK.json')['selected_ids']
    known = set()
    for path in sorted((OLD/'provenance').glob('*.json')):
        for row in read(path).values():
            aliases = identity(row)
            assert aliases and known.isdisjoint(aliases)
            known.update(aliases)
    assert len(known) == 21495
    for name in ('new_qualification', 'textvqa_common_pilot_extra'):
        for row in read(V63/'media'/f'{name}.json').values():
            aliases = identity(row)
            assert aliases and known.isdisjoint(aliases)
            known.update(aliases)
    inherited = len(known)
    control_names, request = {}, {}
    for i, source in enumerate(SOURCES):
        rng = random.Random(SEED+i)
        pool = [g for g in read(OLD/'joined'/f'{source}.json') if not g['official_holdout']
                and known.isdisjoint(identity(g)) and all(x['split'] == 'train' for x in g['rows'])]
        rng.shuffle(pool)
        control_names[source] = []
        for n in (1, 2):
            _, rows = block(source, 'common', n, rng)
            name = f'{source}_common_64qual{n}'
            for j, row in enumerate(rows):
                ident = f'{name}_{j:05}'
                row.update(sample_id=ident, image_group_id=ident, image=str(ROOT/'images'/f'{ident}.jpg'))
                group = pool.pop()
                aliases = identity(group)
                assert aliases and known.isdisjoint(aliases)
                known.update(aliases)
                origin = rng.choice(group['rows']) | {'component_upstream_ids': sorted(aliases)}
                request[ident] = describe(origin, source)
            verify_control(rows)
            freeze(ROOT/'rosters'/f'{name}.json', {'rows': rows})
            freeze(ROOT/'media'/f'{name}.json', {r['sample_id']: request[r['sample_id']] for r in rows})
            control_names[source].append(name)
    panels, occupied = {}, set()
    for source in (*SOURCES, 'vqa_v2_layout'):
        name = f'{source}_formal_reserve' if source.endswith('_layout') else f'{source}_common_formal_reserve'
        old_ids = set().union(*(set(v) for v in prior.get(name, {}).values()))
        origin = read(OLD/'provenance'/f'{name}.json')
        ids = [r['sample_id'] for r in get_roster(name)]
        assert ids == list(origin) and old_ids <= origin.keys()
        allowed = [i for i in ids if i not in old_ids and allowed_source(origin[i])]
        limit = 1024 if source.endswith('_layout') else count_for(source, 512)
        assert len(allowed) >= limit
        chosen = allowed[:limit]
        for ident in chosen:
            aliases = identity(origin[ident])
            assert aliases and occupied.isdisjoint(aliases)
            occupied.update(aliases)
        actual_source = source.removesuffix('_layout')
        freeze(ROOT/'media'/f'{name}.json', {i: describe(origin[i], actual_source) for i in chosen})
        panels[source] = {'roster': name, 'ids': chosen, 'available_official': len(allowed),
                          'excluded_revealed': len(old_ids), 'origins': Counter(origin[i]['split'] for i in chosen)}
    for role in ('pilot', 'fit'):
        name = f'vqa_v2_layout_{role}'
        origin = read(OLD/'provenance'/f'{name}.json')
        assert list(origin) == [r['sample_id'] for r in get_roster(name)]
        freeze(ROOT/'media'/f'{name}.json', {i: describe(row, 'vqa_v2') for i, row in origin.items()})
    out = {'status': 'BLIND_ROSTERS_LOCKED', 'selection_seed': SEED, 'prior_allocated_aliases': inherited,
           'additional_control_aliases': len(known)-inherited, 'fresh_controls': control_names, 'panels': panels,
           'routes': {m: list(s) for m, s in ROUTES.items()}, 'formal_keys_read': 0, 'practical_limits':
           {'family': .02, 'method': .01, 'total': .02, 'structure': .002, 'layout': .03, 'human_point': .005},
           'bootstrap_repetitions': 10000, 'main_alpha': .0125, 'route_alpha': .00625}
    freeze(ROOT/'ROLE_LOCK.json', out)
    print('V64_ROLE_FREEZE', {s: (len(x['ids']),x['available_official'],x['excluded_revealed']) for s,x in panels.items()}, flush=True)


if __name__ == '__main__':
    prepare()
