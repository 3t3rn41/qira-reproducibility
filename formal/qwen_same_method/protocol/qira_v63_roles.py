"""Freeze new control roles without reading any answer files or model scores."""
from collections import Counter
from itertools import product
from pathlib import Path
import random
import re

from qira_v3_layouts import crossed
from qira_v6_assets import read, save


OLD = Path('formal/rank_v62')
ROOT = Path('formal/rank_v63')
SOURCES = ('vqa_v2', 'vizwiz', 'textvqa', 'ai2d', 'chartqa')
WORDS = ('copper', 'silver', 'iron', 'gold')
LETTERS = 'ABCD'
SEED = 2026112163
COMMON = {'R': [[letter, i] for i, letter in enumerate(LETTERS)]}


def identity(group):
    return set(group['component_upstream_ids'])


def describe(row, source):
    return {k: row[k] for k in ('split', 'image_id', 'asset', 'upstream_ids', 'component_upstream_ids')} | {'source': source}


def freeze(path, payload):
    if path.exists():
        assert read(path) == payload, path
    else:
        save(path, payload)


def control(sample, target, options, views):
    word = options[target]
    return {'sample_id': sample, 'image_group_id': sample, 'image': str(ROOT/'images'/f'{sample}.jpg'),
            'question': f"Read the answer choices and return the uppercase letter labeling the exact word '{word}'.",
            'options': list(options), 'views': views}


def verify_control(rows):
    labels = {}
    for view in rows[0]['views']:
        letters, lines, combinations = Counter(), Counter(), Counter()
        for row in rows:
            word = re.fullmatch(r"Read the answer choices and return the uppercase letter labeling the exact word '(\w+)'\.", row['question'])[1]
            rendered = '\n'.join(f'{letter}. {row["options"][option]}' for letter, option in row['views'][view])
            matches = [(i, text[0]) for i, text in enumerate(rendered.splitlines()) if text[3:] == word]
            [(line, letter)] = matches
            letters[letter] += 1
            lines[line] += 1
            combinations[word, letter] += 1
            labels.setdefault(row['sample_id'], {})[view] = {'letter': letter, 'line': line + 1, 'word': word}
        assert letters == dict.fromkeys(LETTERS, 4) and lines == dict.fromkeys(range(4), 4)
        if view == 'R':
            assert combinations == dict.fromkeys(product(WORDS, LETTERS), 1)
    moving = sum(len({x['line'] for x in label.values()}) > 1 for label in labels.values())
    assert moving == (0 if 'R' in rows[0]['views'] else 8)
    return labels


def block(source, protocol, number, rng):
    prefix = f'{source}_{protocol}_qual{number}'
    rows = []
    if protocol == 'common':
        assignments = list(product(range(4), WORDS))
        rng.shuffle(assignments)
        for index, (target, word) in enumerate(assignments):
            alternatives = [x for x in WORDS if x != word]
            rng.shuffle(alternatives)
            alternatives.insert(target, word)
            rows.append(control(f'{prefix}_{index:05}', target, alternatives, COMMON))
    else:
        crossing = rng.sample(list(product('ABC', range(3))), 4)
        for k, r in crossing:
            focus, opponent, *rest = rng.sample(range(4), 4)
            views = crossed(focus, opponent, k, r, dict(zip(sorted(set(range(3))-{r}),
                            zip(rng.sample(sorted(set('ABC')-{k}), 2), rest))))
            options = rng.sample(list(WORDS), 4)
            for target in rng.sample(range(4), 4):
                rows.append(control(f'{prefix}_{len(rows):05}', target, options, views))
    return prefix, rows


def freeze_roles():
    occupied = set()
    for path in sorted((OLD/'provenance').glob('*.json')):
        for row in read(path).values():
            aliases = identity(row)
            assert aliases and occupied.isdisjoint(aliases), path
            occupied.update(aliases)
    assert len(occupied) == read(OLD/'V62_ROLE_LOCK.json')['unique_component_aliases_in_assignment']
    base_aliases = len(occupied)
    request, reservations, pools = {}, {}, {}
    for i, source in enumerate((*SOURCES, 'visual4')):
        rng = random.Random(SEED + 100*i)
        groups = read(OLD/'joined'/f'{source}.json')
        unassigned = [g for g in groups if not g['official_holdout'] and occupied.isdisjoint(identity(g))
                      and all(row['split'] == 'train' for row in g['rows'])]
        rng.shuffle(unassigned)
        initial = len(unassigned)
        protocols = [x for x in ('common', 'layout') if (x == 'common' and source != 'visual4')
                     or (x == 'layout' and source in ('vqa_v2', 'visual4'))]
        for protocol in protocols:
            for number in (1, 2):
                prefix, rows = block(source, protocol, number, rng)
                verify_control(rows)
                for row in rows:
                    group = unassigned.pop()
                    aliases = identity(group)
                    assert aliases and occupied.isdisjoint(aliases)
                    occupied.update(aliases)
                    origin = rng.choice(group['rows']) | {'component_upstream_ids': sorted(aliases)}
                    request[row['sample_id']] = describe(origin, source)
                freeze(ROOT/'rosters'/f'{prefix}.json', {'rows': rows})
                reservations[prefix] = [row['sample_id'] for row in rows]
        if source == 'textvqa':
            from qira_v62_roles import arrange
            import numpy as np

            draw = np.random.default_rng(np.random.SeedSequence([SEED, 128]))
            extra_rows, extra_keys = [], {}
            for j in range(128):
                group = unassigned.pop()
                aliases = identity(group)
                assert aliases and occupied.isdisjoint(aliases)
                occupied.update(aliases)
                sample = f'textvqa_common_pilot_extra_{j:05}'
                origin = rng.choice(group['rows']) | {'component_upstream_ids': sorted(aliases)}
                row, key, _ = arrange(origin, sample, 'common', 'pilot', draw)
                assert len(key['votes']) == 5
                row['image'] = str(ROOT/'images'/f'{sample}.jpg')
                extra_rows.append(row)
                extra_keys[sample] = key
                request[sample] = describe(origin, source)
            freeze(ROOT/'rosters/textvqa_common_pilot_extra.json', {'rows': extra_rows})
            freeze(ROOT/'custody/textvqa_common_pilot_extra_keys.json', extra_keys)
            (ROOT/'custody').chmod(0o700)
            reservations['textvqa_common_pilot_extra'] = [r['sample_id'] for r in extra_rows]
        pools[source] = {'unassigned_before': initial, 'remaining_after': len(unassigned)}
    for source in SOURCES:
        for role in ('common_pilot', 'common_fit', 'common_formal_reserve'):
            name = f'{source}_{role}'
            provenance = read(OLD/'provenance'/f'{name}.json')
            freeze(ROOT/'media'/f'{name}.json', {k: describe(r, source) for k, r in provenance.items()})
            rosters = read(OLD/'rosters'/f'{name}.json')['rows']
            assert [r['sample_id'] for r in rosters] == list(provenance)
            if source == 'textvqa' and role == 'common_formal_reserve':
                assert {x['split'] for x in provenance.values()} == {'val'}
    freeze(ROOT/'media/new_qualification.json', {k: v for k, v in request.items() if '_qual' in k})
    freeze(ROOT/'media/textvqa_common_pilot_extra.json', {k: v for k, v in request.items() if '_extra_' in k})
    freeze(ROOT/'ROLE_LOCK.json', {'status': 'ROLE_LOCKED', 'seed': SEED, 'historical_allocated_aliases': base_aliases,
                                  'new_disjoint_aliases': len(occupied)-base_aliases, 'pools': pools,
                                  'new_roles': reservations, 'formal_images_selected': None,
                                  'shared_textvqa_pilot': 'Qwen predictions reusable after seal; R1 design sees centered values only',
                                  'formal_keys_opened': False})
    print('V63_ROLE_LOCK', {name: len(rows) for name, rows in reservations.items()}, pools, flush=True)


if __name__ == '__main__':
    freeze_roles()
