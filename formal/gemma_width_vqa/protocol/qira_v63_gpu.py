"""Score registered coordinates using the v6.2 native reader and CPU prefetch."""
import argparse
from collections import Counter
import os
from pathlib import Path
from statistics import median
from time import perf_counter, sleep

import torch

from qira_v62_interface_gate import scored_cell, stage_reader
from qira_v63_roles import LETTERS, OLD, ROOT, SOURCES, read, save, verify_control


CORE = ('BF16', 'RTN4', 'RTN8')


def wait_file(path, seconds=300):
    until = perf_counter() + seconds
    while not path.is_file():
        if perf_counter() > until:
            raise FileNotFoundError(path)
        sleep(2)
    return read(path)


def roster(name):
    root = ROOT if '_qual' in name or name.endswith('_extra') else OLD
    return read(root/'rosters'/f'{name}.json')['rows']


def coordinate(row):
    return row['sample_id'], row['view']


def score_grid(engine, model, arm, stage, name, rows, role, verify=False):
    tier = 'common' if '_common_' in name else 'layout'
    dest = ROOT/'scores'/stage/model/arm/f'{name}.json'
    if not dest.is_file():
        start = perf_counter()
        output, pipeline = scored_cell(engine, rows, tier, role, arm, verify)
        save(dest, {'rows': output, 'wall_seconds': perf_counter()-start, 'pipeline_seconds': pipeline,
                    'median_image_and_score_seconds': median(r['end_to_end_seconds'] for r in output)})
    scores = read(dest)['rows']
    expected = [(row['sample_id'], view) for row in rows for view in row['views'] if (view == 'R') == (tier == 'common')]
    assert list(map(coordinate, scores)) == expected and len(expected) == len(set(expected))
    expected_layers = 0 if arm == 'BF16' else len(engine.runtime)
    for row in scores:
        mapping = row['letter_map']
        assert set(mapping) == set(LETTERS) and set(mapping.values()) == set(range(4))
        assert all(row['semantic_logits'][mapping[letter]] == x for letter, x in zip(LETTERS, row['printed_logits']))
        assert len(set(row['tokens'])) == 4 and row['quantized_layers_called'] == expected_layers
    print('V63_SEALED', stage, model, arm, name, len(scores), flush=True)
    return scores


def score_control(scores, keys):
    out = {}
    for row in scores:
        view = row['view']
        state = out.setdefault(view, {'correct': 0, 'n': 0, 'ties': 0, 'target_letter': Counter(),
                                     'target_word': Counter(), 'error_destination': Counter()})
        label = keys[row['sample_id']][view]
        letter, word = label['letter'], label['word']
        top = row['top_semantic']
        match = len(top) == 1 and row['letter_map'][letter] == top[0]
        state['n'] += 1
        state['correct'] += match
        state['ties'] += len(top) > 1
        state['target_letter'][letter+'/'+('hit' if match else 'miss')] += 1
        state['target_word'][word+'/'+('hit' if match else 'miss')] += 1
        if not match:
            reverse = {i: a for a, i in row['letter_map'].items()}
            state['error_destination'][letter+'→'+''.join(sorted(reverse[i] for i in top))] += 1
    assert all(v['n'] == 16 for v in out.values())
    return out


def old_qa(engine, model, arm):
    checks = {}
    for source in SOURCES if model == 'qwen8' else ('textvqa',):
        name = f'{source}_common_engineering'
        rows = roster(name)
        root = OLD/'interface'/model/arm
        if model == 'phi' and arm != 'BF16':
            lookup = f'{source}_common_lookup'
            scores = score_grid(engine, model, arm, 'qualification', lookup, roster(lookup), 'lookup', verify=True)
            keys = read(OLD/'private'/f'{lookup}_keys.json')
            hits = sum(row['top_semantic'] == [keys[row['sample_id']]['gold']] for row in scores)
            natural = score_grid(engine, model, arm, 'qualification', name, rows, 'engineering')
            checks[source] = {'old_control_hits': hits, 'old_natural': len(natural),
                              'old_repeat_added': sum(row['scored_repeats']-1 for row in natural), 'ok': hits >= 15}
        else:
            scores = score_grid(engine, model, arm, 'qualification', name, rows[:4], 'replay', verify=True)
            prior = {coordinate(row): row for row in read(root/f'{name}_blind.json')}
            matches = sum(all(row[field] == prior[coordinate(row)][field] for field in
                          ('semantic_logits', 'printed_logits', 'tokens', 'letter_map')) for row in scores)
            checks[source] = {'exact_replays': matches, 'ok': matches == 4}
    return checks


def qualification(engine, revision, layers, model, arm):
    old = old_qa(engine, model, arm)
    new = {}
    for source in ('textvqa', *[s for s in SOURCES if s != 'textvqa']) if model == 'qwen8' else ('textvqa',):
        new[source] = {}
        for block in (1, 2):
            name = f'{source}_common_qual{block}'
            rows = roster(name)
            wait_file(ROOT/'media'/f'{name}_QA.json')
            scores = score_grid(engine, model, arm, 'qualification', name, rows, 'lookup')
            new[source][str(block)] = score_control(scores, verify_control(rows))
    passed = {source: old[source]['ok'] and all(block['R']['correct'] >= 15 for block in new[source].values())
              for source in new}
    shape_path = Path(f'formal/rank_v6/kernel/{model}_{arm}_micro.json')
    native = None
    if arm != 'BF16':
        native = read(shape_path)
        assert native['status'] == 'PASS' and native['revision'] == revision and native['target_layers'] == len(layers)
        assert native['path'] == engine.qual_path
    receipt = {'status': 'QUALIFIED' if all(passed.values()) else 'HOLD_QUALIFICATION', 'revision': revision,
               'model': model, 'arm': arm, 'template': 'v6.2 original direct', 'source_pass': passed,
               'old': old, 'new': new, 'layer_receipt': layers, 'native_shape_probe': native,
               'gpu_peak_bytes': torch.cuda.max_memory_allocated()}
    save(ROOT/'qualification'/model/f'{arm}.json', receipt)
    print('V63_QUALIFICATION', model, arm, passed, flush=True)


def eligible(model, source):
    states = [ROOT/'qualification'/model/f'{arm}.json' for arm in CORE]
    return all(path.is_file() and read(path)['source_pass'].get(source, False) for path in states)


def evaluate(engine, model, arm, stage):
    if stage == 'pilot':
        h2 = all(eligible(m, 'textvqa') for m in ('qwen8', 'phi'))
        r1 = all(eligible('qwen8', source) for source in SOURCES)
        selected = SOURCES if r1 and model == 'qwen8' else (('textvqa',) if h2 else ())
        names = [f'{s}_common_pilot' for s in selected]
    elif stage == 'extra':
        assert read(ROOT/'H2_SPARSE_TRIGGER.json')['status'] == 'USE_EXTRA_PILOT'
        names = ['textvqa_common_pilot_extra'] if eligible(model, 'textvqa') else []
    else:
        release = read(ROOT/'FORMAL_LOCK.json')
        assert release['status'] == 'RELEASED_FOR_SCORING' and not (ROOT/'KEY_RELEASE.json').exists()
        names = [name for name, models in release['roster_models'].items() if model in models]
    pending = []
    for name in names:
        rows = roster(name)
        if stage == 'formal':
            expected = release['selected_ids'][name][model]
            allowed = set(expected)
            rows = [row for row in rows if row['sample_id'] in allowed]
            assert [row['sample_id'] for row in rows] == expected
        else:
            wait_file(ROOT/'media'/f'{name}_QA.json', seconds=600)
        # Sharded writes preserve validated work and support length-limited resume.
        for left in range(0, len(rows), 32):
            pending.append((stage, f'{name}_{left:05}', rows[left:left+32]))
    if stage == 'formal':
        for name in names:
            fit = name.replace('_formal_reserve', '_fit')
            if not (ROOT/'media'/f'{fit}.json').is_file():
                continue
            rows = roster(fit)
            assert len(rows) == 256
            for left in range(0, len(rows), 32):
                pending.append(('fit', f'{fit}_{left:05}', rows[left:left+32]))
    last_progress = perf_counter()
    while pending:
        idx = next((i for i, (_, _, batch) in enumerate(pending) if all(Path(r['image']).is_file() for r in batch)), None)
        if idx is None:
            if perf_counter()-last_progress > 900:
                raise RuntimeError(f'Media staging timeout at {pending[0][0]}')
            sleep(2)
            continue
        cohort, name, batch = pending.pop(idx)
        score_grid(engine, model, arm, cohort, name, batch, 'score')
        last_progress = perf_counter()


@torch.inference_mode()
def main(model, arm, stage):
    assert read(ROOT/'ROLE_LOCK.json')['status'] == 'ROLE_LOCKED'
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()
    engine, revision, layers = stage_reader(model, arm, False)
    if stage == 'qualification':
        qualification(engine, revision, layers, model, arm)
    else:
        expected = read(ROOT/'qualification'/model/f'{arm}.json')
        assert revision == expected['revision'] and layers == expected['layer_receipt']
        cache = None
        if model == 'phi' and stage == 'formal' and os.environ.get('QIRA_V63_PHI_VISION_CACHE') == '1':
            from qira_v63_phi_cache import ImageEmbeddingCache
            if any('phi' in models for models in read(ROOT/'FORMAL_LOCK.json')['roster_models'].values()):
                try:
                    cache = ImageEmbeddingCache(engine)
                    cache.verify(arm)
                except (AssertionError, OSError, TypeError, ValueError, AttributeError, RuntimeError) as err:
                    if cache is not None:
                        cache.enabled = False
                    save(ROOT/'cache_qa'/f'{arm}.json', {'status': 'HOLD_CACHE_USE_ORIGINAL', 'arm': arm,
                                                         'error': f'{type(err).__name__}: {err}'})
                    torch.cuda.empty_cache()
        evaluate(engine, model, arm, stage)
        if cache is not None:
            cache.finish(arm)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('model', choices=('qwen8', 'phi'))
    p.add_argument('arm', choices=CORE)
    p.add_argument('stage', choices=('qualification', 'pilot', 'extra', 'formal'))
    a = p.parse_args()
    main(a.model, a.arm, a.stage)
