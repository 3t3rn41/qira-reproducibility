"""Select the validated score path and calculate the frozen paired endpoints."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np

ROOT = Path('formal/qwen_same_method')
V64 = Path('formal/rank_v64')
METHODS = ('GPTQ', 'AWQ')
ARMS = ('BF16', 'GPTQ4', 'GPTQ8', 'AWQ4', 'AWQ8')
PAIRS = list(combinations(range(4), 2))


def read(path):
    return json.loads(path.read_bytes())


def write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.part')
    tmp.write_text(json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    tmp.replace(path)


def collect(base, stage, arm, panel, roster):
    result = []
    for offset in range(0, len(roster), 32):
        packet = read(base / 'scores' / stage / 'qwen8' / arm / f'{panel}_{offset:05}.json')
        result.extend(packet['rows'])
    assert len(result) == len(roster)
    for score, row in zip(result, roster):
        assert score['sample_id'] == row['sample_id'] and score['view'] == 'R'
        assert score['letter_map'] == dict(row['views']['R']) and len(set(score['tokens'])) == 4
        semantic, printed = score['semantic_logits'], score['printed_logits']
        assert len(semantic) == len(printed) == 4 and np.isfinite(semantic).all()
        assert [semantic[score['letter_map'][key]] for key in 'ABCD'] == printed
        assert score['top_semantic'] == [i for i, x in enumerate(semantic) if x == max(semantic)]
        assert score['quantized_layers_called'] == (0 if arm == 'BF16' else 252)
    return np.asarray([score['semantic_logits'] for score in result]), result


def verify_engineering():
    lock = read(ROOT / 'LOCK.json')
    archival_exact, archival_rows = {}, {}
    for arm in ('BF16', 'GPTQ4', 'AWQ4'):
        receipt = read(ROOT / 'packed' / 'receipts' / f'engineering_{arm}.json')
        archival_exact[arm] = sum(s['exact'] for s in receipt['sources'].values())
        archival_rows[arm] = sum(s['archival_rows'] for s in receipt['sources'].values())
    assert archival_exact['BF16'] == archival_rows['BF16'], archival_exact
    assert archival_rows['GPTQ4'] == archival_rows['AWQ4'] == 128
    parity = {}
    for method in METHODS:
        arm = method + '8'
        q = read(ROOT / 'quantization' / f'{arm}.json')
        assert q['status'] == 'PASS' and q['revision'] == lock['revision'] and len(q['layers']) == 252
        assert q['calibration_ids'] == [r['sample_id'] for r in lock['calibration']]
        for details in q['shapes'].values():
            assert details['exact_zero_input_bias'] and max(details['relative_error'].values()) <= .02
        parity[arm] = {}
        for source, spec in lock['sources'].items():
            panel = f'{source}_common_engineering'
            x, a = collect(ROOT / 'packed', 'engineering', arm, panel, spec['engineering'])
            y, b = collect(ROOT / 'dense', 'engineering', arm, panel, spec['engineering'])
            ref, _ = collect(ROOT / 'packed', 'engineering', 'BF16', panel, spec['engineering'])
            assert all(p['tokens'] == d['tokens'] for p, d in zip(a, b))
            first = sum(p['top_semantic'] == d['top_semantic'] for p, d in zip(a, b))
            xp, yp, bp = (np.stack([s[:, i] - s[:, j] for i, j in PAIRS], axis=1) for s in (x, y, ref))
            pairs = np.sign(xp) == np.sign(yp)
            parity[arm][source] = {'images': len(x), 'exact_logits': int((x == y).all(axis=1).sum()),
                                   'top_sets_agree': first, 'all_pair_signs_agree': int(pairs.all(axis=1).sum()),
                                   'all_strict_flips_agree': int(((xp * bp < 0) == (yp * bp < 0)).all(axis=1).sum()),
                                   'all_ties_agree': int(((xp == 0) == (yp == 0)).all(axis=1).sum()),
                                   'max_absolute_logit_delta': float(np.abs(x - y).max())}
    packed = archival_exact == archival_rows and all(
        stats['images'] == stats['top_sets_agree'] == stats['all_pair_signs_agree']
        for method in parity.values() for stats in method.values())
    path = 'packed' if packed else 'dense'
    if path == 'dense':
        for arm in ('GPTQ4', 'AWQ4'):
            for source, spec in lock['sources'].items():
                collect(ROOT / path, 'engineering', arm, f'{source}_common_engineering', spec['engineering'])
    target_arms = ['GPTQ8', 'AWQ8'] if packed else list(ARMS[1:])
    route = {'path': path, 'target_arms': target_arms, 'planned_target_forwards': 1024 * len(target_arms),
             'archival_exact_rows': archival_exact, 'archival_rows': archival_rows, 'packed_vs_same_code_dense': parity}
    receipts = [read(ROOT / path / 'receipts' / f'engineering_{arm}.json') for arm in target_arms]
    predicted = {}
    for receipt in receipts:
        arm = receipt['arm']
        cells = [read(ROOT / path / 'scores' / 'engineering' / 'qwen8' / arm /
                      f'{s}_common_engineering_00000.json')['seconds'] for s in lock['sources']]
        streaming = sum(cells)
        predicted[arm] = max(0, receipt['seconds'] - streaming) + streaming * 256 / 33
    route['pilot_budget_seconds'] = sum(predicted.values())
    route['pilot_budget_seconds_by_arm'] = predicted
    return route


def terms(scores, gold, stable_columns, pair_columns):
    tops = scores.argmax(axis=2)
    unique = (scores == scores.max(axis=2, keepdims=True)).sum(axis=2) == 1
    first = tops[:, 0]
    stable = unique[:, stable_columns].all(axis=1) & (tops[:, stable_columns] == first[:, None]).all(axis=1)
    shape = (len(scores), len(pair_columns))
    denominators = np.zeros(len(scores), dtype=np.int64)
    bf_ties = np.zeros_like(denominators)
    flips, ties = np.zeros(shape, dtype=np.int64), np.zeros(shape, dtype=np.int64)
    for a, b in PAIRS:
        relevant = (gold != a) & (gold != b) & (first != a) & (first != b)
        reference = np.sign(scores[:, 0, a] - scores[:, 0, b])
        candidates = np.sign(scores[:, pair_columns, a] - scores[:, pair_columns, b])
        comparable = relevant & (reference != 0)
        denominators += comparable
        bf_ties += relevant & (reference == 0)
        flips += comparable[:, None] & (reference[:, None] == -candidates)
        ties += comparable[:, None] & (candidates == 0)
    valid = stable & (denominators > 0)
    rates = flips / np.maximum(denominators[:, None], 1)
    return rates, valid, {'images': len(scores), 'shared_unique_top': int(stable.sum()),
                         'valid_images': int(valid.sum()), 'comparable_pairs': int(denominators[valid].sum()),
                         'excluded_bf16_ties': int(bf_ties[stable].sum()),
                         'quantized_ties': ties[valid].sum(axis=0).tolist(),
                         'strict_inversions': flips[valid].sum(axis=0).tolist()}


def estimate(panels, lock):
    sampler = np.random.default_rng(lock['bootstrap_seed'])
    samples = {source: sampler.integers(0, len(z), size=(lock['bootstrap_reps'], len(z)))
               for source, (z, _) in panels.items()}
    result = {}
    for scope in ('method_specific', 'common_to_all_five'):
        result[scope] = {}
        for method, compare in zip(METHODS, ((1, 2), (3, 4))):
            results, center, draws = {}, [], []
            columns = (0, *compare) if scope == 'method_specific' else tuple(range(len(ARMS)))
            for source, (z, gold) in panels.items():
                rates, valid, counts = terms(z, gold, columns, compare)
                assert valid.any(), (method, scope, source)
                w4, w8 = rates[valid].mean(axis=0)
                diff = rates[:, 0] - rates[:, 1]
                indices = samples[source]
                weights = valid[indices]
                counts_by_draw = weights.sum(axis=1)
                assert (counts_by_draw > 0).all(), (method, scope, source)
                draw = (diff[indices] * weights).sum(axis=1) / counts_by_draw
                point = float(diff[valid].mean())
                results[source] = counts | {'w4': float(w4), 'w8': float(w8), 'difference': point,
                                           'interval': np.quantile(draw, lock['percentiles']).tolist()}
                center.append([w4, w8, point])
                draws.append(draw)
            w4, w8, point = np.mean(center, axis=0)
            ci = np.quantile(np.mean(draws, axis=0), lock['percentiles']).tolist()
            result[scope][method] = {'w4': float(w4), 'w8': float(w8), 'difference': float(point),
                                     'interval': ci, 'valid_images': sum(r['valid_images'] for r in results.values()),
                                     'sources': results}
    shared = result['common_to_all_five']
    for source, stats in shared['GPTQ']['sources'].items():
        assert all(stats[key] == shared['AWQ']['sources'][source][key]
                   for key in ('shared_unique_top', 'valid_images', 'comparable_pairs', 'excluded_bf16_ties'))
    return result


def load_panel(root, lock, route, keys, export=False):
    panels, forwards = {}, 0
    for source, spec in lock['sources'].items():
        panel, roster = spec['panel'], spec['target']
        scoring, cross_tokens = [], None
        for arm in ARMS:
            new = arm in route['target_arms']
            base, stage = (root / route['path'], 'target') if new else (V64, 'formal')
            if not export:
                base, stage = root, 'frozen_target'
            scores, records = collect(base, stage, arm, panel, roster)
            tokens = [r['tokens'] for r in records]
            if cross_tokens is None:
                cross_tokens = tokens
            else:
                assert cross_tokens == tokens
            scoring.append(scores)
            if export:
                for offset in range(0, len(roster), 32):
                    folder = root / 'scores' / 'frozen_target' / 'qwen8' / arm
                    write(folder / f'{panel}_{offset:05}.json', {
                        'origin': f'{base}/{stage}', 'rows': records[offset:offset+32]})
            forwards += len(records) if new else 0
        gold = np.asarray([keys[panel][r['sample_id']]['gold'] for r in roster])
        assert ((gold >= 0) & (gold < 4)).all()
        panels[source] = (np.stack(scoring, axis=1), gold)
    assert forwards == route['planned_target_forwards']
    return panels


def audit_counts(panels, results):
    for mask_name, methods in results.items():
        for method, chosen in zip(METHODS, ((1, 2), (3, 4))):
            columns = (0, *chosen) if mask_name == 'method_specific' else range(len(ARMS))
            for source, (scores, keys) in panels.items():
                values, denominators, ties, inversions = [[], []], 0, [0, 0], [0, 0]
                for matrix, key in zip(scores.tolist(), keys.tolist()):
                    highest = [{i for i, value in enumerate(row) if value == max(row)} for row in matrix]
                    first = highest[0]
                    if len(first) != 1 or any(highest[col] != first for col in columns):
                        continue
                    candidates = set(range(4)) - (first | {key})
                    pairs = [(i, j) for i, j in combinations(sorted(candidates), 2)
                             if matrix[0][i] != matrix[0][j]]
                    if not pairs:
                        continue
                    denominators += len(pairs)
                    for arm_index, column in enumerate(chosen):
                        counts = [0, 0]
                        for a, b in pairs:
                            x, y = matrix[column][a], matrix[column][b]
                            if x == y:
                                counts[1] += 1
                            elif (x < y) != (matrix[0][a] < matrix[0][b]):
                                counts[0] += 1
                        inversions[arm_index] += counts[0]
                        ties[arm_index] += counts[1]
                        values[arm_index].append(counts[0] / len(pairs))
                original = methods[method]['sources'][source]
                assert original['valid_images'] == len(values[0])
                assert original['comparable_pairs'] == denominators
                assert original['strict_inversions'] == inversions and original['quantized_ties'] == ties
                assert np.allclose([original['w4'], original['w8']], [np.mean(v) for v in values], atol=1e-14)


def self_test():
    z = np.array([
        [[8, 3, 2, 1], [8, 2, 3, 1], [8, 3, 2, 1]],
        [[8, 3, 2, 1], [8, 2, 2, 1], [8, 3, 2, 1]],
        [[8, 3, 3, 1], [8, 2, 4, 1], [8, 3, 2, 1]],
        [[8, 3, 2, 1], [8, 2, 3, 1], [2, 8, 3, 1]],
        [[8, 3, 2, 1], [8, 3, 1, 2], [8, 3, 2, 1]],
        [[8, 3, 3, 1], [8, 3, 1, 2], [8, 3, 2, 1]],
    ])
    r, valid, info = terms(z, np.array([0, 0, 0, 0, 1, 3]), (0, 1, 2), (1, 2))
    assert valid.tolist() == [True, True, True, False, True, False]
    assert np.array_equal(r[valid, 0], [1/3, 0, 0, 1])
    assert info['comparable_pairs'] == 9 and info['excluded_bf16_ties'] == 2
    assert info['quantized_ties'] == [1, 0] and info['strict_inversions'] == [2, 0]
    print('STATISTICAL_SELF_TEST_PASS', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('self-test', 'route', 'analyze', 'reproduce'))
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args()
    if args.action == 'self-test':
        self_test()
        return
    root = args.root
    if args.action == 'route':
        route = verify_engineering()
        write(root / 'ROUTE.json', route)
        print(route['path'], *route['target_arms'])
        return
    lock, route = read(root / 'LOCK.json'), read(root / 'ROUTE.json')
    export = args.action == 'analyze'
    if export:
        full = read(V64 / 'custody/RELEASED_KEYS.json')
        keys = {s['panel']: {r['sample_id']: full[s['panel']][r['sample_id']] for r in s['target']}
                for s in lock['sources'].values()}
    else:
        keys = read(root / 'TARGET_KEYS.json')
    panels = load_panel(root, lock, route, keys, export=export)
    results = estimate(panels, lock)
    audit_counts(panels, results)
    if export:
        write(root / 'TARGET_KEYS.json', keys)
        write(root / 'RESULT.json', results)
    else:
        assert results == read(root / 'RESULT.json')
    print(json.dumps({k: {a: {m: v for m, v in d.items() if m != 'sources'} for a, d in x.items()}
                      for k, x in results.items()}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
