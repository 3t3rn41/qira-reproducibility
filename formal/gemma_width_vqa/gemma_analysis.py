"""Audit the five arms, seal predictions, and reproduce paired contrasts on CPU."""
import argparse
from pathlib import Path
import re

import numpy as np

from qwen_width_stats import ARMS, METHODS, audit_counts, estimate, read, terms, write

ROOT = Path('formal/gemma_width_vqa')
KEY_DIR = Path('formal/rank_v62/private')
QWEN_RESULT = Path('formal/qwen_same_method/RESULT.json')


def arm_packets(root, stage, arm, panel, roster):
    scores, tokens = [], []
    for offset in range(0, len(roster), 32):
        file = root / 'scores' / stage / 'gemma4b' / arm / f'{panel}_{offset:05}.json'
        rows = read(file)['rows']
        reference = roster[offset:offset + 32]
        assert len(rows) == len(reference)
        for score, expected in zip(rows, reference):
            assert score['sample_id'] == expected['sample_id'] and score['view'] == 'R'
            assert score['letter_map'] == dict(expected['views']['R']) and len(set(score['tokens'])) == 4
            z = score['semantic_logits']
            assert len(z) == 4 and np.isfinite(z).all() and all(score['pixel_tensor_shape'])
            assert score['top_semantic'] == [i for i, value in enumerate(z) if value == max(z)]
            assert [z[score['letter_map'][a]] for a in 'ABCD'] == score['printed_logits']
            assert score['quantized_layers_called'] == (0 if arm == 'BF16' else 238)
            assert score['scored_repeats'] == 1 or stage == 'engineering'
            tokens.append((score['tokens'], score['pixel_tensor_shape']))
            scores.append(z)
    return np.asarray(scores), tokens


def joined(root, stage, panel, roster):
    arms, baseline = [], None
    for arm in ARMS:
        z, cur = arm_packets(root, stage, arm, panel, roster)
        if baseline is None:
            baseline = cur
        else:
            assert cur == baseline, (stage, arm)
        arms.append(z)
    return np.stack(arms, axis=1)


def gate(root, lock):
    receipts = {a: read(root / 'qualification' / f'{a}.json') for a in ARMS}
    status = {a: p['status'] for a, p in receipts.items()}
    for panel, roster in lock['controls'].items():
        joined(root, 'engineering', panel, roster)
        for row in roster:
            assert re.fullmatch(r"Read the answer choices and return the uppercase letter labeling the exact word '\w+'\.", row['question'])
    [(panel, roster)] = lock['engineering'].items()
    scores = joined(root, 'engineering', panel, roster)
    repeated = joined(root, 'engineering_repeat', panel, roster)
    assert np.array_equal(scores, repeated)
    engineering_keys = read(KEY_DIR / 'vqa_v2_common_engineering_keys.json')
    gold = np.asarray([engineering_keys[r['sample_id']]['gold'] for r in roster])
    same = {}
    for method, cols in zip(METHODS, ((1, 2), (3, 4))):
        rates, valid, details = terms(scores, gold, (0, *cols), cols)
        same[method] = details | {'strict_inversion_rate': rates[valid].mean(0).tolist() if valid.any() else []}
    for arm in ARMS[1:]:
        q = read(root / 'quantization' / f'{arm}.json')
        assert q['status'] == 'PASS' and q['revision'] == lock['revision']
        assert q['group'] == lock['group'] and q['activation'] == lock['activation_dtype']
        assert q['calibration_ids'] == [r['sample_id'] for r in lock['calibration']]
        assert set(q['layers']) == set(lock['target_layers'])
        assert all(x['integer_roundtrip_exact'] for x in q['layers'].values())
        assert all(check['max_abs_error'] == 0 for shape in q['shapes'].values() for check in shape.values())
    eligible = all(s == 'PASS' for s in status.values())
    predicted = {}
    for arm, receipt in receipts.items():
        natural = root / 'scores/engineering_repeat/gemma4b' / arm / f'{panel}_00000.json'
        setup = receipt['setup_seconds']
        if arm.endswith('8'):
            setup -= read(root / 'quantization' / f'{arm}.json')['calibration_seconds']
        predicted[arm] = read(natural)['seconds'] * 8 + max(setup, 0)
    report = {'status': 'ALL_FIVE_PASS' if eligible else 'HOLD_QUALIFICATION', 'arms': status,
              'target_forwards_authorized': 1280 if eligible else 0, 'control_min_correct': lock['control_min_correct'],
              'target_keys_opened': 0, 'engineering_endpoints_diagnostic_only': same,
              'predicted_seconds_per_arm': predicted, 'predicted_target_total_seconds': sum(predicted.values())}
    write(root / 'GATE.json', report)
    print(report['status'], status, 'target budget seconds', round(sum(predicted.values()), 1), flush=True)
    return eligible


def target_scores(root, lock):
    gate_state = read(root / 'GATE.json')
    assert gate_state['status'] == 'ALL_FIVE_PASS' and gate_state['target_forwards_authorized'] == 1280
    assert lock['arm_order'] == list(ARMS) and len(lock['targets']) == 256
    return joined(root, 'target', lock['panel'], lock['targets'])


def target_keys(root, lock, open_custody):
    ids = [row['sample_id'] for row in lock['targets']]
    if open_custody:
        assert len(set(ids)) == 256
        receipt = {'status': 'SEALED_BEFORE_KEY_ACCESS', 'score_rows': len(ids) * len(ARMS),
                   'arm_order': list(ARMS), 'panel': lock['panel'], 'sample_order': ids,
                   'target_keys_opened_at_seal': 0}
        sealed = root / 'PREDICTIONS_SEALED.json'
        if sealed.exists():
            assert read(sealed) == receipt
        else:
            assert not (root / 'TARGET_KEYS.json').exists()
            write(sealed, receipt)
        key = read(KEY_DIR / 'vqa_v2_common_formal_reserve_keys.json')
        released = {sample: key[sample]['gold'] for sample in ids}
        write(root / 'TARGET_KEYS.json', released)
    else:
        seal = read(root / 'PREDICTIONS_SEALED.json')
        assert seal['status'] == 'SEALED_BEFORE_KEY_ACCESS' and seal['score_rows'] == 1280
        assert seal['sample_order'] == ids
        released = read(root / 'TARGET_KEYS.json')
    assert set(released) == set(ids) and all(v in range(4) for v in released.values())
    return np.asarray([released[sample] for sample in ids])


def analyze(root, lock, run_once):
    z = target_scores(root, lock)
    key = target_keys(root, lock, open_custody=run_once)
    panels = {'vqa_v2': (z, key)}
    results = estimate(panels, lock)
    audit_counts(panels, results)
    if run_once:
        qwen = read(QWEN_RESULT)
        write(root / 'QWEN_VQA_V2.json',
              {arm: qwen['method_specific'][arm]['sources']['vqa_v2'] for arm in METHODS})
        write(root / 'RESULT.json', results)
    else:
        assert results == read(root / 'RESULT.json')
    print({scope: {method: {k: v for k, v in values.items() if k != 'sources'}
                   for method, values in data.items()} for scope, data in results.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=('gate', 'analyze', 'reproduce'))
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args()
    lock = read(args.root / 'LOCK.json')
    if args.phase == 'gate':
        if not gate(args.root, lock):
            raise SystemExit(3)
    else:
        analyze(args.root, lock, run_once=args.phase == 'analyze')


if __name__ == '__main__':
    main()
