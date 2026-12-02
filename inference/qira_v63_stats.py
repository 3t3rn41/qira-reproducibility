"""Paired image-level H2/R1 design, blind release, and confirmatory statistics."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
import json
from pathlib import Path, PurePosixPath
import sys
import tarfile

import numpy as np


HERE = Path(__file__).resolve().parent
if HERE.name.startswith('v6.3'):
    sys.path.insert(0, str(next(HERE.parent.glob('v6.1执行_*'))))
from qira_v61_stats import PRIORITIES, rankings, vote_metrics


ROOT = Path('formal/rank_v63')
OLD = Path('formal/rank_v62')
CORE = ('BF16', 'RTN4', 'RTN8')
MODELS = ('qwen8', 'phi')
SOURCES = ('vqa_v2', 'vizwiz', 'textvqa', 'ai2d', 'chartqa')
GRID = (256, 512, 768, 1024, 1536)
MEANS = np.array([1.680, .342, 2.422, .576])/100
ALPHA = .0125
TRIALS = 10_000


def read(path):
    return json.loads(path.read_bytes())


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    tmp.replace(path)


def draws(rows, n, seed, reps=TRIALS):
    values, counts = np.unique(np.round(rows, 13), axis=0, return_counts=True)
    rng = np.random.Generator(np.random.PCG64(seed))
    weights = rng.multinomial(n, counts/counts.sum(), size=reps)
    return weights @ values / n


def human_vectors(z, keys, vote_field):
    gold = np.asarray([r['gold'] for r in keys])
    votes = np.asarray([r[vote_field] for r in keys])
    out = vote_metrics(z, gold, votes)
    vectors = np.column_stack([out[k][:, i] for i in range(len(z[0])) for k in ('delta_s', 'delta_p')])
    return vectors, out


def human_power(centered, n, seed, means=MEANS):
    centered = centered-centered.mean(axis=0)
    sampled = draws(centered, n, seed)
    critical = np.quantile((sampled[:, :2]+sampled[:, 2:])/2, 1-ALPHA, axis=0)
    effects = draws(centered, n, seed+100000)+means
    bounds = (effects[:, :2]+effects[:, 2:])/2-critical
    prob = float(np.mean((bounds[:, 0] > .01) & (bounds[:, 1] > 0) & (effects > 0).all(axis=1)))
    return {'power': prob, 'mc_se': float(np.sqrt(prob*(1-prob)/TRIALS)), 'critical_difference': critical.tolist(),
            'seed_critical': seed, 'seed_power': seed+100000}


def load_legacy(archive):
    with tarfile.open(archive) as tar:
        def doc(name):
            with tar.extractfile(name) as f:
                return json.load(f)

        lock = doc('./V61_LOCK.json')
        old = {}
        members = [x for x in tar.getmembers() if x.isfile()]
        required = {}
        for name in members:
            path = PurePosixPath(name.name)
            if len(path.parts) != 6 or path.parts[0] != 'scores' or path.stem == 'COMPLETE':
                continue
            _, model, source, stage, arm, _ = path.parts
            if model in MODELS and source in SOURCES[:2] and stage == 'A' and arm in CORE:
                required[path.as_posix()] = (model, source, arm)
        index = {key: {} for key in required.values()}
        for name in members:
            if name.name not in required:
                continue
            cell = index[required[name.name]]
            for row in doc(name.name)['rows']:
                ident = row['sample_id']
                assert ident not in cell and row['view'] == 'R'
                assert all(row['semantic_logits'][row['letter_map'][x]] == z for x, z in zip('ABCD', row['printed_logits']))
                cell[ident] = row['semantic_logits']
        for source in SOURCES[:2]:
            ids = lock['source'][source]['A']
            keys = doc(f'private/{source}_A_keys.json')
            assert len(ids) == 768 and len(set(ids)) == len(ids)
            assert all(set(index[model, source, arm]) == set(ids) for model in MODELS for arm in CORE)
            z = np.asarray([[[index[model, source, arm][ident] for arm in CORE] for model in MODELS] for ident in ids])
            old[source], _ = human_vectors(z, [keys[k] for k in ids], 'eval_votes')
    return old


def legacy(archive, destination):
    old = load_legacy(archive)
    with ThreadPoolExecutor(max_workers=4) as cpu:
        jobs = {(source, n): cpu.submit(human_power, rows, n, 630800+n+i)
                for i, (source, rows) in enumerate(old.items()) for n in GRID}
        estimates = {source: {'means': rows.mean(0).tolist(), 'n': len(rows),
                              'pure_nonzero': int(np.count_nonzero((rows[:, 1]+rows[:, 3])/2)),
                              'power': {n: jobs[source, n].result() for n in GRID},
                              'centered_vectors': (rows-rows.mean(0)).tolist()} for source, rows in old.items()}
    out = {'status': 'RECOMPUTED_FROM_SEALED_V61', 'models': MODELS, 'frozen_means': MEANS.tolist(),
           'resamples_in_each_batch': TRIALS, 'scenarios': estimates}
    save(destination, out)
    print('LEGACY_POWER', {s: {n: x['power'] for n, x in v['power'].items()} for s, v in estimates.items()}, flush=True)


def qualified(model, source):
    files = [ROOT/'qualification'/model/f'{a}.json' for a in CORE]
    assert all(f.is_file() for f in files), model
    return all(read(f)['source_pass'].get(source, False) for f in files)


def pilot_ids(source):
    return [r['sample_id'] for r in read(OLD/'rosters'/f'{source}_common_pilot.json')['rows']]


def results(stage, name, ids, models):
    matrix = []
    for model in models:
        cells = []
        for arm in CORE:
            scores = []
            for i in range(0, len(ids), 32):
                p = ROOT/'scores'/stage/model/arm/f'{name}_{i:05}.json'
                scores.extend(read(p)['rows'])
            assert [r['sample_id'] for r in scores] == ids and all(r['view'] == 'R' for r in scores)
            for row in scores:
                assert len(set(row['tokens'])) == 4 and set(row['letter_map'].values()) == set(range(4))
                assert all(row['semantic_logits'][row['letter_map'][a]] == z for a, z in zip('ABCD', row['printed_logits']))
            cells.append([r['semantic_logits'] for r in scores])
        matrix.append(cells)
    z = np.asarray(matrix).transpose(2, 0, 1, 3)
    assert np.isfinite(z).all()
    return z


def human_pilot(use_extra=False):
    source = 'textvqa'
    if not all(qualified(model, source) for model in MODELS):
        out = {'status': 'HOLD_H2_QUALIFICATION', 'formal_selected': None}
        save(ROOT/'H2_PILOT_DESIGN.json', out)
        return out
    ids = pilot_ids(source)
    name = f'{source}_common_pilot'
    z = results('pilot', name, ids, MODELS)
    keys = read(OLD/'private'/f'{name}_keys.json')
    keyset = [keys[r] for r in ids]
    if use_extra:
        extra = 'textvqa_common_pilot_extra'
        extra_ids = [r['sample_id'] for r in read(ROOT/'rosters'/f'{extra}.json')['rows']]
        z = np.concatenate((z, results('extra', extra, extra_ids, MODELS)))
        extra_keys = read(ROOT/'custody'/f'{extra}_keys.json')
        keyset.extend(extra_keys[r] for r in extra_ids)
    assert all(len(k['votes']) == 5 and sorted(k['vote_split']) == list(range(10)) for k in keyset)
    vectors, components = human_vectors(z, keyset, 'votes')
    centered = vectors-vectors.mean(0)
    nonzero = int(np.count_nonzero((vectors[:, 1]+vectors[:, 3])/2))
    out = {'status': 'ESTIMATED', 'images': len(vectors), 'nonzero_pure': nonzero,
           'outside_ballot_fraction': float(components['outside'].mean()),
           'stable_fraction': components['stable'].mean(0).tolist(),
           'observed_top2_coverage': components['coverage'].mean(0).tolist(),
           'centered_vectors': centered.tolist(), 'formal_selected': None}
    if nonzero < 8:
        out['status'] = 'HOLD_PILOT_VARIANCE' if use_extra else 'USE_EXTRA_PILOT'
        save(ROOT/('H2_PILOT_DESIGN.json' if use_extra else 'H2_SPARSE_TRIGGER.json'), out)
        return out
    historical = read(ROOT/'LEGACY_POWER.json')['scenarios']
    branches = {source: np.asarray(v['centered_vectors']) for source, v in historical.items()}
    branches['textvqa_centered'] = centered
    with ThreadPoolExecutor(max_workers=4) as cpu:
        work = {(n, s): cpu.submit(human_power, x, n, 630800+n+i)
                for i, (s, x) in enumerate(branches.items()) for n in GRID}
        out['power'] = {n: {s: work[n, s].result() for s in branches} for n in GRID}
    out['formal_selected'] = next((n for n, scenario in out['power'].items() if min(v['power'] for v in scenario.values()) >= .8), None)
    out['status'] = 'H2_POWER_PASS' if out['formal_selected'] else 'HOLD_H2_POWER'
    save(ROOT/'H2_PILOT_DESIGN.json', out)
    return out


def rank_data(z, keys):
    assert z.shape[1:] == (3, 4)
    gold = np.asarray([k['gold'] for k in keys])
    top = z.argmax(-1)
    stable = ((z == z.max(-1, keepdims=True)).sum(-1) == 1).all(-1) & (top == top[:, :1]).all(-1)
    n = np.zeros(len(z), dtype=int)
    ties = n.copy()
    new_ties = np.zeros((len(z), 2), dtype=int)
    flips = new_ties.copy()
    for a, b in combinations(range(4), 2):
        pair = (gold != a) & (gold != b)
        delta = z[:, :, a]-z[:, :, b]
        measurable = pair & (delta[:, 0] != 0)
        n += measurable
        ties += pair & ~measurable
        new_ties += measurable[:, None] & (delta[:, 1:] == 0)
        flips += measurable[:, None] & (delta[:, :1]*delta[:, 1:] < 0)
    rate = np.divide(flips, n[:, None], out=np.zeros_like(flips, dtype=float), where=n[:, None] > 0)
    return rate[:, 0]-rate[:, 1], stable & (n > 0), {'stable': stable, 'n': n, 'old_ties': ties, 'new_ties': new_ties,
            'flips': flips, 'top': top, 'gold': gold}


def rank_power(vectors):
    latest = []
    for size in GRID:
        batches, masks, critical_batches, sample_variances, expected_variances, means = [], [], [], [], [], []
        for i, source in enumerate(SOURCES):
            delta, valid = vectors[source]
            mean = float(delta[valid].mean())
            scenario = .03 if source == 'textvqa' else .75*mean
            residual = (delta-mean)*valid
            centered = np.column_stack([residual, valid, residual**2])
            n = 256 if source == 'ai2d' else size
            seed = 631200+size+10*i
            critical = draws(centered, n, seed)
            resampled = draws(centered, n, seed+100000)
            counts = np.rint(resampled[:, 1]*n).astype(int)
            masks.append(counts >= 64)
            critical_batches.append(critical[:, 0]/critical[:, 1])
            conditional_means = resampled[:, 0]/resampled[:, 1]
            batches.append(conditional_means+scenario)
            conditional_variance = np.maximum(resampled[:, 2]/resampled[:, 1]-conditional_means**2, 0)
            sample_variances.append(conditional_variance/np.maximum(counts-1, 1))
            expected_variances.append(delta[valid].var(ddof=1)/(valid.mean()*n))
            means.append({'source': source, 'n': n, 'expected_valid': float(valid.mean()*n), 'design_effect': scenario,
                          'critical_seed': seed, 'power_seed': seed+100000})
        errors = np.column_stack(critical_batches)
        estimates = np.column_stack(batches)
        macro_delta = errors.mean(1)
        macro_crit = np.quantile(macro_delta, 1-ALPHA)
        critical_partial = np.quantile(errors, 1-ALPHA/2, axis=0)
        conditions = (estimates.mean(1)-macro_crit > .02) & ((estimates > critical_partial).sum(1) >= 4)
        valid_counts = np.column_stack(masks).all(1)
        confirm = float(np.mean(conditions & valid_counts))
        raw_half = np.diff(np.quantile(macro_delta, [ALPHA, 1-ALPHA]))[0]/2
        pilot_variance = np.sum(expected_variances)
        scale = np.sqrt(np.column_stack(sample_variances).sum(1)/pilot_variance) if pilot_variance else 0.
        halfwidth = raw_half*scale
        precise = float(np.mean((halfwidth <= .02) & valid_counts))
        latest.append({'grid_size': size, 'sources': means, 'confirmatory_power': confirm,
                       'confirmatory_mc_se': float(np.sqrt(confirm*(1-confirm)/TRIALS)),
                       'precision_achievement': precise, 'precision_mc_se': float(np.sqrt(precise*(1-precise)/TRIALS)),
                       'macro_basic_critical_difference': float(macro_crit), 'macro_stable_variance_adjusted_halfwidth': float(raw_half),
                       'component_basic_critical_differences': critical_partial.tolist()})
    return latest


def rank_pilot():
    missing = [s for s in SOURCES if not qualified('qwen8', s)]
    if missing:
        out = {'status': 'HOLD_R1_QUALIFICATION', 'failed_sources': missing, 'formal_selected': None}
    else:
        vectors, centered = {}, {}
        for source in SOURCES:
            ids = pilot_ids(source)
            name = f'{source}_common_pilot'
            z = results('pilot', name, ids, ('qwen8',))[:, 0]
            keys = read(OLD/'private'/f'{name}_keys.json')
            values, valid, _ = rank_data(z, [keys[r] for r in ids])
            vectors[source] = (values, valid)
            centered[source] = {'images': len(ids), 'stable_usable': int(valid.sum()),
                                'centered_on_stable': ((values-valid*values[valid].mean())*valid).tolist(),
                                'valid_mask': valid.tolist()}
        simulated = rank_power(vectors) if all(np.count_nonzero(v) >= 2 for _, v in vectors.values()) else []
        chosen = next((x for x in simulated if x['confirmatory_power'] >= .8 and all(s['expected_valid'] >= 64 for s in x['sources'])), None)
        status = 'R1_POWER_PASS'
        if chosen is None:
            chosen = next((x for x in simulated if x['precision_achievement'] >= .8 and all(s['expected_valid'] >= 64 for s in x['sources'])), None)
            status = 'R1_PRECISION_ONLY' if chosen else 'HOLD_R1_POWER'
        out = {'status': status, 'formal_selected': chosen, 'pilot_sources': centered, 'simulation': simulated}
    save(ROOT/'R1_PILOT_DESIGN.json', out)
    return out


def formal_lock():
    h, r = (read(ROOT/f'{x}_PILOT_DESIGN.json') for x in ('H2', 'R1'))
    if not (h['formal_selected'] or r['formal_selected']):
        return {'status': 'HOLD_FORMAL', 'H2': h['status'], 'R1': r['status']}
    plan = {}
    h_n = h['formal_selected']
    if h_n:
        plan['textvqa'] = {m: h_n for m in MODELS}
    if r['formal_selected']:
        for source in r['formal_selected']['sources']:
            s, n = source['source'], source['n']
            plan.setdefault(s, {})['qwen8'] = max(plan.get(s, {}).get('qwen8', 0), n)
    release = {'status': 'RELEASED_FOR_SCORING', 'h2_n': h_n, 'r1': r['formal_selected'], 'r1_mode': r['status'],
               'scores_sealed_before_key_access': True, 'key_reads_prior_to_seal': 0, 'bootstrap_reps': TRIALS,
               'selected_ids': {}, 'roster_models': {}, 'formal_alpha': ALPHA, 'all_arms': CORE}
    occupied = set()
    for source, models in plan.items():
        name = f'{source}_common_formal_reserve'
        ids = [x['sample_id'] for x in read(OLD/'rosters'/f'{name}.json')['rows']]
        origins = read(OLD/'provenance'/f'{name}.json')
        assert all(n <= len(ids) for n in models.values())
        release['selected_ids'][name] = {m: ids[:n] for m, n in models.items()}
        release['roster_models'][name] = list(models)
        for ident in ids[:max(models.values())]:
            aliases = set(origins[ident]['component_upstream_ids'])
            assert aliases and occupied.isdisjoint(aliases)
            occupied.update(aliases)
    dst = ROOT/'FORMAL_LOCK.json'
    if dst.exists():
        assert read(dst) == json.loads(json.dumps(release))
    else:
        save(dst, release)
    return {k: v for k, v in release.items() if k != 'selected_ids'}


def summary(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    return x


def formal():
    lock = read(ROOT/'FORMAL_LOCK.json')
    raw = {}
    for name, models in lock['selected_ids'].items():
        for model, ids in models.items():
            raw[name, model] = results('formal', name, ids, (model,))[:, 0]
    release = ROOT/'KEY_RELEASE.json'
    selected_keys = ROOT/'custody/selected_formal_keys.json'
    release_payload = {'status': 'SEALED_PREDICTIONS_RELEASE_KEYS_ONCE',
                       'score_endpoints': sum(len(x)*len(CORE) for x in raw.values()), 'n_by_coordinate':
                           {f'{s}/{m}': len(x) for (s, m), x in raw.items()}}
    if not selected_keys.exists():
        assert not release.exists()
        selected = {}
        for name, models in lock['selected_ids'].items():
            subset = set().union(*map(set, models.values()))
            keys = read(OLD/'private'/f'{name}_keys.json')
            selected[name] = {k: keys[k] for k in sorted(subset)}
        save(selected_keys, selected)
    if release.exists():
        assert read(release) == release_payload
    else:
        save(release, release_payload)
    selected = read(selected_keys)
    out = {}
    if lock['h2_n']:
        n = lock['h2_n']
        name = 'textvqa_common_formal_reserve'
        ids = lock['selected_ids'][name]['qwen8'][:n]
        keys = selected[name]
        z = np.stack([raw[name, model][:n] for model in MODELS], axis=1)
        vectors, v = human_vectors(z, [keys[i] for i in ids], 'votes')
        paired = (vectors[:, :2]+vectors[:, 2:])/2
        effect = paired.mean(0)
        centered = draws(paired, n, 633001)-effect
        lower = effect-np.quantile(centered, 1-ALPHA, axis=0)
        positive = bool((vectors.mean(0) > 0).all())
        gate = bool(lower[0] > .01 and lower[1] > 0 and positive)
        out['H2'] = {'status': 'PASS' if gate else 'FAIL', 'n': n, 'models': MODELS, 'effect': effect.tolist(),
                     'lower': lower.tolist(), 'model_deltas': vectors.mean(0).reshape(2, 2).tolist(),
                     'pure_lower_exceeds_0_5pp': bool(lower[1] > .005),
                     'coverage': {k: summary(val.mean(0)) for k, val in v.items()},
                     'net_loss': (v['loss']-v['gain']).mean(0).tolist(), 'seed': 633001}
    elif ('textvqa_common_formal_reserve', 'qwen8') in raw:
        name = 'textvqa_common_formal_reserve'
        ids = lock['selected_ids'][name]['qwen8']
        z = raw[name, 'qwen8'][:, None]
        vectors, v = human_vectors(z, [selected[name][k] for k in ids], 'votes')
        out['QWEN_TEXTVQA_DESCRIPTIVE'] = {'status': 'ONE_MODEL_DESCRIPTIVE', 'n': len(ids),
                                         'delta_s_and_p': vectors.mean(0).tolist(),
                                         'coverage': {k: summary(val.mean(0)) for k, val in v.items()}}
    if lock['r1']:
        values, details, boot = [], {}, []
        for i, setting in enumerate(lock['r1']['sources']):
            src, n = setting['source'], setting['n']
            name = f'{src}_common_formal_reserve'
            ids = lock['selected_ids'][name]['qwen8'][:n]
            kd = selected[name]
            z = raw[name, 'qwen8'][:n]
            d, valid, aux = rank_data(z, [kd[key] for key in ids])
            p = read(OLD/'provenance'/f'{name}.json')
            point = float(d[valid].mean()) if valid.any() else 0.
            re = draws(np.column_stack([d*valid, valid]), n, 633100+i)
            ratio = np.divide(re[:, 0], re[:, 1], out=np.zeros(len(re)), where=re[:, 1] > 0)
            error = ratio-point
            component_p = float((1+np.count_nonzero(error >= point))/(TRIALS+1))
            stable = aux['stable']
            correct = aux['top'] == aux['gold'][:, None]
            at_reference = correct[:, 0]
            rank_hits = np.zeros((n, 3, 2))
            for priority in PRIORITIES:
                rank = rankings(z, priority)
                rank_hits += np.stack((rank[..., 0] == aux['gold'][:, None],
                    (rank[..., :2] == aux['gold'][:, None, None]).any(-1)), axis=-1)
            coverage = rank_hits.mean(0)/len(PRIORITIES)
            strata = {}
            for tag, mask in {src: np.ones(n, dtype=bool), 'official_holdout': np.array([p[k]['split'] in ('val', 'test') for k in ids]),
                              'project_train_holdout': np.array([p[k]['split'] == 'train' for k in ids]),
                              'first_reference': at_reference, 'first_nonreference': ~at_reference}.items():
                restricted = mask & valid
                strata[tag] = {'images': int(mask.sum()), 'eligible': int(restricted.sum()),
                               'effect': float(d[restricted].mean()) if restricted.any() else None}
            details[src] = {'n': n, 'stable': int(stable.sum()), 'n_valid': int(valid.sum()), 'effect': point,
                            'lower': float(point-np.quantile(error, 1-ALPHA)), 'component_p': component_p, 'strata': strata,
                            'stable_contribution_all_images': float((d*valid).mean()),
                            'pair_weighted_effect': float(np.diff(aux['flips'][valid].sum(0)[::-1])[0]/aux['n'][valid].sum()) if valid.any() else None,
                            'old_ties': int(aux['old_ties'].sum()), 'new_ties': aux['new_ties'].sum(0).tolist(),
                            'top1_reference': coverage[:, 0].tolist(), 'top2_reference': coverage[:, 1].tolist()}
            values.append(point)
            boot.append(error)
        point = float(np.mean(values))
        error = np.column_stack(boot).mean(1)
        lower = float(point-np.quantile(error, 1-ALPHA))
        partial = min(1., 2*sorted(d['component_p'] for d in details.values())[3])
        enough = all(d['n_valid'] >= 64 for d in details.values())
        passed = lower > .02 and partial <= ALPHA and enough
        status = ('PASS' if passed else 'FAIL') if lock['r1_mode'] == 'R1_POWER_PASS' else 'PRECISION_ONLY'
        out['R1'] = {'status': status, 'n': sum(d['n'] for d in details.values()), 'effect': point, 'lower': lower,
                     'upper_symmetric_tail': float(point-np.quantile(error, ALPHA)), 'partial_conjunction_p': partial,
                     'enough_stable_images': enough, 'sources': details}
    result = {'status': 'COMPLETE_SELECTED_FORMAL', 'bootstrap_draws': TRIALS, 'alpha': ALPHA, 'branches': out}
    save(ROOT/'FORMAL_RESULT.json', result)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=('legacy', 'h2', 'h2extra', 'r1', 'lock', 'formal'))
    p.add_argument('files', nargs='*', type=Path)
    a = p.parse_args()
    if a.action == 'legacy':
        legacy(*a.files)
    else:
        result = {'h2': human_pilot, 'h2extra': lambda: human_pilot(True), 'r1': rank_pilot,
                  'lock': formal_lock, 'formal': formal}[a.action]()
        print({k: v for k, v in result.items() if k in ('status', 'images', 'nonzero_pure', 'formal_selected', 'H2', 'R1', 'branches')}, flush=True)
