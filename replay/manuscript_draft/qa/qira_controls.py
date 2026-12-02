"""Replay QIRA controls from archived logits, with paired image bootstraps."""

import argparse
import json
from pathlib import Path
import sys
import tarfile

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(next(ROOT.glob('v7执行_*'))))
from qira_data import geometry, load_version, read, version_dir
from qira_prediction import I, J, make_labels, metrics, probabilities, source_inputs


LAYOUTS = ('D_last', 'D_inner', 'K_last', 'K_inner')
LAYOUT_WEIGHTS = np.array([.5, .5, -.5, -.5])
MODELS = ('qwen8', 'intern8')
ARMS = ('RTN4', 'RTN8')
METHODS = ('observed', 'equal_energy', 'pooled_signed', 'letter_bias', 'letter_row', 'cell_mean', 'layout_matched')
RANK_DRAWS = 10000
LAYOUT_DRAWS = 3999


def estimate(point, draws):
    return {'point': float(point), 'percentile_95': np.quantile(draws, [.025, .975]).tolist()}


def contrast_summary(point, draws, names, ratio_names):
    report = {'observed': estimate(point[0], draws[:, 0])}
    for i, name in enumerate(names, start=1):
        report[name] = {
            'contrast': estimate(point[i], draws[:, i]),
            'observed_minus_control': estimate(point[0] - point[i], draws[:, 0] - draws[:, i]),
        }
        if name in ratio_names:
            assert np.all(draws[:, 0] > 0)
            report[name]['control_divided_by_observed'] = estimate(point[i] / point[0], draws[:, i] / draws[:, 0])
    return report


def ranking_analysis():
    reports = {}
    for version, comparisons in (
        ('v6.3', [('RTN4', 'RTN8', True)]),
        ('v6.4', [('RTN4', 'GPTQ4', True), ('RTN4', 'AWQ4', False)]),
    ):
        cohorts = [cell for cell in load_version(version) if cell.model == 'qwen8']
        assert len(cohorts) == (5 if version == 'v6.3' else 4), [c.name for c in cohorts]
        rng = np.random.default_rng(2026112301 if version == 'v6.3' else 2026112302)
        lock = read(version_dir(version) / 'FORMAL_LOCK.json')
        for higher, lower, ratio in comparisons:
            cells, boot = [], []
            sizes = {}
            for c in cohorts:
                a, b = [geometry(c, arm) for arm in (higher, lower)]
                keep = a['common'] & a['valid'].any(axis=1)
                if version == 'v6.3':
                    primary = set(lock['selected_ids'][c.panel]['qwen8'][:256])
                    keep = a['core'] & a['valid'].any(axis=1) & np.isin(c.ids, list(primary))
                valid = a['valid'][keep]
                denom = valid.sum(axis=1)

                def isotropic(g):
                    radius = np.sqrt(2 * g['energy'][keep])[:, None]
                    probabilities = .5 * np.maximum(0, 1 - np.abs(g['gap'][keep]) / np.maximum(radius, 1e-300))
                    return (probabilities * valid).sum(axis=1) / denom

                observed = (a['strict'][keep].sum(axis=1) - b['strict'][keep].sum(axis=1)) / denom
                paired = np.column_stack((observed, isotropic(a) - isotropic(b)))
                cells.append(paired.mean(axis=0))
                indices = rng.integers(len(paired), size=(RANK_DRAWS, len(paired)))
                boot.append(paired[indices].mean(axis=1))
                sizes[c.source] = len(paired)
            key = f'{higher}-{lower}'
            result = contrast_summary(np.mean(cells, axis=0), np.mean(boot, axis=0), ['equal_energy'],
                                      {'equal_energy'} if ratio else set())
            result['eligible_images'] = sizes
            print(key, result, flush=True)
            reports[key] = result
    return reports


def ranking_sensitivity():
    """Use the restricted denominator and estimate score offsets out of fold."""
    rng = np.random.default_rng(2026112303)
    cohorts = [c for c in load_version('v6.3') if c.model == 'qwen8']
    lock = read(version_dir('v6.3') / 'FORMAL_LOCK.json')
    panels, sizes = [], {}
    for c in cohorts:
        ids = set(lock['selected_ids'][c.panel]['qwen8'][:256])
        a, b = [geometry(c, arm) for arm in ARMS]
        primary = np.isin(c.ids, list(ids))
        assert primary.sum() == 256 and len(set(c.clusters)) == len(c.ids)
        assert all(tuple(letters[k] for k in 'ABCD') == (0, 1, 2, 3) for letters in c.letter_maps)
        winner = c.scores[c.reference].argmax(axis=1)
        left, right = a['pairs'].T
        valid = a['valid'] & (winner[:, None] != left) & (winner[:, None] != right)
        keep = primary & a['core'] & valid.any(axis=1)
        errors = np.stack([a['error'][primary], b['error'][primary]], axis=1)
        margin = a['gap'][keep]
        valid = valid[keep]
        denom = valid.sum(axis=1)
        post = np.stack([a['post'][keep], b['post'][keep]], axis=1)
        observed = ((a['strict'][keep] & valid).sum(1) - (b['strict'][keep] & valid).sum(1)) / denom
        radius = np.sqrt(2 * np.stack([a['energy'][keep], b['energy'][keep]], axis=1))
        iso = .5 * np.maximum(0, 1 - np.abs(margin[:, None, :]) / np.maximum(radius[..., None], 1e-300))
        control = ((iso[:, 0] - iso[:, 1]) * valid).sum(axis=1) / denom
        folds = rng.permutation(np.tile(np.arange(4), 64))
        held_folds = folds[keep[primary]]
        # Stratify the resampling by fold so refitting never uses a target's fold.
        draws = np.zeros((RANK_DRAWS + 1, 3))
        totals = np.zeros(RANK_DRAWS + 1)
        # Shared bootstrap weights preserve fit/evaluation correlations across folds.
        weights = np.ones((RANK_DRAWS + 1, len(folds)), dtype=int)
        for part in range(4):
            indices = np.flatnonzero(folds == part)
            weights[1:, indices] = rng.multinomial(len(indices), np.full(len(indices), 1 / len(indices)), size=RANK_DRAWS)
        for fold in range(4):
            target = np.flatnonzero(held_folds == fold)
            fit = np.flatnonzero(folds != fold)
            beta = (weights[:, fit] @ errors[fit].reshape(len(fit), -1) / len(fit)).reshape(-1, 2, 4)
            shift = beta[..., left] - beta[..., right]
            corrected_post = post[target][None, ...] - shift[:, None, ...]
            flip = (margin[target][None, :, None, :] * corrected_post < 0).astype(int)
            adjusted = ((flip[:, :, 0] - flip[:, :, 1]) * valid[target]).sum(axis=-1) / denom[target]
            w = weights[:, keep[primary]][:, target]
            draws += np.column_stack((w @ observed[target], w @ control[target], (w * adjusted).sum(axis=1)))
            totals += w.sum(axis=1)
        panels.append(draws / totals[:, None])
        sizes[c.source] = int(keep.sum())
    draws = np.mean(panels, axis=0)
    report = contrast_summary(draws[0], draws[1:], ['equal_energy', 'offset_adjusted'], {'equal_energy'})
    report['eligible_images'] = sizes
    assert sum(sizes.values()) == 1118 and abs(report['observed']['point'] * 100 - 14.12) < .006
    print('Restricted ranking:', report, flush=True)
    return report


def load_layout():
    archive = next(ROOT.glob('v6.1执行_*/V61_EVIDENCE*.tar.gz'))
    docs = {}
    with tarfile.open(archive, 'r|gz') as packet:
        for entry in packet:
            name = entry.name.removeprefix('./')
            fields = name.split('/')
            if name == 'V61_LOCK.json' or (name.startswith('private/') and '_B_' in name):
                docs[name] = json.load(packet.extractfile(entry))
            if len(fields) == 6 and fields[0] == 'scores' and fields[3] in ('B_formal', 'B_fit'):
                if fields[1] in MODELS and fields[4] in ('BF16', *ARMS) and Path(fields[-1]).stem.isdigit():
                    rows = docs.setdefault(tuple(fields[1:-1]), {})
                    for row in json.load(packet.extractfile(entry))['rows']:
                        key = row['sample_id'], row['view']
                        assert key not in rows
                        rows[key] = row
    return docs


def layout_arrays(docs, source, model, role):
    ids = docs['V61_LOCK.json']['source'][source]['B' if role == 'B_formal' else 'B_fit']
    keys = docs[f'private/{source}_{role}_keys.json']
    pairs = np.array([keys[i]['direction_pair'] for i in ids])
    assert all(keys[i]['gold'] not in p for i, p in zip(ids, pairs))
    scores = []
    labels = []
    for arm in ('BF16', *ARMS):
        shard = docs[model, source, role, arm]
        rows = [[shard[i, view] for view in LAYOUTS] for i in ids]
        scores.append(np.array([[row['printed_logits'] for row in rowset] for rowset in rows]))
        labels.append(np.array([[[row['letter_map'][letter] for letter in 'ABCD']
                                 for row in rowset] for rowset in rows]))
    assert np.array_equal(labels[0], labels[1]) and np.array_equal(labels[0], labels[2])
    # The printed-to-semantic map determines which two printed scores to read.
    letters = (labels[0][..., None] == pairs[:, None, None, :]).argmax(axis=2)
    raw = np.stack(scores, axis=0)
    pair = np.take_along_axis(raw, letters[None, ...], axis=-1)
    gaps = pair[..., 0] - pair[..., 1]
    epsilon = raw[1:] - raw[0]
    epsilon -= epsilon.mean(axis=-1, keepdims=True)
    return gaps[0], gaps[1:], gaps[1:] - gaps[0], epsilon, letters


class EmpiricalErrors:
    """Weighted CDFs of fixed arrays, evaluated at arbitrary target thresholds."""

    def __init__(self, values, image_indices):
        order = np.argsort(values)
        self.values = values[order]
        self.images = image_indices[order]

    def counts(self, threshold, weights):
        cumulative = np.pad(np.cumsum(weights[:, self.images], axis=1), ((0, 0), (1, 0)))
        rows = np.arange(len(weights))[:, None]
        left = cumulative[rows, np.searchsorted(self.values, threshold, side='left')]
        right = cumulative[rows, np.searchsorted(self.values, threshold, side='right')]
        return left, right


class DonorForecasts:
    def __init__(self, shifts, errors, letters):
        indices = np.arange(len(shifts))
        self.average_errors = errors.mean(axis=1)
        self.shifts = shifts
        self.pooled = EmpiricalErrors(shifts.ravel(), np.repeat(indices, len(LAYOUTS)))
        self.matched = [EmpiricalErrors(shifts[:, layout], indices) for layout in range(len(LAYOUTS))]
        self.groups = {}
        for focal, other in np.unique(letters.reshape(-1, 2), axis=0):
            mask = (letters[..., 0] == focal) & (letters[..., 1] == other)
            self.groups[focal, other] = EmpiricalErrors(shifts[mask], np.where(mask)[0])

    def predictions(self, margin, target_letters, weights):
        donor_n = weights.sum(axis=1, keepdims=True)
        beta = weights @ self.average_errors / donor_n
        pairs = target_letters.reshape(-1, 2)
        threshold = -margin.ravel()
        target_shift = beta[:, pairs[:, 0]] - beta[:, pairs[:, 1]]

        pooled = np.array(self.pooled.counts(threshold, weights)) / len(LAYOUTS)
        bias = np.zeros_like(pooled)
        base_cut = threshold - target_shift
        for (focal, other), cdf in self.groups.items():
            donor_shift = (beta[:, focal] - beta[:, other])[:, None]
            bias += cdf.counts(base_cut + donor_shift, weights)
        bias /= len(LAYOUTS)
        means = weights @ self.shifts / donor_n
        grid = means.reshape(-1, 2, 2)
        additive = (grid.mean(axis=1, keepdims=True) + grid.mean(axis=2, keepdims=True)
                    - grid.mean(axis=(1, 2), keepdims=True)).reshape(-1, 4)
        mean_controls = []
        for fitted in (additive, means):
            shifts = fitted[:, None, :].repeat(len(margin), axis=1).reshape(len(weights), -1)
            counts = np.zeros_like(pooled)
            for j, cdf in enumerate(self.matched):
                counts += cdf.counts(threshold - shifts + fitted[:, j, None], weights)
            mean_controls.append(counts / len(LAYOUTS))
        matched = np.stack([cdf.counts(-margin[:, j], weights) for j, cdf in enumerate(self.matched)], axis=-1)
        matched = matched.reshape(2, len(weights), -1)

        for left, right in (pooled, bias, *mean_controls, matched):
            wins = (donor_n - right + .5 * (right - left)) / donor_n
            strict = np.where(margin.ravel() > 0, left, donor_n - right)
            prob = (strict + .5) / (donor_n + 1)
            yield wins.reshape(-1, *margin.shape), prob.reshape(-1, *margin.shape)


def win_score(gap):
    return (gap > 0) + .5 * (gap == 0)


def layout_source(docs, source, seed):
    rng = np.random.default_rng(seed)
    cells = []
    for model in MODELS:
        margin, post, _, error, letters = layout_arrays(docs, source, model, 'B_formal')
        _, _, shifts, donor_error, donor_letters = layout_arrays(docs, source, model, 'B_fit')
        cells.append((margin, post, error, letters,
                      [DonorForecasts(shifts[i], donor_error[i], donor_letters) for i in range(len(ARMS))]))
    target_n = len(cells[0][0])
    donor_n = len(cells[0][-1][0].average_errors)
    counts = np.r_[np.ones((1, donor_n), dtype=int),
                   rng.multinomial(donor_n, np.full(donor_n, 1 / donor_n), size=LAYOUT_DRAWS)]
    samples = np.r_[np.arange(target_n)[None, :], rng.integers(target_n, size=(LAYOUT_DRAWS, target_n))]
    interactions, losses = [], []
    for start in range(0, len(counts), 32):
        w = counts[start:start + 32]
        draw = samples[start:start + len(w)]
        draw_rows = np.arange(len(w))[:, None]
        by_model, by_model_loss = [], []
        for margin, post, error, letters, fits in cells:
            valid = margin != 0
            divisor = valid.sum(axis=1)
            keep = divisor[draw] > 0
            radius = np.sqrt(2 * (error ** 2).sum(axis=-1))
            iso = np.where(radius > 0, np.clip(.5 + .5 * margin / np.maximum(radius, 1e-300), 0, 1), win_score(margin))
            delta = [np.broadcast_to((win_score(post[0]) - win_score(post[1])) @ LAYOUT_WEIGHTS,
                                     (len(w), target_n)),
                     np.broadcast_to((iso[0] - iso[1]) @ LAYOUT_WEIGHTS, (len(w), target_n))]
            loss = []
            reversed_w4 = margin * post[0] < 0
            for (w4_win, prob), (w8_win, _) in zip(fits[0].predictions(margin, letters, w),
                                                 fits[1].predictions(margin, letters, w)):
                delta.append((w4_win - w8_win) @ LAYOUT_WEIGHTS)
                log_loss = -np.where(reversed_w4, np.log(prob), np.log1p(-prob))
                per_image = (log_loss * valid).sum(axis=-1) / np.maximum(divisor, 1)
                loss.append(per_image[draw_rows, draw].sum(axis=-1) / keep.sum(axis=-1))
            by_model.append(np.stack([d[draw_rows, draw].mean(axis=-1) for d in delta], axis=-1))
            by_model_loss.append(np.stack(loss, axis=-1))
        interactions.append(by_model[1] - by_model[0])
        losses.append(np.mean(by_model_loss, axis=0))
    return np.concatenate(interactions), np.concatenate(losses)


def layout_analysis():
    docs = load_layout()
    reports = []
    for i, source in enumerate(('visual4', 'vqa_v2')):
        print(f'Computing layout controls for {source}', flush=True)
        reports.append(layout_source(docs, source, 2026112310 + i))
    contrasts, losses = (np.mean(pair, axis=0) for pair in zip(*reports))
    result = {
        'letter_interaction': contrast_summary(contrasts[0], contrasts[1:], METHODS[1:],
                                               {'equal_energy', 'letter_bias', 'letter_row', 'cell_mean', 'layout_matched'}),
        'w4_log_loss': {name: estimate(losses[0, i], losses[1:, i]) for i, name in enumerate(METHODS[2:])},
        'w4_log_loss_reduction_vs_matched': {
            name: estimate(losses[0, i] - losses[0, -1], losses[1:, i] - losses[1:, -1])
            for i, name in enumerate(METHODS[2:-1])
        },
    }
    print(result, flush=True)
    return result


def heldout_analysis():
    data = source_inputs()
    labels = make_labels(data)
    names = ('energy', 'pooled_signed', 'letter_bias', 'pair_specific')
    reports, panels = {}, []
    for index, source in enumerate(('vqa_v2', 'chartqa')):
        item = data[source]
        donor = item['donor']
        bf = item['BF16']
        c, outcomes, order = labels[source]
        assert len(bf) == 256 and len(donor) == 128
        assert all(tuple(letters[k] for k in 'ABCD') == (0, 1, 2, 3) for letters in c.letter_maps)
        assert set(item['ids']).isdisjoint(item['donor_ids'])
        original = probabilities(bf, donor)[..., :2]
        np.testing.assert_allclose(original, item['locked_AB'], rtol=0, atol=1e-14)
        margin = bf[:, I] - bf[:, J]
        err = donor[:, 1] - donor[:, 0]
        signed = err[:, I] - err[:, J]
        shift = signed.mean(axis=0)
        pool = signed.ravel()
        residual = (signed - shift).ravel()
        baseline = ((len(donor) + 1) * original[..., 0] - .5) / len(donor)
        cutoff = -margin[..., None]

        def forecast(z):
            fraction = np.where(margin[..., None] > 0, z < cutoff, z > cutoff).mean(axis=-1)
            return (len(donor) * fraction + 8 * baseline + .5) / (len(donor) + 9)

        all_predictions = np.stack((original[..., 0], forecast(pool),
                                    forecast(shift[:, None] + residual), original[..., 1]), axis=-1)
        summary, losses = metrics(all_predictions[order], outcomes)
        rng = np.random.default_rng(2026112320 + index)
        sample = rng.integers(len(losses), size=(RANK_DRAWS, len(losses)))
        paired = np.r_[losses.mean(axis=0)[None, :], losses[sample].mean(axis=1)]
        panels.append(paired)
        reports[source] = {'images': summary['effective_images'], 'pairs': summary['pairs'],
                           'log_loss': dict(zip(names, summary['image_mean_logloss']))}
    paired = np.mean(panels, axis=0)
    reports['equal_source'] = {
        'log_loss': dict(zip(names, paired[0].tolist())),
        'loss_reduction_vs_pair_specific': {
            name: estimate(paired[0, i] - paired[0, -1], paired[1:, i] - paired[1:, -1])
            for i, name in enumerate(names[:-1])
        },
    }
    for i, source in enumerate(('vqa_v2', 'chartqa')):
        comparisons = panels[i]
        reports[source]['loss_reduction_vs_pair_specific'] = {
            name: estimate(comparisons[0, j] - comparisons[0, -1], comparisons[1:, j] - comparisons[1:, -1])
            for j, name in enumerate(names[:-1])
        }
    assert abs(paired[0, 0] - .314939) < 1e-6 and abs(paired[0, -1] - .294686) < 1e-6
    print('Held-out forecasts:', reports, flush=True)
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    ranking = ranking_analysis()
    sensitivity = ranking_sensitivity()
    heldout = heldout_analysis()
    layout = layout_analysis()
    for key, observed, control in [('RTN4-RTN8', 10.61, 11.70), ('RTN4-GPTQ4', 5.46, 4.39), ('RTN4-AWQ4', 2.95, 2.27)]:
        assert abs(100 * ranking[key]['observed']['point'] - observed) < .006
        assert abs(100 * ranking[key]['equal_energy']['contrast']['point'] - control) < .006
    for key, value in [('observed', 12.45), ('equal_energy', -.92), ('layout_matched', 10.92)]:
        result = layout['letter_interaction'][key]
        if key != 'observed':
            result = result['contrast']
        assert abs(100 * result['point'] - value) < .01, (key, result)
    assert abs(layout['w4_log_loss']['layout_matched']['point'] - .15275) < .00002
    result = {'status': 'retrospective_reanalysis_of_archived_scores',
              'rank_bootstrap_draws': RANK_DRAWS, 'layout_bootstrap_draws': LAYOUT_DRAWS,
              'ranking': ranking, 'ranking_sensitivity': sensitivity, 'layout': layout, 'heldout': heldout}
    args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
