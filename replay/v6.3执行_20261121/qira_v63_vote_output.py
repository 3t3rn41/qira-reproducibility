"""Export per-vote counts from the released TextVQA scoring cohort."""
import numpy as np

from qira_v63_stats import CORE, MODELS, PRIORITIES, ROOT, rankings, read, results, save


def vote_ledger(ids, z, keys):
    votes = np.asarray([keys[k]['votes'] for k in ids])
    gold = np.asarray([keys[k]['gold'] for k in ids])
    top = z.argmax(axis=-1)
    unique = (z == z.max(axis=-1, keepdims=True)).sum(axis=-1) == 1
    stable = unique.all(-1) & (top == top[..., :1]).all(-1)
    coverage = np.zeros((*z.shape[:3], 5), np.uint8)
    loss = np.zeros((*z.shape[:2], 2, 5), np.uint8)
    gain, pure_loss, pure_gain = (np.zeros_like(loss) for _ in range(3))
    for order in PRIORITIES:
        r = rankings(z, order)
        included = (r[..., :2, None] == votes[:, None, None, None, :]).any(-2)
        out = included[..., :1, :] & ~included[..., 1:, :]
        into = ~included[..., :1, :] & included[..., 1:, :]
        pure = ((r[..., :1, 1] != gold[:, None, None]) & (r[..., 1:, 1] != gold[:, None, None]))[..., None]
        coverage += included
        loss += out
        gain += into
        pure_loss += out & pure
        pure_gain += into & pure
    return [{'sample_id': ident, 'gold': int(gold[i]), 'five_vote_semantics': votes[i].tolist(),
             'stable_by_model': stable[i].tolist(), 'coverage_count_of_24': coverage[i].tolist(),
             'loss_count_of_24': loss[i].tolist(), 'gain_count_of_24': gain[i].tolist(),
             'pure_loss_count_of_24': pure_loss[i].tolist(), 'pure_gain_count_of_24': pure_gain[i].tolist()}
            for i, ident in enumerate(ids)]


if __name__ == '__main__':
    lock = read(ROOT/'FORMAL_LOCK.json')
    name = 'textvqa_common_formal_reserve'
    ids = lock['selected_ids'][name]['phi'][:lock['h2_n']]
    assert lock['h2_n'] and read(ROOT/'KEY_RELEASE.json')['status'] == 'SEALED_PREDICTIONS_RELEASE_KEYS_ONCE'
    keys = read(ROOT/'custody/selected_formal_keys.json')[name]
    z = results('formal', name, ids, MODELS)
    ledger = vote_ledger(ids, z, keys)
    save(ROOT/'custody/H2_RELEASED_VOTE_LEDGER.json', {'models': MODELS, 'arms': CORE,
          'comparison_arms': CORE[1:], 'priority_orders': len(PRIORITIES), 'rows': ledger})
