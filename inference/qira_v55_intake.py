"""Reconstruct the untouched v5.4 reserves and freeze v5.5 draws before scoring."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import hypergeom

import qira_v52_intake as v52
import qira_v53_intake as v53
import qira_v54_intake as v54
from qira_v54_assets import valid
from qira_v54_graph import lower, self_test
from qira_v52_stats import read, write


ROOT = Path('formal/rank_v55')
P54 = Path('formal/rank_v54')
QUEUES = ('vqa_v1', 'visual4')
SEED = 2026112055
N, NB = 2048, 768


def rng(*parts):
    return np.random.default_rng(np.random.SeedSequence([SEED, *parts]))


def newest_history():
    _, question_signatures, option_signatures, denied, flickr, _ = v53.base_inputs()[2]
    for root in (v52.ROOT, v53.ROOT, P54):
        for phase in ('formal', 'engineering'):
            for file in sorted(root.glob(f'*_{phase}.json')):
                source = read(root / 'provenance' / file.name) if root == P54 else None
                for row in read(file)['rows']:
                    origin = source[row['sample_id']] if source is not None else row
                    denied.update(identity_aliases(origin['upstream_ids'],flickr))
                    stem = v52.canon(row['question'])
                    if len(stem.split()) >= 7:
                        question_signatures.add(stem)
                    option_signatures.add((stem, tuple(sorted(map(v52.canon,row['options'])))))
    latest = {}
    for p in sorted((P54 / 'provenance').glob('*.json')):
        latest.update({r['source_image']:r['upstream_ids'] for r in read(p).values()})
    with ThreadPoolExecutor(max_workers=12) as pool:
        recent_pixels = np.stack(list(pool.map(v52.path_thumb, map(Path, sorted(latest)))))
    return {'ids':denied, 'q':question_signatures, 'options':option_signatures,
            'latest_paths':len(latest), 'recent_pixels':recent_pixels, 'flickr':flickr}


def identity_aliases(identifiers,flickr):
    return set(identifiers) | {flickr[int(key[5:])] for key in identifiers
                              if key.startswith('coco:') and int(key[5:]) in flickr}


def vqa_reserve(history):
    raw, _, h0 = v53.base_inputs()
    lookup = v52.members({})['vqa_v1']
    rows, _ = v52.shortlist('vqa_v1', raw, lookup, h0)
    pixels = v53.thumbnails(rows, 'vqa')
    groups, _ = v52.cluster(rows, pixels, h0[0])
    assert len(groups) == 13404
    order = list(map(int,v52.rng(0,10).permutation(sorted(groups))))
    px = {row['group']: pixels[i] for i,row in enumerate(rows)}

    def partition(ids, h, start):
        eligible = [i for i in ids if all(h[3].isdisjoint(r['upstream_ids']) and all(
            q['signature'] not in h[2] and q['signature'][0] not in h[1] for q in r['options']) for r in groups[i])]
        candidates = [r for i in eligible for r in groups[i]]
        near = bad_images(candidates, px, h[0][start:])
        return [i for i in eligible if all(r['group'] not in near for r in groups[i])]

    h52 = v54.augment(h0,[v52.ROOT])
    v53_pool = partition(order[2080:],h52,len(h0[0]))
    assert len(v53_pool) == 11256
    h53 = v54.augment(h52,[v53.ROOT])
    v54_pool = partition(v53_pool[2080:],h53,len(h52[0]))
    assert len(v54_pool) == 9144
    old_draw = [v54_pool[i] for i in v54.rng(80).permutation(len(v54_pool))]
    old = provenance_ids('vqa_v1')
    assert all(any(old.intersection(r['upstream_ids']) for r in groups[i]) for i in old_draw[:2592])
    reserve = old_draw[2592:]
    assert len(reserve) == 6552
    return filtered(reserve, groups, px, history, 'vqa_v1'), groups, px


def provenance_ids(queue):
    return {identifier for part in ('formal','engineering')
            for row in read(P54/'provenance'/f'{queue}_{part}.json').values()
            for identifier in row['upstream_ids']}


def visual_reserve(history):
    _, _, h0 = v53.base_inputs()
    h = v54.augment(h0, [v52.ROOT,v53.ROOT,P54])
    (_, official), _, _ = v52.previous.official_annotations()
    options = defaultdict(list)
    for row in official:
        if not valid(row) or not h[3].isdisjoint(row['upstream_ids']):
            continue
        sig = v52.canon(row['question']), tuple(sorted(map(v52.canon,row['options'])))
        if sig not in h[2]:
            options[row['image_id']].append(row | {'signature':sig})
    candidates = []
    for image_id, rows in sorted(options.items()):
        file = P54/'intake'/'images'/'visual7w'/f'{image_id:012d}.jpg'
        assert file.is_file()
        candidates.append({'group':str(image_id),'file':file,'upstream_ids':rows[0]['upstream_ids'], 'options':rows})
    with ThreadPoolExecutor(max_workers=20) as pool:
        pixels = np.stack(list(pool.map(v52.path_thumb,(r['file'] for r in candidates))))
    groups, _ = v52.cluster(candidates,pixels,h[0])
    assert len(groups) == 10638
    old = provenance_ids('visual4') | provenance_ids('visual3')
    reserve = [i for i, members in groups.items() if all(old.isdisjoint(r['upstream_ids']) for r in members)]
    assert len(reserve) == 8014
    px = {row['group']: pixels[i] for i,row in enumerate(candidates)}
    return filtered(reserve,groups,px,history,'visual4'), groups, px


def bad_images(rows, pixels, history_pixels):
    stack = np.stack([pixels[r['group']] for r in rows])
    return {rows[i]['group'] for i,_,_ in v52.previous.close_pairs(stack,history_pixels)}


def filtered(reserve, groups, pixels, history, queue):
    exact = [i for i in reserve if all(history['ids'].isdisjoint(identity_aliases(r['upstream_ids'],history['flickr']))
             for r in groups[i])]
    near = bad_images([r for i in exact for r in groups[i]], pixels, history['recent_pixels'])
    result, exclusions = [], Counter(identities=len(reserve)-len(exact))
    for i in exact:
        if any(r['group'] in near for r in groups[i]):
            exclusions['thumbnail_neighbors'] += 1
            continue
        component = []
        for row in groups[i]:
            eligible = [q for q in row['options'] if q['signature'] not in history['options'] and
                        (queue != 'vqa_v1' or q['signature'][0] not in history['q'])]
            if eligible:
                component.append(row | {'options':eligible})
        if component:
            groups[i] = component
            result.append(i)
        else:
            exclusions['question_signatures'] += 1
    meta = {'queue':queue,'old_reserve':len(reserve),'effective_pool':len(result), 'excluded':dict(exclusions),
            'history_v54_paths':history['latest_paths']}
    print('POOL',meta,flush=True)
    write(ROOT/f'{queue}_SUPPORT.json',meta,locked=True)
    return sorted(result)


def visual_rows(groups, selected):
    rng_q, rng_g, rng_letter, rng_tie = (rng(53,i) for i in range(4))
    rows, grades = [], {}
    for i in selected:
        members = groups[i]
        image = members[int(rng_g.integers(len(members)))]; options = image['options']
        question = options[int(rng_q.integers(len(options)))]; native = question['options']
        order = list(map(int,rng_letter.permutation(4)))
        id_ = question['sample_id']; split = question['split']
        rows.append({'sample_id':id_,'source_image_id':str(question['image_id']),'image':str(image['file']),
                     'upstream_ids':sorted({x for r in members for x in r['upstream_ids']}), 'split':split,
                     'question':question['question'],'options':[native[o] for o in order],
                     'views':{'R':list(zip('ABCD',range(4)))}, 'tie_priority':list(map(int,rng_tie.permutation(4)))})
        grades[id_] = {'high_semantic':order.index(question['gold_original']),
                       'option_indices_in_native_source':order, 'split':split}
    return rows, grades


def power(ms, n, proportion):
    minimum = next((k for k in range((3*n+99)//100,n+1) if 50*lower(ms,n,k)>ms),n+1)
    count = int(proportion * ms)
    p = float(hypergeom.sf(minimum-1, ms, count, n)) if minimum <= n else 0.
    return {'pool':ms,'assumed_count':count,'min_saved':minimum,'power':p}


def main():
    history = newest_history()
    vqa = vqa_reserve(history)
    vg = visual_reserve(history)
    # Assign all shared identities to VQA before either source is sampled.
    vqa_rows = [r for i in vqa[0] for r in vqa[1][i]]
    vg_rows = [r for i in vg[0] for r in vg[1][i]]
    vqa_ids = identity_aliases({x for row in vqa_rows for x in row['upstream_ids']},history['flickr'])
    vqa_pixels = np.stack([vqa[2][r['group']] for r in vqa_rows])
    shared_pixels = bad_images(vg_rows,vg[2],vqa_pixels)
    visual_eligible = [i for i in vg[0] if all(vqa_ids.isdisjoint(r['upstream_ids']) and
                      r['group'] not in shared_pixels for r in vg[1][i])]
    write(ROOT/'CROSS_SOURCE_SCREEN.json',{'initial_visual_pool':len(vg[0]),'effective_visual_pool':len(visual_eligible),
          'removed_components':len(vg[0])-len(visual_eligible),'priority':'vqa_v1'},locked=True)
    vg = visual_eligible, vg[1], vg[2]
    pools = dict(zip(QUEUES,(vqa[0],vg[0])))
    capacity = all(len(p) >= N for p in pools.values())
    tests = ({str(p): {q: power(len(pools[q]), N, p) for q in QUEUES} for p in (.035,.04)} if capacity else {})
    joint = {p:a[QUEUES[0]]['power']*a[QUEUES[1]]['power'] for p,a in tests.items()}
    go = capacity and joint['0.035'] >= .80
    write(ROOT/'DESIGN_POWER.json', {'status':'PASS' if go else 'HOLD_CAPACITY_OR_POWER',
          'n':N,'n_bf16':NB,'scenario':tests,'joint':joint,'cpu_graph':self_test()},locked=True)
    if not go:
        return
    v54.ROOT, v54.INTAKE, v54.QUEUES, v54.rng = ROOT, ROOT/'intake', QUEUES, rng
    v52.INTAKE, v52.rng = ROOT/'intake', rng
    for j, (queue, (eligible, members, _)) in enumerate(zip(QUEUES,(vqa,vg))):
        draw = [eligible[i] for i in rng(55,j).permutation(len(eligible))[:N]]
        rows, gold = v52.materialize(queue,members,draw,0) if j == 0 else visual_rows(members,draw)
        v54.opaque(queue,'formal',rows,gold)
        manifest = read(ROOT/f'{queue}_formal.json')
        ids = [r['sample_id'] for r in manifest['rows']]
        pick = [ids[i] for i in rng(56,j).permutation(len(ids))[:NB]]
        selected = set(pick)
        write(ROOT/f'{queue}_bf16.json',{'rows':[r for r in manifest['rows'] if r['sample_id'] in selected],
              'selection_order':pick},locked=True)
        for phase in ('lookup','engineering'):
            obj = read(P54/f'{queue}_{phase}.json')
            write(ROOT/f'{queue}_{phase}.json',obj,locked=True)
    write(ROOT/'INPUT_LOCK.json',{'status':'FROZEN','seed':SEED,'queues':list(QUEUES),'groups_each':N,'bf16_each':NB,
          'priority_and_candidate_order_locked':True},locked=True)
    print('INPUT_LOCK',joint,flush=True)


if __name__ == '__main__':
    main()
