"""Apply cross-source identity, menu, pair and pixel exclusions before assigning roles."""
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import qira_v6_intake as old
from qira_v62_reserve import prior


ROOT=Path('formal/rank_v62')
ORDER=('vqa_v2','vizwiz','textvqa','ai2d','chartqa','visual4')
GRID=(256,512,768,1024,1536)
DEV={'vqa_v2':904,'vizwiz':472,'textvqa':432,'ai2d':472,'chartqa':472,'visual4':432}


def packet(src):
    if src=='visual4':
        folder=old.ROOT/'candidates'
        d=old.read(folder/'visual4.json')
        img=np.load(folder/'visual4_thumbs.npy',mmap_mode='r')
    elif src in ('chartqa','textvqa'):
        prefix='V62_'+src.upper()
        d=old.read(Path(prefix+'_CANDIDATES.json'))
        data=Path(prefix+'_PIXELS.npz') if src=='chartqa' else Path('TEXTVQA_SCREEN_PIXELS.npz')
        with np.load(data,allow_pickle=False) as f:
            lookup=dict(zip(f['ids'].tolist(),f['pixels']))
        img=np.stack([lookup[row['image_id']] for row in d['rows']])
    else:
        d=old.read(ROOT/'candidates'/f'{src}.json')
        img=np.load(ROOT/'candidates'/f'{src}_pixels.npy',mmap_mode='r')
        if src in ('vqa_v2','vizwiz'):
            assert old.read(ROOT/f'{src}_PIXEL_QA.json')['status']=='PIXELS_COMPLETE'
    assert img.shape==(len(d['rows']),192)
    return d,img


def historical_pixels(identities):
    banks=[np.load(old.ROOT/'THUMBNAIL_PREMATCH.npz')['past']]
    for src in old.SOURCES:
        packet=old.read(old.ROOT/'candidates'/f'{src}.json')
        images=np.load(old.ROOT/'candidates'/f'{src}_thumbs.npy',mmap_mode='r')
        represented=[i for i,row in enumerate(packet['rows']) if identities.intersection(row['upstream_ids'])]
        banks.append(images[represented])
    return np.concatenate(banks)


def formal_cap(src,counts):
    if counts['train_only']<DEV[src]:
        return 0
    holdout=counts['official_holdout']
    if src in ('chartqa','ai2d'):
        holdout+=counts['train_only']-DEV[src]
    if src=='vqa_v2':
        holdout//=2
    return max((n for n in GRID if n<=holdout),default=0)


def run():
    exposed,signatures=prior()
    raw,pixels,links=[],[],[]
    before=Counter()
    blocked=Counter()
    for src in ORDER:
        d,img=packet(src)
        pixels.append(img)
        links.extend(d['pairs'])
        for row in d['rows']:
            identity=bool(exposed.intersection(row['upstream_ids']))
            menu=not row.get('vocab_only') and old.signature(row['question'],row['choices']) in signatures
            if identity or menu:
                # A rejected row still anchors its whole near-duplicate component.
                row=row|{'vocab_only':True}
                blocked[src]+=1
            before[src]+=int(not row.get('vocab_only'))
            raw.append(row)
        print('JOIN_INPUT',src,len(d['rows']),flush=True)
    history=historical_pixels(exposed)
    groups,details=old.cluster(raw,np.concatenate(pixels),history,links)
    assigned=defaultdict(list)
    counts={src:Counter(official_holdout=0,train_only=0) for src in ORDER}
    for group in groups.values():
        src=min({r['source'] for r in group},key=ORDER.index)
        local=[r for r in group if r['source']==src]
        fixed={x for r in group for x in r['upstream_ids']}
        assert not fixed.intersection(exposed)
        held=any(r['split'] in ('val','test') for r in local)
        if held:
            counts[src]['official_holdout']+=1
        elif all(r['split']=='train' for r in local):
            counts[src]['train_only']+=1
        else:
            counts[src]['other_split']+=1
        assigned[src].append({'rows':local,'component_upstream_ids':sorted(fixed),'official_holdout':held})
    caps={src:{'frozen_candidate_capacity':formal_cap(src,counts[src]),'components':counts[src]} for src in ORDER}
    report={'status':'CROSS_SOURCE_CAPACITY_RECOUNT','source_order':ORDER,'before_own_history_and_pixel_join':before,
            'history_anchors':blocked,'historical_pixel_count':len(history),'components':details,'capacity':caps,
            'score_accessed':False,'formal_roles_allocated':False}
    for src in ORDER:
        old.save(ROOT/'joined'/f'{src}.json',assigned[src])
    old.save(ROOT/'V62_CAPACITY_AFTER_JOIN.json',report)
    print(report,flush=True)


if __name__=='__main__':
    run()
