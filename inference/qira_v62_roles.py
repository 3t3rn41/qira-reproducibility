"""Freeze role assignments and balanced lookup/layout maps after the cross-source gate."""
from collections import Counter
import itertools
from pathlib import Path

import numpy as np

from qira_v6_assets import read,save
from qira_v3_layouts import assignments,crossed
from qira_v62_join import DEV,ORDER


ROOT=Path('formal/rank_v62')
SEED=2026112162
LETTERS='ABCD'
CALIBRATION={'vqa_v2','vizwiz','ai2d','chartqa'}
LAYOUT={'vqa_v2','visual4'}
CORE_ROLES={'lookup':16,'engineering':32,'fit':256,'pilot':128}
ROLES=(*CORE_ROLES,'calibration','formal_reserve')
WORD_LIST=('copper','silver','iron','gold')


def draw(*namespace):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([SEED,*namespace])))


def choose_rows(groups,source,seed,allowed):
    rows=[]
    for group in groups:
        selection=[r for r in group['rows'] if r['split'] in allowed]
        assert selection
        row=selection[int(seed.integers(len(selection)))]
        rows.append(row|{'component_upstream_ids':group['component_upstream_ids']})
    return rows


def pick_groups(src,groups,cap):
    source_index=ORDER.index(src)
    perm=draw(source_index,7,0).permutation(len(groups))
    ordered=[groups[i] for i in perm]
    train=[g for g in ordered if all(r['split']=='train' for r in g['rows'])]
    held=[g for g in ordered if g['official_holdout']]
    assert len(train)>=DEV[src]
    position=0
    out={}
    if src in CALIBRATION:
        out['common_calibration']=choose_rows(train[:40],src,draw(source_index,7,1),{'train'})
        position=40
    if src!='visual4':
        for i,(role,n) in enumerate(CORE_ROLES.items(),start=2):
            out['common_'+role]=choose_rows(train[position:position+n],src,draw(source_index,7,i),{'train'})
            position+=n
    if src in LAYOUT:
        for i,(role,n) in enumerate(CORE_ROLES.items(),start=8):
            out['layout_'+role]=choose_rows(train[position:position+n],src,draw(source_index,7,i),{'train'})
            position+=n
    assert position==DEV[src]
    formal_sources=('val','test')
    if src!='visual4':
        use=held[:cap]
        extra=cap-len(use)
        assert extra==0 or src in ('ai2d','chartqa')
        out['common_formal_reserve']=choose_rows(use,src,draw(source_index,7,15),set(formal_sources))
        if extra:
            more=train[position:position+extra]
            assert len(more)==extra
            out['common_formal_reserve']+=choose_rows(more,src,draw(source_index,7,16),{'train'})
        held=held[len(use):]
    if src in LAYOUT:
        assert len(held)>=cap
        out['layout_formal_reserve']=choose_rows(held[:cap],src,draw(source_index,7,17),set(formal_sources))
    return out


def arrange(row,sample_id,arm,role,seed,want=None,cross=None):
    if role=='lookup':
        term=WORD_LIST[int(seed.integers(4))]
        others=[w for w in WORD_LIST if w!=term]
        others=seed.permutation(others).tolist()
        others.insert(want,term)
        question=f"Read the answer choices and return the uppercase letter labeling the exact word '{term}'."
        options=others
        key={'gold':want}
    else:
        question=row['question']
        perm=seed.permutation(4).tolist()
        options=[row['choices'][i] for i in perm]
        gold=perm.index(0)
        key={'gold':gold}
        if row.get('votes') is not None:
            key.update(votes=[options.index(x) if x in options else -1 for x in row['votes']],
                       raw_answers_in_official_order=row['raw_answers_in_official_order'],
                       normalized_answers_in_official_order=row['normalized_answers_in_official_order'],
                       vote_split=row['vote_split'],unanswerable=row['unanswerable'])
            assert len(key['votes'])==5 and sorted(key['vote_split'])==list(range(10))
    views={'R':[[letter,i] for i,letter in enumerate(LETTERS)]}
    if arm=='layout':
        g=key['gold']
        a,b=map(int,seed.permutation([i for i in range(4) if i!=g])[:2])
        k,r=cross
        remaining_lines=sorted(set(range(3))-{r})
        other_letters=seed.permutation(sorted(set('ABC')-{k})).tolist()
        other_semantics=seed.permutation(sorted(set(range(4))-{a,b})).tolist()
        views.update(crossed(a,b,k,r,dict(zip(remaining_lines,zip(other_letters,other_semantics)))))
        key['direction_pair']=[a,b]
    public={'sample_id':sample_id,'image_group_id':sample_id,'image':str(ROOT/'images'/f'{sample_id}.jpg'),
            'question':question,'options':options,'views':views}
    provenance={'split':row['split'],'image_id':row['image_id'],'asset':row['asset'],
                'upstream_ids':row['upstream_ids'],'component_upstream_ids':row['component_upstream_ids']}
    return public,key,provenance


def run():
    capacity=read(ROOT/'V62_CAPACITY_AFTER_JOIN.json')
    assert capacity['status']=='CROSS_SOURCE_CAPACITY_RECOUNT'
    assert not (ROOT/'V62_ROLE_LOCK.json').exists()
    capped={src:capacity['capacity'][src]['frozen_candidate_capacity'] for src in ORDER}
    failed=[src for src,x in capped.items() if not x]
    if failed:
        hold={'status':'HOLD_ROLE_CAPACITY','failed_sources':failed,
              'clevr_eligibility_check_allowed':len(failed)==1 and failed[0] in ('ai2d','chartqa'),
              'candidate_capacity':capped}
        save(ROOT/'V62_ROLE_HOLD.json',hold)
        print(hold,flush=True)
        return
    occupied=set()
    records={}
    for src in ORDER:
        src_index=ORDER.index(src)
        groups=read(ROOT/'joined'/f'{src}.json')
        partitions=pick_groups(src,groups,capped[src])
        records[src]={}
        for compound,rows in partitions.items():
            arm,role=compound.split('_',1)
            role_index=ROLES.index(role)
            seed=draw(src_index,8,0 if arm=='common' else 1,role_index)
            labels=seed.permutation(np.repeat(np.arange(4),4)).tolist() if role=='lookup' else [None]*len(rows)
            grid=assignments(len(rows),seed) if arm=='layout' else [None]*len(rows)
            rosters,truth,origins=[],{},{}
            for i,(row,letter,cell) in enumerate(zip(rows,labels,grid)):
                new=set(row['component_upstream_ids'])
                assert new and occupied.isdisjoint(new)
                occupied.update(new)
                sample=f'{src}_{compound}_{i:05d}'
                public,key,exposure=arrange(row,sample,arm,role,seed,letter,cell)
                rosters.append(public)
                truth[sample]=key
                origins[sample]=exposure
            if role=='lookup':
                assert Counter(x['gold'] for x in truth.values())=={i:4 for i in range(4)}
            filename=f'{src}_{compound}.json'
            save(ROOT/'rosters'/filename,{'rows':rosters})
            save(ROOT/'private'/(filename.removesuffix('.json')+'_keys.json'),truth)
            save(ROOT/'provenance'/filename,origins)
            records[src][compound]={'n':len(rosters),'origin_splits':Counter(r['split'] for r in rows)}
    result={'status':'ROLE_RESERVES_FROZEN','seed':SEED,'selected_formal_sample_size':None,'capacity':capped,
            'phase_counts':records,'unique_component_aliases_in_assignment':len(occupied),
            'calibration_training_only_and_textvqa_excluded':True,'evaluation_keys_released_to_scorers':False}
    save(ROOT/'V62_ROLE_LOCK.json',result)
    print(result,flush=True)


if __name__=='__main__':
    run()
