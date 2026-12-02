"""Construct four-choice pools and freeze disjoint image and vote roles."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import re
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from scipy.spatial import cKDTree

import qira_v52_intake as v52
import qira_v53_intake as v53
import qira_v54_intake as v54
import qira_v55_intake as v55
from qira_v3_layouts import crossed
from qira_v6_assets import read, save


ROOT=Path('formal/rank_v6')
ASSET=ROOT/'assets'
V55=Path('formal/rank_v55')
COCO=Path('/root/autodl-pub/COCO14')
SOURCES=('visual4','vqa_v2','vizwiz')
SEED=2026112061
LETTERS='ABCD'
COMMAS=re.compile(r'(\d)(,)(\d)')
PERIODS=re.compile(r'(?!<=\d)(\.)(?!\d)')


def rng(*parts):
    return np.random.default_rng(np.random.SeedSequence([SEED,*parts]))


def archived(path, suffix='.json'):
    with ZipFile(path) as z:
        name=next(n for n in z.namelist() if n.endswith(suffix) and not n.startswith('__MACOSX'))
        with z.open(name) as f:
            return json.load(f)


@lru_cache(maxsize=1)
def vqa_normalization():
    return read(ROOT/'VQA_NORMALIZATION.json')


def normalize(text):
    initial=' '.join(text.lower().split())
    text=initial
    spec=vqa_normalization()
    for mark in spec['punct']:
        remove=(mark+' ' in initial or ' '+mark in initial or COMMAS.search(initial))
        text=text.replace(mark,'' if remove else ' ')
    text=PERIODS.sub('',text)
    if text in ('unsuitable','unsuitable image'):
        return 'unanswerable'
    digits=[spec['manualMap'].get(x,x) for x in text.split()]
    return ' '.join(spec['contractions'].get(x,x) for x in digits if x not in spec['articles'])


def category(question):
    q=v52.canon(question)
    if any(x in q for x in ('what color','which color','what colour','which colour')):
        return 'color'
    if q.startswith(('how many','what number','how much')):
        return 'number'
    if q.startswith(('is ','are ','does ','do ','can ','have ','has ','did ')):
        return 'yes/no'
    if any(x in q for x in ('does this say','what does it say','what does this read','what is written','read this')):
        return 'reading'
    return ' '.join(q.split()[:2])


def vote_row(src,split,qid,image,question,typ,raw,asset,upstream):
    assert len(raw)==10
    answers=[normalize(a['answer']) for a in raw]
    split_index=rng(60,SOURCES.index(src),int(qid)).permutation(10).tolist()
    picked=[answers[i] for i in split_index[:5] if answers[i]]
    votes=Counter(picked)
    more=sorted(votes,key=lambda v:(-votes[v],picked.index(v)))
    if len(more)<2 or votes[more[0]]<2 or votes[more[0]]==votes[more[1]]:
        return
    return {'qid':qid,'source':src,'image_id':str(image),'question':question,'type':typ,'split':split,
            'choices':more[:4],'build':dict(votes),'votes':[answers[i] for i in split_index[5:]],
            'vote_split':split_index,'asset':list(map(str,asset)),'upstream_ids':upstream,
            'unanswerable':more[0]=='unanswerable'}


def history(with_pixels=False):
    result=v55.newest_history()
    seen=set()
    paths=set()
    for file in sorted((V55/'provenance').glob('*.json')):
        for row in read(file).values():
            seen.update(v55.identity_aliases(row['upstream_ids'],result['flickr']))
            paths.add(Path(row['source_image']))
        for row in read(V55/file.name)['rows']:
            result['options'].add(signature(row['question'],row['options']))
    result['seen55']=seen
    result['ids'].update(seen)
    if with_pixels:
        old=v54.augment(v53.base_inputs()[2],[v52.ROOT,v53.ROOT])[0]
        with ThreadPoolExecutor(max_workers=16) as pool:
            new=np.stack(list(pool.map(v52.path_thumb,sorted(paths))))
        result['pixels']=np.concatenate((old,result['recent_pixels'],new)).astype(np.uint8)
    return result


def signature(question,options):
    return v52.canon(question),tuple(sorted(map(v52.canon,options)))


def fill(src, rows, hist):
    tally=Counter(construction_votes_eligible=len(rows))
    vocabulary=defaultdict(Counter)
    grouped=defaultdict(list)
    for r in rows:
        if hist['ids'].isdisjoint(r['upstream_ids']):
            grouped[r['image_id']].append(r)
        else:
            tally['historic_identity_questions']+=1
    representatives=[]
    for group in grouped.values():
        r=group[0]
        if r['split']=='train' and rng(61,SOURCES.index(src),int(r['qid'])).integers(16)==0:
            for candidate in group:
                vocabulary[candidate['type']].update(candidate['build'])
            representatives.append(r | {'vocab_only':True})
    used={r['image_id'] for r in representatives}
    wordlists={k:sorted(v,key=lambda w:(-v[w],w)) for k,v in vocabulary.items()}
    for img,group in grouped.items():
        if img in used:
            continue
        options=[]
        for r in group:
            choice=r['choices']
            full=choice+[w for w in wordlists.get(r['type'],[]) if w not in choice][:4-len(choice)]
            if len(full)!=4:
                tally['no_type_matched_fillers']+=1
            elif signature(r['question'],full) in hist['options']:
                tally['historic_question_with_choices']+=1
            else:
                tally['fully_constructible_questions']+=1
                options.append(r | {'choices':full})
        if options:
            i=rng(62,SOURCES.index(src),int(options[0]['qid'])).integers(len(options))
            representatives.append(options[i])
    tally['separate_vocabulary_images']=len(used)
    tally['constructible_images_before_pixel_dedup']=len(representatives)-len(used)
    return representatives,dict(tally)


def vqa(hist):
    rows=[]; links=[]; counts={}
    for part,n in (('Train',443757),('Val',214354)):
        label=archived(ASSET/f'v2_Annotations_{part}_mscoco.zip')['annotations']
        prompt={d['question_id']:d for d in archived(ASSET/f'v2_Questions_{part}_mscoco.zip')['questions']}
        assert len(label)==len(prompt)==n
        links.extend(archived(ASSET/f'v2_Complementary_Pairs_{part}_mscoco.zip'))
        split=part.lower(); y=split+'2014'
        for a in label:
            i=a['image_id']; q=a['question_id']; p=prompt[q]
            assert p['image_id']==i
            up=sorted(v55.identity_aliases([f'coco:{i}'],hist['flickr']))
            row=vote_row('vqa_v2',split,q,i,p['question'],a['question_type'],a['answers'],
                         (COCO/f'{y}.zip',f'{y}/COCO_{y}_{i:012d}.jpg'),up)
            if row:
                rows.append(row)
        counts[f'raw_{split}']=n
    result,more=fill('vqa_v2',rows,hist)
    return result,counts|more,links


def vizwiz(hist):
    rows=[]; counts={}
    original_index=read(ROOT/'VIZWIZ_ZIP_INDEX.json')
    for split,n in (('train',20523),('val',4319)):
        dataset=archived(ASSET/'vizwiz_Annotations.zip',f'{split}.json')
        assert len(dataset)==n
        archive=ASSET/f'vizwiz_{split}.zip'
        filenames={name:row[0] for name,row in original_index[split].items()}
        for a in dataset:
            image=a['image']; q=a['question']
            qid=int(Path(image).stem.split('_')[-1])+int(split=='val')*10**8
            r=vote_row('vizwiz',split,qid,image,q,category(q),a['answers'],(archive,filenames[image]),[f'vizwiz:{image}'])
            if r:
                rows.append(r)
        counts[f'raw_{split}']=n
    result,more=fill('vizwiz',rows,hist)
    return result,counts|more,[]


def visual(hist):
    with patch.object(v55,'write'):
        old, groups, _=v55.visual_reserve(v55.newest_history())
    kept=[i for i in old if all(hist['seen55'].isdisjoint(x['upstream_ids']) for x in groups[i])]
    assert (len(old),len(kept))==(8014,5966),(len(old),len(kept))
    rows=[]
    for i in kept:
        group=groups[i]; draw=rng(63,i)
        eligible=[(im,q) for im in group for q in im['options'] if q['signature'] not in hist['options']]
        if eligible:
            im,q=eligible[int(draw.integers(len(eligible)))]
            j=q['gold_original']
            opt=q['options']
            rows.append({'qid':q['sample_id'],'source':'visual4','image_id':str(q['image_id']),'question':q['question'],
                'type':category(q['question']),'split':q['split'],'choices':[opt[j],*[x for k,x in enumerate(opt) if k!=j]],
                'asset':[str(im['file'])],'upstream_ids':sorted({u for x in group for u in x['upstream_ids']}),
                'votes':None,'build':None,'unanswerable':False})
    return rows,{'raw_telling_qa':139868,'v55_reserve':len(old),'remaining_after_v55':len(kept),
                 'constructible_images_before_pixel_dedup':len(rows)},[]


def candidate_stage(src):
    rows,stats,links={'visual4':visual,'vqa_v2':vqa,'vizwiz':vizwiz}[src](history())
    save(ROOT/'candidates'/f'{src}.json',{'rows':rows,'counts':stats,'pairs':links})
    print('CANDIDATE',src,len(rows),stats,flush=True)


def thumb(row):
    a=row['asset']
    return v52.path_thumb(Path(a[0])) if len(a)==1 else v52.thumbnail(row)


def projection(pixels):
    return pixels.reshape(-1,4,2,4,2,3).sum(axis=(2,4)).reshape(-1,48)


def exact_pairs(a,reference=None):
    b=a if reference is None else reference
    tree=cKDTree(projection(b))
    projected=projection(a)
    for start in range(0,len(a),256):
        nearby=tree.query_ball_point(projected[start:start+256],576,p=1,workers=12)
        for j,indices in enumerate(nearby):
            i=start+j
            possible=np.asarray(indices if reference is not None else [k for k in indices if k>i],dtype=int)
            if len(possible):
                distances=np.abs(b[possible].astype(np.int16)-a[i]).sum(axis=1)
                yield from ((i,int(k)) for k in possible[distances<=576])


def cluster(rows,pixels,past,links,cached=None):
    parent=list(range(len(rows)))
    def find(i):
        while i!=parent[i]:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    def union(i,j):
        a,b=sorted((find(i),find(j)))
        parent[b]=a
    seen={}; vqa_ids={}
    for i,row in enumerate(rows):
        keys=list(row['upstream_ids'])
        if not row.get('vocab_only'):
            keys.append(signature(row['question'],row['choices']))
        for k in keys:
            union(i,seen.setdefault(k,i))
        if row['source']=='vqa_v2':
            vqa_ids[row['qid']]=i
    links_kept=0
    for a,b in links:
        if a in vqa_ids and b in vqa_ids:
            union(vqa_ids[a],vqa_ids[b]); links_kept+=1
    near=0
    if cached is None:
        for i,j in exact_pairs(pixels):
            union(i,j); near+=1
        historical_rows={i for i,_ in exact_pairs(pixels,past)}
    else:
        prefix=int(cached['prefix'])
        assert prefix==sum(r['source']!='vizwiz' for r in rows)
        for i,j in cached['internal']:
            union(int(i),int(j)); near+=1
        extra=pixels[prefix:]
        for i,j in exact_pairs(extra,pixels[:prefix]):
            union(prefix+i,j); near+=1
        for i,j in exact_pairs(extra):
            union(prefix+i,prefix+j); near+=1
        historical_rows=set(map(int,cached['old_rows']))|{prefix+i for i,_ in exact_pairs(extra,past)}
    historic={find(i) for i in historical_rows}
    vocab={find(i) for i,r in enumerate(rows) if r.get('vocab_only')}
    black=historic|vocab
    groups=defaultdict(list)
    for i,r in enumerate(rows):
        if find(i) not in black:
            groups[find(i)].append(r)
    return groups,{'selected_complementary_links':links_kept,'near_pixel_links':near,'historical_components':len(historic),
                   'vocabulary_components':len(vocab),'independent_components':len(groups)}


def stage_image(row,ident):
    p=ROOT/'images'/f'{ident}.jpg'
    p.parent.mkdir(parents=True,exist_ok=True)
    if not p.exists():
        asset=row['asset']
        if len(asset)==1:
            p.symlink_to(Path(asset[0]).resolve())
        elif row['source']=='vizwiz' and not Path(asset[0]).exists():
            # The immutable roster and its required byte ranges can be
            # registered while the published archive is still being staged.
            return str(p)
        else:
            part=p.with_suffix('.partial')
            part.write_bytes(v52.payload(Path(asset[0]),asset[1]))
            part.replace(p)
    return str(p)


def layout(gold, draw):
    x,y=map(int,draw.permutation([j for j in range(4) if j!=gold])[:2])
    letter=LETTERS[int(draw.integers(3))]; line=int(draw.integers(3))
    spare=sorted(set(range(3))-{line})
    others=draw.permutation(sorted(set(LETTERS)-{'D',letter})).tolist()
    semantics=draw.permutation(sorted(set(range(4))-{x,y})).tolist()
    return crossed(x,y,letter,line,dict(zip(spare,zip(others,semantics)))),[x,y]


def publish(row,ident,role,draw):
    order=draw.permutation(4).tolist()
    options=[row['choices'][j] for j in order]
    gold=order.index(0)
    views={'R':list(zip(LETTERS,range(4)))}
    focus=None
    if role in ('power','formal') and row['source']!='vizwiz':
        other,focus=layout(gold,draw)
        views.update(other)
    v=row['votes']
    key={'gold':gold,'eval_votes':[options.index(x) if x in options else -1 for x in v] if v else None,
         'direction_pair':focus,'type':row['type'],'unanswerable':row['unanswerable'],
         'construction_counts':row['build'],'vote_split':row.get('vote_split')}
    question=row['question']
    if role=='lookup':
        options=draw.permutation(['copper','silver','iron','gold']).tolist()
        correct=int(draw.integers(4))
        question=f'Find the option with the exact text "{options[correct]}". Return its printed letter.'
        key={'gold':correct}
    return {'sample_id':ident,'image_group_id':ident,'image':stage_image(row,ident),
            'question':question,'options':options,'views':views}, key


def thumbnails_for(src,rows):
    loc=ROOT/'candidates'/f'{src}_thumbs.npy'
    if loc.exists():
        x=np.load(loc)
        if src=='vizwiz' and (ROOT/'VIZWIZ_THUMBNAIL_NAMES.json').is_file():
            names=read(ROOT/'VIZWIZ_THUMBNAIL_NAMES.json')
            assert len(names)==len(set(names))==len(x)==len(rows)
            i={name:j for j,name in enumerate(names)}
            x=x[[i[r['image_id']] for r in rows]]
    else:
        with ThreadPoolExecutor(max_workers=18) as pool:
            x=np.stack(list(pool.map(thumb,rows))).astype(np.uint8)
        tmp=loc.with_name(loc.stem+'.partial.npy')
        np.save(tmp,x)
        tmp.replace(loc)
    assert x.shape==(len(rows),192),x.shape
    return x


def prematch():
    a=[]
    for src in SOURCES[:2]:
        rows=read(ROOT/'candidates'/f'{src}.json')['rows']
        a.append(thumbnails_for(src,rows))
    pixels=np.concatenate(a)
    past=history(with_pixels=True)['pixels']
    print('PREMATCH_HISTORY',len(pixels),len(past),flush=True)
    inner=np.asarray(list(exact_pairs(pixels)),dtype=np.int32).reshape(-1,2)
    print('PREMATCH_INTERNAL',len(inner),flush=True)
    old_rows=np.asarray(sorted({i for i,_ in exact_pairs(pixels,past)}),dtype=np.int32)
    staging=ROOT/'THUMBNAIL_PREMATCH.partial.npz'
    np.savez(staging,prefix=len(pixels),internal=inner,old_rows=old_rows,past=past)
    staging.replace(ROOT/'THUMBNAIL_PREMATCH.npz')
    print('PREMATCH_DONE',len(old_rows),flush=True)


def freeze():
    assert not (ROOT/'INPUT_LOCK.json').exists(), 'the input assignments were already frozen'
    cache=ROOT/'THUMBNAIL_PREMATCH.npz'
    cached=np.load(cache) if cache.exists() else None
    past=history(with_pixels=True)['pixels'] if cached is None else cached['past']
    counts={}; rows=[]; links=[]; thumbnails=[]
    for src in SOURCES:
        d=read(ROOT/'candidates'/f'{src}.json')
        counts[src]=d['counts']
        rows.extend(d['rows'])
        links.extend(d['pairs'])
        x=thumbnails_for(src,d['rows'])
        thumbnails.append(x)
        print('THUMBS',src,len(x),flush=True)
    groups,stats=cluster(rows,np.concatenate(thumbnails),past,links,cached)
    queues=defaultdict(list)
    for group in groups.values():
        src=min({r['source'] for r in group},key=SOURCES.index)
        queues[src].append([r for r in group if r['source']==src])
    phases=('lookup','engineering','fit','power','formal')
    viz_images={}
    for s,src in enumerate(SOURCES):
        group=queues[src]
        sequence=rng(64,s).permutation(len(group)).tolist()
        n_cal=42 if src=='vizwiz' else 43
        calibration=[i for i in sequence if any(r['split']=='train' for r in group[i])][:n_cal]
        assert len(calibration)==n_cal
        taken=set(calibration)
        remaining=[i for i in sequence if i not in taken]
        allocated={'calibration':calibration}
        for role,n in zip(phases,(16,32,256,128,2048)):
            allocated[role],remaining=remaining[:n],remaining[n:]
        counts[src]['dedup_groups']=len(group)
        counts[src]['allocated']={role:len(ids) for role,ids in allocated.items()}
        counts[src]['unused']=len(remaining)
        all_types=Counter(); rosters={}
        for role_index,(role,indices) in enumerate(allocated.items()):
            draw=rng(65,s,role_index)
            outputs=[]; provenance={}; role_keys={}
            for j,i in enumerate(indices):
                options=group[i] if role!='calibration' else [r for r in group[i] if r['split']=='train']
                row=options[int(draw.integers(len(options)))]
                ident=f'{src}_{role}_{j:05d}'
                public,key=publish(row,ident,role,draw)
                outputs.append(public)
                role_keys[ident]=key
                if 'type' in key:
                    all_types[key['type']]+=1
                if src=='vizwiz':
                    viz_images[ident]={'image_id':row['image_id'],'split':row['split']}
                provenance[ident]={'qid':row['qid'],'image_id':row['image_id'],'split':row['split'],'asset':row['asset'],
                    'component_upstream_ids':sorted({u for r in group[i] for u in r['upstream_ids']})}
            rosters[role]=outputs
            save(ROOT/'rosters'/f'{src}_{role}.json',{'rows':outputs})
            save(ROOT/'provenance'/f'{src}_{role}.json',provenance)
            save(ROOT/'private'/f'{src}_{role}_keys.json',role_keys)
        subset={}
        for n in (1024,1536,2048):
            if len(rosters['formal'])>=n:
                subset[str(n)]=[rosters['formal'][i]['sample_id'] for i in rng(66,s,n).permutation(n)[:n//2]]
        if src!='vizwiz' and len(rosters['power'])==128:
            subset['power_layouts']=[rosters['power'][i]['sample_id'] for i in rng(67,s).permutation(128)[:64]]
        if src!='vizwiz' and len(rosters['formal'])>=1024:
            subset['formal_layouts']=[rosters['formal'][i]['sample_id'] for i in rng(68,s).permutation(1024)[:256]]
        save(ROOT/'rosters'/f'{src}_subsets.json',subset)
        counts[src]['types']=dict(all_types)
        print('FROZEN',src,counts[src]['allocated'],flush=True)
    save(ROOT/'VIZWIZ_SELECTED_IMAGES.json',viz_images)
    save(ROOT/'INPUT_LOCK.json',{'status':'FROZEN','seed':SEED,'sources':counts,'dedup_audit':stats,
         'evaluation_votes_separate':True,'available_common_N':min(x['allocated']['formal'] for x in counts.values())})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('task',choices=(*SOURCES,'freeze','prematch',*(f'thumb_{src}' for src in SOURCES)))
    op=p.parse_args().task
    if op.startswith('thumb_'):
        src=op.removeprefix('thumb_')
        rows=read(ROOT/'candidates'/f'{src}.json')['rows']
        print('THUMBS',src,thumbnails_for(src,rows).shape,flush=True)
    elif op=='freeze':
        freeze()
    elif op=='prematch':
        prematch()
    else:
        candidate_stage(op)
