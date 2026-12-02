"""Recount the old candidate pools and the independent AI2D capacity on the asset host."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
from zipfile import ZipFile

import numpy as np
import requests

import qira_v6_intake as old
import qira_v52_intake as ai2d


ROOT = Path('formal/rank_v62')
SPLIT = 'https://s3-us-east-2.amazonaws.com/prior-datasets/ai2d_test_ids.csv'


def prior():
    aliases, signatures = set(), set()
    for d in ('rank_v52','rank_v53','rank_v54','rank_v55','rank_v6'):
        folder = Path('formal') / d
        for file in sorted((folder/'provenance').glob('*.json')):
            rows = old.read(file)
            if isinstance(rows, dict):
                for row in rows.values():
                    if isinstance(row,dict):
                        aliases.update(row.get('component_upstream_ids',row.get('upstream_ids',[])))
        sources = [*folder.glob('ai2d_*.json'), *((folder/'rosters').glob('*.json'))]
        if d == 'rank_v55':
            sources += [folder/f.name for f in (folder/'provenance').glob('*.json')]
        for file in sorted(set(sources)):
            if not file.is_file():
                continue
            dct=old.read(file)
            for row in dct.get('rows',[]) if isinstance(dct,dict) else []:
                aliases.update(row.get('upstream_ids',[]))
                if 'question' in row and 'options' in row:
                    signatures.add(old.signature(row['question'],row['options']))
    return aliases, signatures


def recount_existing(aliases):
    candidate_rows, pixels, links = [], [], []
    for source in old.SOURCES:
        packet=old.read(old.ROOT/'candidates'/f'{source}.json')
        candidate_rows.extend(packet['rows'])
        pixels.append(np.load(old.ROOT/'candidates'/f'{source}_thumbs.npy',mmap_mode='r'))
        links.extend(packet['pairs'])
    cached=np.load(old.ROOT/'THUMBNAIL_PREMATCH.npz')
    groups,recount=old.cluster(candidate_rows,np.concatenate(pixels),cached['past'],links,cached)
    unused={source:Counter() for source in old.SOURCES}
    for group in groups.values():
        if any(aliases.intersection(row['upstream_ids']) for row in group):
            continue
        src=min({row['source'] for row in group},key=old.SOURCES.index)
        origin={row['split'] for row in group if row['source']==src}
        unused[src]['total']+=1
        unused[src]['with_official_holdout']+=bool(origin & {'val','test'})
        unused[src]['with_training_member']+='train' in origin
        unused[src]['mixed_train_holdout']+=('train' in origin and bool(origin & {'val','test'}))
    record={'status':'HISTORICAL_CANDIDATE_COMPONENTS_RECOUNTED','counts':unused,'recovered_cluster_statistics':recount,
            'scope':'v6 candidate construction and near-duplicate cache; new-source joins and v6.2 vote seed are pending'}
    old.save(ROOT/'OLD_RESERVE.json',record)
    print(json.dumps(record,ensure_ascii=False),flush=True)


def recount_ai2d(aliases, signatures):
    r=requests.get(SPLIT,timeout=12)
    r.raise_for_status()
    held={f'{int(x)}.png' for x in r.text.splitlines() if x.strip()}
    assert len(held)==982
    rows=[]
    rejects=Counter()
    archive=ai2d.INTAKE/'ai2d.zip'
    with ZipFile(archive) as z:
        paths={Path(n).name:n for n in z.namelist() if n.startswith('ai2d/images/') and n.endswith('.png')}
        for file in sorted(n for n in z.namelist() if n.startswith('ai2d/questions/') and n.endswith('.json')):
            d=json.loads(z.read(file))
            image=d['imageName']
            rejects['question_files']+=1
            if f'ai2d:{image}' in aliases:
                rejects['historical_identity']+=1
                continue
            for q, item in sorted(d['questions'].items()):
                choices=item['answerTexts']
                if (len(choices)!=4 or len(set(map(ai2d.canon,choices)))!=4 or not ai2d.valid_text(q,*choices)
                    or any(ai2d.CHOICE_LABEL.fullmatch(t) or ai2d.LIST_SHORTHAND.search(t) for t in choices)):
                    rejects['invalid_or_position_dependent_question']+=1
                    continue
                if old.signature(q,choices) in signatures:
                    rejects['historical_menu_signature']+=1
                    continue
                g=int(item['correctAnswer'])
                assert 0<=g<4 and image in paths
                rows.append({'source':'ai2d','image_id':image,'question':q,
                             'choices':[choices[g],*(x for i,x in enumerate(choices) if i!=g)],
                             'split':'test' if image in held else 'train',
                             'asset':(str(archive),paths[image]),'upstream_ids':[f'ai2d:{image}']})
    unique={row['image_id']:row for row in rows}
    values=list(unique.values())
    with ThreadPoolExecutor(max_workers=16) as pool:
        thumbs=dict(zip(unique,pool.map(old.thumb,values)))
    p=np.stack([thumbs[row['image_id']] for row in rows])
    # Add v6 allocated rows to the older historical pixel bank before screening.
    history=[np.load(old.ROOT/'THUMBNAIL_PREMATCH.npz')['past']]
    for source in old.SOURCES:
        old_rows=old.read(old.ROOT/'candidates'/f'{source}.json')['rows']
        old_pixels=np.load(old.ROOT/'candidates'/f'{source}_thumbs.npy',mmap_mode='r')
        exposed=[i for i,row in enumerate(old_rows) if aliases.intersection(row['upstream_ids'])]
        history.append(old_pixels[exposed])
    historical=np.concatenate(history)
    groups,recount=old.cluster(rows,p,historical,[])
    counts=Counter('with_official_test' if any(row['split']=='test' for row in group) else 'train_only'
                   for group in groups.values())
    record={'status':'WITHIN_SOURCE_AND_HISTORICAL_PIXELS_RECOUNTED','official_test_ids':len(held),
            'eligible_questions_after_identity_and_menu_checks':len(rows),'eligible_unique_images_before_pixels':len(unique),
            'candidate_components':counts,'rejections':rejects,'cluster_statistics':recount,
            'historical_pixel_records':len(historical),
            'remaining_check':'join the five other current source pools before freezing'}
    retained=[r for group in groups.values() for r in group]
    folder=ROOT/'candidates'
    folder.mkdir(exist_ok=True)
    old.save(folder/'ai2d.json',{'rows':retained,'pairs':[]})
    np.save(folder/'ai2d_pixels.npy',np.stack([thumbs[r['image_id']] for r in retained]))
    old.save(ROOT/'AI2D_RESERVE.json',record)
    print(json.dumps(record,ensure_ascii=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('pool',choices=('old','ai2d'))
    mode=p.parse_args().pool
    ROOT.mkdir(parents=True,exist_ok=True)
    aliases,signatures=prior()
    if mode=='old':
        recount_existing(aliases)
    else:
        recount_ai2d(aliases,signatures)
