"""Read released paired score records and retain the original evaluation coordinates."""
from collections import defaultdict, Counter
from dataclasses import dataclass
from itertools import combinations
import json
from pathlib import Path
import re
import tarfile

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
CORE = ('BF16', 'RTN4', 'RTN8')
CONFIGS = {
    'v3': 'qira_v3_confirm*', 'v5.1': 'qira_v51_formal_RK*',
    'v5.2': 'qira_v52_formal*', 'v5.3': 'qira_v53_formal*',
    'v5.4': 'qira_v54_formal*', 'v5.5': 'qira_v55_formal*',
    'v6.1': 'V61_EVIDENCE*', 'v6.3': 'V63_EVIDENCE*', 'v6.4': 'V64_EVIDENCE*',
    'v6.5': 'V65_REMOTE_EVIDENCE*', 'v6.6': 'V66_REMOTE_EVIDENCE*',
    'v6.7': 'V67_REMOTE_EVIDENCE*', 'v6.8': 'V68_REMOTE_EVIDENCE*',
    'v6.9': 'V69_REMOTE_EVIDENCE*',
}
V1 = BASE/'实验结果数据_20261119'/'formal'/'rank'
SOURCES = ('vqa_v2','vizwiz','textvqa','chartqa','ai2d','scienceqa','vqa_v1','visual4','visual3',
           'visual7w','aokvqa','visdial','seed_v1','mmt')
LEGACY_SELECTED = {
    'v5.2': {'w4','truth'},
    'v5.3': {'pilot4','pilot8','screen4','truth'},
    'v5.4': {'pilot4','pilot8','screen4','truth','full'},
}


def read(path):
    return json.loads(path.read_bytes())


def save(name, payload):
    target = HERE/name
    tmp=target.with_suffix('.partial')
    tmp.write_text(json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    tmp.replace(target)


def version_dir(version):
    return next(BASE.glob(f'{version}执行_*'))


def archive_path(version):
    return next(version_dir(version).glob(CONFIGS[version]+'.tar.gz'))


def packet(version, choose=lambda _:True, path=None):
    out={}
    with tarfile.open(path or archive_path(version),'r|gz') as tar:
        for member in tar:
            name=member.name.removeprefix('./')
            if name.startswith('formal/rank_'):
                name='/'.join(name.split('/')[2:])
            if member.isfile() and name.endswith('.json') and choose(name):
                assert name not in out,name
                out[name]=json.load(tar.extractfile(member))
    return out


def score_ref(version, panel, model, arm, packet):
    a=packet.get(f'qualification/{model}/{arm}.json',{})
    if a.get('revision'):
        return a['revision']
    if version=='v6.5':
        return packet['FORMAL_LOCK.json']['qualified_configs'][model][arm]['revision']
    if version=='v6.7':
        if model=='qwen8':
            return packet_ref_v65(model,arm)
        return packet[f'qualification/e1/{model}/{arm}/vizwiz.json']['revision']
    if version=='v6.8':
        return packet['V68_E3_TARGET_LOCK.json']['score_configs'][model][arm]['revision']
    if version=='v6.4' and arm in ('GPTQ4','AWQ4'):
        return packet[f'qualification/{model}/BF16.json']['revision']
    raise KeyError((version,panel,model,arm))


def packet_ref_v65(model,arm):
    return packet('v6.5',lambda n:n=='FORMAL_LOCK.json')['FORMAL_LOCK.json']['qualified_configs'][model][arm]['revision']


def arm_path(version,arm):
    if arm=='BF16':
        return 'BF16 dense'
    if version=='v5.5':
        return f'RTN-Marlin native {arm}'
    if arm in ('GPTQ4','AWQ4'):
        return f'{version} packed CUDA {arm}'
    if arm in ('RTN4','RTN8'):
        return f'RTN {arm[-1]}'
    return f'{version} historical {arm}'


def source_name(panel):
    return next(s for s in SOURCES if re.search(rf'(^|_){s}(_|$)',panel))


def answer(key):
    if isinstance(key,dict):
        for field in ('gold','high_semantic'):
            if field in key:
                return int(key[field])
    if isinstance(key,str) and len(key)==1 and key in 'ABCD':
        return 'ABCD'.index(key)
    return int(key)


@dataclass
class Cohort:
    version: str
    source: str
    model: str
    panel: str
    view: str
    role: str
    evidence: str
    reference: str
    arms: dict
    revisions: dict
    ids: list
    clusters: list
    gold: np.ndarray
    labels: list
    letter_maps: list
    scores: dict
    annotations: list
    archive: str
    arm_coverage: dict

    @property
    def name(self):
        return '/'.join((self.version,self.source,self.model,self.panel,self.view,'+'.join(self.arms)))

    @property
    def k(self):
        return self.scores[self.reference].shape[1]


def convert(original, view):
    row=original['views'][view] if 'views' in original else original
    if 'semantic_logits' in row:
        z=row['semantic_logits']
        labels=tuple(range(len(z)))
        maps=row['letter_map']
        assert [z[maps[x]] for x in sorted(maps)]==row['printed_logits']
    else:
        printed=row['option_logits']
        maps=row.get('allowed_letter_to_semantic',row.get('letter_to_semantic',list(range(len(printed)))))
        if isinstance(maps,list):
            maps=dict(zip('ABCD',maps))
        labels=tuple(sorted(set(maps.values())))
        z=[printed[ord(next(a for a,b in maps.items() if b==lab))-ord('A')] for lab in labels]
    assert len(z) in (3,4) and np.isfinite(z).all()
    assert tuple(sorted(maps.values()))==labels
    return tuple(z),labels,tuple(sorted(maps.items())),str(original.get('image_group_id',original['sample_id']))


def add(index,revs,coordinate,arm,doc,known_revision=None):
    revision=doc.get('revision',doc.get('model_revision',known_revision))
    assert revision
    if arm in revs[coordinate]:
        assert revs[coordinate][arm]==revision,coordinate
    revs[coordinate][arm]=revision
    for row in doc.get('rows',doc.get('records',[])):
        for view in row.get('views',{row.get('view','R'):None}):
            key=(coordinate,view)
            scores=index[key][arm]
            ident=str(row['sample_id'])
            item=convert(row,view)
            if ident in scores:
                assert scores[ident]==item,(coordinate,arm,ident)
            scores[ident]=item


def build(index,revs,keys,version,payload,archive):
    out=[]
    for ((model,panel,role),view),arm_data in sorted(index.items()):
        reference='BF16' if 'BF16' in arm_data else 'W8' if 'W8' in arm_data else None
        if not reference:
            continue
        base=arm_data[reference]
        truth=keys[panel]
        all_arms=list(arm_data)
        alignment_groups={}
        for arm,records in arm_data.items():
            if arm == reference:
                continue
            ids=tuple(i for i in base if i in records and i in truth)
            if ids:
                alignment_groups.setdefault(ids,[]).append(arm)
        if version=='v5.5' and 'W8' in arm_data and 'W4' in arm_data:
            wide=arm_data['W8']
            ids=tuple(i for i in wide if i in arm_data['W4'] and i in truth)
            if len(ids)>len(base):
                alignment_groups[(None,*ids)]=['W4']
        for ids,other in alignment_groups.items():
            ref='W8' if ids[0] is None else reference
            ids=list(ids[1:] if ids[0] is None else ids)
            active=[ref,*other]
            first=arm_data[ref]
            nlabels={len(first[i][1]) for i in ids}
            for k in sorted(nlabels):
                used=[i for i in ids if len(first[i][1])==k]
                for arm in active:
                    assert all(first[i][1:]==arm_data[arm][i][1:] for i in used),(version,panel,view,arm)
                y=np.asarray([first[i][1].index(answer(truth[i])) if answer(truth[i]) in first[i][1] else -1 for i in used])
                tag=panel if len(nlabels)==1 else f'{panel}_K{k}'
                source=source_name(panel)
                data={a:np.asarray([arm_data[a][i][0] for i in used]) for a in active}
                status=payload[1](model,source,role,view)
                out.append(Cohort(version,source,model,tag,view,role,status,ref,
                            {a:arm_path(version,a) for a in active},
                            {a:revs[model,panel,role][a] for a in active},used,
                            [first[i][3] for i in used],y,[first[i][1] for i in used],
                            [dict(first[i][2]) for i in used],data,[truth[i] for i in used],archive,
                            {a:len(arm_data[a]) for a in all_arms}))
    return out


def historical_status(version):
    if version in ('v5.2','v5.3','v5.4'):
        return lambda m,s,r,v:'HISTORICAL_ADAPTIVE_FORMAL_COMPLETE_CASE'
    if version=='v5.1':
        return lambda m,s,r,v:'HISTORICAL_FORMAL_FULL_CANDIDATES' if v=='F' else 'HISTORICAL_FORMAL_RK_INTERVENTION'
    if version=='v6.5':
        return lambda m,s,r,v:'HISTORICAL_FORMAL' if m=='gemma4b' else 'HISTORICAL_FORMAL_BRIDGE'
    if version=='v6.7':
        return lambda m,s,r,v:'HISTORICAL_FORMAL' if m=='gemma4b' else 'HISTORICAL_FORMAL_BRIDGE'
    if version=='v6.8':
        return lambda m,s,r,v:'HISTORICAL_FORMAL_PREDICTION'
    if version=='v6.9':
        return lambda m,s,r,v:'DEVELOPMENT'
    return lambda m,s,r,v:'HISTORICAL_FORMAL'


def load_v1():
    docs=read(V1/'PUBLIC_EVIDENCE_KEYS.json')
    index=defaultdict(lambda:defaultdict(dict))
    rev=defaultdict(dict)
    for folder in sorted((V1/'scores').iterdir()):
        if '_confirm_' not in folder.name:
            continue
        prefix,model,arm=folder.name.rsplit('_',2)
        for f in sorted(folder.glob('[0-9]*.json')):
            add(index,rev,(model,prefix,'confirm'),arm,read(f))
    keys={p.split('/')[-1]:d for p,d in docs.items()}
    return build(index,rev,keys,'v1',(None,historical_status('v1')),str(V1.relative_to(BASE)))


def load_v51_full(keys):
    path=next(version_dir('v5.1').glob('qira_v51_formal_F*.tar.gz'))
    p=packet('v5.1',lambda n:n.startswith('scores/') and n.rsplit('/',1)[-1].removesuffix('.json').isdigit(),
             path=path)
    index=defaultdict(lambda:defaultdict(dict))
    revisions=defaultdict(dict)
    full_keys={}
    for name,doc in sorted(p.items()):
        _,panel,arm,_=name.split('/')
        full_keys[panel]=keys[panel.removesuffix('_F')]
        add(index,revisions,('qwen',panel,'formal_full_candidates'),arm,doc)
    return build(index,revisions,full_keys,'v5.1',(None,historical_status('v5.1')),str(path.relative_to(BASE)))


def load_version(version):
    def use(name):
        if not name.startswith('scores/'):
            return ('key' in name.lower() or 'LOCK' in name or 'qualification/' in name or name.startswith('predictor_configs/')
                    or name.endswith(('V69_DEVELOPMENT_INPUTS.json','A_RESULT.json')))
        if not name.rsplit('/',1)[-1].removesuffix('.json').split('_')[-1].isdigit():
            return False
        seg=name.split('/')
        if version=='v6.6':
            return False
        if version in ('v6.3','v6.4','v6.5','v6.7','v6.8'):
            return seg[1] in ('formal','prediction_formal')
        if version=='v6.9':
            return seg[1] in ('prediction_development','recipe_pilot')
        if version=='v6.1':
            return seg[-3] in ('A','B_formal')
        if version=='v5.5':
            return seg[-3]=='formal'
        if version in LEGACY_SELECTED:
            return seg[-3] in LEGACY_SELECTED[version] or bool(re.fullmatch(r'blind\d*',seg[-3]))
        return True
    p=packet(version,use)
    index=defaultdict(lambda:defaultdict(dict))
    rev=defaultdict(dict)
    keys={}
    if version=='v6.3':
        keys=p['custody/selected_formal_keys.json']
    if version in ('v6.4','v6.5'):
        keys=p['custody/RELEASED_KEYS.json']
    if version=='v6.7':
        keys=p['E1_KEYS_SELECTED.json']
    if version=='v6.8':
        keys={s['panel']:p['V68_E3_KEYS_SELECTED.json'][name]
              for name,s in p['V68_E3_TARGET_LOCK.json']['sources'].items()}
    if version in ('v3','v5.1') or version in LEGACY_SELECTED or version=='v5.5':
        keys={Path(name).stem.replace('_keys',''):data for name,data in p.items()
              if (name.startswith('keys/') and re.search(r'_(formal|confirm)\.json$',name))
              or (name.startswith('intake/') and name.endswith('_confirm_keys.json'))}
    if version=='v6.1':
        keys={Path(name).stem.removesuffix('_keys'):data for name,data in p.items()
              if name.startswith('private/') and name.endswith(('A_keys.json','B_formal_keys.json'))}
    if version=='v6.9':
        raw=p['V69_DEVELOPMENT_INPUTS.json']
        role=read(version_dir(version)/'V69_ROLE_LOCK.json')
        for s,d in raw['prediction'].items():
            keys[role['prediction'][s]['development']['panel']]=dict(zip(d['ids'],d['gold']))
        for s,d in raw['recipe'].items():
            keys[role['recipes'][s]['pilot']['panel']]=dict(zip(d['ids'],d['gold']))
    for name,doc in sorted(p.items()):
        if not name.startswith('scores/'):
            continue
        fields=name.split('/')
        if version=='v3':
            _,panel,model,arm,_=fields
            role='confirm_layout'
        elif version=='v5.1':
            _,panel,arm,_=fields
            model='qwen'
            role='formal_intervention'
            keys[panel]=keys[panel.removesuffix('_RK')]
        elif version in (*LEGACY_SELECTED,'v5.5','v6.1'):
            _,model,source,role,arm,_=fields
            if version=='v6.1':
                panel=f'{source}_{role}'
            else:
                panel=f'{source}_formal'
                if panel not in keys:
                    continue
                role='formal' if version=='v5.5' else 'released_adaptive'
        else:
            _,role,model,arm,shard=fields
            panel=shard.rsplit('_',1)[0]
        if panel not in keys:
            continue
        revision=None
        if 'revision' not in doc and 'model_revision' not in doc:
            if version=='v6.9':
                revision=(p[f'predictor_configs/{arm}.json'] if model=='qwen8' else
                          p[f'qualification/gemma4b/{arm}/{source_name(panel)}.json'])['revision']
            else:
                revision=score_ref(version,panel,model,arm,p)
        add(index,rev,(model,panel,role),arm,doc,revision)
    rel=str(archive_path(version).relative_to(BASE))
    result=build(index,rev,keys,version,(p,historical_status(version)),rel)
    if version=='v5.1':
        result.extend(load_v51_full(keys))
    return result


def load():
    docs=load_v1()
    for v in CONFIGS:
        if v!='v6.6':
            docs.extend(load_version(v))
    assert len({c.name for c in docs})==len(docs)
    return docs


def geometry(c,arm):
    b=c.scores[c.reference]
    q=c.scores[arm]
    pairs=np.asarray(list(combinations(range(c.k),2)))
    i,j=pairs.T
    ref=b[:,i]-b[:,j]
    post=q[:,i]-q[:,j]
    eps=q-b
    eps-=eps.mean(1,keepdims=True)
    all_ok=(c.gold>=0)[:,None]
    wrong=all_ok&(c.gold[:,None]!=i)&(c.gold[:,None]!=j)
    nonzero=wrong&(ref!=0)
    flip=nonzero&(ref*post<0)
    ties=nonzero&(post==0)
    energy=(eps**2).sum(1)
    stack=np.stack(list(c.scores.values()),axis=1)
    maxima=stack==stack.max(2,keepdims=True)
    top=stack.argmax(2)
    compared=stack[:,[0,list(c.scores).index(arm)]]
    one=(compared==compared.max(2,keepdims=True)).sum(2)==1
    stable=one.all(1)&(compared.argmax(2)[:,0]==compared.argmax(2)[:,1])
    common=maxima.sum(2).max(1)==1
    common&=(top==top[:,:1]).all(1)
    core=None
    if c.reference=='BF16' and {'RTN4','RTN8'}<=c.scores.keys():
        core_scores=np.stack([c.scores[a] for a in CORE],axis=1)
        head=core_scores.argmax(2)
        core=((core_scores==core_scores.max(2,keepdims=True)).sum(2)==1).all(1)&(head==head[:,:1]).all(1)
    if c.reference=='BF16' and {'W4','W8'}<=c.scores.keys():
        core=common.copy()
    return {'wrong':wrong,'valid':nonzero,'strict':flip,'tied':ties,'gap':ref,'post':post,
            'energy':energy,'error':eps,'stable':stable,'common':common,'core':core,
            'top_correct':(c.gold>=0)&(top[:,0]==c.gold)&(maxima[:,0].sum(1)==1),
            'top_wrong':(c.gold>=0)&(top[:,0]!=c.gold)&(maxima[:,0].sum(1)==1),'pairs':pairs}


if __name__=='__main__':
    for c in load():
        print(c.name,c.k,len(c.ids),len(set(c.clusters)),list(c.scores),c.revisions)
