"""Reconstruct the strong-support vote estimands in sealed and prospective panels."""
from functools import lru_cache
from itertools import combinations
import json
from pathlib import Path, PurePosixPath
import sys
import tarfile

import numpy as np

HERE = Path(__file__).resolve().parent
LOCAL = HERE.name.startswith('v6.4')
if LOCAL:
    sys.path.insert(0, str(next(HERE.parent.glob('v6.3执行_*'))))
from qira_v63_stats import CORE, MODELS, PRIORITIES, draws, rankings, save
from qira_v63_vote_output import vote_ledger


HUMAN = ('vqa_v2', 'vizwiz', 'textvqa')
SPLITS = tuple(combinations(range(5), 3))


@lru_cache(maxsize=4096)
def check_split(vote_values):
    v = np.asarray(vote_values)
    c = np.zeros(5)
    d = c.copy()
    for train in SPLITS:
        for i in set(range(5))-set(train):
            if v[i] < 0:
                continue
            matches = (v[list(train)]==v[i]).sum()
            c[i] += matches>=2
            d[i] += matches==3
    c /= 4
    d /= 4
    n = np.array([np.count_nonzero(v==x) if x>=0 else 0 for x in v])
    assert np.array_equal(c, np.asarray([0,0,0,.5,1,1])[n])
    assert np.array_equal(d, np.asarray([0,0,0,0,.25,1])[n])
    return n, c, d


def vote_analysis(ids, z, keys, detailed=True):
    indexed = {i: keys[i] for i in ids}
    ledger = vote_ledger(ids, z, indexed)
    views = [check_split(tuple(row['five_vote_semantics'])) for row in ledger]
    n, w, strong = np.asarray(views).transpose(1,0,2)
    votes = np.asarray([x['five_vote_semantics'] for x in ledger])
    stable = np.asarray([x['stable_by_model'] for x in ledger])
    s = np.asarray([np.asarray(x['loss_count_of_24'])+np.asarray(x['gain_count_of_24']) for x in ledger])
    p = np.asarray([np.asarray(x['pure_loss_count_of_24'])+np.asarray(x['pure_gain_count_of_24']) for x in ledger])
    diff = (np.stack((s,p),axis=-1)[:,:,0]-np.stack((s,p),axis=-1)[:,:,1])*stable[...,None,None]/24
    vectors = (diff*w[:,None,:,None]).mean(axis=(1,2))
    unanimous = (diff*strong[:,None,:,None]).mean(axis=(1,2))
    tiers = np.stack([(diff*(n==k)[:,None,:,None]).mean(axis=(1,2)) for k in range(6)],axis=1)
    assert np.allclose(tiers.sum(1),diff.mean(axis=(1,2)))
    result = {'n': len(ids), 'effect': diff.mean(axis=(0,1,2)).tolist(), 'tiers': tiers.mean(0).tolist(),
              'strong_screen': vectors.mean(0).tolist(), 'unanimous_screen': unanimous.mean(0).tolist(),
              'sparse_images': [int(np.count_nonzero(np.round(vectors[:,k],13))) for k in range(2)],
              'outside_vote_fraction': float(np.mean(votes<0)), 'stability': stable.mean(0).tolist()}
    if detailed:
        votes_per_answer = (votes[...,None] == np.arange(4)).sum(1)
        result['opportunity_counts'] = np.bincount(votes_per_answer.ravel(),minlength=6).tolist()
        result['in_menu_vote_denominators'] = [int(((n==i)&(votes>=0)).sum()) for i in range(6)]
        change = np.zeros((len(ids),2,6,3,2),dtype=np.int32)
        gold = np.asarray([r['gold'] for r in ledger])
        for order in PRIORITIES:
            rank = rankings(z, order)[...,1]
            prior = rank[...,0]
            for j in (1,2):
                after = rank[...,j]
                changed = (prior!=after) & stable
                pn = np.take_along_axis(votes_per_answer[:,None],prior[...,None],axis=-1)[...,0]
                an = np.take_along_axis(votes_per_answer[:,None],after[...,None],axis=-1)[...,0]
                pure = (prior!=gold[:,None]) & (after!=gold[:,None])
                for k in range(6):
                    for l, (a, b, cond) in enumerate(((prior,after,changed),(after,prior,changed),(after,prior,changed & pure))):
                        level = pn if l==0 else an
                        change[:,:,k,l,j-1] += cond & (level==k)
        result['candidate_second_displacements_by_support'] = (change.sum(0)/24).tolist()
        result['displacement_axes'] = ['model', 'vote_count', ['removed','added','added_pure'], 'quant_arm']
        collected = {}
        for tag in ('loss','gain','pure_loss','pure_gain'):
            table = np.asarray([r[tag+'_count_of_24'] for r in ledger])/24
            table *= stable[...,None,None]
            collected[tag] = np.stack([(table*((votes>=0)&(n==k))[:,None,None,:]).mean(axis=(0,3)) for k in range(6)],axis=1).tolist()
        result['stable_vote_rates_all_five_votes'] = collected
    return vectors,result


def inner_doc(tar, member):
    with tar.extractfile(member) as fp:
        return json.load(fp)


def historical_panels():
    v61 = next(HERE.parent.glob('v6.1执行_*/*EVIDENCE*.tar.gz'))
    v63 = next(HERE.parent.glob('v6.3执行_*/*EVIDENCE*.tar.gz'))
    out = {}
    with tarfile.open(v61, 'r|gz') as bundle:
        z = {}
        lock, keys = None, {}
        for m in bundle:
            p = PurePosixPath(m.name)
            if not m.isfile() or p.suffix != '.json':
                continue
            if p.name=='V61_LOCK.json':
                lock=inner_doc(bundle,m)['source']
            if p.parts[0]=='private' and p.name in {f'{k}_A_keys.json' for k in HUMAN[:2]}:
                s=p.name.removesuffix('_A_keys.json')
                keys[s]=inner_doc(bundle,m)
                for k in keys[s].values():
                    k['votes']=k['eval_votes']
            if len(p.parts)==6 and p.parts[0]=='scores' and p.stem.isdigit():
                _, model,source,role,arm,_=p.parts
                if model in MODELS and role=='A' and source in HUMAN[:2] and arm in CORE:
                    z.setdefault((source,model,arm),{}).update({r['sample_id']:r['semantic_logits'] for r in inner_doc(bundle,m)['rows']})
        for s in HUMAN[:2]:
            ids=lock[s]['A']
            values=np.asarray([[[z[s,m,a][k] for a in CORE] for m in MODELS] for k in ids])
            out[s]=(ids,values,keys[s])
    with tarfile.open(v63,'r|gz') as bundle:
        index={}
        for m in bundle:
            p=PurePosixPath(m.name)
            if not m.isfile() or p.suffix!='.json':
                continue
            if p.name=='FORMAL_LOCK.json':
                lock=inner_doc(bundle,m)
            if p.name=='selected_formal_keys.json':
                keys=inner_doc(bundle,m)['textvqa_common_formal_reserve']
            if len(p.parts)==5 and p.parts[:2]==('scores','formal') and p.name.startswith('textvqa_common_formal_reserve_'):
                _,_,model,arm,_=p.parts
                if model in MODELS and arm in CORE:
                    index.setdefault((model,arm),{}).update({r['sample_id']:r['semantic_logits'] for r in inner_doc(bundle,m)['rows']})
        ids=lock['selected_ids']['textvqa_common_formal_reserve']['phi']
        z=np.asarray([[[index[m,a][k] for a in CORE] for m in MODELS] for k in ids])
        out['textvqa']=(ids,z,keys)
    return out


def vote_power(data, sizes, base=643010):
    means=[v.mean(0) for v in data]
    resamples=[]
    for i,(v,n,mean) in enumerate(zip(data,sizes,means)):
        resamples.append((draws(v-mean,n,base+i),draws(v-mean,n,base+100000+i)+.75*mean))
    error=np.stack([r[0] for r in resamples],axis=1).mean(1)
    crit=np.quantile(error,.9875,axis=0)
    effects=np.stack([r[1] for r in resamples],axis=1)
    total=effects.mean(1)
    passed=(total[:,0]>=.005) & (total[:,0]>crit[0]) & ((effects[:,:,0]>0).sum(1)>=2)
    second=(total[:,1]>crit[1]) & ((effects[:,:,1]>0).sum(1)>=2)
    return {'n':list(sizes),'strong_s_power':float(np.mean(passed)),'joint_power':float(np.mean(passed&second)),
            'critical_difference':crit.tolist(), 'centered_around_shrunken_pilot':True, 'resamples_per_batch':10_000}


def history(path):
    data={s:vote_analysis(*args) for s,args in historical_panels().items()}
    power=[vote_power([data[s][0] for s in HUMAN],[256]*3),vote_power([data[s][0] for s in HUMAN],[1280,1280,512])]
    out={'status':'HISTORICAL_REPLAY_PASS','models':MODELS,'sources':{k:v[1] for k,v in data.items()}, 'power':power}
    expected = [[2.754,.742,1.084,.029],[3.507,.749,1.426,.140],[2.129,.620,1.011,.225]]
    for s,e in zip(HUMAN,expected):
        summary=data[s][1]
        np.testing.assert_allclose(100*np.asarray([*summary['effect'],*summary['strong_screen']]),e,atol=.001,rtol=0)
    save(path,out)
    print('HISTORICAL_STRONG_VOTES',power,flush=True)


if __name__=='__main__':
    history(HERE/'HISTORICAL_VOTES.json')
