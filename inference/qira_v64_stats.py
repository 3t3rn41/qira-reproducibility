"""Paired family, recipe and majority-vote estimands and gate receipts."""
import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
if HERE.name.startswith('v6.4'):
    sys.path.insert(0,str(next(HERE.parent.glob('v6.3执行_*'))))
from qira_v63_stats import draws
from qira_v64_votes import HUMAN, vote_analysis, vote_power

ROOT=Path('formal/rank_v64')
V63=Path('formal/rank_v63')
OLD=Path('formal/rank_v62')
SOURCES=('vqa_v2','vizwiz','textvqa','chartqa')
ROUTES={'gemma4b':('vqa_v2','textvqa','chartqa'),'phi':HUMAN}
ARMS=('BF16','RTN4','RTN8')
ALL=(*ARMS,'GPTQ4','AWQ4')
GRID=(256,384,512)
CONTRAST=np.array([[1,-1,0],[1,0,-1],[0,1,-1]])
REPS=10000
ALPHA=.0125
ALPHA_ROUTE=.00625


def read(p):
    return json.loads(p.read_bytes())


def save(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_suffix('.tmp')
    temp.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
    temp.replace(p)


def scoreboard(root,stage,model,arm,name,ids,views=('R',)):
    index={}
    for offset in range(0,len(ids),32):
        f=root/'scores'/stage/model/arm/f'{name}_{offset:05}.json'
        for r in read(f)['rows']:
            coordinate=r['sample_id'],r['view']
            assert coordinate not in index and len(set(r['tokens']))==4
            assert all(r['semantic_logits'][r['letter_map'][a]]==z for a,z in zip('ABCD',r['printed_logits']))
            index[coordinate]=r['semantic_logits']
    z=np.asarray([[index[s,v] for v in views] for s in ids])
    assert np.isfinite(z).all()
    return z


def development(name,model,arm,views=('R',)):
    ids=[r['sample_id'] for r in read(OLD/'rosters'/f'{name}.json')['rows']]
    reuse=('_common_' in name and ((model=='qwen8' and arm in ARMS) or (model=='phi' and name.startswith('textvqa'))))
    stage='fit' if name.endswith('_fit') else 'pilot'
    return scoreboard(V63 if reuse else ROOT,stage if reuse else 'development',model,arm,name,ids,views)


def pilot(source,models,arms=ARMS):
    name=f'{source}_common_pilot'
    ids=[r['sample_id'] for r in read(OLD/'rosters'/f'{name}.json')['rows']]
    keys=read(OLD/'private'/f'{name}_keys.json')
    z=np.array([[development(name,m,a)[:,0] for a in arms] for m in models]).transpose(2,0,1,3)
    return ids,z,{k:keys[k] for k in ids}


def grid_counts(sources,n):
    return [min(n,256 if s=='chartqa' else 512) for s in sources]


def rank_terms(z,gold):
    unique=(z==z.max(-1,keepdims=True)).sum(-1)==1
    first=z.argmax(-1)
    stable=unique.all(-1)&(first==first[:,:1]).all(-1)
    usable=np.zeros(len(z),dtype=int)
    old_ties=usable.copy()
    flips=np.zeros((len(z),z.shape[1]-1),dtype=int)
    ties=flips.copy()
    gap_records=[]
    for a,b in combinations(range(4),2):
        pair=(gold!=a)&(gold!=b)
        d=z[:,:,a]-z[:,:,b]
        nonzero=pair&(d[:,0]!=0)
        usable+=nonzero
        old_ties+=pair&~nonzero
        flips+=nonzero[:,None]&(d[:,:1]*d[:,1:]<0)
        ties+=nonzero[:,None]&(d[:,1:]==0)
        gap_records.append((d,pair))
    rates=flips/np.maximum(usable[:,None],1)
    valid=stable&(usable>0)
    def summary(mask):
        return {'n':int(mask.sum()),'rates':rates[mask].mean(0).tolist() if mask.any() else None}
    signed=np.stack([r[0] for r in gap_records],axis=1)
    wrong=np.stack([r[1] for r in gap_records],axis=1)
    widths=np.abs(signed[...,0])
    band=np.digitize(widths,[.25,.5,1,2])+1
    band[widths==0]=0
    actual=wrong[...,None]&(signed[...,:1]*signed[...,1:]<0)
    changed=wrong[...,None]&(np.sign(signed[...,:1])!=np.sign(signed[...,1:]))
    bins={}
    for tag,active in [('all_images',np.ones(len(z),dtype=bool)),('common_stable',valid)]:
        table=[]
        for j in range(6):
            keep=wrong&active[:,None]&(band==j)
            table.append({'pairs':int(keep.sum()),'strict_flips':actual[keep].sum(0).tolist(),
                          'including_tie_changes':changed[keep].sum(0).tolist()})
        bins[tag]=table
    return rates,valid,{'images':len(z),'stable_effective':summary(valid),'common_unique_first':int(stable.sum()),
           'conditional_first_correct':summary(valid&(first[:,0]==gold)), 'conditional_first_wrong':summary(valid&(first[:,0]!=gold)),
           'all_images_reversals':rates.mean(0).tolist(),'full_stable_contribution':(rates*valid[:,None]).mean(0).tolist(),
           'old_ties':int(old_ties.sum()),'new_ties':ties.sum(0).tolist(),'wrong_comparable_pairs':int(usable.sum()),
           'pairwise_unique_first_agreement':(unique[:,:1]&unique[:,1:]&(first[:,:1]==first[:,1:])).mean(0).tolist(),
           'wrong_pair_gap_bins':bins,'gap_bin_labels':['zero','below_0.25','0.25_to_0.5','0.5_to_1','1_to_2','2_or_more']}


def ratio(packets):
    return np.divide(packets[...,0],packets[...,1],out=np.zeros(packets.shape[:-1]),where=packets[...,1]>0)


def family(ids,z,keys):
    gold=np.array([keys[k]['gold'] for k in ids])
    x,desc,metrics,selected=[],[],[],[]
    for j in range(z.shape[1]):
        r,keep,d=rank_terms(z[:,j],gold)
        effect=r[:,0]-r[:,1]
        x.append(np.column_stack([effect*keep,keep]))
        desc.append(d)
        metrics.append(effect)
        selected.append(keep)
    hold=selected[0]&selected[1]
    difference=metrics[1]-metrics[0]
    pair_interval=None
    if hold.any():
        observations=np.column_stack([difference*hold,hold])
        point=float(difference[hold].mean())
        re=ratio(draws(observations,len(hold),645170))-point
        pair_interval=[float(point-np.quantile(re,q)) for q in (.99375,.00625)]
    return np.hstack(x),{'counts':desc,'joint_stable_n':int(hold.sum()),
                         'paired_candidate_minus_qwen':float(difference[hold].mean()) if hold.any() else None,
                         'paired_descriptive_interval':pair_interval}


def family_sim(panel,sizes,seed):
    point=np.array([ratio(x.mean(0).reshape(2,2)) for x in panel])
    sims,power,counts=[],[],[]
    for i,(a,n) in enumerate(zip(panel,sizes)):
        x=draws(a,n,seed+i).reshape(REPS,2,2)
        y=draws(a,n,seed+100000+i).reshape(REPS,2,2)
        sims.append(ratio(x)-point[i])
        power.append(ratio(y)-.25*point[i])
        counts.append((y[:,:,1]*n>=63.9999).all(1))
    x,y=np.stack(sims,axis=1),np.stack(power,axis=1)
    crit=np.quantile(x,1-ALPHA_ROUTE,axis=0)
    macro=np.quantile(x.mean(1),1-ALPHA_ROUTE,axis=0)
    passed=(y>crit).all((1,2)) & ((y.mean(1)-macro)>.02).all(1) & np.stack(counts,axis=1).all(1)
    return {'n':list(sizes),'power':float(passed.mean()),'source_critical':crit.tolist(),'macro_critical':macro.tolist()}


def method(ids,z,keys):
    gold=np.array([keys[k]['gold'] for k in ids])
    rates,valid,desc=rank_terms(z[:,0],gold)
    return np.column_stack([(rates[:,(0,2,3)]@CONTRAST.T)*valid[:,None],valid]),desc


def moments(rows,n,seed=None):
    quantity,denom=rows[:,:-1],rows[:,-1]
    if seed is None:
        p=denom.mean()
        mean=quantity.mean(0)/max(p,1.e-10)
        var=(quantity-denom[:,None]*mean).var(axis=0,ddof=1)/(max(p,1.e-10)**2*n)
        return mean,var,p*n
    rng=np.random.Generator(np.random.PCG64(seed))
    w=rng.multinomial(n,np.repeat(1/len(rows),len(rows)),size=REPS)
    share=w@denom/n
    p=np.maximum(share,1.e-10)
    q=w@quantity/n
    mean=q/p[:,None]
    var=(w@(quantity**2)/n-2*mean*q+mean**2*share[:,None])/(p[:,None]**2*(n-1))
    return mean,np.maximum(var,0),share*n


def sim_interval(panel,sizes,seed):
    fitted=[moments(a,n) for a,n in zip(panel,sizes)]
    pt=np.mean([x[0] for x in fitted],axis=0)
    se=np.sqrt(np.sum([x[1] for x in fitted],axis=0))/len(panel)
    draws_=[moments(a,n,seed+i) for i,(a,n) in enumerate(zip(panel,sizes))]
    rr=np.mean([x[0] for x in draws_],axis=0)
    ss=np.sqrt(np.sum([x[1] for x in draws_],axis=0))/len(panel)
    keep=np.stack([x[2]>=63.9999 for x in draws_],axis=1).all(1)
    if not keep.any():
        return pt,se,None
    piv=np.divide(np.abs(rr-pt),ss,out=np.zeros_like(ss),where=ss>0)
    return pt,se,float(np.quantile(piv[keep].max(1),1-ALPHA))


def method_sim(panel,sizes,seed):
    pt,_,cut=sim_interval(panel,sizes,seed)
    if cut is None:
        return {'n':sizes,'difference_power':0.,'equivalence_power':0.}
    x=[moments(a,n,seed+100000+i) for i,(a,n) in enumerate(zip(panel,sizes))]
    errors=np.mean([v[0] for v in x],axis=0)-pt
    width=cut*np.sqrt(np.sum([v[1] for v in x],axis=0))/len(x)
    shift=.75*pt+errors
    valid=np.stack([v[2]>=63.9999 for v in x],axis=1).all(1)
    return {'n':sizes,'difference_power':float((((shift-width>.01)|(shift+width<-.01)).any(1)&valid).mean()),
            'equivalence_power':float((((errors-width>-.01)&(errors+width<.01)).all(1)&valid).mean()),
            'max_t':cut,'pilot_differences':pt.tolist()}


def eligible(model,sources,arms):
    for arm in arms:
        p=ROOT/'qualification'/model/f'{arm}.json'
        if not p.is_file() or not all(read(p)['sources'].get(s,{}).get('pass') for s in sources):
            return False
    return True


def planning():
    out={}
    for branch,sources,models,arms,func,sim,goal,seed in [
        *((m,s,('qwen8',m),ARMS,family,family_sim,('power',),644100+i*2000) for i,(m,s) in enumerate(ROUTES.items())),
        ('E2',SOURCES,('qwen8',),ALL,method,method_sim,('difference_power','equivalence_power'),644200),
        ('E4',HUMAN,('qwen8','phi'),ARMS,vote_analysis,vote_power,('strong_s_power',),643010-256),
    ]:
        if not all(eligible(m,sources,arms) for m in models):
            out[branch]={'status':'HOLD_QUALIFICATION'}
            continue
        p={s:func(*pilot(s,models,arms)) for s in sources}
        data=[x[0] for x in p.values()]
        power=[sim(data,grid_counts(sources,n),seed+n) for n in GRID]
        ok=next(((x,k) for x in power for k in goal if x[k]>=.8),None)
        out[branch]={'status':'PASS_POWER' if ok else 'HOLD_POWER','design':power,
                     'selected':ok[0] if ok else None,'registered_goal':ok[1] if ok else None,
                     'development':{s:x[1] for s,x in p.items()}}
    save(ROOT/'PRIMARY_POWER.json',out)
    print('PRIMARY_POWER',{k:(v['status'],None if not v.get('selected') else v['selected']['n']) for k,v in out.items()},flush=True)


def register():
    base=read(ROOT/'ROLE_LOCK.json')
    decisions=read(ROOT/'PRIMARY_POWER.json') | read(ROOT/'MECHANISM_POWER.json')
    branches={}
    targets=defaultdict(lambda:defaultdict(dict))
    specs=[*((m,s,('qwen8',m),ARMS) for m,s in ROUTES.items()), ('E2',SOURCES,('qwen8',),ALL),
           ('E3_common',SOURCES,('qwen8',),ARMS),('E3_layout',('vqa_v2_layout',),('qwen8',),ARMS),
           ('E4',HUMAN,('qwen8','phi'),ARMS)]
    for branch,sources,models,arms in specs:
        chosen=decisions[branch].get('selected')
        if chosen is None:
            continue
        branches[branch]={}
        for s,n in zip(sources,chosen['n']):
            panel=base['panels'][s]
            name=panel['roster']
            ids=panel['ids'][:n]
            assert len(ids)==n
            branches[branch][s]={'panel':name,'n':n}
            for m in models:
                for arm in arms:
                    previous=targets[name][m].get(arm,[])
                    targets[name][m][arm]=ids if len(ids)>len(previous) else previous
    status='READY_FOR_SCORING' if targets else 'HOLD_ALL_BRANCHES'
    receipt={'status':status,'branches':branches,'predictions':targets,'formal_bootstrap_n':REPS,
             'held':{k:v['status'] for k,v in decisions.items() if not v.get('selected')},'formal_keys_read':0}
    dst=ROOT/'FORMAL_LOCK.json'
    if dst.exists():
        assert read(dst)==receipt
    else:
        save(dst,receipt)
    print('FORMAL_LOCK',status,branches,flush=True)


def seal_keys():
    lock=read(ROOT/'FORMAL_LOCK.json')
    assert lock['status']=='READY_FOR_SCORING'
    confirmed={}
    for panel,entries in lock['predictions'].items():
        views=('D_last','D_inner','K_last','K_inner') if '_layout_' in panel else ('R',)
        for model,arms in entries.items():
            for arm,ids in arms.items():
                z=scoreboard(ROOT,'formal',model,arm,panel,ids,views)
                assert z.shape==(len(ids),len(views),4)
                confirmed[f'{panel}/{model}/{arm}']=len(ids)*len(views)
    receipt={'status':'ALL_REGISTERED_PREDICTIONS_VALIDATED','endpoint_count':sum(confirmed.values()),'by_cell':confirmed}
    if (ROOT/'KEY_RELEASE.json').exists():
        assert read(ROOT/'KEY_RELEASE.json')==receipt
    else:
        released={}
        for panel,entries in lock['predictions'].items():
            selected=sorted({k for cfg in entries.values() for ids in cfg.values() for k in ids})
            available=read(OLD/'private'/f'{panel}_keys.json')
            released[panel]={k:available[k] for k in selected}
        save(ROOT/'custody/RELEASED_KEYS.json',released)
        save(ROOT/'KEY_RELEASE.json',receipt)
    print('SEALED_BEFORE_KEYS',receipt['endpoint_count'],flush=True)


def cohort(spec,models,arms=ARMS,views=('R',)):
    lock=read(ROOT/'FORMAL_LOCK.json')
    n,panel=spec['n'],spec['panel']
    locked=lock['predictions'][panel]
    ids=locked[models[0]][arms[0]][:n]
    keys=read(ROOT/'custody/RELEASED_KEYS.json')[panel]
    assert all(locked[m][a][:n]==ids for m in models for a in arms)
    cube=np.array([[scoreboard(ROOT,'formal',m,a,panel,ids,views) for a in arms] for m in models]).transpose(2,0,1,3,4)
    return ids,(cube[:,:,:,0] if views==('R',) else cube),{k:keys[k] for k in ids}


def conclude():
    assert read(ROOT/'KEY_RELEASE.json')['status']=='ALL_REGISTERED_PREDICTIONS_VALIDATED'
    lock=read(ROOT/'FORMAL_LOCK.json')['branches']
    result={}
    for m in ROUTES:
        if m not in lock:
            continue
        values={s:family(*cohort(spec,('qwen8',m))) for s,spec in lock[m].items()}
        data=[x[0] for x in values.values()]
        point=np.array([ratio(x.mean(0).reshape(2,2)) for x in data])
        deviations=np.stack([ratio(draws(x,len(x),645100+i).reshape(REPS,2,2))-point[i] for i,x in enumerate(data)],axis=1)
        low=point-np.quantile(deviations,1-ALPHA_ROUTE,axis=0)
        macro=point.mean(0)-np.quantile(deviations.mean(1),1-ALPHA_ROUTE,axis=0)
        passes=(low>0).all() and (macro>.02).all() and all((x[:,1::2].sum(0)>=64).all() for x in data)
        result[m]={'status':'PASS' if passes else 'FAIL','source_points':point.tolist(),'source_lower':low.tolist(),
                   'macro':point.mean(0).tolist(),'macro_lower':macro.tolist(),'sources':{s:x[1] for s,x in values.items()}}
    if 'E2' in lock:
        values={s:method(*cohort(spec,('qwen8',),ALL)) for s,spec in lock['E2'].items()}
        data=[x[0] for x in values.values()]
        pt,se,cut=sim_interval(data,[len(x) for x in data],645200)
        result['E2']={'status':'HOLD_STABILITY','sources':{s:x[1] for s,x in values.items()}}
        if cut is not None and all(x[:,-1].sum()>=64 for x in data):
            intervals=np.column_stack((pt-se*cut,pt+se*cut))
            verdict=['PRACTICAL_DIFFERENCE' if lo>.01 or hi<-.01 else 'PRACTICALLY_CLOSE' if lo>-.01 and hi<.01 else 'INCONCLUSIVE'
                     for lo,hi in intervals]
            result['E2'].update(status='COMPLETE',contrasts=['RTN4-GPTQ4','RTN4-AWQ4','GPTQ4-AWQ4'],points=pt.tolist(),
                                simultaneous_intervals=intervals.tolist(),max_t=cut,verdicts=verdict)
    if 'E4' in lock:
        values={s:vote_analysis(*cohort(spec,('qwen8','phi'))) for s,spec in lock['E4'].items()}
        pop=np.array([v[0].mean(0) for v in values.values()])
        pt=pop.mean(0)
        boot=np.array([draws(v[0],len(v[0]),645300+i)-pop[i] for i,v in enumerate(values.values())]).mean(0)
        lower=pt-np.quantile(boot,.9875,axis=0)
        passes=bool(lower[0]>0 and pt[0]>=.005 and (pop[:,0]>0).sum()>=2)
        pure=bool(lower[1]>0 and (pop[:,1]>0).sum()>=2) if passes else None
        result['E4']={'status':'PASS' if passes else 'FAIL','point':pt.tolist(),'lower':lower.tolist(),
                      'pure_gate':'NOT_TESTED' if pure is None else 'PASS' if pure else 'FAIL','sources':{s:x[1] for s,x in values.items()}}
    save(ROOT/'PRIMARY_RESULT.json',result)
    print('PRIMARY_RESULT',{k:v['status'] for k,v in result.items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('operation',choices=('plan','lock','seal','result'))
    {'plan':planning,'lock':register,'seal':seal_keys,'result':conclude}[p.parse_args().operation]()
