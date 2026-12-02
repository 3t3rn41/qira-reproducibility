"""Paired-image qualification gates, blind power, and formal results for v6.6."""
import argparse
from itertools import combinations
import numpy as np

import qira_v64_stats as stats
from qira_v63_roles import OLD, freeze, read
from qira_v66_roles import CORE, METHODS, ROOT, SOURCES, V65

MODELS={'e1':('gemma4b','qwen8'),'e2':('phi',)}
ARMS={'e1':CORE,'e2':METHODS}
GRID=(256,384,512)


def registered(branch):
    data=read(ROOT/'V66_LEGACY_ROLES.json')[branch]
    if branch=='e1':
        s=read(ROOT/'V66_SCIENCE_ROLES.json')
        if s['status']=='ROLES_FROZEN':
            data['scienceqa']=s['roles']
    return data


def audit(branch,data):
    out={}
    for model in MODELS[branch]:
        out[model]={}
        for source in SOURCES[branch]:
            cells={}
            for arm in ARMS[branch]:
                p=ROOT/'qualification'/model/arm/f'{source}.json'
                if p.is_file():
                    q=read(p)
                    cells[arm]={'status':q['status'],'hits':[x['correct'] for x in q['blocks'].values()]}
                else:
                    cells[arm]={'status':'NOT_RUN'}
            out[model][source]=cells
    return out


def vectors(z, gold, branch):
    rates,keep,desc=stats.rank_terms(z,gold)
    if branch=='e1':
        diff=(rates[:,0]-rates[:,1])[:,None]
    else:
        diff=rates[:,(0,2,3)]@stats.CONTRAST.T
    return np.column_stack((diff*keep[:,None],keep)),desc


def keys_for(spec,stage):
    panel=spec['panel']
    if panel.startswith('e1_scienceqa'):
        return read(ROOT/'private'/f'{panel}.json')
    name=spec['underlying_key_panel']
    keys=read(OLD/'private'/f'{name}_keys.json')
    if name.startswith('textvqa') and stage=='formal':
        keys.update(read(V65/'custody/textvqa_extension_unreleased.json'))
    return keys


def inputs(spec,stage,model,branch,keys=None):
    panel=spec['panel']
    ids=spec.get('ids')
    if ids is None:
        ids=[r['sample_id'] for r in read(ROOT/'rosters'/f'{panel}.json')['rows']]
    z=np.stack([stats.scoreboard(ROOT,stage,model,arm,panel,ids)[:,0] for arm in ARMS[branch]],axis=1)
    ref=keys_for(spec,stage) if keys is None else keys
    gold=np.asarray([ref[i]['gold'] for i in ids])
    return z,gold


def simulations(data,sizes,branch):
    report={}
    for n in sizes:
        centers=[]
        b1,b2,good=[],[],[]
        for i,v in enumerate(data):
            point,_,_=stats.moments(v,n)
            a=stats.moments(v,n,660000+n+i)
            b=stats.moments(v,n,670000+n+i)
            centers.append(point)
            b1.append((a[0]-point,a[1]))
            b2.append((b[0]-point,b[1]))
            good.append(b[2]>=64)
        count=np.stack(good,axis=1).all(1)
        critical=np.stack([x[0] for x in b1],axis=1)
        trials=np.stack([x[0] for x in b2],axis=1)+.75*np.asarray(centers)[None]
        if branch=='e1':
            local=np.quantile(critical,.9875,axis=0)
            macro=np.quantile(critical.mean(1),.9875,axis=0)
            success=(trials>local).all((1,2)) & ((trials.mean(1)-macro)>.02).all(1)
            diagnostics={'shrunken_source_points':(.75*np.asarray(centers)).ravel().tolist(),
                         'source_critical_width':local.ravel().tolist(),'pooled_critical_width':float(macro[0])}
        else:
            scales=np.sqrt(sum(x[1] for x in b1))/len(data)
            t=np.divide(np.abs(critical.mean(1)),scales,out=np.zeros_like(scales),where=scales>0)
            cutoff=float(np.quantile(t.max(1),.9875))
            observed=trials.mean(1)
            width=cutoff*np.sqrt(sum(x[1] for x in b2))/len(data)
            expectation=.75*np.mean(centers,axis=0)
            masks=np.where(expectation>.01,observed-width>.01,np.where(expectation<-.01,observed+width<-.01,
                                              (observed-width>-.01)&(observed+width<.01)))
            success=masks.all(1)
            diagnostics={'max_t':cutoff,'shrunken_effects':expectation.tolist(),
                         'marginal_power':(masks&count[:,None]).mean(0).tolist()}
        report[n]={'power':float((success&count).mean()),'reps_per_batch':10000,**diagnostics}
    return report


def plan(branch):
    data=registered(branch)
    previous=audit(branch,data)
    ready={source:all(previous[m][source][a]['status']=='PASS' for m in MODELS[branch] for a in ARMS[branch])
           for source in SOURCES[branch]}
    available={s:data[s]['formal']['n'] if s in data else 0 for s in SOURCES[branch]}
    endpoint=ROOT/f'V66_{branch.upper()}_RESULT.json'
    if not all(ready.values()):
        diagnostic={}
        if branch=='e1':
            for source,passed in ready.items():
                if all(previous[MODELS[branch][0]][source][a]['status']=='PASS' for a in ARMS[branch]):
                    z,g=inputs(data[source]['pilot'],'pilot',MODELS[branch][0],branch)
                    value,details=vectors(z,g,branch)
                    point=stats.moments(value,len(value))[0][0]
                    sample=stats.moments(value,len(value),662900)[0][:,0]
                    diagnostic[source]={'role':'DEVELOPMENT','effect':float(point),
                        'descriptive_interval_95':np.quantile(sample,[.025,.975]).tolist(),'details':details}
        freeze(endpoint,{'status':'HOLD_QUALIFICATION','qualified_sources':ready,'available':available,
                         'formal_scores':0,'qualification':previous,'single_source_pilot':diagnostic})
        print(branch,'HOLD_QUALIFICATION',ready,flush=True)
        return
    source_order=SOURCES[branch]
    model=MODELS[branch][0]
    vectors_by_source=[]
    description={}
    for source in source_order:
        z,g=inputs(data[source]['pilot'],'pilot',model,branch)
        value,desc=vectors(z,g,branch)
        vectors_by_source.append(value)
        description[source]=desc
    report=simulations(vectors_by_source,GRID,branch)
    for n,result in report.items():
        result['sample_available']=all(c>=n for c in available.values())
    selection=next((n for n,v in report.items() if v['sample_available'] and v['power']>=.8),None)
    power={'status':'READY_FOR_FORMAL' if selection else 'HOLD_POWER','n':selection,'available':available,
           'paired_simulation':report,'pilot':description,'pilot_shrinkage':.25}
    freeze(ROOT/f'{branch.upper()}_POWER.json',power)
    if selection is None:
        freeze(endpoint,power|{'formal_scores':0})
        return
    cohorts={}
    for source in source_order:
        spec=data[source]['formal']
        chosen=spec['ids'][:selection]
        origins=read(ROOT/'media'/f"{spec['panel']}.json")
        cohorts[source]=spec|{'ids':chosen,'n':selection,
            'split_counts':{s:sum(origins[i]['split']==s for i in chosen) for s in sorted({origins[i]['split'] for i in chosen})}}
    freeze(ROOT/f'{branch.upper()}_FORMAL_LOCK.json',{'sources':cohorts,'models':MODELS[branch],
           'arms':ARMS[branch],'formal_keys_read_before_score':0})
    print(branch,power['status'],selection,{n:v['power'] for n,v in report.items()},flush=True)


def independently(z,gold):
    per=[]
    for x,answer in zip(z,gold):
        maxima=[set(np.flatnonzero(a==a.max())) for a in x]
        wrong=[k for k in range(4) if k!=answer]
        vals=[]
        if len(maxima[0])==1 and all(s==maxima[0] for s in maxima[1:]):
            for a,b in combinations(wrong,2):
                delta=x[:,a]-x[:,b]
                if delta[0]:
                    vals.append((delta[0]*delta[1:])<0)
        per.append(np.mean(vals,axis=0) if vals else np.full(z.shape[1]-1,np.nan))
    return np.asarray(per)


def lock_keys(branch,lock):
    for source,spec in lock['sources'].items():
        for m in lock['models']:
            for arm in lock['arms']:
                z=stats.scoreboard(ROOT,'formal',m,arm,spec['panel'],spec['ids'])
                assert z.shape==(spec['n'],1,4)
    released={}
    for spec in lock['sources'].values():
        key=keys_for(spec,'formal')
        released[spec['panel']]={i:key[i] for i in spec['ids']}
    freeze(ROOT/f'{branch.upper()}_KEYS_SELECTED.json',released)
    freeze(ROOT/f'{branch.upper()}_KEY_RELEASE.json',{'images':sum(len(x) for x in released.values()),
                  'formally_validated_scores':sum(len(x) for x in released.values())*len(lock['arms'])*len(lock['models'])})
    return released


def conclude(branch):
    lock=read(ROOT/f'{branch.upper()}_FORMAL_LOCK.json')
    released=lock_keys(branch,lock)
    records={}
    vectors_all=[]
    for source,plan in lock['sources'].items():
        rec={}
        for m in MODELS[branch]:
            z,gold=inputs(plan,'formal',m,branch,released[plan['panel']])
            v,desc=vectors(z,gold,branch)
            direct=independently(z,gold)
            ok=np.isfinite(direct).all(1)
            assert np.array_equal(ok,v[:,-1]>0)
            fallback=direct[:,[0]]-direct[:,[1]] if branch=='e1' else direct[:,(0,2,3)]@stats.CONTRAST.T
            np.testing.assert_allclose(fallback[ok],v[ok,:-1],rtol=0,atol=1e-15)
            rec[m]={'summary':desc,'effective':int(ok.sum()),'point':v[ok,:-1].mean(0).tolist(),
                    'sample_count':len(v),'splits':plan['split_counts'],'vectors':v}
        vectors_all.append(rec[MODELS[branch][0]]['vectors'])
        if branch=='e1':
            a,b=rec['gemma4b']['vectors'],rec['qwen8']['vectors']
            joint=(a[:,1]>0)&(b[:,1]>0)
            if joint.any():
                delta=a[joint,0]-b[joint,0]
                samples=stats.draws(delta[:,None],len(delta),663300+len(records))[:,0]
                rec['bridge']={'joint_images':len(delta),'paired_point':float(delta.mean()),
                               'paired_interval_98_75_descriptive':np.quantile(samples,[.00625,.99375]).tolist()}
        for m in MODELS[branch]:
            del rec[m]['vectors']
        records[source]=rec
    if branch=='e1':
        points=np.array([stats.moments(x,len(x))[0][0] for x in vectors_all])
        errors=np.array([stats.moments(x,len(x),662200+i)[0][:,0] for i,x in enumerate(vectors_all)])-points[:,None]
        lower=points-np.quantile(errors,.9875,axis=1)
        macro=float(points.mean()); pooled_lower=float(macro-np.quantile(errors.mean(0),.9875))
        minimum=min(x['gemma4b']['effective'] for x in records.values())
        passed=pooled_lower>.02 and (lower>0).all() and minimum>=64
        result={'status':'FORMAL_PASS' if passed else 'FORMAL_FAIL','equal_source_effect':macro,
                'lower_98_75':pooled_lower,'source_points':dict(zip(records,points.tolist())),
                'source_lower_98_75':dict(zip(records,lower.tolist()))}
    else:
        minimum=min(x['phi']['effective'] for x in records.values())
        center,se,crit=stats.sim_interval(vectors_all,[len(x) for x in vectors_all],662400)
        assert crit is not None
        lo,hi=center-crit*se,center+crit*se
        classes=['PRACTICAL_DIFFERENCE' if l>.01 or h<-.01 else
                  'PRACTICALLY_EQUIVALENT' if l>-.01 and h<.01 else 'INCONCLUSIVE' for l,h in zip(lo,hi)]
        if minimum<64:
            status='FORMAL_FAIL'
        else:
            status='FORMAL_PASS' if 'PRACTICAL_DIFFERENCE' in classes else 'INCONCLUSIVE'
        result={'status':status,'comparison_names':['RTN4-GPTQ4','RTN4-AWQ4','GPTQ4-AWQ4'],
                'points':center.tolist(),'intervals':np.column_stack((lo,hi)).tolist(),'comparisons':classes}
    freeze(ROOT/f'V66_{branch.upper()}_RESULT.json',result|{'details':records,'independent_pair_check':'PASS'})
    print(branch,result,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=('plan','conclude'))
    parser.add_argument('branch',choices=('e1','e2'))
    args=parser.parse_args()
    {'plan':plan,'conclude':conclude}[args.action](args.branch)
