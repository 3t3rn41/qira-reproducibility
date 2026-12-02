"""Audit v6.7 power with two implementations and evaluate v6.8 designs."""
from itertools import combinations
from pathlib import Path
import math
import numpy as np

import qira_v66_e3 as distribution
import qira_v67_e3 as original
from qira_v63_roles import OLD,freeze,identity,read
from qira_v64_stats import scoreboard
from qira_v68_roles import ROOT,V65,V66,V67

GRID=(256,384,512,768,1024)
B=10000
PAIR=list(combinations(range(4),2))
SOURCE=('vqa_v2','textvqa','chartqa')
MODELS=('qwen8','gemma4b')


def align(r,phase,model,tag,ids):
    return np.stack([scoreboard(r,phase,model,a,tag,ids)[:,0] for a in ('BF16','RTN4')],axis=1)


def direct(z,pred,gold):
    """An independent scalar loss construction, excluding the reference and BF16 ties."""
    out=[]
    for scores,prob,k in zip(z,pred,gold):
        losses=[]
        for (i,j),ps in zip(PAIR,prob):
            gap=scores[0,i]-scores[0,j]
            if k in (i,j) or not gap:
                continue
            switch=gap*(scores[1,i]-scores[1,j])<0
            losses.append([-math.log(x if switch else 1-x) for x in ps])
        out.append(np.mean(losses,axis=0) if losses else [np.nan,np.nan])
    return np.asarray(out)


def historical():
    locked=read(V66/'E3_PREDICTION_LOCK.json')
    old_keys=read(V65/'custody/RELEASED_KEYS.json')
    assert tuple(locked['model_order'])==MODELS
    values={}
    for site in SOURCE:
        entry=locked['data'][site]
        ids=entry['ids']
        assert len(ids)==len(set(ids))==256
        tag=f'{site}_common_formal_reserve'
        y=np.asarray([old_keys[tag][i]['gold'] for i in ids])
        different=[]
        for m in MODELS:
            pred=np.asarray(entry['probabilities'][m])
            assert pred.shape==(256,6,2) and (pred>0).all() and (pred<1).all()
            paired=align(V65,'formal',m,tag,ids)
            np.testing.assert_array_equal(paired[:,0],entry['scores_BF16'][m])
            different.append(direct(paired,pred,y))
        x=np.stack(different,axis=1)
        values[site]=x[np.isfinite(x).all((1,2))]
    return values


def mean_batches(x,n,seed):
    w=np.random.default_rng(seed).multinomial(n,np.full(len(x),1/len(x)),size=B)
    return (w@x.reshape(len(x),-1)/n).reshape((B,)+x.shape[1:])


def pooled_test(a,b):
    # a is the centered resampling batch. b is a batch at the assumed design effect.
    error=a.mean((1,2))
    old=b.mean((1,2))
    diff=old[:,0]-old[:,1]
    assert (old[:,0]>0).all()
    rate=diff/old[:,0]
    gate=diff>=.05*old[:,0]
    np.testing.assert_array_equal(rate>=.05,gate)
    upper=np.quantile(error[:,0]-error[:,1],[.975,.9875])
    bdiff=b[...,0]-b[...,1]
    return {'pooled_gate_power':float((gate&(diff>upper[0])).mean()),
            'budget_sensitivity_98_75':float((gate&(diff>upper[1])).mean()),
            'positive_effect_only_power':float((diff>upper[0]).mean()),
            'relative_gate_attainment':float(gate.mean()),
            'both_directions_diagnostic':float(((bdiff.mean(1)>0).all(1)&(bdiff.mean(2)>0).all(1)).mean()),
            'relative_gate_and_all_directions':float((gate&(diff>upper[0])&
                    (bdiff.mean(1)>0).all(1)&(bdiff.mean(2)>0).all(1)).mean()),
            'critical_97_5':float(upper[0]),'replicate_denominator':len(rate)}


def nested_raw(x,seed):
    rng=np.random.default_rng(seed)
    sums=np.zeros((B,)+x.shape[1:])
    total=0
    result={}
    for n in GRID:
        size=n-total
        w=rng.multinomial(size,np.full(len(x),1/len(x)),size=B)
        assert (w.sum(1)==size).all()
        sums+=(w@x.reshape(len(x),-1)).reshape(sums.shape)
        result[n]=sums/n
        total=n
    return result


def audit_v67(h):
    legacy=read(V67/'V67_E3_RESULT.json')
    refs,order=original.old_images()
    assert tuple(order)==MODELS
    for s in SOURCE:
        np.testing.assert_allclose(h[s],refs[s],rtol=0,atol=1e-14)
    base=np.mean([x.mean(0) for x in h.values()],axis=0)
    design=base.copy()
    design[:,1]=base[:,0]-.75*(base[:,0]-base[:,1])
    relative=float((design[:,0]-design[:,1]).mean()/design[:,0].mean())
    np.testing.assert_allclose(relative,legacy['shrunken_design_relative_improvement'],atol=1e-13)
    proxy={
       'pooled_textvqa_chartqa_variance_proxy':np.concatenate([h[s]-h[s].mean(0) for s in SOURCE[1:]]),
       'textvqa_variance_proxy':h['textvqa'],'chartqa_variance_proxy':h['chartqa']}
    results={}
    for index,(name,p) in enumerate(proxy.items()):
        sites=(h['vqa_v2'],p)
        table={}
        for n in GRID:
            seed=673500+n+100*index
            old=original.estimate(sites,design,n,seed)
            recorded=legacy['power_scenarios'][name][str(n)]
            a=np.stack([mean_batches(x-x.mean(0),n,seed+i) for i,x in enumerate(sites)],axis=1)
            b=np.stack([mean_batches(x-x.mean(0),n,seed+50000+i)
                       for i,x in enumerate(sites)],axis=1)+design
            alternative=pooled_test(a,b)
            for key in ('pooled_gate_power','critical_abs_width_97_5','critical_abs_width_98_75'):
                assert abs(old[key]-recorded[key])<1e-13
            assert abs(alternative['pooled_gate_power']-recorded['pooled_gate_power'])<1e-13
            assert abs(alternative['critical_97_5']-recorded['critical_abs_width_97_5'])<1e-13
            table[n]={'v67_recorded':recorded,'reexecuted_original':old,'independent_recalculation':alternative}
        nested_a=[nested_raw(x-x.mean(0),681100+10*index+i) for i,x in enumerate(sites)]
        nested_b=[nested_raw(x-x.mean(0),682100+10*index+i) for i,x in enumerate(sites)]
        nested={n:pooled_test(np.stack([x[n] for x in nested_a],axis=1),
                    np.stack([x[n] for x in nested_b],axis=1)+design) for n in GRID}
        results[name]={'per_size_independent_original_batches':table,'nested_independent_check':nested}
    return {'status':'PASS_TWO_IMPLEMENTATIONS','historical_shrunken_relative':relative,
         'expected_linear_margin':float((design[:,0]-design[:,1]-.05*design[:,0]).mean()),
         'v67_seeds':'673500 + n + 100*proxy_index + source_index; second batch +50000',
         'v67_grid_nested':False,'new_grid_nested_within_each_independent_batch':True,
         'bootstrap_unit':'same complete image across models, arms and pairs within source',
         'pooled_success_rule':'relative improvement >= .05 AND one-sided lower bound >0',
         'direction_rule':'Both-model and both-source signs replayed as sensitivity, without conditional denominator',
         'retrospective_sources':{s:len(x) for s,x in h.items()},'proxy_results':results}


def source_dev():
    e3=read(V66/'E3_PREDICTION_LOCK.json')
    frozen=read(V67/'V67_ROLE_LOCK.json')['e3_target_reserve']
    ready={}
    audit={}
    for site in (*SOURCE,'vizwiz'):
        donors=f'{site}_common_pilot'
        dev=f'{site}_common_engineering'
        first=read(OLD/'provenance'/f'{donors}.json')
        second=read(OLD/'provenance'/f'{dev}.json')
        reserve=read(OLD/'provenance'/f'{site}_common_formal_reserve.json')
        d={a for x in first.values() for a in identity(x)}
        e={a for x in second.values() for a in identity(x)}
        assert d.isdisjoint(e) and len(first)==128 and len(second)==32
        if site in frozen:
            t={a for x in frozen[site]['eligible_ids'] for a in identity(reserve[x])}
            assert t.isdisjoint(d|e)
        ids=list(second)
        key=read(OLD/'private'/f'{dev}_keys.json')
        y=np.array([key[i]['gold'] for i in ids])
        current={}
        for m in MODELS:
            if site=='vizwiz':
                if m=='qwen8':
                    continue
                donor=align(V66,'pilot',m,'e1_vizwiz_pilot',list(first))
                held=align(V66,'qualification',m,'e1_vizwiz_engineering',ids)
            else:
                info=e3['fit_roles'][f'{m}/{site}']
                assert info['donor_ids']==list(first) and info['development_ids']==ids
                assert d.isdisjoint({a for idx in info['target_ids'] for a in identity(reserve[idx])})
                _,donor=distribution.donors(m,site)
                held=align(V65,'qualification',m,dev,ids)
            pred=distribution.forecast(held[:,0],donor)
            current[m]=direct(held,pred,y)
        names=tuple(current)
        aligned=np.stack(list(current.values()),axis=1)
        ready[site]=aligned[np.isfinite(aligned).all((1,2))]
        audit[site]={'models':names,'donor_n':128,'input_development_n':len(ids),
                     'usable_paired_development_n':len(ready[site]),'roles_component_disjoint':True,
                     'v67_target_n_protected':frozen.get(site,{}).get('n',0),
                     'development_model_logloss_A_B':ready[site].mean(0).tolist()}
    return ready,audit


def replan(dev,role):
    analysis={}
    base_capacity={'vqa_v2':256,'vizwiz':512,'textvqa':0,'chartqa':512}
    # TextVQA's locked candidate queue is reserved for E1/E2.
    z={}
    for i,(s,q) in enumerate(dev.items()):
        shifted=q-q.mean(0)
        z[s]=(nested_raw(shifted,683000+i),nested_raw(shifted,684000+i))
    configured=[]
    for tag,sizes,members in (('A',(2,),(MODELS,)),('B',(2,),tuple((m,) for m in MODELS)),
                               ('C',(1,),tuple((m,) for m in MODELS))):
        for nsrc in sizes:
            for sites in combinations(dev,nsrc):
                for m in members:
                    if not all(set(m)<=set(role[s]['models']) for s in sites):
                        continue
                    lookup=[tuple(role[s]['models'].index(i) for i in m) for s in sites]
                    site_means=np.stack([dev[s].mean(0)[list(k)] for s,k in zip(sites,lookup)])
                    original_a=site_means[...,0].mean()
                    rel=float((site_means[...,0]-site_means[...,1]).mean()/original_a)
                    design=site_means.copy()
                    design[...,1]=site_means[...,0]-.75*(site_means[...,0]-site_means[...,1])
                    power={}
                    for n in GRID:
                        a=np.stack([z[s][0][n][:,list(k)] for s,k in zip(sites,lookup)],axis=1)
                        b=np.stack([z[s][1][n][:,list(k)] for s,k in zip(sites,lookup)],axis=1)
                        power[n]=pooled_test(a,b+design)|{'within_current_disjoint_capacity':
                                 all(base_capacity[s]>=n for s in sites),
                                 'unshrunk_development_sensitivity':pooled_test(a,b+site_means)['pooled_gate_power']}
                    name=tag+'/'+','.join(m)+'/'+','.join(sites)
                    chosen=next((n for n,x in power.items() if x['within_current_disjoint_capacity']
                                 and x['pooled_gate_power']>=.8),None)
                    info={'design_type':tag,'sources':sites,'models':m,
                          'development_relative_improvement':rel,'design_relative_improvement':.75*rel,
                          'results_by_n':power,'first_feasible_n':chosen}
                    analysis[name]=info
                    if chosen:
                        configured.append((0 if tag=='B' else 1 if tag=='A' else 2,chosen,name))
    selection=sorted(configured)[0] if configured else None
    return analysis,selection,base_capacity


def main():
    v67=audit_v67(historical())
    available,role=source_dev()
    table,choice,capacity=replan(available,role)
    elite=sorted([(max(t['pooled_gate_power'] for t in d['results_by_n'].values()),p)
                  for p,d in table.items()],reverse=True)
    document=v67|{'v68_designs':table,'v68_donor_and_development_audit':role,
             'preset_priority':['B','A','C'],'max_power_designs':elite[:10],
             'currently_available_disjoint_capacity':capacity,
             'vizwiz_qwen_donor':'matching 128-image score pair unavailable; archived v67 proxy audited separately',
             'target_role_values':'prior v67 VQA v2 and VizWiz kept sealed. ChartQA capacity is an unused earlier reserve pending target lock.',
             'fresh_target_answer_keys_read':0,'fresh_target_quantized_scores_read':0}
    freeze(ROOT/'V68_E3_POWER_AUDIT.json',document)
    outcome={'status':'READY_FOR_PROSPECTIVE_GATE' if choice else 'HOLD_POWER',
             'selected_design':choice,'eligible_designs':sum(d['first_feasible_n'] is not None for d in table.values()),
             'required_power':.8,'best_designs_theoretical':elite[:3],'historical_power_audit':'PASS_TWO_IMPLEMENTATIONS',
             'new_target_scores':0,'new_target_answers_released':0}
    freeze(ROOT/'V68_E3_RESULT.json',outcome)
    print('E3_AUDIT',outcome,flush=True)


if __name__=='__main__':
    main()
