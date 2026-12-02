"""Re-estimate the pooled gate on archived, image-paired error vectors."""
import argparse
import numpy as np

import qira_v66_e3 as historical
from qira_v63_roles import freeze,read
from qira_v64_stats import scoreboard
from qira_v67_roles import ROOT,V65,V66

STEPS=(256,384,512,768,1024)
REPS=10000
HISTORICAL=('vqa_v2','textvqa','chartqa')


def old_images():
    forecast=read(V66/'E3_PREDICTION_LOCK.json')
    keys=read(V65/'custody/RELEASED_KEYS.json')
    by_source={}
    for source in HISTORICAL:
        panel=f'{source}_common_formal_reserve'
        pack=forecast['data'][source]
        ids=pack['ids']
        gold=np.array([keys[panel][i]['gold'] for i in ids])
        records={}
        common=np.ones(len(ids),dtype=bool)
        for model in forecast['model_order']:
            b=np.asarray(pack['scores_BF16'][model])
            w=scoreboard(V65,'formal',model,'RTN4',panel,ids)[:,0]
            z=np.stack((b,w),axis=1)
            p=np.asarray(pack['probabilities'][model])
            _,valid,_,_,_=historical.ledger(z,p,gold)
            common&=valid.any(1)
            records[model]=(z,p)
        by_source[source]=np.stack([historical.ledger(z[common],p[common],gold[common])[0]
                                   for z,p in records.values()],axis=1)
    return by_source,forecast['model_order']


def pooled(values):
    return values.mean(axis=(1,2))


def estimate(sites,design,n,seed):
    critical=[]
    sample=[]
    for i,source in enumerate(sites):
        residual=source-source.mean(0)
        critical.append(historical.bootstrap_matrix(residual,n,seed+i))
        sample.append(historical.bootstrap_matrix(residual,n,seed+50000+i))
    c=np.stack(critical,axis=1)
    t=np.stack(sample,axis=1)+design
    error=pooled(c)
    widths=[float(np.quantile(error[:,0]-error[:,1],a)) for a in (.975,.9875)]
    p=pooled(t)
    effect=p[:,0]-p[:,1]
    ratio=effect/p[:,0]
    by_model=(t[...,0]-t[...,1]).mean(1)
    by_source=(t[...,0]-t[...,1]).mean(2)
    return {'resamples_per_batch':REPS,'pooled_gate_power':float((ratio>=.05).sum()/REPS
                 if widths[0]==0 else ((ratio>=.05)&(effect>widths[0])).mean()),
            'pooled_power_budget_sensitivity_98_75':float(((ratio>=.05)&(effect>widths[1])).mean()),
            'positive_effect_only_power_97_5':float((effect>widths[0]).mean()),
            'minimum_effect_attainment_probability':float((ratio>=.05).mean()),
            'critical_abs_width_97_5':widths[0],'critical_abs_width_98_75':widths[1],
            'both_model_point_estimates_positive_probability':float((by_model>0).all(1).mean()),
            'both_source_point_estimates_positive_probability':float((by_source>0).all(1).mean())}


def main():
    prior=read(V66/'V66_E3_RESULT.json')
    old,model_order=old_images()
    original=np.mean([p.mean(0) for p in old.values()],axis=0)
    np.testing.assert_allclose(original.mean(0),prior['equal_weight_logloss_A_B'],atol=1e-13,rtol=0)
    design=original.copy()
    design[:,1]=original[:,0]-.75*(original[:,0]-original[:,1])
    delta=float((design[:,0]-design[:,1]).mean())
    relative=float(delta/design[:,0].mean())
    caps=read(ROOT/'V67_ROLE_LOCK.json')['e3_target_reserve']
    scenarios={'pooled_textvqa_chartqa_variance_proxy':
               np.concatenate([old[s]-old[s].mean(0) for s in HISTORICAL[1:]]),
               'textvqa_variance_proxy':old['textvqa'],
               'chartqa_variance_proxy':old['chartqa']}
    power={}
    for label,variance in scenarios.items():
        designs={}
        for n in STEPS:
            v=estimate((old['vqa_v2'],variance),design,n,673500+n+100*len(power))
            designs[n]=v|{'currently_frozen_capacity_sufficient':all(ob['n']>=n for ob in caps.values())}
        power[label]=designs
    target=power['pooled_textvqa_chartqa_variance_proxy']
    launch=next((n for n,p in target.items() if p['currently_frozen_capacity_sufficient'] and p['pooled_gate_power']>=.8),None)
    out={'status':'HOLD_POWER' if launch is None else 'DEVELOPMENT',
         'primary_pooled_power_minimum':.8,'selected_n':launch,'historical_model_order':model_order,
         'historical_relative_improvement':prior['relative_logloss_reduction'],
         'prespecified_effect_shrinkage':.25,'shrunken_design_relative_improvement':relative,
         'shrunken_design_absolute_improvement':delta,'required_relative_improvement':.05,
         'power_scenarios':power,'prospective_target_roles':{s:ob['n'] for s,ob in caps.items()},
         'vizwiz_planning_variance':'VQA v2 observed; VizWiz uses v6.6 archived paired source variance proxies',
         'target_keys_read':0,'target_quantized_scores_read':0,'new_target_scores':0,
         'historical_scores_only_used_for_planning':True,
         'donor_readiness':{'vqa_v2':'v6.6 Qwen 128 and v6.5 Gemma 128',
              'vizwiz':'v6.6 Gemma 128 scored on the pilot role; matching Qwen donor run gated by power'}}
    freeze(ROOT/'V67_E3_RESULT.json',out)
    print('E3_POWER',out['status'],relative,{n:p['pooled_gate_power'] for n,p in target.items()},flush=True)


if __name__=='__main__':
    main()
