"""Separate donor prediction and archived outcome evaluation for E3.6."""
from itertools import combinations
from pathlib import Path
import argparse

import numpy as np

import qira_v64_stats as stats
from qira_v63_roles import OLD, freeze, identity, read
from qira_v66_roles import ROOT, V65

MODELS=('qwen8','gemma4b')
SOURCES=('vqa_v2','textvqa','chartqa')
ARMS=('BF16','RTN4')
LEFT,RIGHT=np.array(list(combinations(range(4),2))).T
REPS=10000
SMOOTH_N=8
ECE_TOL=.02


def model_data(root,stage,model,name,ids,arms=ARMS):
    return np.stack([stats.scoreboard(root,stage,model,a,name,ids)[:,0] for a in arms],axis=1)


def donors(model,source):
    panel=f'{source}_common_pilot'
    rows=read(OLD/'rosters'/f'{panel}.json')['rows']
    ids=[r['sample_id'] for r in rows]
    assert len(ids)==len(set(ids))==128
    if model=='qwen8':
        path=ROOT/'donor_config'/model
        prior=read(V65/'FORMAL_LOCK.json')['qualified_configs'][model]
        for a in ARMS:
            q=read(path/f'{a}.json')
            assert q['revision']==prior[a]['revision'] and q['target_names']==prior[a]['target_names']
            assert q['prompt']==prior[a]['prompt']=='v6.4 registered alternate'
        values=model_data(ROOT,'donor',model,panel,ids)
    else:
        prior=read(V65/'FORMAL_LOCK.json')['qualified_configs'][model]
        assert all(prior[a]['prompt']=='v6.4 registered alternate' for a in ARMS)
        values=model_data(V65,'development',model,panel,ids)
    return ids,values


def component_set(ids,panel):
    prov=read(OLD/'provenance'/f'{panel}.json')
    out=set()
    for i in ids:
        a=identity(prov[i])
        assert a and out.isdisjoint(a)
        out.update(a)
    return out


def forecast(bf, z):
    margin=bf[:,LEFT]-bf[:,RIGHT]
    err=z[:,1]-z[:,0]
    diff=err[:,LEFT]-err[:,RIGHT]
    r=np.sqrt(2)*np.linalg.norm(err-err.mean(axis=1,keepdims=True),axis=1)
    # Donor dispersion is integrated over the same disjoint library for both predictors.
    denominator=np.where(r>0,r,np.inf)
    distance=np.abs(margin)[:,:,None]
    baseline=.5*np.where(r[None,None,:]>0,np.maximum(0,1-distance/denominator[None,None,:]),0).mean(2)
    crossing=np.where(margin[:,:,None]>0, diff.T[None,:,:] < -margin[:,:,None],
                     diff.T[None,:,:] > -margin[:,:,None])
    count=crossing.sum(2)
    n=len(z)
    a=(n*baseline+.5)/(n+1)
    b=(count+SMOOTH_N*baseline+.5)/(n+SMOOTH_N+1)
    return np.stack((a,b),axis=-1)


def predictor_independent(bf, donor):
    errors=[q-b for b,q in donor]
    rad=[np.sqrt(2*sum((e-e.mean())**2)) for e in errors]
    arr=np.empty((len(bf),6,2))
    for i,row in enumerate(bf):
        for j,(l,r) in enumerate(zip(LEFT,RIGHT)):
            gap=row[l]-row[r]
            baseline=sum(.5*max(0,1-abs(gap)/radius) for radius in rad if radius>0)/len(rad)
            wins=sum(int(e[l]-e[r]<-gap) if gap>0 else int(e[l]-e[r]>-gap) for e in errors)
            arr[i,j,:]=((len(rad)*baseline+.5)/(len(rad)+1),(wins+SMOOTH_N*baseline+.5)/(len(rad)+SMOOTH_N+1))
    return arr


def ledger(z,pred,gold):
    ref=z[:,0,LEFT]-z[:,0,RIGHT]
    later=z[:,1,LEFT]-z[:,1,RIGHT]
    good=(ref!=0)&(gold[:,None]!=LEFT)&(gold[:,None]!=RIGHT)
    label=(ref*later)<0
    loss=np.where(label[:,:,None],-np.log(pred),-np.log1p(-pred))
    brier=(pred-label[:,:,None])**2
    n=good.sum(1)
    eligible=n>0
    assert eligible.sum()>0
    image=(loss*good[:,:,None]).sum(1)[eligible]/n[eligible,None]
    return image,good,label,brier,ref


def ece(p,y):
    bands=np.minimum((p*10).astype(int),9)
    weighted=0.
    for j in range(10):
        rows=bands==j
        if rows.any():
            weighted+=rows.mean()*abs(p[rows].mean()-y[rows].mean())
    return float(weighted)


def bootstrap_matrix(samples,n,seed):
    rng=np.random.default_rng(seed)
    pick=rng.multinomial(n,np.full(len(samples),1/len(samples)),size=REPS)
    return np.einsum('ki,imc->kmc',pick,samples,optimize=True)/n


def pivot(data,n,seed):
    ordered=[data[s] for s in SOURCES]
    point=np.array([x.mean(0) for x in ordered])
    draws=np.stack([bootstrap_matrix(x,len(x) if n is None else n,seed+i) for i,x in enumerate(ordered)],axis=1)
    return point,draws


def criteria(draws):
    change=draws[...,0]-draws[...,1]
    base=draws[...,0].mean((1,2))
    delta=change.mean((1,2))
    return delta,delta/base,(change.mean(1)>0).all(1),((change.mean(2)>0).sum(1)>=2)


def prep():
    target=read(V65/'FORMAL_LOCK.json')
    assert read(V65/'KEY_RELEASE.json')['endpoint_count']==4608
    data={}
    config={}
    development={}
    for s in SOURCES:
        name=f'{s}_common_formal_reserve'
        ids=target['predictions'][name]['qwen8']['BF16']
        assert len(ids)==256 and ids==target['predictions'][name]['gemma4b']['BF16']
        dev=f'{s}_common_engineering'
        dev_ids=[r['sample_id'] for r in read(OLD/'rosters'/f'{dev}.json')['rows']]
        dev_keys=read(OLD/'private'/f'{dev}_keys.json')
        dev_g=np.array([dev_keys[i]['gold'] for i in dev_ids])
        target_set=component_set(ids,name)
        dev_set=component_set(dev_ids,dev)
        assert target_set.isdisjoint(dev_set)
        per={}
        for model in MODELS:
            donor_ids,library=donors(model,s)
            donor_set=component_set(donor_ids,f'{s}_common_pilot')
            assert donor_set.isdisjoint(target_set|dev_set)
            b=stats.scoreboard(V65,'formal',model,'BF16',name,ids)[:,0]
            p=forecast(b,library)
            np.testing.assert_allclose(p,predictor_independent(b,library),atol=2e-15,rtol=0)
            z=model_data(V65,'qualification',model,dev,dev_ids)
            # Preserve common image indexing for the two-model bootstrap.
            per[model]=(p,z,library)
            config[f'{model}/{s}']={'n_donor':len(library),'donor_ids':donor_ids,'development_ids':dev_ids,
                                    'target_ids':ids,'component_overlap':0,'target_config':
                                    {a:target['qualified_configs'][model][a]['revision'] for a in ARMS}}
        data[s]={'ids':ids,'scores_BF16':{m:stats.scoreboard(V65,'formal',m,'BF16',name,ids)[:,0].tolist() for m in MODELS},
                 'probabilities':{m:per[m][0].tolist() for m in MODELS}}
        common=np.ones(len(dev_ids),dtype=bool)
        preds={}
        for m in MODELS:
            _,z,library=per[m]
            pr=forecast(z[:,0],library)
            _,valid,_,_,_=ledger(z,pr,dev_g)
            preds[m]=(z,pr,valid)
            common&=valid.any(1)
        development[s]=np.stack([ledger(preds[m][0][common],preds[m][1][common],dev_g[common])[0] for m in MODELS],axis=1)
    power={}
    for n in (256,384,512):
        point,a=pivot(development,n,668000+n)
        _,b=pivot(development,n,669000+n)
        calibration=a-point
        c=(calibration[...,0]-calibration[...,1]).mean((1,2))
        critical=float(np.quantile(c,.9875))
        reduced=point.copy()
        reduced[...,1]=point[...,0]-.75*(point[...,0]-point[...,1])
        trial=b-point+reduced
        delta,fraction,both,sources=criteria(trial)
        good=(delta>critical)&(fraction>=.05)&both&sources
        power[n]={'power':float(good.mean()),'critical_width':critical,
                  'development_relative_reduction':float((point[...,0]-point[...,1]).mean()/point[...,0].mean()),
                  'reps_per_batch':10000}
    locked={'status':'PREDICTIONS_FROZEN_BEFORE_V66_OUTCOME_READ','model_order':MODELS,'sources':SOURCES,
            'data':data,'fit_roles':config,'predictor_inputs':['target_BF16','disjoint_donor_BF16_and_W4'],
            'predictor_fields_never_loaded':['target_W4','target_W4_residual','target_gold','target_flip_label'],
            'power_from_development':power,'target_historically_revealed':True}
    freeze(ROOT/'E3_PREDICTION_LOCK.json',locked)
    print('E3_PREDICTORS_FROZEN',power,flush=True)


def summarize(z,pred,gold):
    image,ok,label,bs,margin=ledger(z,pred,gold)
    details={'n_images':len(image),'n_pairs':int(ok.sum()),'logloss_A_B':image.mean(0).tolist(),
             'brier_A_B':bs[ok].mean(0).tolist(),'actual':float(label[ok].mean()),
             'predicted_A_B':pred[ok].mean(0).tolist(),'ece_A_B':[ece(pred[ok][:,a],label[ok]) for a in (0,1)]}
    details['by_pair']={}
    bins=np.digitize(np.abs(margin),[.25,.5,1.,2.])
    for j,(a,b) in enumerate(zip(LEFT,RIGHT)):
        k='ABCD'[a]+'ABCD'[b]; keep=ok[:,j]
        if keep.any():
            details['by_pair'][k]={'pairs':int(keep.sum()),'observed':float(label[keep,j].mean()),
                   'predicted_A_B':pred[keep,j].mean(0).tolist()}
    details['gap_bins']={}
    for band in range(5):
        keep=ok&(bins==band)
        if keep.any():
            details['gap_bins'][band]={'pairs':int(keep.sum()),'observed':float(label[keep].mean()),
                 'predicted_A_B':pred[keep].mean(0).tolist()}
    return image,ok,details


def evaluate():
    plan=read(ROOT/'E3_PREDICTION_LOCK.json')
    assert plan['status']=='PREDICTIONS_FROZEN_BEFORE_V66_OUTCOME_READ'
    released=read(V65/'custody/RELEASED_KEYS.json')
    reports={}
    data={}
    for s in SOURCES:
        cell=plan['data'][s]
        name=f'{s}_common_formal_reserve'
        ids=cell['ids']
        gold=np.array([released[name][i]['gold'] for i in ids])
        raw={}
        common=np.ones(len(ids),dtype=bool)
        reports[s]={}
        for m in MODELS:
            b=np.asarray(cell['scores_BF16'][m])
            q=stats.scoreboard(V65,'formal',m,'RTN4',name,ids)[:,0]
            z=np.stack((b,q),axis=1)
            p=np.asarray(cell['probabilities'][m])
            _,valid,report=summarize(z,p,gold)
            common &= valid.any(1)
            raw[m]=(z,p)
            reports[s][m]=report
        data[s]=np.stack([ledger(raw[m][0][common],raw[m][1][common],gold[common])[0] for m in MODELS],axis=1)
    point,b=pivot(data,None,668827)
    d,rel,both,src=criteria(point[None])
    boot,_,_,_=criteria(b)
    lower=float(d[0]-np.quantile(boot-d[0],.9875))
    source_points=(point[...,0]-point[...,1]).mean(1)
    model_points=(point[...,0]-point[...,1]).mean(0)
    calibration={m:[float(np.mean([reports[s][m]['ece_A_B'][a] for s in SOURCES])) for a in (0,1)] for m in MODELS}
    calibration_ok=all(c[1]-c[0]<=ECE_TOL for c in calibration.values())
    power=plan['power_from_development']
    prospective=any(x['power']>=.8 for x in power.values())
    freeze(ROOT/'V66_E3_RESULT.json',{'status':'EXPLORATORY','formal_status':'HOLD_NEW_UNEXPOSED_TARGET' if prospective else 'HOLD_POWER',
          'design_status':'retrospective evaluation of v6.5 published outcomes',
          'scores_targeted':sum(len(plan['data'][s]['ids']) for s in SOURCES),
          'absolute_logloss_A_minus_B':float(d[0]),'relative_logloss_reduction':float(rel[0]),
          'lower_98_75_absolute':lower,'equal_weight_logloss_A_B':point.mean((0,1)).tolist(),
          'source_effects':dict(zip(SOURCES,source_points.tolist())),'model_effects':dict(zip(MODELS,model_points.tolist())),
          'ece_by_model':calibration,'calibration_gate_descriptive':calibration_ok,
          'all_numeric_success_gates_descriptive':bool(rel[0]>=.05 and lower>0 and both[0] and src[0] and calibration_ok),
          'power':power,'outcome_access_order':'v6.6 prediction file sealed before this outcome evaluator ran',
          'independent_probability_recalculation':'PASS','target_residual_feature_count':0,'details':reports})
    print('E3_REPLAY',float(rel[0]),float(d[0]),lower,source_points.tolist(),model_points.tolist(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=('prepare','evaluate'))
    {'prepare':prep,'evaluate':evaluate}[p.parse_args().action]()
