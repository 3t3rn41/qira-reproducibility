"""Replay the frozen independent prediction and explore held-task transfer."""
from itertools import combinations
from math import sqrt
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit, ndtr
from scipy.stats import ks_2samp

from qira_data import CORE, geometry, load_version, packet, read, save, version_dir

PAIRS=np.array(list(combinations(range(4),2)))
I,J=PAIRS.T
B=10000
SOURCES=('vqa_v2','chartqa','textvqa','vizwiz')


def matrix(p,root,ids):
    scores={}
    for path,data in p.items():
        if not path.startswith(root+'_'):
            continue
        for row in data['rows']:
            assert row['sample_id'] not in scores
            scores[row['sample_id']]=row['semantic_logits']
    assert len(ids)==len(set(ids)) and len(ids)==len(scores)
    return np.array([scores[i] for i in ids])


def source_inputs():
    p=packet('v6.8',lambda n: n.startswith('scores/prediction_formal/qwen8/BF16/')
             or n in ('V68_E3_TARGET_LOCK.json','V68_E3_PREDICTION_LOCK.json'))
    target=p['V68_E3_TARGET_LOCK.json']
    f=p['V68_E3_PREDICTION_LOCK.json']
    v66=packet('v6.6',lambda n:n.startswith('donor_config/qwen8/') or n.startswith('scores/donor/qwen8/'))
    v69=packet('v6.9',lambda n: n=='V69_ROLE_LOCK.json' or n.startswith('scores/prediction_development/qwen8/BF16/')
              or n.startswith('scores/prediction_donor/qwen8/') or n.startswith('predictor_configs/'))
    development=v69['V69_ROLE_LOCK.json']['prediction']
    result={}
    for s,t in target['sources'].items():
        node=f['sources'][s]['qwen8']
        assert t['ids']==node['ids']
        expected=target['score_configs']['qwen8']
        for arm in CORE[:2]:
            cfg=v66[f'donor_config/qwen8/{arm}.json']
            assert expected[arm]['revision']==cfg['revision'] and expected[arm]['target_count']==len(cfg['target_names'])
            assert expected[arm]['prompt']==cfg['prompt']
        ids=node['donor_ids']
        d=np.stack([matrix(v66,f'scores/donor/qwen8/{arm}/{s}_common_pilot',ids) for arm in CORE[:2]],axis=1)
        bf=matrix(p,f"scores/prediction_formal/qwen8/BF16/{t['panel']}",t['ids'])
        np.testing.assert_array_equal(bf,node['BF16'])
        result[s]={'ids':t['ids'],'donor_ids':ids,'locked_AB':np.array(node['forecast_AB']),
                   'BF16':bf,'donor':d,'phase':'HISTORICAL_FORMAL_V68'}
    for s,role in development.items():
        dev,donor=(role[k] for k in ('development','donor'))
        for arm in CORE[:2]:
            q=v69[f'predictor_configs/{arm}.json']
            assert expected[arm]['revision']==q['revision'] and expected[arm]['prompt']==q['prompt']
            assert expected[arm]['target_count']==len(q['target_names'])
        source=[matrix(v66,f'scores/donor/qwen8/{arm}/{s}_common_pilot',donor['ids'])
                if role['reuse_qwen_donor'] else
                matrix(v69,f"scores/prediction_donor/qwen8/{arm}/{donor['panel']}",donor['ids'])
                for arm in CORE[:2]]
        bf=matrix(v69,f"scores/prediction_development/qwen8/BF16/{dev['panel']}",dev['ids'])
        result[s]={'ids':dev['ids'],'donor_ids':donor['ids'],'BF16':bf,
                   'donor':np.stack(source,axis=1),'phase':'DEVELOPMENT_V69'}
    pools=[set(info['donor_ids']) for info in result.values()]
    for s,x in result.items():
        assert all(set(x['ids']).isdisjoint(p) for p in pools),s
        assert len(x['donor'])==128
    return result


def probabilities(bf,donor):
    m=bf[:,I]-bf[:,J]
    eps=donor[:,1]-donor[:,0]
    centered=eps-eps.mean(1,keepdims=True)
    rad=np.sqrt(2)*np.linalg.norm(centered,axis=1)
    n=len(donor)
    baseline=.5*np.where(rad[None,None,:]>0,np.maximum(0,1-np.abs(m[:,:,None])/
                    np.where(rad>0,rad,np.inf)[None,None,:]),0).mean(2)
    z=eps[:,I]-eps[:,J]
    wins=np.where(m[:,:,None]>0,z.T[None,:,:]<-m[:,:,None],z.T[None,:,:]>-m[:,:,None]).sum(2)
    a=(n*baseline+.5)/(n+1)
    b=(wins+8*baseline+.5)/(n+9)
    target=-m
    sd=z.std(0,ddof=1)
    mean=z.mean(0)
    left=ndtr((target-mean)/np.maximum(sd,1e-300))
    gauss=np.where(m>0,left,1-left)
    gauss=np.where(sd>0,gauss,(m*(m+mean)<0).astype(float))
    gauss=(n*gauss+.5)/(n+1)
    return np.stack([a,b,gauss],axis=-1)


def independent(bf,donor):
    n=len(donor)
    raw=[w-b for b,w in donor]
    radii=[sqrt(2*sum((v-v.mean())**2)) for v in raw]
    rows=[]
    for b in bf:
        pair=[]
        for i,j in PAIRS:
            gap=b[i]-b[j]
            base=sum(.5*max(1-abs(gap)/r,0) for r in radii if r>0)/n
            crossings=sum(int((v[i]-v[j])<-gap) if gap>0 else int((v[i]-v[j])>-gap) for v in raw)
            pair.append(((n*base+.5)/(n+1),(crossings+8*base+.5)/(n+9)))
        rows.append(pair)
    return np.array(rows)


def gaussian_ablation(bf,donor,mean_covariance):
    e=donor[:,1]-donor[:,0]
    centered=e-e.mean(1,keepdims=True)
    cov=np.cov(centered,rowvar=False,ddof=1)
    dim=bf.shape[1]-1
    isotropic_trace=np.trace(cov)/dim
    np.testing.assert_allclose(np.trace(cov),dim*isotropic_trace,rtol=1e-14,atol=1e-14)
    pair_sd=np.sqrt(np.maximum(cov[I,I]+cov[J,J]-2*cov[I,J],0))
    m=np.abs(bf[:,I]-bf[:,J])
    ref=np.sqrt(2*isotropic_trace)
    iso=ndtr(-m/ref) if ref>0 else np.zeros_like(m)
    structured=np.where(pair_sd>0,ndtr(-m/np.maximum(pair_sd,1e-150)),0.)
    n=len(donor)
    return np.stack([(n*iso+.5)/(n+1),(n*structured+.5)/(n+1),mean_covariance],axis=-1)


def realized_radius(c,g):
    m=np.abs(g['gap'])
    r=np.sqrt(2*g['energy'])[:,None]
    p=.5*np.maximum(0,1.-m/np.maximum(r,1e-150))
    active=g['valid']
    n=active.sum(1)
    kept=n>0
    expected=(p*active).sum(1)[kept]/n[kept]
    actual=g['strict'].sum(1)[kept]/n[kept]
    contrast=actual-expected
    draws=replay_interval([contrast[:,None]],701785)[0][:,0]
    return {'evaluated_images':len(actual),'actual':float(actual.mean()),'radius_only':float(expected.mean()),
            'contrast_actual_minus_radius_only':float(contrast.mean()),
            'paired_95':np.quantile(draws,[.025,.975]).tolist(),
            'purpose':'After-outcome explanatory counterfactual using target norm'}


def make_features(bf,donor,pred):
    # A held task supplies only BF16 logits. Task moments come from its donor set.
    m=np.abs(bf[:,I]-bf[:,J])
    gap=np.log1p(m)
    ref=donor[:,0,I]-donor[:,0,J]
    er=donor[:,1]-donor[:,0]
    centered=er-er.mean(1,keepdims=True)
    energy=np.full(m.shape,np.log1p((centered**2).sum(1).mean()))
    var=np.broadcast_to(np.log1p((er[:,I]-er[:,J]).var(0,ddof=1)),m.shape)
    shift=np.abs(gap-np.median(np.log1p(np.abs(ref)),axis=0))
    structure=logit(pred[:,:,1])-logit(pred[:,:,0])
    return np.stack([gap,energy,var,shift,structure],axis=-1)


def lock(data):
    forecasts={}
    for s,item in data.items():
        z=item['BF16']
        p=probabilities(z,item['donor'])
        if 'locked_AB' in item:
            np.testing.assert_allclose(p[:,:,:2],item['locked_AB'],rtol=0,atol=1e-14)
        np.testing.assert_allclose(p[:,:,:2],independent(z,item['donor']),rtol=0,atol=1e-14)
        transfer={k:probabilities(z,other['donor']).tolist() for k,other in data.items() if k!=s}
        forecasts[s]={'phase':item['phase'],'ids':item['ids'],'donor_ids':item['donor_ids'],
                      'matched_AB_covariance_gaussian':p.tolist(),'cross_task_AB_covariance_gaussian':transfer,
                      'gaussian_trace_control':gaussian_ablation(z,item['donor'],p[:,:,2]).tolist(),
                      'features':make_features(z,item['donor'],p).tolist()}
    save('QIRA_PREDICTION_LOCK.json',{'scope':'v7 historical replay CPU forecast before stage reads evaluation records',
          'inputs':['target BF16','frozen donor BF16 and RTN4'],'target_W4_W8_or_label_inputs':0,
          'variant_order':['A_isotropic','B_empirical','C_covariance_gaussian'],'sources':forecasts})
    return forecasts


def metrics(p,g):
    valid=g['valid']
    y=g['strict']
    n=valid.sum(1)
    usable=n>0
    ll=np.where(y[:,:,None],-np.log(p),-np.log1p(-p))
    br=(p-y[:,:,None])**2
    img=(ll*valid[:,:,None]).sum(1)[usable]/n[usable,None]
    brier=(br*valid[:,:,None]).sum(1)[usable]/n[usable,None]
    ece=[]
    tables=[]
    for values in p.transpose(2,0,1):
        vals=values[valid]
        result=y[valid]
        bins=np.minimum((10*vals).astype(int),9)
        err=0.
        table=[]
        for j in range(10):
            kept=bins==j
            if kept.any():
                pred=float(vals[kept].mean())
                fact=float(result[kept].mean())
                err+=abs(pred-fact)*kept.mean()
                table.append({'bin':j,'pairs':int(kept.sum()),'predicted':pred,'observed':fact})
        ece.append(float(err))
        tables.append(table)
    totals=img.mean(0)
    return {'effective_images':int(usable.sum()),'pairs':int(valid.sum()),'observed':float(y[valid].mean()),
            'image_mean_logloss':totals.tolist(),'image_mean_brier':brier.mean(0).tolist(),
            'pair_weighted_ece':ece,'calibration_bins':tables,
            'relative_vs_A':((totals[0]-totals)/totals[0]).tolist()},img


def make_labels(data):
    out={}
    for v in ('v6.8','v6.9'):
        for c in load_version(v):
            if c.model!='qwen8':
                continue
            expected=data[c.source]
            index={x:i for i,x in enumerate(expected['ids'])}
            assert set(index)==set(c.ids)
            order=np.array([index[x] for x in c.ids])
            np.testing.assert_array_equal(c.scores['BF16'],expected['BF16'][order])
            out[c.source]=(c,geometry(c,'RTN4'),order)
    return out


def apply_loto(source,forecasts,evaluation):
    train=[]
    for s,(c,g,order) in evaluation.items():
        if source==s:
            continue
        p=np.asarray(forecasts[s]['matched_AB_covariance_gaussian'])[order]
        f=np.asarray(forecasts[s]['features'])[order]
        valid=g['valid']
        img,_=np.where(valid)
        w=1/(np.maximum(valid.sum(1)[img],1)*len(c.ids))
        train.append((f[valid],logit(p[:,:,1][valid]),g['strict'][valid],w))
    X,z,y,w=(np.concatenate(v) for v in zip(*train))
    mean=X.mean(0)
    scale=np.maximum(X.std(0),1e-8)
    xx=np.column_stack([np.ones(len(X)),(X-mean)/scale])
    # Normalize the fit to an effective mass of 128 images.
    w=w*128/w.sum()
    penalty=np.array([4.,16.,16.,16.,16.,16.])
    def objective(beta):
        v=z+xx@beta
        val=np.dot(w,np.logaddexp(0.,v)-y*v)+.5*np.dot(penalty,beta**2)
        grad=xx.T@(w*(expit(v)-y))+penalty*beta
        return val,grad
    fit=minimize(objective,np.zeros(6),jac=True,method='BFGS',options={'gtol':1e-7})
    assert fit.success or np.linalg.norm(fit.jac)<1e-6
    f=np.asarray(forecasts[source]['features'])
    p=np.asarray(forecasts[source]['matched_AB_covariance_gaussian'])
    beta=fit.x
    predicted=expit(logit(p[:,:,1])+beta[0]+((f-mean)/scale)@beta[1:])
    return predicted,{'training_sources':list(s for s in evaluation if s!=source),
                      'features':['log_BF16_margin','donor_energy','donor_pair_variance','BF16_margin_shift','B_A_logit_delta'],
                      'adjustment_coefficients':beta.tolist(),'training_feature_mean':mean.tolist(),
                      'training_feature_scale':scale.tolist(),'trained_on_held_task_labels':0}


def rel(x):
    return (x[...,0]-x[...,1])/x[...,0]


def replay_interval(images,seed):
    clouds=[]
    for j,q in enumerate(images):
        rng=np.random.default_rng(seed+j)
        w=rng.multinomial(len(q),np.full(len(q),1/len(q)),size=B)
        clouds.append(w@q/len(q))
    return clouds


def gap_shift(item,c,g):
    d=item['donor']
    donor_gap=np.abs(d[:,0,I]-d[:,0,J])
    target_gap=np.abs(g['gap'])
    e=d[:,1]-d[:,0]
    u=e-e.mean(1,keepdims=True)
    donor_energy=(u*u).sum(1)
    tgt_energy=g['energy']
    return {'BF16_margin_medians_donor_target':[float(np.median(donor_gap)),float(np.median(target_gap))],
            'BF16_margin_KS_descriptive':float(ks_2samp(donor_gap.ravel(),target_gap.ravel()).statistic),
            'energy_mean_donor_target_post_reveal':[float(donor_energy.mean()),float(tgt_energy.mean())],
            'energy_KS_post_reveal_descriptive':float(ks_2samp(donor_energy,tgt_energy).statistic),
            'pair_mean_error_donor':(e[:,I]-e[:,J]).mean(0).tolist(),
            'pair_mean_error_target_post_reveal':(g['post']-g['gap']).mean(0).tolist(),
            'candidate_count':c.k}


def historical_v66():
    archive=packet('v6.6',lambda n:n in ('E3_PREDICTION_LOCK.json','V66_E3_RESULT.json'))
    frozen=archive['E3_PREDICTION_LOCK.json']
    old=archive['V66_E3_RESULT.json']
    cohorts={(c.source,c.model):c for c in load_version('v6.5')}
    panel=[]
    sources={}
    for s in frozen['sources']:
        f=frozen['data'][s]
        details=[]
        common=np.ones(len(f['ids']),dtype=bool)
        for m in frozen['model_order']:
            c=cohorts[s,m]
            order={x:i for i,x in enumerate(c.ids)}
            idx=[order[x] for x in f['ids']]
            np.testing.assert_array_equal(c.scores['BF16'][idx],f['scores_BF16'][m])
            g=geometry(c,'RTN4')
            validity=g['valid'][idx]
            actual=g['strict'][idx]
            p=np.asarray(f['probabilities'][m])
            raw=np.where(actual[:,:,None],-np.log(p),-np.log1p(-p))
            size=validity.sum(1)
            common &=size>0
            details.append((raw*validity[:,:,None]).sum(1)/np.maximum(size[:,None],1))
        x=np.stack(details,axis=1)[common]
        panel.append(x.mean(1))
        value=x.mean(0)
        sources[s]={'joint_effective_images':len(x),'model_A_B':dict(zip(frozen['model_order'],value.tolist())),
                    'effects_AB_by_model_and_source':(value[:,0]-value[:,1]).tolist()}
        np.testing.assert_allclose((value[:,0]-value[:,1]).mean(),old['source_effects'][s],rtol=0,atol=1e-14)
    point=np.mean([x.mean(0) for x in panel],axis=0)
    np.testing.assert_allclose(point,old['equal_weight_logloss_A_B'],rtol=0,atol=1e-14)
    joint=np.mean(replay_interval(panel,668827),axis=0)
    d=point[0]-point[1]
    lower=float(d-np.quantile(joint[:,0]-joint[:,1]-d,.9875))
    np.testing.assert_allclose(lower,old['lower_98_75_absolute'],rtol=0,atol=1e-14)
    return {'status':old['status'],'formal_status':old['formal_status'],'source_data':sources,
            'relative_gain':float(rel(point)),'lower_98_75_absolute':lower,'independent_replay':'PASS'}


def run():
    data=source_inputs()
    forecasts=lock(data)
    evaluation=make_labels(data)
    dev=packet('v6.9',lambda n:n=='V69_DEVELOPMENT_INPUTS.json')['V69_DEVELOPMENT_INPUTS.json']['prediction']
    for s,d in dev.items():
        assert d['ids']==forecasts[s]['ids'] and d['donor_ids']==forecasts[s]['donor_ids']
        np.testing.assert_array_equal(data[s]['donor'],d['donor'])
        np.testing.assert_allclose(np.asarray(forecasts[s]['matched_AB_covariance_gaussian'])[:,:,:2],
                                   d['prediction'],rtol=0,atol=1e-14)
    transfer={}
    shifts={}
    covariance={}
    loci={}
    loto_predictions={}
    for s in SOURCES:
        predicted,meta=apply_loto(s,forecasts,evaluation)
        loto_predictions[s]={'probability':predicted.tolist(),'fit':meta}
    save('QIRA_LOTO_PREDICTION_LOCK.json',{'phase':'HISTORICAL_EXPLORATORY', 'sources':loto_predictions})
    for s,(c,g,order) in evaluation.items():
        p=np.asarray(forecasts[s]['matched_AB_covariance_gaussian'])[order]
        a,img=metrics(p,g)
        shift=gap_shift(data[s],c,g)
        gaussian=np.array(forecasts[s]['gaussian_trace_control'])[order]
        stat_g,which=metrics(gaussian,g)
        sim=replay_interval([which],701773)[0]
        covariance[s]={'scores':stat_g,
                       'zero_mean_iso_minus_zero_mean_covariance_95':np.quantile(sim[:,0]-sim[:,1],[.025,.975]).tolist(),
                       'zero_mean_covariance_minus_mean_covariance_95':np.quantile(sim[:,1]-sim[:,2],[.025,.975]).tolist(),
                       'target_slice_radius_control':realized_radius(c,g)}
        d=forecasts[s]['cross_task_AB_covariance_gaussian']
        x={}
        for t in SOURCES:
            if t==s:
                continue
            q=np.asarray(d[t])[order]
            transfer_metrics,_=metrics(q,g)
            x[t]=transfer_metrics | {'delta_B_loss_vs_matched_donor':transfer_metrics['image_mean_logloss'][1]-a['image_mean_logloss'][1]}
        other_pred=np.array(loto_predictions[s]['probability'])[order]
        stat,_=metrics(np.concatenate([p,other_pred[:,:,None]],axis=2),g)
        loci[s]=stat
        shifts[s]=shift
        transfer[s]={'phase':data[s]['phase'],'matched':a,'cross_task_donor':x,'image_vectors':img}
    formal=['vqa_v2','chartqa']
    image=[transfer[s]['image_vectors'] for s in formal]
    center=np.mean([x.mean(0) for x in image],axis=0)
    sims=replay_interval(image,688200)
    avg=np.mean(sims,axis=0)
    gain=float(rel(center))
    lower97=gain-np.quantile(rel(avg)-gain,.975)
    old=read(version_dir('v6.8')/'V68_E3_RESULT.json')
    np.testing.assert_allclose(center[:2],old['logloss_A_B'],rtol=0,atol=1e-14)
    np.testing.assert_allclose(gain,old['relative_improvement'],rtol=0,atol=1e-14)
    np.testing.assert_allclose(lower97,old['relative_lower_97_5'],rtol=0,atol=1e-14)
    for s in formal:
        ref=old['per_source_model'][s]['qwen8']
        now=transfer[s]['matched']
        np.testing.assert_allclose(now['pair_weighted_ece'][:2],ref['ece_A_B'],rtol=0,atol=1e-14)
        np.testing.assert_allclose(now['image_mean_logloss'][:2],ref['logloss_A_B'],rtol=0,atol=1e-14)
    # The historical stage used an independent target lock before W4/W8 and key release.
    sys.path.insert(0,str(version_dir('v6.8')))
    import qira_v68_receipts as receipt
    p,timestamps=receipt.packet()
    _,records=receipt.scores(p)
    audit=receipt.target_audit(p,timestamps,records)
    assert audit['status']=='PASS'
    r={s:{k:v for k,v in e.items() if k!='image_vectors'} for s,e in transfer.items()}
    save('QIRA_PREDICTION.json',{'historical_status':old['status'],'new_v7_status':'HISTORICAL_EXPLORATORY',
         'historical_sources':formal,'matched_and_cross_task':r,'donor_and_target_shift':shifts,
         'pooled_historical_A_B_covariance':center.tolist(),'historical_B_relative_gain':gain,
         'historical_relative_one_sided_lower_97_5':float(lower97),'historical_prediction_and_label_order_audit':audit,
         'leave_one_task_calibration':loci,'leave_one_task_model_order':['A','B','C_covariance','B_adjusted_on_other_tasks'],
         'gaussian_trace_and_direction_control':{'order':['isotropic_zero_mean','covariance_zero_mean','covariance_donor_mean'],
                                                  'sources':covariance},
         'earlier_v66_retrospective_replay':historical_v66(),
         'loto_fits':{s:x['fit'] for s,x in loto_predictions.items()},
         'historical_independent_predictions_v7_new':0,'V69_held_new_power':read(version_dir('v6.9')/'V69_E1_RESULT.json')['status']})
    point={s:float(rel(transfer[s]['image_vectors'].mean(0))) for s in SOURCES}
    hist=read(version_dir('v6.9')/'V69_E3_RESULT.json')['historical_interaction']
    contrast=point['chartqa']-point['vqa_v2']
    np.testing.assert_allclose(contrast,hist['source_method_interaction']['chartqa minus vqa_v2']['relative_gain_difference'],atol=1e-14,rtol=0)
    rng_sim=replay_interval(image,701650)
    delta=rel(rng_sim[1])-rel(rng_sim[0])
    structured={}
    for s in SOURCES:
        p=loci[s]['image_mean_logloss']
        structured[s]={'B_minus_adjusted_loss':p[1]-p[3],
                       'target_role':r[s]['phase'],'task_shift':shifts[s]}
    save('QIRA_HETEROGENEITY.json',{'status':'HISTORICAL_EXPLORATORY',
        'source_relative_gains':point,'chartqa_minus_vqa_v2_gain':contrast,
        'chartqa_minus_vqa_v2_basic_95':(2*contrast-np.quantile(delta,[.975,.025])).tolist(),
        'v69_same_historical_interaction':hist,'historical_equal_source_gain_if_left_out':
         {'vqa_v2':point['chartqa'],'chartqa':point['vqa_v2']},
        'loto_adjusted_model':structured,'candidate_count_predictive_inputs_all_four':True,
        'v69_exploratory_random_intercepts':read(version_dir('v6.9')/'V69_E3_HIERARCHICAL.json')})
    print('QIRA_PREDICTION',gain,contrast,{s:loci[s]['image_mean_logloss'][1]-loci[s]['image_mean_logloss'][3] for s in SOURCES},flush=True)


if __name__=='__main__':
    run()
