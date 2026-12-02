"""QIRA historical metrics, conditional flip analysis and native recipe contrasts."""
from collections import Counter, defaultdict
import csv
from itertools import combinations
import math

import numpy as np
from scipy.linalg import solve
from scipy.special import expit

from qira_data import BASE, CORE, HERE, geometry, load, packet, read, save, version_dir

REPS=2000
BINS=(.25,.5,1,2)
LABELS=('0','(0,0.25)','[0.25,0.5)','[0.5,1)','[1,2)','[2,+inf)')
QUANT=(.1,.25,.5,.75,.9)
ARMS=('RTN4','RTN8','GPTQ4','AWQ4')
SEED=701000


def summary(x):
    x=np.asarray(x)
    return {'n':len(x),'mean':float(x.mean()),'quantiles':np.quantile(x,QUANT).tolist()} if x.size else {'n':0}


def ci(x):
    x=np.asarray(x)
    x=x[np.isfinite(x)]
    return np.quantile(x,[.025,.975]).tolist() if x.size else None


def ratio(n,d):
    return np.divide(n,d,out=np.full_like(np.asarray(n,dtype=float),np.nan),where=d>0)


def aggregate_by_cluster(groups, arrays):
    _,index=np.unique(groups,return_inverse=True)
    sums=np.zeros((1+index.max(),arrays.shape[1]))
    np.add.at(sums,index,arrays)
    return sums


def table_metrics(c,arm,g,weights):
    n=len(c.ids)
    counts=g['valid'].sum(1)
    useful=counts>0
    rate=ratio(g['strict'].sum(1),counts)
    tie=ratio(g['tied'].sum(1),counts)
    masks={'all':useful, 'pairwise_stable':g['stable']&useful,'all_arms_common':g['common']&useful,
           'BF16_unique_correct' if c.reference=='BF16' else 'reference_unique_correct':g['top_correct']&useful,
           'BF16_unique_wrong' if c.reference=='BF16' else 'reference_unique_wrong':g['top_wrong']&useful}
    if g['core'] is not None:
        masks.update(core_stable=g['core']&useful, core_stable_correct=g['core']&g['top_correct']&useful,
                     core_stable_wrong=g['core']&g['top_wrong']&useful)
    results={}
    draws={}
    for tag,idx in masks.items():
        p=np.where(idx,rate,0.)
        t=np.where(idx,tie,0.)
        sums=aggregate_by_cluster(c.clusters,np.column_stack((p,t,idx)))
        k=weights@sums
        est=ratio(k[:,0],k[:,2])
        draws[tag]=est
        row={'effective_images':int(idx.sum()),'valid_pairs':int(g['valid'][idx].sum()),
             'strict_reversals':int(g['strict'][idx].sum()),'new_ties':int(g['tied'][idx].sum())}
        if idx.any():
            row.update(image_mean_strict=float(rate[idx].mean()),image_mean_new_tie=float(tie[idx].mean()),
                       bootstrap_95=ci(est), new_tie_bootstrap_95=ci(ratio(k[:,1],k[:,2])))
        results[tag]=row
    return {'images':n,'clusters':len(set(c.clusters)),'candidate_count':c.k,
            'legal_reference_count':int((c.gold>=0).sum()),
            'original_tied_wrong_pairs':int((g['wrong']&(g['gap']==0)).sum()),
            'any_pairwise_unique_top_stable':float(g['stable'].mean()),
            'all_arms_unique_top_stable':float(g['common'].mean()),
            'core_unique_top_stable':float(g['core'].mean()) if g['core'] is not None else None,
            'partitions':results},draws


def bands(gap):
    return np.where(gap==0,0,np.searchsorted(BINS,gap,side='right')+1)


def pfr_by_band(c,g,energy_cut,rng):
    gap=np.abs(g['gap'])
    classes=bands(gap)
    e=np.searchsorted(energy_cut,g['energy'],side='right')
    kept=g['valid'].sum(1)
    w=1/np.maximum(kept,1)
    group_keys=np.unique(c.clusters)
    W=rng.multinomial(len(group_keys),np.full(len(group_keys),1/len(group_keys)),size=REPS)
    rows=[]
    for a,label in enumerate(LABELS):
        for b in range(3):
            wrong=g['wrong']&(classes==a)&(e[:,None]==b)
            test=g['valid']&wrong
            hit=g['strict']&test
            denom=(w[:,None]*test).sum(1)
            numer=(w[:,None]*hit).sum(1)
            sums=aggregate_by_cluster(c.clusters,np.column_stack([numer,denom]))
            sims=W@sums
            rows.append({'gap_bin':label,'energy_tertile':b+1,
                         'images_with_pairs':int(wrong.any(1).sum()),'original_pairs':int(wrong.sum()),
                         'valid_pairs':int(test.sum()),'strict_flips':int(hit.sum()),
                         'image_weighted_probability':float(numer.sum()/denom.sum()) if denom.sum()>0 else None,
                         'bootstrap_95':ci(ratio(sims[:,0],sims[:,1])) if denom.sum()>0 else None})
    return rows


def smooth_curve(g,cut):
    m=np.log1p(np.abs(g['gap']))
    e=np.searchsorted(cut,g['energy'],side='right')
    weights=1/np.maximum(g['valid'].sum(1),1)
    out=[]
    grid=(.06,.125,.25,.375,.5,.75,1.,1.5,2.,3.,5.,8.)
    for value in grid:
        row={'margin':value,'energy_cells':[]}
        kernel=np.maximum(0.,1.-np.abs(m-math.log1p(value))/.17)
        for b in range(3):
            w=kernel*g['valid']*(weights*(e==b))[:,None]
            row['energy_cells'].append({'effective_weight':float(w.sum()),
                                        'probability':float((w*g['strict']).sum()/w.sum()) if w.sum()>=5 else None})
        out.append(row)
    return out


def smooth_curve_bootstrap(c,g,cut,W,cluster_lookup):
    """Use the same image weights for a source's models and precision arms."""
    rows=smooth_curve(g,cut)
    margin=np.log1p(np.abs(g['gap']))
    rank=np.searchsorted(cut,g['energy'],side='right')
    image_weight=1/np.maximum(g['valid'].sum(1),1)
    packet=[]
    for row in rows:
        kernel=np.maximum(0,1-np.abs(margin-math.log1p(row['margin']))/.17)*g['valid']
        for j in range(3):
            weight=kernel*(image_weight*(rank==j))[:,None]
            packet.extend([(weight*g['strict']).sum(1),weight.sum(1)])
    loc=[cluster_lookup[v] for v in c.clusters]
    agg=np.zeros((len(cluster_lookup),len(packet)))
    np.add.at(agg,loc,np.asarray(packet).T)
    z=W@agg
    samples=ratio(z[:,::2],z[:,1::2]).reshape(len(W),len(rows),3)
    for i,row in enumerate(rows):
        for j,item in enumerate(row['energy_cells']):
            if item['probability'] is None:
                samples[:,i,j]=np.nan
                item['image_bootstrap_95']=None
            else:
                item['image_bootstrap_95']=ci(samples[:,i,j])
    return rows,samples


def curve_contrasts(cells):
    comparisons={}
    entries=list(cells.items())
    for i,((m,s,a),(left,x)) in enumerate(entries):
        for (n,t,b),(right,y) in entries[i+1:]:
            axis=('model' if s==t and a==b and m!=n else
                  'task' if m==n and a==b and s!=t else
                  'precision' if m==n and s==t and a!=b else None)
            if axis is None:
                continue
            values=[]
            for j,(rr,ss) in enumerate(zip(left,right)):
                assert rr['margin']==ss['margin']
                for k,(p,q) in enumerate(zip(rr['energy_cells'],ss['energy_cells'])):
                    if p['probability'] is None or q['probability'] is None:
                        continue
                    values.append({'margin':rr['margin'],'within_cell_energy_tertile':k+1,
                                   'right_minus_left':q['probability']-p['probability'],
                                   'pointwise_95':ci(y[:,j,k]-x[:,j,k])})
            comparisons[f'{m}/{s}/{a} versus {n}/{t}/{b}']={'varying_coordinate':axis,'common_support':values}
    return comparisons


def structures(c,g):
    x=g['error']
    i,j=g['pairs'].T
    err=g['post']-g['gap']
    cov=np.cov(x,rowvar=False,ddof=1)
    diff=np.cov(err,rowvar=False,ddof=1)
    np.testing.assert_allclose(cov[i,i]+cov[j,j]-2*cov[i,j],np.diag(diff),atol=1e-11,rtol=1e-13)
    corr=ratio(cov,np.sqrt(np.diag(cov)[:,None]*np.diag(cov)))
    directions={}
    for p,(a,b) in enumerate(g['pairs']):
        absolute=err[:,p]
        signed=np.sign(g['gap'][:,p])*absolute
        directions[f'{a+1}-{b+1}']={'difference':summary(absolute),
                        'positive_share':float((absolute>0).mean()),'negative_share':float((absolute<0).mean()),
                        'zero_share':float((absolute==0).mean()),
                        'against_original_margin':summary(signed[g['valid'][:,p]]),
                        'difference_variance':float(diff[p,p])}
    by_letters={}
    for a,b in combinations('ABCD',2):
        values=[]
        for k,mp in enumerate(c.letter_maps):
            if a not in mp or b not in mp:
                continue
            labels=c.labels[k]
            i0,j0=(labels.index(mp[v]) for v in (a,b))
            values.append(x[k,i0]-x[k,j0])
        by_letters[a+b]=summary(values)
    bound=(np.abs(g['gap'])>=np.sqrt(2*g['energy'])[:,None])
    assert not (bound&g['strict']).any()
    return {'reference_margin_abs_wrong_pairs':summary(np.abs(g['gap'][g['wrong']])),
            'relative_perturbation_norm':summary(np.sqrt(g['energy'])),
            'relative_perturbation_energy':summary(g['energy']),
            'candidate_centered_error_means':x.mean(0).tolist(),'candidate_covariance':cov.tolist(),
            'candidate_correlation':[[None if not np.isfinite(q) else q.item() for q in r] for r in corr],
            'error_difference_covariance':diff.tolist(),'semantic_directions':directions,
            'letter_directions':by_letters,'same_energy_bound_flip_violations':0}


def main_cohorts(cohorts):
    def selected(c):
        if c.model=='qwen8':
            return c.version=='v6.3'
        if c.model=='phi':
            return c.version==('v6.3' if c.source=='textvqa' else 'v6.4')
        return c.model=='gemma4b' and c.version==('v6.7' if c.source=='vizwiz' else 'v6.5')
    return [c for c in cohorts if c.view=='R' and set(CORE)<=set(c.arms) and selected(c)]


def fit_logistic(X,y,w,precision=None,steps=60):
    beta=np.zeros(X.shape[1])
    prec=np.asarray(precision) if precision is not None else np.full(X.shape[1],1e-6)
    for iterations in range(steps):
        p=expit(X@beta)
        pv=np.maximum(p*(1-p),1e-8)
        grad=X.T@(w*(y-p))-prec*beta
        h=X.T@(X*(w*pv)[:,None])+np.diag(prec)
        delta=solve(h,grad,assume_a='pos')
        if np.max(np.abs(delta))>3:
            delta*=3/np.max(np.abs(delta))
        beta+=delta
        if np.max(np.abs(delta))<1e-7:
            break
    return beta,h,iterations+1


def design(c,arm,g):
    valid=g['valid']
    img,pair=np.where(valid)
    margin=np.log1p(np.abs(g['gap'][img,pair]))
    e=np.log1p(g['energy'])
    e-=e.mean()
    X=np.column_stack([np.ones(len(margin)),margin,e[img]])
    y=g['strict'][img,pair].astype(float)
    w=1/valid.sum(1)[img]
    return X,y,w,img


def cell_reg(c,g,arm,W,cluster_lookup):
    X,y,w,img=design(c,arm,g)
    beta,h,niter=fit_logistic(X,y,w)
    probabilities=expit(X@beta)
    score=X*(w*(y-probabilities))[:,None]
    loc=[cluster_lookup[v] for v in c.clusters]
    agg=np.zeros((len(cluster_lookup),X.shape[1]))
    np.add.at(agg,np.array(loc)[img],score)
    shift=(W-1)@agg@np.linalg.inv(h)
    cloud=shift+beta
    residual=[]
    mb=bands(np.expm1(X[:,1]))
    for b in range(1,6):
        k=mb==b
        residual.append(float(np.average((y-probabilities)[k],weights=w[k])) if np.any(k) else None)
    return {'coefficients':beta.tolist(),'margin_log_odds_95':ci(cloud[:,1]),'energy_log_odds_95':ci(cloud[:,2]),
            'image_weighted_bias_by_nonzero_gap_bin':residual,'iterations':niter,
            'paired_records':len(y)},cloud[:,1:]


def mixed(cells):
    models=sorted({c.model for c,_,_ in cells})
    tasks=sorted({c.source for c,_,_ in cells})
    designs=[]
    outcome=[]
    weights=[]
    for c,arm,g in cells:
        X,y,w,_=design(c,arm,g)
        M=np.zeros((len(X),len(models)))
        T=np.zeros((len(X),len(tasks)))
        M[:,models.index(c.model)]=1
        T[:,tasks.index(c.source)]=1
        designs.append(np.column_stack([X,np.repeat(arm=='RTN8',len(X)),M,T]))
        outcome.append(y)
        weights.append(w)
    X=np.concatenate(designs)
    y=np.concatenate(outcome)
    w=np.concatenate(weights)
    assert np.linalg.matrix_rank(X[:,:4])==4
    m=np.arange(4,4+len(models))
    t=np.arange(m[-1]+1,X.shape[1])
    variances=np.array([.5,.5])
    steps=0
    for outer in range(36):
        penalty=np.r_[np.full(4,1e-6),np.full(len(m),1/variances[0]),np.full(len(t),1/variances[1])]
        beta,h,steps=fit_logistic(X,y,w,penalty)
        posterior=np.diag(np.linalg.inv(h))
        nv=np.maximum(1e-6,[np.mean(beta[m]**2+posterior[m]),np.mean(beta[t]**2+posterior[t])])
        variance_gap=np.max(np.abs(nv-variances))
        if variance_gap<1e-4:
            break
        variances=nv
    return {'method':'Penalized logistic random intercepts, Laplace posterior moment updates, image-balanced weights',
            'fixed_effect_order':['intercept','log1p_margin','within_cell_centered_log1p_energy','RTN8'],
            'coefficients':beta[:4].tolist(),'model_random_intercepts':dict(zip(models,beta[m].tolist())),
            'task_random_intercepts':dict(zip(tasks,beta[t].tolist())),'random_intercept_variances':variances.tolist(),
            'outer_iterations':outer+1, 'last_IRLS_iterations':steps,
            'variance_update_converged':bool(variance_gap<1e-4)}


def fixed_effect_reports(reg):
    data={}
    for grouping in ('model','source'):
        groups=defaultdict(list)
        for c,(fit,cloud) in reg:
            groups[getattr(c,grouping)].append((fit,cloud,c.source))
        for group,arr in groups.items():
            center=np.mean([q['coefficients'][1:] for q,_,_ in arr],axis=0)
            cloud=np.mean([v for _,v,_ in arr],axis=0)
            intervals=[ci(cloud[:,i]) for i in range(2)]
            data[f'{grouping}/{group}']={'cell_count':len(arr),'coefficients':center.tolist(),
                'margin_ci95':intervals[0],'energy_ci95':intervals[1],
                'expected_directions':bool(center[0]<0 and center[1]>0),
                'both_CIs_expected':bool(intervals[0][1]<0 and intervals[1][0]>0)}
    return data


def joint_slope_intervals(reg):
    observed=np.array([f['coefficients'][1:] for _,(f,_) in reg])
    simulated=np.stack([v for _,(_,v) in reg],axis=1)
    sd=simulated.std(0,ddof=1)
    assert (sd>0).all()
    cutoff=float(np.quantile(np.max(np.abs((simulated-observed)/sd),axis=(1,2)),.95))
    low=observed-cutoff*sd
    high=observed+cutoff*sd
    rows={}
    for i,(c,_) in enumerate(reg):
        rows[f'{c.model}/{c.source}']={
            'margin_95_simultaneous':[low[i,0].item(),high[i,0].item()],
            'energy_95_simultaneous':[low[i,1].item(),high[i,1].item()],
            'both_expected_directions':bool(high[i,0]<0 and low[i,1]>0),
        }
    return {'max_standardized_abs_cutoff':cutoff,'tests':observed.size,'cells':rows}


def paired_models(cohorts,geoms):
    result={}
    for version in ('v6.3','v6.4','v6.5','v6.7'):
        group=[c for c in cohorts if c.version==version and set(CORE)<=set(c.arms)]
        for pos,s in enumerate(sorted({c.source for c in group})):
            by={c.model:c for c in group if c.source==s}
            if 'qwen8' not in by or len(by)<2:
                continue
            first=by['qwen8']
            for m,second in by.items():
                if m=='qwen8':
                    continue
                idx={i:j for j,i in enumerate(second.ids)}
                a=[j for j,i in enumerate(first.ids) if i in idx]
                b=[idx[first.ids[j]] for j in a]
                assert a
                np.testing.assert_array_equal(first.gold[a],second.gold[b])
                items=[(first,a),(second,b)]
                g=[geoms[c.name,'RTN4'] for c,_ in items]
                common=np.logical_and.reduce([v['core'][order]&(v['valid'][order].sum(1)>0)
                                             for (_,order),v in zip(items,g)])
                contrasts=[]
                for arm in ('RTN4','RTN8'):
                    model_rates=[]
                    for c,order in items:
                        info=geoms[c.name,arm]
                        model_rates.append(np.nan_to_num(ratio(info['strict'][order].sum(1),
                                                              info['valid'][order].sum(1))))
                    contrasts.append((model_rates[1]-model_rates[0])*common)
                rows=np.column_stack([*contrasts,common])
                groups=[first.clusters[j] for j in a]
                agg=aggregate_by_cluster(groups,rows)
                rng=np.random.default_rng(SEED+26500+len(result)+pos)
                n=len(agg)
                samples=rng.multinomial(n,np.full(n,1/n),size=REPS)@agg
                diff=ratio(samples[:,:2],samples[:,2:3])
                result[f'{version}/{s}/{m}_minus_qwen8']={'matched_images':len(a),
                       'both_models_core_stable_valid':int(common.sum()),
                       'rates_diff_W4_W8':(rows[:,:2].sum(0)/common.sum()).tolist(),
                       'image_bootstrap_95':[ci(diff[:,j]) for j in range(2)]}
    return result


def comparison(cohorts,geoms):
    source_order=list(packet('v6.4',lambda n:n=='FORMAL_LOCK.json')['FORMAL_LOCK.json']['branches']['E2'])
    old=read(version_dir('v6.4')/'结果归档'/'PRIMARY_RESULT.json')['E2']
    cells={c.source:c for c in cohorts if c.version=='v6.4' and c.model=='qwen8'}
    comparisons=(('RTN4','GPTQ4'),('RTN4','AWQ4'),('GPTQ4','AWQ4'))
    sources={}
    data=[]
    energy_contrasts=[]
    parts={}
    for s in source_order:
        c=cells[s]
        g=[geoms[c.name,a] for a in ARMS]
        valid=g[0]['common']&(g[0]['valid'].sum(1)>0)
        z={a:geoms[c.name,a] for a in ARMS}
        r={a:np.nan_to_num(ratio(v['strict'].sum(1),v['valid'].sum(1))) for a,v in z.items()}
        d=np.column_stack([r[a]-r[b] for a,b in comparisons])
        energies=np.column_stack([z[a]['energy']-z[b]['energy'] for a,b in comparisons])
        data.append(np.column_stack([d*valid[:,None],valid]))
        energy_contrasts.append(energies[valid].mean(0))
        sources[s]={'images':len(c.ids),'common_valid':int(valid.sum()),
                    'contrasts':d[valid].mean(0).tolist(),'method_results':{}}
        radius_predictions={}
        for a in ARMS:
            gg=z[a]
            gaps=np.abs(gg['gap'])
            e=gg['energy']
            p=np.maximum(0,1.-gaps/np.maximum(np.sqrt(2*e)[:,None],1e-300))*.5
            pp=ratio((p*gg['valid']).sum(1),gg['valid'].sum(1))
            radius_predictions[a]=pp[valid]
            sources[s]['method_results'][a]={
                'image_strict_rate':float(r[a][valid].mean()),
                'unique_top_agreement_BF16':float(gg['stable'].mean()),
                'mean_centered_energy':float(e[valid].mean()),
                'pair_error_difference_var':(gg['post']-gg['gap'])[valid].var(0,ddof=1).tolist(),
                'actual_minus_equal_energy_isotropic_rate':float((r[a][valid]-pp[valid]).mean())}
        energy=np.column_stack([radius_predictions[a]-radius_predictions[b] for a,b in comparisons])
        raw=d[valid]
        parts[s]=np.stack([raw,energy,raw-energy],axis=-1)
    point=np.mean([r[:,:-1].sum(0)/r[:,-1].sum() for r in data],axis=0)
    np.testing.assert_allclose(point,old['points'],rtol=0,atol=1e-14)
    return {'sources':sources,'historical_v64_E2':{k:v for k,v in old.items() if k!='sources'},
            'paired_mean_energy_differences':np.mean(energy_contrasts,axis=0).tolist(),
            'registered_points_replayed':True,
            'same_image_energy_and_direction_decomposition':recipe_decomposition(parts),
            'interpretation':'Differences in energy and equal-energy residual are paired descriptive quantities.'}


def recipe_decomposition(parts):
    names=list(parts)
    points=np.stack([r.mean(0) for r in parts.values()])
    np.testing.assert_allclose(points[:,:,0],points[:,:,1]+points[:,:,2],atol=1e-14,rtol=0)
    boot=[]
    for i,x in enumerate(parts.values()):
        n=len(x)
        w=np.random.default_rng(SEED+41000+i).multinomial(n,np.full(n,1/n),size=5000)
        boot.append((w@x.reshape(n,-1)/n).reshape(5000,*x.shape[1:]))
    boot=np.stack(boot,axis=1)
    describe=lambda point,draws:{'point':point.tolist(),
                                'percentile_95':np.moveaxis(np.quantile(draws,[.025,.975],axis=0),0,-1).tolist()}
    pairs=list(combinations(range(len(names)),2))
    by_task=np.stack([points[j,:,0]-points[i,:,0] for i,j in pairs])
    sim=np.stack([boot[:,j,:,0]-boot[:,i,:,0] for i,j in pairs],axis=1)
    spread=sim.std(0,ddof=1)
    z=np.divide(sim-by_task,spread,out=np.zeros_like(sim),where=spread>0)
    cutoff=float(np.quantile(np.max(np.abs(z),axis=(1,2)),.95))
    return {'status':'HISTORICAL_EXPLORATORY',
            'component_order':['observed_contrast','isotropic_at_each_arm_realized_energy','direction_and_distribution_remainder'],
            'contrast_order':['RTN4-GPTQ4','RTN4-AWQ4','GPTQ4-AWQ4'],
            'sources':{s:describe(points[i],boot[:,i]) for i,s in enumerate(names)},
            'equal_source':describe(points.mean(0),boot.mean(1)),
            'task_interaction_on_observed':{f'{names[j]} minus {names[i]}':{
                'point':by_task[k].tolist(),'simultaneous_95':np.column_stack(
                    [by_task[k]-cutoff*spread[k],by_task[k]+cutoff*spread[k]]).tolist()}
                 for k,(i,j) in enumerate(pairs)},
            'task_interaction_family_size':int(by_task.size),
            'cross_model_recipe_interaction':'HOLD_QUALIFICATION_ONLY_QWEN_HAS_MATCHED_FORMAL_ARMS',
            'raw_equals_radius_only_plus_remainder':True,
            'image_cluster_repetitions':5000}


def other_history():
    return [
      ('v2','旧题开发与回放','HISTORICAL_DEVELOPMENT',version_dir('v2')/'old_development'/'INDEPENDENT_AUDIT.json'),
      ('v4','功效与查键','HISTORICAL_POWER_AND_LOOKUP',version_dir('v4')/'实验回执.md'),
      ('v5','功效与查键','HISTORICAL_POWER_AND_LOOKUP',version_dir('v5')/'实验回执.md'),
      ('v6','预试及资格','HISTORICAL_PILOT',version_dir('v6')/'v6实验结题回执.md'),
      ('v6.2','原图及工程资格','HISTORICAL_ENGINEERING',next(version_dir('v6.2').glob('V62_ENGINEERING_EVIDENCE*.tar.gz'))),
      ('v6.6','封存供体与预测锁','HISTORICAL_DEVELOPMENT_AND_REPLAY',version_dir('v6.6')/'V66_REMOTE_EVIDENCE.tar.gz'),
    ]


def matrix(cohorts):
    columns=('version','source','model','panel','view','score_role','evidence_stage',
             'reference','arm','quantization_path','model_revision','candidate_count',
             'paired_rows','image_components','arm_rows_in_archive','source_artifact')
    rows=[]
    for c in cohorts:
        for arm,path in c.arms.items():
            rows.append((c.version,c.source,c.model,c.panel,c.view,c.role,c.evidence,c.reference,arm,
                         path,c.revisions[arm],c.k,len(c.ids),len(set(c.clusters)),c.arm_coverage[arm],c.archive))
    for v,role,status,file in other_history():
        assert file.exists()
        rows.append((v,'','','','',role,status,'','','','','','','','',str(file.relative_to(BASE))))
    path=HERE/'QIRA_DATA_MATRIX.csv'
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(columns)
        w.writerows(rows)
    with path.open(encoding='utf-8-sig',newline='') as f:
        rows_read=list(csv.reader(f))
    assert rows_read[0]==list(columns) and len(rows_read)==len(rows)+1
    assert len(set(map(tuple,rows_read[1:])))==len(rows)
    return len(rows)


def run():
    cohorts=load()
    matrix_n=matrix(cohorts)
    primary=main_cohorts(cohorts)
    geoms={}
    output={}
    perturb={}
    macro=defaultdict(list)
    partition_macros=defaultdict(list)
    geo_audit=0
    for pos,c in enumerate(cohorts):
        un=len(set(c.clusters))
        weights=np.random.default_rng(SEED+pos).multinomial(un,np.full(un,1/un),size=REPS)
        entry={}
        dct={}
        for arm in c.scores:
            if arm==c.reference:
                continue
            g=geoms[c.name,arm]=geometry(c,arm)
            m,cloud=table_metrics(c,arm,g,weights)
            entry[arm]=m
            dct[arm]=structures(c,g)
            geo_audit+=g['gap'].size
            key=(c.version,c.model,c.view,c.role,c.reference,arm,c.k)
            rr=m['partitions']['all']
            if 'image_mean_strict' in rr:
                macro[key].append((c.source,rr['image_mean_strict'],cloud['all']))
            for tag,row in m['partitions'].items():
                if 'image_mean_strict' in row:
                    partition_macros[key+(tag,)].append((c.source,row['image_mean_strict'],cloud[tag]))
        output[c.name]=entry
        perturb[c.name]=dct
    pooled={}
    for tag,values in macro.items():
        s=[q[0] for q in values]
        if len(s)>=2 and len(s)==len(set(s)):
            label='/'.join(map(str,tag))
            pooled[label]={'sources':s,'equal_source_rate':float(np.mean([q[1] for q in values])),
                          'bootstrap_95':ci(np.mean([q[2] for q in values],axis=0))}
    for tag,values in partition_macros.items():
        s=[q[0] for q in values]
        if tag[-1]!='all' and len(s)>=2 and len(s)==len(set(s)):
            pooled['/'.join(map(str,tag))]={'sources':s,'equal_source_rate':float(np.mean([q[1] for q in values])),
                                           'bootstrap_95':ci(np.mean([q[2] for q in values],axis=0))}
    cells={}
    curves={}
    shared={}
    by_source=defaultdict(set)
    for c in primary:
        by_source[c.source].update(c.clusters)
    for j,(s,ids) in enumerate(sorted(by_source.items())):
        index={v:i for i,v in enumerate(sorted(ids))}
        weights=np.random.default_rng(SEED+1000+j).multinomial(len(ids),np.full(len(ids),1/len(ids)),size=REPS)
        shared[s]=(weights,index)
    inputs=[]
    reg=[]
    for j,c in enumerate(primary):
        for k,arm in enumerate(('RTN4','RTN8')):
            g=geoms[c.name,arm]
            cut=np.quantile(g['energy'],[1/3,2/3])
            bands_result=pfr_by_band(c,g,cut,np.random.default_rng(SEED+2000+j))
            fit,cloud=cell_reg(c,g,arm,*shared[c.source])
            curve,samples=smooth_curve_bootstrap(c,g,cut,*shared[c.source])
            curves[c.model,c.source,arm]=(curve,samples)
            cells[f'{c.name}/{arm}']={'energy_cutpoints':cut.tolist(), 'conditional_bins':bands_result,
                                      'nonparametric_curves':curve,'logistic':fit}
            inputs.append((c,arm,g))
            if arm=='RTN4':
                reg.append((c,(fit,cloud)))
    science={}
    for j,c in enumerate(cohorts):
        if c.source=='scienceqa':
            g=geoms[c.name,'W4']
            cut=np.quantile(g['energy'],[1/3,2/3])
            science[c.name]={'reference':'W8','score_role':c.evidence,
              'complete_case_images':len(c.ids),'arm_coverage':c.arm_coverage,
              'conditional_bins':pfr_by_band(c,g,cut,np.random.default_rng(SEED+3000+j)),
              'nonparametric_curves':smooth_curve(g,cut)}
    directions=fixed_effect_reports(reg)
    supported_m=[s.split('/')[-1] for s,v in directions.items() if s.startswith('model/') and v['both_CIs_expected']]
    supported_s=[s.split('/')[-1] for s,v in directions.items() if s.startswith('source/') and v['both_CIs_expected']]
    both_cells=[f'{c.model}/{c.source}' for c,(f,_) in reg
                if f['margin_log_odds_95'][1]<0 and f['energy_log_odds_95'][0]>0]
    two={x.split('/')[0] for x in both_cells}
    three={x.split('/')[1] for x in both_cells}
    save('QIRA_MARGIN_ANALYSIS.json',{'status':'HISTORICAL_EXPLORATORY_REPLAY',
         'bootstrap_reps':REPS,'candidate_gap_bins':list(LABELS),'cohort_metrics':output,
         'equal_source_summaries':pooled,'primary_model_task_cells':cells,'scienceqa_W8_reference':science,
         'same_image_two_model_common_stable':paired_models(cohorts,geoms),
         'exploratory_curve_contrasts':curve_contrasts(curves),
         'W4_effect_by_model_and_task':directions,'pointwise_intervals_both_directions':both_cells,
         'direction_consistency_threshold_met':len(two)>=2 and len(three)>=3,
         'model_equal_task_summaries_both_CIs':supported_m,'task_equal_model_summaries_both_CIs':supported_s,
         'W4_simultaneous_model_task_slopes':joint_slope_intervals(reg),
         'CI_method_E2':'Source-stratified image bootstrap of logistic score influence, pointwise and jointly standardized descriptive intervals.',
         'mixed_logistic':mixed(inputs)})
    save('QIRA_PERTURBATION.json',{'status':'HISTORICAL_EXPLORATORY_REPLAY',
         'checked_pair_coordinates':int(geo_audit),'groups':perturb,
         'native_recipe_Qwen':comparison(cohorts,geoms)})
    print('QIRA_HISTORY',{'cohorts':len(cohorts),'matrix_rows':matrix_n,'primary_model_task_cells':len(primary),
         'W4_expected_dirs_both_CIs':both_cells,'pair_coordinates':geo_audit},flush=True)


if __name__=='__main__':
    run()
