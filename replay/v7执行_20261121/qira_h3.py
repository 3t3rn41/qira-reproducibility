"""Evaluate the fixed v7 task calibration on separate development sources."""
import numpy as np

from qira_data import HERE, read, save, version_dir
from qira_prediction import apply_loto, make_labels, metrics, source_inputs

TRAIN=('vqa_v2','chartqa')
DEVELOPMENT=('textvqa','vizwiz')
GRID=(256,384,512,768)
B=10_000
LEVEL=.9875


def run():
    data=source_inputs()
    forecasts=read(HERE/'QIRA_PREDICTION_LOCK.json')['sources']
    evaluation=make_labels(data)
    training={s:evaluation[s] for s in TRAIN}
    results={}
    vectors=[]
    capacity={}
    fixed_model=None
    role=read(version_dir('v6.9')/'V69_ROLE_LOCK.json')['prediction']
    prior=read(version_dir('v6.9')/'V69_ROLE_AUDIT.json')
    assert prior['status']=='PASS'
    archived=set().union(*(set(x['ids'])|set(x['donor_ids']) for x in data.values()))
    for s in DEVELOPMENT:
        c,g,order=evaluation[s]
        p=np.asarray(forecasts[s]['matched_AB_covariance_gaussian'])[order]
        adjusted,meta=apply_loto(s,forecasts,training)
        if fixed_model is None:
            fixed_model=meta
        else:
            assert fixed_model==meta
        info,per_image=metrics(np.stack([p[:,:,1],adjusted[order]],axis=-1),g)
        vectors.append(per_image)
        spec=role[s]['formal']
        check=prior['checks']['prediction/'+s]
        assert all(check[k]==0 for k in ('prior_score_id_overlap','prior_component_overlap','role_component_overlap'))
        assert set(spec['ids']).isdisjoint(archived) and len(set(spec['ids']))==spec['count']==check['target_reserve_n']
        assert spec['source_counts']=={'val':spec['count']}
        capacity[s]=spec['count']
        b,a=info['image_mean_logloss']
        results[s]={'development_model_order':['B','B_calibrated'],'images':len(c.ids),
                    'effective_images':len(per_image),'B_and_calibrated_loss':[b,a],
                    'B_minus_calibrated':b-a,'relative_gain':(b-a)/b}
    points=np.array([(v[:,0]-v[:,1]).mean() for v in vectors])
    decisions={}
    selected=None
    for n in GRID:
        ds=[]
        for batch in range(2):
            by_source=[]
            for j,v in enumerate(vectors):
                contrast=v[:,0]-v[:,1]
                rng=np.random.default_rng(701023+1000*batch+10*n+j)
                count=rng.multinomial(n//2,np.full(len(v),1/len(v)),B)
                by_source.append(count@contrast/(n//2))
            ds.append(np.mean(by_source,axis=0))
        paired=[]
        for design,test in ((0,1),(1,0)):
            crit=np.quantile(ds[design]-points.mean(),LEVEL)
            dev=ds[test]-points.mean()
            hit=(dev+.75*points.mean()>crit)
            raw=(dev+points.mean()>crit)
            paired.append({'power':float(hit.mean()),'unshrunk_power':float(raw.mean()),'critical':float(crit)})
        power=min(q['power'] for q in paired)
        feasible=n//2<=min(capacity.values())
        decisions[str(n)]={'per_source':n//2,'batches':paired,'gate_power':power,'capacity_pass':feasible}
        if selected is None and feasible and power>=.8:
            selected=n
    out={'status':'HOLD_POWER' if selected is None else 'READY_FOR_FORMAL_SETUP',
         'model':fixed_model,'development':results,'mean_shrunken_absolute_design_gain':.75*float(points.mean()),
         'capacity':capacity,'power_grid':decisions,'selected_total':selected,'per_batch':B,
         'target_images_read':0,'target_keys_read':0,'target_scores_read':0,
         'role_audit':'v6.9 audited official validation reserve, independent from fit, donor and development IDs',
         'power_scope':'Conditional on fitted calibration and fixed donor libraries',
         'candidate_count_effect':'HOLD_QUALIFICATION_MATCHED_DONOR_AND_UNREVEALED_TARGET_K_VARIATION'}
    save('QIRA_H3_PROSPECTIVE_GATE.json',out)
    print('QIRA_H3',out['status'],results,{n:v['gate_power'] for n,v in decisions.items()},flush=True)


if __name__=='__main__':
    run()
