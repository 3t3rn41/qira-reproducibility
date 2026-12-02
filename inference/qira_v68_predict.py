"""Sequential key-blind prospective prediction and formal testing of E3.8."""
import argparse
from collections import Counter
from pathlib import Path
import subprocess
import sys
import numpy as np

import qira_v66_e3 as prior
import qira_v66_roles as media
import qira_v67_roles as release
from qira_v63_roles import OLD,describe,freeze,identity,read,save
from qira_v67_stats import aligned,request_masks
from qira_v68_e3 import B,direct
from qira_v68_roles import CORE,ROOT,V65,V66,V67,exposed_ids

TARGET=ROOT/'V68_E3_TARGET_LOCK.json'
PREDICT=ROOT/'V68_E3_PREDICTION_LOCK.json'
KEYS=ROOT/'V68_E3_KEYS_SELECTED.json'


def donor(site,m):
    if site=='vizwiz':
        assert m=='gemma4b'
        panel='e1_vizwiz_pilot'
        ids=[r['sample_id'] for r in read(V66/'rosters'/f'{panel}.json')['rows']]
        return ids,aligned(V66,'pilot',m,panel,ids,CORE[:2])
    return prior.donors(m,site)


def roles():
    if TARGET.is_file():
        return
    power=read(ROOT/'V68_E3_POWER_AUDIT.json')
    prospective=read(ROOT/'V68_E3_RESULT.json')
    assert prospective['status']=='READY_FOR_PROSPECTIVE_GATE'
    _,n,design=prospective['selected_design']
    configuration=power['v68_designs'][design]
    chosen=configuration['results_by_n'][str(n)]
    assert chosen['pooled_gate_power']>=.8 and chosen['within_current_disjoint_capacity']
    models=configuration['models']
    sites=configuration['sources']
    old=read(V67/'V67_ROLE_LOCK.json')
    common=read(ROOT/'V68_ROLE_LOCK.json')['sources']
    omit={a for s in common.values() for name in (*s['controls'],s['formal']['panel'])
          for v in read(ROOT/'media'/f'{name}.json').values() for a in identity(v)}
    previous=exposed_ids()
    locked={}
    used=set()
    for s in sites:
        panel=f'{s}_common_formal_reserve'
        if s=='chartqa':
            old_chart=old['branches']['e2'][s]['formal']
            original=old_chart['panel']
            order=old_chart['ids'][:n]
            origins=read(V67/'media'/f'{original}.json')
            rows=read(V67/'rosters'/f'{original}.json')['rows']
        else:
            order=old['e3_target_reserve'][s]['eligible_ids'][:n]
            origins=read(OLD/'provenance'/f'{panel}.json')
            rows=read(OLD/'rosters'/f'{panel}.json')['rows']
        assert len(order)==len(set(order))==n and set(order).isdisjoint(previous)
        proof={}
        for r in ('pilot','engineering'):
            roster=f'{s}_common_{r}'
            p=read(OLD/'provenance'/f'{roster}.json')
            omit.update(a for v in p.values() for a in identity(v))
            proof[r]=list(p)
        for i in order:
            keys=identity(origins[i])
            assert keys and keys.isdisjoint(omit|used)
            used.update(keys)
        indexed={r['sample_id']:r for r in rows}
        tag=f'e3_{s}_prospective'
        freeze(ROOT/'rosters'/f'{tag}.json',{'rows':[indexed[i] for i in order]})
        freeze(ROOT/'media'/f'{tag}.json',{i:describe(origins[i],s) for i in order})
        locked[s]={'panel':tag,'underlying':panel,'ids':order,'n':n,'role_disjoint':True,
                   'official_split_counts':dict(Counter(origins[i]['split'] for i in order)),
                   'prior_queue':old_chart['panel'] if s=='chartqa' else panel,'donor_development_ids':proof}
        if s=='chartqa':
            assert not (V67/'E2_KEY_RELEASE.json').is_file()
    revisions={}
    configs=read(V65/'FORMAL_LOCK.json')['qualified_configs']
    for m in models:
        revisions[m]={}
        for a in CORE:
            config=configs[m][a]
            assert config['prompt']=='v6.4 registered alternate'
            revisions[m][a]={'revision':config['revision'],'target_count':len(config['target_names']),
                             'prompt':config['prompt']}
        for s in sites:
            if m=='qwen8':
                assert s in prior.SOURCES
                for a in CORE[:2]:
                    cache=read(V66/'donor_config'/m/f'{a}.json')
                    assert cache['revision']==configs[m][a]['revision']
                    assert cache['target_names']==configs[m][a]['target_names']
            assert len(locked[s]['donor_development_ids']['pilot'])==128
    freeze(TARGET,{'design':design,'n_per_source':n,'sources':locked,'models':models,
           'score_configs':revisions,'power':chosen,'keys_read':0,'target_scores_read':0,
           'prior_scored_sample_ids_excluded':len(previous),'total_planned':len(models)*len(sites)*n*len(CORE),
           'primary':'strict W4 reversals vs BF16 on BF16-nontied wrong pairs',
           'RTN8_role':'same-shard descriptive evaluation, primary predictor unchanged',
           'design_calibration':'10 fixed equal-width ECE bins, equal sources, per-model ECE_B-ECE_A <= 0.02'})
    print('E3_TARGET_FROZEN',models,sites,n,flush=True)


def assets():
    from concurrent.futures import ThreadPoolExecutor
    lock=read(TARGET)
    def get(item):
        s,r=item
        current=ROOT/'media'/f"{r['panel']}_QA_{r['n']}.json"
        if current.is_file():
            receipt=read(current)
            rows=read(ROOT/'rosters'/f"{r['panel']}.json")['rows']
            assert receipt['count']==len(rows)==r['n']
            assert all(Path(row['image']).is_file() for row in rows)
            return
        if s=='chartqa':
            archived=V67/'media'/f"{r['prior_queue']}_QA_{r['n']}.json"
            if not archived.is_file():
                release.media_panel(r['prior_queue'],r['n'])
            freeze(current,read(archived))
        else:
            media.ROOT=ROOT
            path=ROOT/'media'/f"{r['panel']}.json"
            manifest=read(path)
            if any('source' not in v for v in manifest.values()):
                assert list(manifest)==r['ids']
                save(path,{i:describe(v,s) for i,v in manifest.items()})
            media.materialize(r['panel'])
    with ThreadPoolExecutor(max_workers=len(lock['sources'])) as pool:
        list(pool.map(get,lock['sources'].items()))


def score(arm):
    import torch
    import qira_v64_gpu as engine
    from qira_v68_gpu import open_engine
    lock=read(TARGET)
    assert not KEYS.is_file()
    assert PREDICT.is_file() if arm!='BF16' else not PREDICT.exists()
    engine.ROOT=ROOT
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=False
    with torch.inference_mode():
        for m in lock['models']:
            reader,revision,_=open_engine(m,arm)
            info=lock['score_configs'][m][arm]
            assert revision==info['revision'] and len(reader.names)==info['target_count']
            for p in lock['sources'].values():
                panel=p['panel']
                rows=read(ROOT/'rosters'/f'{panel}.json')['rows']
                assert [x['sample_id'] for x in rows]==p['ids']
                for start in range(0,len(rows),32):
                    engine.records(reader,m,arm,'prediction_formal',panel,rows[start:start+32],
                                   begin=start,validate=start==0)
            del reader
            torch.cuda.empty_cache()


def predict():
    lock=read(TARGET)
    assert not KEYS.exists()
    for a in CORE[1:]:
        assert not list((ROOT/'scores/prediction_formal').glob(f'*/{a}/*.json'))
    result={}
    for s,p in lock['sources'].items():
        result[s]={}
        for m in lock['models']:
            b=aligned(ROOT,'prediction_formal',m,p['panel'],p['ids'],CORE[:1])[:,0]
            donor_ids,library=donor(s,m)
            assert donor_ids==p['donor_development_ids']['pilot']
            forecast=prior.forecast(b,library)
            np.testing.assert_allclose(forecast,prior.predictor_independent(b,library),rtol=0,atol=1e-14)
            result[s][m]={'BF16':b.tolist(),'forecast_AB':forecast.tolist(),'ids':p['ids'],
                         'donor_ids':donor_ids}
    freeze(PREDICT,{'status':'PREDICTIONS_FROZEN_BEFORE_TARGET_QUANTIZATION','sources':result,
                    'inputs':['target BF16','disjoint donor BF16 and RTN4'],
                    'target_quantized_records_read':0,'target_answer_keys_read':0,
                    'independent_probability_calculation':'PASS'})
    print('E3_PREDICTIONS_FROZEN',list(result),flush=True)


def infer(images):
    point=np.array([q.mean(0) for q in images])
    by_model=(point[...,0]-point[...,1]).mean(0)
    by_source=(point[...,0]-point[...,1]).mean(1)
    center=point.mean((0,1))
    delta=center[0]-center[1]
    relative=delta/center[0]
    boot=[]
    for i,q in enumerate(images):
        rng=np.random.default_rng(688200+i)
        picks=rng.multinomial(len(q),np.full(len(q),1/len(q)),size=B)
        boot.append((picks@q.reshape(len(q),-1)/len(q)).reshape(B,q.shape[1],2))
    draws=np.mean(boot,axis=(0,2))
    abs_lo=delta-np.quantile(draws[:,0]-draws[:,1]-delta,[.975,.9875])
    rel_lo=relative-np.quantile((draws[:,0]-draws[:,1])/draws[:,0]-relative,[.975,.9875])
    return {'logloss_A_B':center.tolist(),'absolute_delta':float(delta),'relative_improvement':float(relative),
            'absolute_lower_97_5':float(abs_lo[0]),'absolute_lower_98_75':float(abs_lo[1]),
            'relative_lower_97_5':float(rel_lo[0]),'relative_lower_98_75':float(rel_lo[1]),
            'source_absolute_differences':by_source.tolist(),'model_absolute_differences':by_model.tolist()}


def key_custody(scope):
    lock=read(TARGET)
    assert PREDICT.is_file()
    plan=read(ROOT/'V68_E3_LOOKUP_PLAN.json')
    path=ROOT/'V68_E3_LOOKUP_SERVICE.json' if scope=='service' else KEYS
    if scope=='audit':
        assert (ROOT/'V68_E3_LOOKUP_SERVICE.json').is_file()
    returned={}
    for s,p in lock['sources'].items():
        ids=plan[s]['ask'] if scope=='service' else p['ids']
        assert set(ids)<=set(p['ids'])
        vault=read(OLD/'private'/f"{p['underlying']}_keys.json")
        returned[s]={i:vault[i]['gold'] for i in ids}
    freeze(path,returned)


def evaluate():
    lock=read(TARGET)
    pred=read(PREDICT)
    assert pred['status']=='PREDICTIONS_FROZEN_BEFORE_TARGET_QUANTIZATION'
    scoredata={}
    for s,p in lock['sources'].items():
        scoredata[s]={}
        for m,t in pred['sources'][s].items():
            z=aligned(ROOT,'prediction_formal',m,p['panel'],p['ids'],CORE)
            np.testing.assert_array_equal(z[:,0],t['BF16'])
            assert t['ids']==p['ids'] and z.shape==(p['n'],3,4)
            scoredata[s][m]=z
    pre={}
    tensors={}
    for s,p in lock['sources'].items():
        cubes={m:request_masks(z) for m,z in scoredata[s].items()}
        ask=np.any([q[1] for q in cubes.values()],axis=0)
        strong=np.any([q[2] for q in cubes.values()],axis=0)
        assert not (ask&~strong).any()
        pre[s]={'ask':[i for i,b in zip(p['ids'],ask) if b],'strong':[i for i,b in zip(p['ids'],strong) if b],
                'n':p['n']}
        tensors[s]=cubes
    freeze(ROOT/'V68_E3_LOOKUP_PLAN.json',pre)
    for scope in ('service','audit'):
        subprocess.run([sys.executable,'-B',__file__,'custody-'+scope],check=True)
    service=read(ROOT/'V68_E3_LOOKUP_SERVICE.json')
    release_keys=read(KEYS)
    freeze(ROOT/'V68_E3_KEY_RELEASE.json',{'selected_keys':sum(map(len,release_keys.values())),
           'records_validated_before_key_release':lock['total_planned'],'prediction_already_frozen':True})
    lookup={}
    for s,p in lock['sources'].items():
        idx=np.arange(len(p['ids']))
        truth=np.array([release_keys[s][i] for i in p['ids']])
        obtained=np.array([service[s].get(i,0) for i in p['ids']])
        for values,_,_ in tensors[s].values():
            np.testing.assert_array_equal(values[idx,:,obtained],values[idx,:,truth])
        full=len(idx)
        actual=len(service[s])
        union=len(pre[s]['strong'])
        lookup[s]={'full':full,'service_reads':actual,'strong_union':union,'saved_vs_full':full-actual,
                   'saved_vs_strong_union':union-actual,'independent_full_reads':full,'discrepancies':0}
    freeze(ROOT/'V68_E3_LOOKUP_AUDIT.json',lookup)
    images=[]
    rows={}
    calibr={m:[] for m in lock['models']}
    for s,p in lock['sources'].items():
        rows[s]={}
        combined=[]
        gold=np.array([release_keys[s][i] for i in p['ids']])
        for m,z in scoredata[s].items():
            f=np.array(pred['sources'][s][m]['forecast_AB'])
            primary=z[:,(0,1)]
            scalar=direct(primary,f,gold)
            loss,eligible,details=prior.summarize(primary,f,gold)
            np.testing.assert_array_equal(np.isfinite(scalar).all(1),eligible.any(1))
            np.testing.assert_allclose(loss,scalar[eligible.any(1)],atol=1e-14,rtol=0)
            _,keep,w8,_,_=prior.ledger(z[:,(0,2)],f,gold)
            assert np.array_equal(keep,eligible)
            details['W8_reversal_rate_descriptive']=float(w8[keep].mean())
            rows[s][m]=details
            combined.append(scalar)
            calibr[m].append(details['ece_A_B'])
        image=np.stack(combined,axis=1)
        images.append(image[np.isfinite(image).all((1,2))])
    out=infer(images)
    ece={m:np.mean(values,axis=0).tolist() for m,values in calibr.items()}
    success={'practical_relative_improvement':out['relative_improvement']>=.05,
             'positive_97_5_lower':out['absolute_lower_97_5']>0,
             'calibration':all(v[1]-v[0]<=prior.ECE_TOL for v in ece.values()),
             'role_independence':all(x['role_disjoint'] for x in lock['sources'].values()),
             'prediction_frozen_before_quantized_scores':True}
    freeze(ROOT/'V68_E3_FORMAL_RESULT.json',out|{'status':'FORMAL_PASS' if all(success.values()) else 'FORMAL_FAIL',
           'design':lock['design'],'models':lock['models'],'sources':list(lock['sources']),
           'new_target_scores':lock['total_planned'],'new_target_answers_released':sum(map(len,release_keys.values())),
           'power_at_frozen_n':lock['power']['pooled_gate_power'],'gates':success,
           'paired_image_counts':dict(zip(lock['sources'],map(len,images))),
           'calibration_ece_by_model_AB':ece,'calibration_tolerance':prior.ECE_TOL,
           'per_source_model':rows,'independent_scalar_loss_replay':'PASS'})
    print('E3_FORMAL',out,success,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=('roles','assets','score','predict','evaluate','custody-service','custody-audit'))
    p.add_argument('arm',choices=CORE,nargs='?')
    a=p.parse_args()
    if a.action=='score':
        score(a.arm)
    elif a.action.startswith('custody-'):
        key_custody(a.action.split('-',1)[1])
    else:
        {'roles':roles,'assets':assets,'predict':predict,'evaluate':evaluate}[a.action]()
