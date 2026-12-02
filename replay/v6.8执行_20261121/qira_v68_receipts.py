"""Verify the archived controls, role locks, outcome order, votes and lookup."""
from collections import Counter
from itertools import combinations
from pathlib import Path, PurePosixPath
import argparse
import json
import math
import sys
import tarfile

import numpy as np

HERE=Path(__file__).resolve().parent
V67=next(HERE.parent.glob('v6.7执行_*'))
sys.path.insert(0,str(V67))
from qira_v67_receipts import e1_audit,engineering,raw,scores
import qira_v67_history as history

CORE=('BF16','RTN4','RTN8')
PAIRS=list(combinations(range(4),2))


def write(name,doc):
    path=HERE/name
    part=path.with_suffix('.pending')
    part.write_text(json.dumps(doc,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    part.replace(path)


def read(name):
    return json.loads((HERE/name).read_bytes())


def readback():
    selected=('V67_ROLE_LOCK.json','V67_E1_RESULT.json','V67_E2_RESULT.json','V67_E3_RESULT.json',
              'V67_E4_RESULT.json','V67_E5_RESULT.json','V67_INDEPENDENT_AUDIT.json',
              'V67_REMOTE_EVIDENCE.tar.gz')
    with tarfile.open(V67/'V67_EVIDENCE.tar.gz','r:gz') as z:
        for name in selected:
            with z.extractfile(name) as f:
                assert f.read()==(V67/name).read_bytes(),name
    p=raw()
    count,records=scores(p)
    qual=engineering(p,records)
    e1=e1_audit(p,records)
    captured={}
    history.write=lambda n,o:captured.update({n:o})
    history.main()
    vote=captured['V67_HISTORICAL_VOTES.json']
    assert vote['historical_S']=='PASS' and vote['historical_P']=='FAIL'
    archive_votes=json.loads((V67/'V67_E5_RESULT.json').read_bytes())['historical_votes']
    assert vote['independent_replay']==archive_votes['independent_replay']
    np.testing.assert_allclose(vote['macro']['point'],archive_votes['macro']['point'],rtol=0,atol=1e-15)
    assert all(x['explicit_split_count']==10 for x in vote['independent_replay'].values())
    old_lookup=p['V67_E1_RESULT.json']['lookup']['vizwiz']
    assert old_lookup['actual_scoped_service_reads']==143
    assert old_lookup['saved_vs_full']==113 and old_lookup['saved_vs_individual_union']==3
    assert old_lookup['later_full_reference_reads_for_independent_audit']==256
    assert old_lookup['full_key_discrepancies']==0
    write('V68_HISTORICAL_READBACK.json',{'status':'PASS','verified_v67_archive_members':selected,
          'v67_raw_record_counts':dict(count),'v67_replayed_qualification_packets':len(qual),
          'v67_formal_gemma_reconstruction':e1,'historical_votes':vote,
          'historical_lookup':old_lookup,'upstream_vote_data_readback':captured['V67_HISTORY_READBACK.json']})
    print('HISTORICAL_READBACK_PASS',e1,flush=True)


def packet():
    p={}
    mtimes={}
    with tarfile.open(HERE/'V68_REMOTE_EVIDENCE.tar.gz','r|gz') as z:
        for f in z:
            k=PurePosixPath(f.name)
            assert not set(k.parts)&{'private','packed','images'}
            if k.suffix=='.json' and f.isfile():
                path=k.as_posix()
                assert path not in p
                p[path]=json.load(z.extractfile(f))
                mtimes[path]=f.mtime
    return p,mtimes


def fresh_controls(p,scored):
    details={}
    qual=p['V68_QUALIFICATION.json']['cells']
    assert len(qual)==16
    for key,q in qual.items():
        if q['status']=='ENGINEERING_FAILURE':
            details[key]={'status':q['status']}
            continue
        model,arm,site=key.split('/')
        results=[]
        for tag,ref in q['controls'].items():
            raw_rows=scored['qualification',model,arm,tag]
            expected=p[f'rosters/{tag}.json']['rows']
            assert len(raw_rows)==len(expected)==16
            assert list(raw_rows)==[r['sample_id'] for r in expected]
            tally=Counter()
            hit=0
            for r in expected:
                label=r['options'].index(r['question'].split("'")[1])
                tally.update(a for a,j in r['views']['R'] if j==label)
                out=raw_rows[r['sample_id']]
                z=out['semantic_logits']
                hit+=int(z.count(max(z))==1 and z.index(max(z))==label)
                assert out['quantized_layers_called']==(0 if arm=='BF16' else len(q['target_names']))
            assert tally==dict.fromkeys('ABCD',4) and hit==ref['correct']
            results.append(hit)
        details[key]={'status':q['status'],'hits_by_control':results}
        if arm in CORE or q['status']=='PASS':
            assert (q['status']=='PASS')==all(h>=15 for h in results)
        if q['native_reuse']:
            receipt=q['native_reuse']
            assert receipt['verified_layer_count']==238 and receipt['group']==128 and receipt['activation']=='BF16'
            assert all(r['kernels'] and r['exact_zero_input_bias'] and max(r['relative_error'].values())<=.02
                       for r in receipt['kernel_shape_checks'].values())
            if q['status']=='PASS':
                natural=scored['qualification',model,arm,f'shared_{site}_engineering']
                assert len(natural)==32 and all(x['quantized_layers_called']==238 for x in natural.values())
                assert sum(x['scored_repeats']>=2 for x in natural.values())>=4
                details[key]['native_targets']=238
    return details


def reversal(z,w,pair):
    i,j=pair
    return (z[i]-z[j])*(w[i]-w[j])<0


def lookup_image(z,w,v,gold):
    a=any(reversal(z,w,pair) for pair in PAIRS if gold not in pair)
    b=any(reversal(z,v,pair) for pair in PAIRS if gold not in pair)
    return int(a),int(b)


def calibration(rows):
    bands={}
    for p,y in rows:
        i=min(int(p*10),9)
        bands.setdefault(i,[]).append(p-y)
    return sum(abs(sum(values)) for values in bands.values())/len(rows)


def target_audit(p,mts,scored):
    formal=p.get('V68_E3_FORMAL_RESULT.json')
    if formal is None:
        assert 'V68_E3_KEY_RELEASE.json' not in p
        return None
    target=p['V68_E3_TARGET_LOCK.json']
    frozen=p['V68_E3_PREDICTION_LOCK.json']
    chosen=p['V68_E3_KEYS_SELECTED.json']
    proof=p['V68_E3_LOOKUP_AUDIT.json']
    pre=p['V68_E3_LOOKUP_PLAN.json']
    service=p['V68_E3_LOOKUP_SERVICE.json']
    release=p['V68_E3_KEY_RELEASE.json']
    assert target['keys_read']==frozen['target_answer_keys_read']==frozen['target_quantized_records_read']==0
    assert release['records_validated_before_key_release']==target['total_planned']
    assert release['prediction_already_frozen'] and release['selected_keys']==sum(map(len,chosen.values()))
    assert mts['V68_E3_TARGET_LOCK.json']<=mts['V68_E3_PREDICTION_LOCK.json']
    assert mts['V68_E3_LOOKUP_PLAN.json']<=mts['V68_E3_LOOKUP_SERVICE.json']<=mts['V68_E3_KEY_RELEASE.json']
    prediction_mtime=mts['V68_E3_PREDICTION_LOCK.json']
    for k,t in mts.items():
        if k.startswith('scores/prediction_formal/'):
            a=k.split('/')[3]
            assert t<=prediction_mtime if a=='BF16' else prediction_mtime<=t<=mts['V68_E3_KEY_RELEASE.json']
    means=[]
    overlaps=set()
    calibration_by_model={m:[] for m in target['models']}
    shared=p['V68_ROLE_LOCK.json']['sources']
    occupied={x for q in shared.values() for x in q['formal']['ids']}
    for s,info in target['sources'].items():
        ids=info['ids']
        assert len(set(ids))==len(ids)==info['n'] and set(chosen[s])==set(ids)
        assert set(ids).isdisjoint(occupied)
        for x in info['donor_development_ids'].values():
            assert set(x).isdisjoint(ids)
        assert set(ids).isdisjoint(overlaps)
        overlaps.update(ids)
        local_losses=[]
        queries=set()
        unions=set()
        for m in target['models']:
            packets=[scored['prediction_formal',m,a,info['panel']] for a in CORE]
            assert all(list(v)==ids for v in packets)
            model_losses=[]
            probability_pairs=[[],[]]
            predicted=frozen['sources'][s][m]
            assert predicted['ids']==ids and predicted['donor_ids']==info['donor_development_ids']['pilot']
            for i,key in enumerate(ids):
                z,w,v=[table[key]['semantic_logits'] for table in packets]
                assert z==predicted['BF16'][i]
                options=[lookup_image(z,w,v,g) for g in range(4)]
                expression=[a-b for a,b in options]
                if len(set(expression))>1:
                    queries.add(key)
                if any(len(set(coordinates))>1 for coordinates in zip(*options)):
                    unions.add(key)
                gold=chosen[s][key]
                assert expression[gold]==expression[service[s].get(key,0)]
                loss=[]
                for pair,probs in zip(PAIRS,predicted['forecast_AB'][i]):
                    if gold in pair or z[pair[0]]==z[pair[1]]:
                        continue
                    label=reversal(z,w,pair)
                    loss.append(tuple(-math.log(value if label else 1-value) for value in probs))
                    for rows,value in zip(probability_pairs,probs):
                        rows.append((value,label))
                model_losses.append(np.mean(loss,axis=0) if loss else [np.nan,np.nan])
            local_losses.append(model_losses)
            ece=[calibration(v) for v in probability_pairs]
            np.testing.assert_allclose(ece,formal['per_source_model'][s][m]['ece_A_B'],rtol=0,atol=1e-14)
            calibration_by_model[m].append(ece)
        assert set(pre[s]['ask'])==queries==set(service[s])
        assert set(pre[s]['strong'])==unions
        assert all(chosen[s][k]==v for k,v in service[s].items())
        assert len(queries)==proof[s]['service_reads'] and len(unions)==proof[s]['strong_union']
        assert proof[s]['discrepancies']==0 and proof[s]['independent_full_reads']==len(ids)
        v=np.stack(local_losses,axis=1)
        v=v[np.isfinite(v).all((1,2))]
        assert len(v)==formal['paired_image_counts'][s]
        means.append(v)
    center=np.mean([a.mean((0,1)) for a in means],axis=0)
    diff=center[0]-center[1]
    np.testing.assert_allclose(center,formal['logloss_A_B'],atol=1e-14,rtol=0)
    np.testing.assert_allclose(diff/center[0],formal['relative_improvement'],atol=1e-14,rtol=0)
    bootstrap=[]
    for i,a in enumerate(means):
        sample=a.mean(1)
        contrasts=sample[:,0]-sample[:,1]
        rng=np.random.default_rng(688200+i)
        pick=rng.multinomial(len(a),np.repeat(1/len(a),len(a)),size=10000)
        bootstrap.append(pick@contrasts/len(a))
    lower=diff-np.quantile(np.mean(bootstrap,axis=0)-diff,.975)
    assert abs(lower-formal['absolute_lower_97_5'])<1e-14
    verified_ece={m:np.mean(v,axis=0).tolist() for m,v in calibration_by_model.items()}
    for m,v in verified_ece.items():
        np.testing.assert_allclose(v,formal['calibration_ece_by_model_AB'][m],rtol=0,atol=1e-14)
    assert formal['gates']['calibration']==all(b-a<=formal['calibration_tolerance']
                                              for a,b in verified_ece.values())
    return {'status':'PASS','independent_relative_improvement':float(diff/center[0]),
            'independent_absolute_lower_97_5':float(lower),'lookup':proof,
            'independent_ECE_AB_by_model':verified_ece,
            'raw_prediction_and_key_order_verified':True}


def main():
    p,mts=packet()
    totals,scored=scores(p)
    old=read('V68_HISTORICAL_READBACK.json')
    controls=fresh_controls(p,scored)
    target=target_audit(p,mts,scored)
    history_lookup=old['historical_lookup']
    e3=p.get('V68_E3_FORMAL_RESULT.json',p['V68_E3_RESULT.json'])
    for f in ('V68_ROLE_LOCK.json','V68_QUALIFICATION.json','V68_E1_RESULT.json','V68_E2_RESULT.json',
              'V68_E3_POWER_AUDIT.json','V68_E1_POWER.json','V68_E2_POWER.json',
              'V68_E3_TARGET_LOCK.json','V68_E3_LOOKUP_AUDIT.json','V68_NEW_LOOKUP_AUDIT.json'):
        if f in p:
            write(f,p[f])
    write('V68_E3_RESULT.json',e3)
    new={}
    if 'V68_E3_LOOKUP_AUDIT.json' in p:
        new['E3.8']=p['V68_E3_LOOKUP_AUDIT.json']
    if 'V68_NEW_LOOKUP_AUDIT.json' in p:
        new['E1.8_E2.8']=p['V68_NEW_LOOKUP_AUDIT.json']
    write('V68_E4_RESULT.json',{'status':'HISTORICAL_REVIEW_COMPLETE',
          'historical_votes':old['historical_votes'],'historical_lookup':history_lookup,
          'new_scoped_lookup':new,'services_and_full_key_audits_have_separate_counts':True})
    write('V68_INDEPENDENT_AUDIT.json',{'status':'PASS','raw_score_counts':dict(totals),
          'controls_recount_from_logits':controls,'E3_target_outcome_and_lookup':target,
          'historical_archive_and_vote_replay':old['status']})
    e1=p['V68_E1_RESULT.json']
    e2=p['V68_E2_RESULT.json']
    final={'E1.8':e1['status'],'E2.8':e2['status'],'E3.8':e3['status'],'E4.8':'HISTORICAL_REVIEW_COMPLETE',
           'unique_new_formal_scores':totals['formal']+totals['prediction_formal'],
           'new_formal_scores_E1_E2_unique':totals['formal'],'new_formal_scores_E3':totals['prediction_formal'],
           'raw_score_counts':dict(totals),'plan_total_limit':7168,'gpu_retention':read('V68_GPU_RETENTION.json')}
    assert final['unique_new_formal_scores']<=7168
    if e1['status'].startswith('HOLD') and e2['status'].startswith('HOLD'):
        assert totals['formal']==0
    assert totals['prediction_formal']==e3['new_target_scores']
    write('V68_FINAL_STATUS.json',final)
    print('FINAL',final,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=('history','verify'))
    {'history':readback,'verify':main}[p.parse_args().action]()
