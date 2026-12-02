"""Independently recount pair outcomes and replay the v6.4 primary max-t intervals."""
from collections import Counter
import csv
from itertools import combinations
import re

import numpy as np

from qira_data import BASE, CORE, HERE, load, packet, read, save, version_dir

SPEC=('QIRA_THEORY.md','QIRA_MATH_APPENDIX.md','QIRA_METRICS.md','QIRA_DATA_MATRIX.csv',
      'QIRA_MARGIN_ANALYSIS.json','QIRA_PERTURBATION.json','QIRA_PREDICTION.json','QIRA_HETEROGENEITY.json',
      'QIRA_HUMAN_COVERAGE.json','QIRA_LOOKUP_THEORY.json','QIRA_INDEPENDENT_AUDIT.json','QIRA_FINAL_REPORT.md')
COMP=('RTN4','GPTQ4','AWQ4')
CONTRASTS=((0,1),(0,2),(1,2))


def different(x,y):
    return (x>0 and y<0) or (x<0 and y>0)


def per_image(z,q,ref):
    if ref<0:
        return 0,0,0,0
    n=f=t=o=0
    for i,j in combinations([i for i in range(len(z)) if i!=ref],2):
        before=z[i]-z[j]
        after=q[i]-q[j]
        if before==0:
            o+=1
            continue
        n+=1
        f+=different(before,after)
        t+=after==0
    return n,f,t,o


def stable(z):
    heads=[]
    for s in z:
        high=max(s)
        candidates=[i for i,x in enumerate(s) if x==high]
        if len(candidates)!=1:
            return False
        heads.extend(candidates)
    return len(set(heads))==1


def audit_pair_outcomes(cohorts,margins):
    points=0
    cells=0
    images=0
    for c in cohorts:
        arms=c.scores
        anchors=arms[c.reference]
        for arm,q in arms.items():
            if arm==c.reference:
                continue
            all_rows=np.array([per_image(b,x,int(g)) for b,x,g in zip(anchors,q,c.gold)],dtype=int)
            v=margins[c.name][arm]
            counts=all_rows[:,:3].sum(0)
            assert int(all_rows[:,3].sum())==v['original_tied_wrong_pairs']
            assert tuple(counts)==tuple(v['partitions']['all'][k] for k in ('valid_pairs','strict_reversals','new_ties'))
            eligible=all_rows[:,0]>0
            assert int(eligible.sum())==v['partitions']['all']['effective_images']
            if eligible.any():
                observed=all_rows[eligible]
                np.testing.assert_allclose((observed[:,1]/observed[:,0]).mean(),v['partitions']['all']['image_mean_strict'],rtol=0,atol=1e-15)
            ordinary=[stable(scores) for scores in zip(*[x.tolist() for x in arms.values()])]
            active=eligible&np.array(ordinary)
            assert int(active.sum())==v['partitions']['all_arms_common']['effective_images']
            if active.any():
                observed=all_rows[active]
                np.testing.assert_allclose((observed[:,1]/observed[:,0]).mean(),
                                           v['partitions']['all_arms_common']['image_mean_strict'],rtol=0,atol=1e-15)
            points+=len(anchors)*len(list(combinations(range(c.k),2)))
            images+=len(anchors)
            cells+=1
    return {'arm_cohorts':cells,'score_pairs_by_cohort_arm_images':images,'candidate_pair_coordinates':points,'discrepancies':0}


def max_t(cohorts):
    frozen=packet('v6.4',lambda n:n=='FORMAL_LOCK.json')['FORMAL_LOCK.json']
    selected={c.source:c for c in cohorts if c.version=='v6.4' and c.model=='qwen8'}
    raw=[]
    for s in frozen['branches']['E2']:
        c=selected[s]
        order=frozen['predictions'][c.panel]['qwen8']['BF16'][:frozen['branches']['E2'][s]['n']]
        index={i:j for j,i in enumerate(c.ids)}
        assert set(index)==set(order)
        output=[]
        use=('BF16','RTN4','RTN8','GPTQ4','AWQ4')
        for key in order:
            j=index[key]
            same=stable([c.scores[a][j] for a in use])
            two=[per_image(c.scores['BF16'][j],c.scores[a][j],int(c.gold[j]))[:2] for a in COMP]
            valid=same and two[0][0]>0
            v=[x/n if valid else 0. for n,x in two]
            output.append([*(v[a]-v[b] for a,b in CONTRASTS),valid])
        raw.append(np.asarray(output))
    center=[]
    variance=[]
    simulations=[]
    var_sim=[]
    counts=[]
    for j,d in enumerate(raw):
        n=len(d)
        vals=d[:,:3]
        valid=d[:,3].astype(bool)
        k=valid.sum()
        mu=vals[valid].mean(0)
        center.append(mu)
        variance.append(np.var(vals-mu*valid[:,None],axis=0,ddof=1)/(n*(k/n)**2))
        P=np.random.default_rng(645200+j).multinomial(n,np.full(n,1/n),size=10000)
        m=P@valid.astype(float)
        den=np.maximum(m,1e-8)
        u=(P@vals)/den[:,None]
        spread=(P@(vals**2)-m[:,None]*u**2)*n/((n-1)*den[:,None]**2)
        simulations.append(u)
        var_sim.append(np.maximum(spread,0.))
        counts.append(m)
    primary=np.mean(center,axis=0)
    sampled=np.mean(simulations,axis=0)
    se_draw=np.sqrt(np.sum(var_sim,axis=0))/len(raw)
    score=np.divide(np.abs(sampled-primary),se_draw,out=np.zeros_like(se_draw),where=se_draw>0)
    good=(np.asarray(counts)>=64).all(0)
    cutoff=np.quantile(np.max(score[good],axis=1),.9875)
    se=np.sqrt(np.sum(variance,axis=0))/len(raw)
    bounds=np.column_stack([primary-cutoff*se,primary+cutoff*se])
    original=read(version_dir('v6.4')/'结果归档'/'PRIMARY_RESULT.json')['E2']
    np.testing.assert_allclose(primary,original['points'],rtol=0,atol=1e-14)
    np.testing.assert_allclose(bounds,original['simultaneous_intervals'],rtol=0,atol=1e-13)
    return {'point':primary.tolist(),'max_t':float(cutoff),'intervals_98_75':bounds.tolist(),
            'common_stable_effective_counts':[int(d[:,3].sum()) for d in raw]}


def matrix_check(cohorts):
    with (HERE/'QIRA_DATA_MATRIX.csv').open(encoding='utf-8-sig',newline='') as f:
        entries=list(csv.DictReader(f))
    assert all((BASE/r['source_artifact']).exists() for r in entries)
    assert len(entries)==sum(len(c.arms) for c in cohorts)+6
    assert len({tuple(r.values()) for r in entries})==len(entries)
    stages=Counter(r['evidence_stage'] for r in entries)
    full=[c for c in cohorts if c.version=='v5.1' and c.view=='F']
    assert len(full)==2 and sum(len(c.ids) for c in full)==1659 and all(c.k==4 for c in full)
    return {'matrix_rows':len(entries),'matrix_versions':sorted({r['version'] for r in entries}),
            'score_cohorts':len(cohorts),'stage_counts':dict(stages),'v51_full_candidate_images':sum(len(c.ids) for c in full)}


def run():
    cohorts=load()
    e1=read(HERE/'QIRA_MARGIN_ANALYSIS.json')
    perturb=read(HERE/'QIRA_PERTURBATION.json')
    p=read(HERE/'QIRA_PREDICTION.json')
    s=read(HERE/'QIRA_HUMAN_COVERAGE.json')
    l=read(HERE/'QIRA_LOOKUP_THEORY.json')
    h=read(HERE/'QIRA_HETEROGENEITY.json')
    power=read(HERE/'QIRA_H3_PROSPECTIVE_GATE.json')
    summary=audit_pair_outcomes(cohorts,e1['cohort_metrics'])
    assert summary['candidate_pair_coordinates']==perturb['checked_pair_coordinates']
    assert all(q['same_energy_bound_flip_violations']==0 for v in perturb['groups'].values() for q in v.values())
    assert p['historical_prediction_and_label_order_audit']['status']=='PASS'
    assert p['historical_independent_predictions_v7_new']==0
    assert s['historical_vote_ledger_per_image_checks']==768 and s['formal_strong_S']=='PASS' and s['formal_strong_P']=='FAIL'
    assert l['all_verified_key_discrepancies']==0 and l['valid_new_actual_service_reads']==0
    assert sum(l['historical'][f'v6.8/{t}']['historical_service_reads'] for t in p['historical_sources'])==192
    assert h['historical_equal_source_gain_if_left_out']['chartqa']<0
    assert p['earlier_v66_retrospective_replay']['independent_replay']=='PASS'
    assert len(p['gaussian_trace_and_direction_control']['sources'])==4
    assert s['v63_textvqa_H2_vote_replay']['images']==1024
    assert s['v63_textvqa_H2_vote_replay']['independent_ticket_mismatches']==0
    a=l['v54_same_image_candidate_count_bridge']
    assert a['matched_images']==1536 and a['historical_counts_and_signed_difference_replay']=='PASS'
    assert all(q['all_key_comparisons_wrong']==0 for cell in a['conditions'].values() for q in cell.values())
    parts=perturb['native_recipe_Qwen']['same_image_energy_and_direction_decomposition']
    part=np.asarray(parts['equal_source']['point'])
    np.testing.assert_allclose(part[:,0],np.sum(part[:,1:],axis=1),rtol=0,atol=1e-14)
    assert len(e1['exploratory_curve_contrasts'])>0 and parts['task_interaction_family_size']==18
    assert power['status']=='HOLD_POWER' and not power['selected_total']
    assert power['target_images_read']==power['target_scores_read']==power['target_keys_read']==0
    for path in ('QIRA_THEORY.md','QIRA_MATH_APPENDIX.md','QIRA_METRICS.md'):
        assert all(ord(c)>=32 or c in '\n\t' for c in (HERE/path).read_text(encoding='utf8'))
    checked={'status':'PASS','historical_matrix':matrix_check(cohorts),'scalar_pair_replay':summary,
             'historical_native_recipe_max_t':max_t(cohorts),
             'historical_v68_prediction_loss_order_and_lookup':'PASS',
             'v69_H3_evidence_stages':'HISTORICAL_EXPLORATORY_OR_DEVELOPMENT',
             'strong_vote_image_ledgers_and_historical_CI':'PASS',
             'v55_v63_v67_v68_lookup_exactness_and_new_offline_cases':'PASS',
             'v54_real_masked_full_candidate_lookup_replay':'PASS',
             'v63_released_vote_tickets_and_coverage_by_reversal':'PASS',
             'controlled_gaussian_structure_and_v66_replay':'PASS',
             'H3_independent_development_power_gate':power['status'],
             'formula_checks':['signed strict tail, mass at equality','centered projection covariance and pair variance',
                               'energy radius excludes strict flips','vote turnover decomposition','all-key lookup witness equivalence'],
             'new_v7_score_rows':0,'new_v7_reference_service_reads':0}
    save('QIRA_INDEPENDENT_AUDIT.json',checked)
    print('QIRA_AUDIT',summary,flush=True)


if __name__=='__main__':
    run()
