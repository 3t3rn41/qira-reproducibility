"""Replay human vote coverage, original lookup traces, and multicontrast extensions."""
from collections import defaultdict
from itertools import combinations, permutations

import numpy as np

from qira_data import CORE, load_version, packet, read, save, version_dir

CHANNELS=('removed','recovered','net_coverage','total_turnover','pure_nonreference_turnover')
HUMAN=('vqa_v2','vizwiz','textvqa')
ARMS=CORE[1:]
B=10000


def channel(events):
    lose,gain,pure=np.moveaxis(events,-1,0)
    return np.stack([lose,gain,gain-lose,lose+gain,pure],axis=-1)


def tally(z,gold,votes):
    out=np.zeros((*z.shape[:2],2,5,3),dtype=np.int16)
    heads=z.argmax(-1)
    unique=(z==z.max(-1,keepdims=True)).sum(-1)==1
    stable=unique.all(-1)&(heads==heads[:,:,:1]).all(-1)
    for priority in permutations(range(4)):
        descending=np.asarray(priority)[np.argsort(-z[...,priority],axis=-1,kind='stable')]
        two=descending[...,:2]
        inc=(two[:,:,:,:,None]==votes[:,None,None,None,:]).any(3)
        old,new=inc[:,:,:1],inc[:,:,1:]
        lost=old&~new
        found=~old&new
        second=two[...,1]
        pure=(second[:,:,:1]!=gold[:,None,None])&(second[:,:,1:]!=gold[:,None,None])
        out[...,0]+=lost
        out[...,1]+=found
        out[...,2]+=(lost|found)&pure[:,:,:,None]
    return out*stable[:,:,None,None,None],stable


def group_z(cells,version,source,models,role):
    selected={c.model:c for c in cells if c.version==version and c.source==source and c.view=='R' and c.role==role}
    assert all(m in selected for m in models)
    q=selected[models[0]]
    index=[{i:j for j,i in enumerate(selected[m].ids)} for m in models]
    assert all(set(q.ids)==set(one) for one in index)
    z=np.stack([np.stack([selected[m].scores[a][[look[i] for i in q.ids]] for a in CORE],axis=1)
                for m,look in zip(models,index)],axis=1)
    return q,z


def source_view(x):
    return {'by_model_arm':x.mean(0).tolist(),'W4_minus_W8_by_model':(x[:,:,0]-x[:,:,1]).mean(0).tolist()}


def coverage_by_reversal(z,gold,stable,coverage):
    i,j=np.array(list(combinations(range(4),2))).T
    margins=z[...,i]-z[...,j]
    wrong=(gold[:,None]!=i)&(gold[:,None]!=j)
    flips=((margins[:,:,:1]*margins[:,:,1:]<0)&wrong[:,None,None,:]).any(3)
    rows={}
    for tag,condition in (('has_strict_wrong_pair_reversal',flips),('has_no_strict_wrong_pair_reversal',~flips)):
        group=condition&stable[:,:,None]
        counts=group.sum(0)
        sums=(coverage*group[...,None]).sum(0)
        values=[[(sums[m,a]/counts[m,a]).tolist() if counts[m,a] else None
                 for a in range(group.shape[2])] for m in range(group.shape[1])]
        rows[tag]={'images_by_model_arm':counts.tolist(),'channel_means_by_model_arm':values}
    return rows


def interval(images,seed,upper=.9875):
    mean=np.array([x.mean(0) for x in images]).mean(0)
    draws=[]
    for i,value in enumerate(images):
        rng=np.random.default_rng(seed+i)
        rows,counts=np.unique(np.round(value,13),axis=0,return_counts=True)
        w=rng.multinomial(len(value),counts/counts.sum(),size=B)
        draws.append(w@rows/len(value))
    q=np.mean(draws,axis=0)
    return {'point':mean.tolist(),'lower_98_75':(mean-np.quantile(q-mean,upper,axis=0)).tolist(),
            'percentile95':np.quantile(q,[.025,.975],axis=0).tolist()}


def human():
    old=read(version_dir('v6.9')/'V69_E4_RESULT.json')
    ledger=read(version_dir('v6.9')/'V69_E4_VOTE_LEDGER.json')['images_by_source']
    legacy=read(version_dir('v6.1')/'结果归档'/'A_RESULT.json')
    cells=load_version('v6.4')
    earlier=load_version('v6.1')
    results={}
    strong={}
    v61={}
    for s in HUMAN:
        q,z=group_z(cells,'v6.4',s,('qwen8','phi'),'formal')
        v=np.array([a['votes'] for a in q.annotations])
        ext,stable=tally(z,q.gold,v)
        matches=(v[:,:,None]==v[:,None,:])&(v[:,:,None]>=0)
        totals=matches.sum(2)
        screen_scores=np.zeros_like(ext[:,:,:,0])
        tier=np.zeros((*screen_scores.shape[:-1],6,3),dtype=ext.dtype)
        checks={x['id']:x for x in ledger[s]}
        for screen in combinations(range(5),3):
            hold=[j for j in range(5) if j not in screen]
            eligible=matches[:,hold][:,:,screen].sum(2)>=2
            kept=ext[:,:,:,hold]*eligible[:,None,None,:,None]
            screen_scores+=kept.sum(3)
            for n in (2,3,4,5):
                t=(totals[:,hold]==n)
                tier[:,:,:,n,:]+=(kept*t[:,None,None,:,None]).sum(3)
        np.testing.assert_array_equal(tier.sum(3),screen_scores)
        for j,i in enumerate(q.ids):
            orig=checks[i]
            assert orig['votes']==v[j].tolist()
            np.testing.assert_array_equal(screen_scores[j,:,:,0],orig['removed_numerator'])
            np.testing.assert_array_equal(screen_scores[j,:,:,1],orig['recovered_numerator'])
        full=channel(ext.sum(3))/(24*5)
        screened=channel(screen_scores)/(10*2*24)
        crop=(screened[:,:,0]-screened[:,:,1]).mean(1)
        strong[s]=crop[:,[3,4]]
        tiers={str(n):source_view(channel(tier[:,:,:,n,:])/(10*2*24)) for n in (3,4,5)}
        all_tiers={str(n):source_view(channel((ext*(totals==n)[:,None,None,:,None]).sum(3))/(5*24))
                   for n in range(1,6)}
        results[s]={'images':len(q.ids),'votes':int(v.size),'outside_votes':int((v<0).sum()),
                    'all_vote_coverage':source_view(full),'strong':source_view(screened),
                    'strong_coverage_given_strict_wrong_pair_reversal':coverage_by_reversal(z,q.gold,stable,screened),
                    'strong_same_full_support_vote_contributions':tiers,
                    'all_vote_support_tiers':all_tiers,
                    'image_bootstrap_strong_turnover_and_pure':interval([strong[s]],645300+HUMAN.index(s))}
    draw=interval(list(strong.values()),645300)
    archived=old['historical_votes']['macro']
    np.testing.assert_allclose(draw['point'],archived['point'],atol=1e-15,rtol=0)
    np.testing.assert_allclose(draw['lower_98_75'],archived['historical_one_sided_98_75_lower'],atol=1e-15,rtol=0)
    leave_one={}
    for s in HUMAN:
        l=np.mean([x.mean(0) for t,x in strong.items() if t!=s],axis=0)
        np.testing.assert_allclose(l,old['historical_votes']['leave_one_source_out'][s]['point'],atol=1e-15,rtol=0)
        leave_one[s]=l.tolist()
    for s in ('vqa_v2','vizwiz'):
        q,z=group_z(earlier,'v6.1',s,tuple(legacy['models']),'A')
        v=np.array([x['eval_votes'] for x in q.annotations])
        ext,stable=tally(z,q.gold,v)
        coverage=channel(ext.sum(3))/(24*5)
        diff=(coverage[:,:,0]-coverage[:,:,1]).mean(1)
        need=[legacy['components'][f'{s}.{x}']['estimate'] for x in ('S','P')]
        np.testing.assert_allclose(diff[:,[3,4]].mean(0),need,atol=1e-14,rtol=0)
        v61[s]={'n':len(q.ids),'outside_votes':int((v<0).sum()),'held_out_votes':int(v.size),
                'common_top1_stability_by_model':stable.mean(0).tolist(),
                'full_coverage':source_view(coverage),'historical_S_P':need}
    v63=human_v63()
    save('QIRA_HUMAN_COVERAGE.json',{'status':'HISTORICAL_REPLAY_PASS','channel_order':list(CHANNELS),'arm_order':list(ARMS),
         'strong_history_models':['qwen8','phi'],'strong_history_sources':results,
         'formal_strong_S':old['historical_votes']['historical_S'],'formal_strong_P':old['historical_votes']['historical_P'],
         'strong_turnover_and_pure_macro':draw,'leave_one_source':leave_one,'v61_original_models':legacy['models'],
         'v61_historical_status':legacy['status'],'v61_all_heldout_vote_replay':v61,
         'v63_textvqa_H2_vote_replay':v63,
         'historical_vote_ledger_per_image_checks':sum(len(x) for x in ledger.values())})
    print('QIRA_HUMAN',draw['point'],draw['lower_98_75'],flush=True)


def human_v63():
    p=packet('v6.3',lambda name:name in ('FORMAL_RESULT.json','custody/H2_RELEASED_VOTE_LEDGER.json'))
    ticket=p['custody/H2_RELEASED_VOTE_LEDGER.json']
    old=p['FORMAL_RESULT.json']['branches']['H2']
    q,z=group_z(load_version('v6.3'),'v6.3','textvqa',tuple(ticket['models']),'formal')
    votes=np.array([x['votes'] for x in q.annotations])
    raw,stable=tally(z,q.gold,votes)
    rows={r['sample_id']:r for r in ticket['rows']}
    for n,key in enumerate(q.ids):
        r=rows[key]
        assert r['gold']==q.gold[n] and r['five_vote_semantics']==votes[n].tolist()
        np.testing.assert_array_equal(r['stable_by_model'],stable[n])
        np.testing.assert_array_equal(np.asarray(r['loss_count_of_24'])*stable[n,:,None,None],raw[n,...,0])
        np.testing.assert_array_equal(np.asarray(r['gain_count_of_24'])*stable[n,:,None,None],raw[n,...,1])
        np.testing.assert_array_equal((np.asarray(r['pure_loss_count_of_24'])+
                                       np.asarray(r['pure_gain_count_of_24']))*stable[n,:,None,None],raw[n,...,2])
    counts=((votes[:,:,None]==votes[:,None,:])&(votes[:,:,None]>=0)).sum(2)
    full=channel(raw.sum(3))/(24*5)
    delta=(full[:,:,0]-full[:,:,1]).mean(1)
    np.testing.assert_allclose(delta[:,[3,4]].mean(0),old['effect'],rtol=0,atol=1e-14)
    return {'historical_status':old['status'],'images':len(q.ids),'outside_votes':int((votes<0).sum()),
            'vote_denominator':int(votes.size),'independent_ticket_mismatches':0,
            'all_vote_coverage':source_view(full),'historical_S_P':old['effect'],'historical_one_sided_lower':old['lower'],
            'support_tiers':{str(n):source_view(channel((raw*(counts==n)[:,None,None,:,None]).sum(3))/(24*5))
                             for n in range(1,6)},
            'coverage_given_strict_wrong_pair_reversal':coverage_by_reversal(z,q.gold,stable,full)}


def flags(a,b,kind):
    pairs=list(combinations(range(a.shape[1]),2))
    i,j=np.asarray(pairs).T
    x=a[:,i]-a[:,j]
    y=b[:,i]-b[:,j]
    changed=(x*y<0) if kind=='strict' else np.sign(x)!=np.sign(y)
    k=a.shape[1]
    return np.stack([changed[:,(i!=g)&(j!=g)].any(1) for g in range(k)],axis=1).astype(int)


def scalar_flags(pairs,kind):
    a,b=pairs
    return [int(any(((a[i]>a[j] and b[i]<b[j]) or (a[i]<a[j] and b[i]>b[j]))
                    if kind=='strict' else (((a[i]>a[j]) != (b[i]>b[j])) or ((a[i]<a[j])!=(b[i]<b[j])))
                    for i,j in combinations(range(len(a)),2) if key not in (i,j)))
            for key in range(len(a))]


def join(cells):
    c=cells[0]
    ids=c.ids
    data=[]
    gold=c.gold
    for other in cells:
        index={i:j for j,i in enumerate(other.ids)}
        assert set(index)==set(ids)
        order=[index[i] for i in ids]
        np.testing.assert_array_equal(gold,other.gold[order])
        data.append({a:z[order] for a,z in other.scores.items()})
    return ids,gold,data


def minimal(tensor,gold,L,allowed=None):
    n,terms,k=tensor.shape
    if allowed is None:
        allowed=np.ones((n,k),dtype=bool)
    assert allowed.any(1).all() and (gold>=0).all() and allowed[np.arange(n),gold].all()
    target=np.einsum('ntk,at->nak',tensor,L)
    upper=np.max(np.where(allowed[:,None],target,-np.inf),axis=2)
    lower=np.min(np.where(allowed[:,None],target,np.inf),axis=2)
    query=(upper!=lower).any(1)
    individual=np.max(np.where(allowed[:,None],tensor,-1),axis=2)!=np.min(np.where(allowed[:,None],tensor,2),axis=2)
    strong=individual.any(1)
    substitution=np.where(query,gold,np.argmax(allowed,axis=1))
    exact=target[np.arange(n),:,gold]
    estimated=target[np.arange(n),:,substitution]
    assert (query<=strong).all()
    np.testing.assert_array_equal(exact,estimated)
    for g in range(k):
        # Check every feasible key for every no-query image.
        assert np.array_equal(target[~query&allowed[:,g],:,g],estimated[~query&allowed[:,g]])
    return {'total_images':n,'offline_minimum_keys':int(query.sum()),'per_coordinate_union':int(strong.sum()),
            'savings_vs_full':int(n-query.sum()),'savings_vs_union':int(strong.sum()-query.sum()),
            'all_key_comparisons_wrong':0,'nonconstant_key_witnesses':int(query.sum())},query,exact


def track(comparisons,gold,L,kind,allowed=None):
    tensor=np.stack([flags(a,b,kind) for a,b in comparisons],axis=1)
    independent=np.stack([[scalar_flags((a,b),kind) for a,b in zip(x,y)] for x,y in comparisons],axis=1)
    np.testing.assert_array_equal(tensor,independent)
    result=minimal(tensor,gold,np.asarray(L),allowed)
    return (tensor,*result)


def printed(c,arm,ids,letters):
    index={k:i for i,k in enumerate(c.ids)}
    rows=[]
    for iid in ids:
        j=index[iid]
        order=[c.labels[j].index(c.letter_maps[j][letter]) for letter in letters]
        rows.append(c.scores[arm][j,order])
    return np.asarray(rows)


def printed_reference(c,ids):
    index={k:i for i,k in enumerate(c.ids)}
    gold=[]
    for iid in ids:
        j=index[iid]
        ref=c.labels[j][c.gold[j]]
        gold.append('ABCD'.index(next(a for a,s in c.letter_maps[j].items() if s==ref)))
    return np.asarray(gold)


def visual_candidate_bridge():
    p=packet('v5.4',lambda n:n in ('keys/VISUAL_BRIDGE_LINK.json','GRAPH_RESULT.json'))
    bridges=p['keys/VISUAL_BRIDGE_LINK.json']
    rows=load_version('v5.4')
    orig=p['GRAPH_RESULT.json']['visual_pair_decomposition']
    conditions={}
    queries={}
    gold=None
    for label,queue,letters in (('real3','visual3','ABC'),('masked4','visual4','ABC'),('full4','visual4','ABCD')):
        selected={c.model:c for c in rows if c.source==queue}
        ids=list(bridges if queue=='visual3' else bridges.values())
        ref=[printed_reference(selected[model],ids) for model in ('qwen','phi')]
        if gold is None:
            gold=ref[0]
        assert (gold<3).all() and all(np.array_equal(q,gold) for q in ref)
        comps=[tuple(printed(selected[m],arm,ids,letters) for arm in ('W8','W4')) for m in ('qwen','phi')]
        legal=np.broadcast_to(np.arange(len(letters))<3,(len(gold),len(letters)))
        modes={}
        for kind in ('change','strict'):
            _,summary,ask,value=track(comps,gold,[[1,-1]],kind,legal)
            if kind=='change':
                expected=orig['conditions'][label]
                assert summary['offline_minimum_keys']==expected['C_joint']
                assert summary['per_coordinate_union']==expected['C_union']
                assert int(value.sum())==expected['sum_delta']
            modes[kind]=summary
            queries[label,kind]=ask.astype(int)
        conditions[label]=modes
    r=np.random.default_rng(701145)
    ids=r.integers(len(gold),size=(5000,len(gold)))
    paired={}
    for kind in ('change','strict'):
        summary={}
        for a,b in (('real3','masked4'),('masked4','full4'),('real3','full4')):
            d=queries[a,kind]-queries[b,kind]
            summary[f'{a}_minus_{b}']={'key_count_difference':int(d.sum()),'rate_difference':float(d.mean()),
                                      'paired_image_percentile_95':np.quantile(d[ids].mean(1),[.025,.975]).tolist()}
        paired[kind]=summary
    return {'matched_images':len(gold),'legal_reference_letters':['A','B','C'],'conditions':conditions,
            'paired_rates':paired,'historical_counts_and_signed_difference_replay':'PASS',
            'score_reference':'W8 versus W4','new_service_reads':0}


def lookup():
    select=lambda v:load_version(v)
    main55=packet('v5.5',lambda x:x.startswith('blind/') and x.endswith('_LOCK.json'))
    s55=select('v5.5')
    history={}
    for source in ('vqa_v1','visual4'):
        result={}
        for role,a,b in (('main','W8','W4'),('sub48','W8','W4'),('sub8B','BF16','W8'),('sub4B','BF16','W4')):
            ref='W8' if role=='main' else 'BF16'
            use=[next(c for c in s55 if c.source==source and c.model==m and c.reference==ref) for m in ('qwen','phi')]
            ids,gold,z=join(use)
            _,summary,ask,values=track([(c[a],c[b]) for c in z],gold,[[1,-1]],'change')
            locked=main55[f'blind/{source}_{role}_LOCK.json']
            true_map=dict(zip(ids,values[:,0].tolist()))
            np.testing.assert_array_equal([true_map[i] for i in locked['rows']],locked['trace']['joint']['difference'])
            assert summary['offline_minimum_keys']==locked['trace']['joint']['count']
            assert summary['per_coordinate_union']==locked['trace']['union']['count']
            assert {i for i,asked in zip(ids,ask) if asked}=={locked['rows'][int(i)] for i in locked['trace']['joint']['keys']}
            result[role]=summary|{'historical_service_reads':locked['trace']['joint']['count'],'candidates':use[0].k}
        history[f'v5.5/{source}']=result
    c63=[c for c in select('v6.3') if c.source=='textvqa']
    ids,gold,z=join([next(c for c in c63 if c.model==m) for m in ('qwen8','phi')])
    old63=read(version_dir('v6.3')/'结果归档'/'LOOKUP_AUDIT.json')
    for row in old63['branches']:
        kind='strict' if row['strict'] else 'change'
        _,s,_,y=track([(c['RTN8'],c['RTN4']) for c in z],gold,[[-1,1]],kind)
        assert s['offline_minimum_keys']==row['joint'] and s['per_coordinate_union']==row['per_model_union']
        assert dict(zip(ids,y[:,0].tolist()))==row['per_image_difference']
        history[f'v6.3/textvqa/{kind}']=s|{'contrast':'Phi minus Qwen'}
    c67=select('v6.7')
    gemma=next(c for c in c67 if c.model=='gemma4b')
    ids,gold,z=join([gemma,next(c for c in c67 if c.model=='qwen8')])
    geom=[(r['BF16'],r[a]) for r in z for a in ARMS]
    q67=packet('v6.7',lambda n:n in ('E1_LOOKUP_PLAN.json','E1_LOOKUP_SERVICE.json'))
    tensor,tab,query,_=track(geom[:2],gold,[[1,-1]],'strict')
    route=q67['E1_LOOKUP_PLAN.json'][gemma.panel]
    assert set(route['ask'])=={i for i,yes in zip(ids,query) if yes}
    assert tab['per_coordinate_union']==len(route['strong_union'])
    history['v6.7/vizwiz/Gemma']=tab|{'historical_service_reads':len(q67['E1_LOOKUP_SERVICE.json'][gemma.panel])}
    v68=select('v6.8')
    a68=read(version_dir('v6.8')/'V68_E3_LOOKUP_AUDIT.json')
    for c in v68:
        tensor,a,ask,_=track([(c.scores['BF16'],c.scores[arm]) for arm in ARMS],c.gold,[[1,-1]],'strict')
        assert a['offline_minimum_keys']==a68[c.source]['service_reads']
        assert a['per_coordinate_union']==a68[c.source]['strong_union']
        history[f'v6.8/{c.source}']=a|{'historical_service_reads':a68[c.source]['service_reads']}
    extension={}
    mix,four,query,_=track(geom,gold,[[1,-1,-1,1]],'strict')
    extension['vizwiz_Gemma_minus_Qwen_W4_minus_W8']=four
    contrast=np.array([[(int(k==a)-int(k==b)) for k in range(4)] for a,b in combinations(range(4),2)])
    extension['vizwiz_all_six_pairwise_contrasts_of_four_flags']=minimal(mix,gold,contrast)[0]
    allowed=(gemma.scores['BF16'].argsort(1)[:,-2:,None]==np.arange(4)[None,None,:]).any(1)
    in_scope=allowed[np.arange(len(gold)),gold]
    a,t,values=minimal(mix[in_scope],gold[in_scope],np.array([[1,-1,-1,1]]),allowed[in_scope])
    unrestricted=minimal(mix[in_scope],gold[in_scope],np.array([[1,-1,-1,1]]))[0]
    assert a['offline_minimum_keys']<=unrestricted['offline_minimum_keys']
    extension['vizwiz_legal_answer_known_in_BF16_top2']={'n_where_true_answer_in_restricted_domain':int(in_scope.sum()),
          'full_domain_same_subset':unrestricted,'restricted_domain':a,
          'scope':'Retrospective sensitivity under an externally supplied true containment guarantee.'}
    recipes=[c for c in select('v6.4') if c.model=='qwen8']
    for c in recipes:
        arms=['RTN4','RTN8','GPTQ4','AWQ4']
        pairs=[(c.scores['BF16'],c.scores[a]) for a in arms]
        _,a,_,_=track(pairs,c.gold,contrast,'strict')
        extension[f'{c.source}_Qwen_four_arm_all_pairwise']=a
    bridge=visual_candidate_bridge()
    save('QIRA_LOOKUP_THEORY.json',{'status':'HISTORICAL_AND_OFFLINE_AUDIT_PASS',
        'historical':history,'new_offline_only':extension,'v54_same_image_candidate_count_bridge':bridge,
        'valid_new_actual_service_reads':0,
        'v55_main_candidates_and_scope':'vqa_v1 K=3 and Visual7W K=4, repository order changes include ties',
        'minimum':'Require lookup iff the vector of requested contrasts varies across the allowed answer domain.',
        'hypotheses':['Each image can have any independently allowed reference','A query returns an exact key',
                      'Requested output is exact on each image'],
        'scope':'Restricted-domain comparisons condition on an external guarantee about answer support.',
        'all_verified_key_discrepancies':0})
    print('QIRA_LOOKUP', {s:history[s]['offline_minimum_keys'] for s in ('v6.8/vqa_v2','v6.8/chartqa')},extension['vizwiz_Gemma_minus_Qwen_W4_minus_W8'],flush=True)


if __name__=='__main__':
    human()
    lookup()
