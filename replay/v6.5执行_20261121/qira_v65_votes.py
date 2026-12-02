"""Audit every split of the sealed E4 five-vote ledger at the image level."""
from itertools import combinations, permutations
import numpy as np

from qira_v65_archive import CORE, HUMAN, MODELS, ReleasedPanel, write
from qira_v63_stats import draws
from qira_v63_vote_output import vote_ledger
from qira_v64_votes import vote_analysis

SPLITS=tuple(combinations(range(5),3))
PRIORITIES=tuple(permutations(range(4)))
# Channels store BF16-to-low-bit changes as a fraction of all evaluation votes.
CHANNELS=('removed','recovered','net_coverage','turnover','pure_turnover')


def pair_events(scores,gold,votes):
    n,m,_,_=scores.shape
    best=scores.argmax(-1)
    stable=((scores==scores.max(-1,keepdims=True)).sum(-1)==1).all(-1)
    stable&=(best==best[..., :1]).all(-1)
    out=np.zeros((n,m,2,5,3),dtype=np.int16)
    for order in PRIORITIES:
        # Use explicit candidate ordering to audit ties independently of the archived ranker.
        rank=np.asarray(order)[np.argsort(-scores[...,order],axis=-1,kind='stable')]
        included=(rank[..., :2,None]==votes[:,None,None,None,:]).any(-2)
        removed=included[..., :1,:] & ~included[..., 1:,:]
        recovered=~included[..., :1,:] & included[..., 1:,:]
        pure=((rank[..., :1,1]!=gold[:,None,None])&(rank[..., 1:,1]!=gold[:,None,None]))[...,None]
        out[...,0]+=removed
        out[...,1]+=recovered
        out[...,2]+=(removed|recovered)&pure
    return out*stable[...,None,None,None]


def all_splits(events,votes):
    matching=(votes[:,:,None]==votes[:,None,:])&(votes[:,:,None]>=0)
    cells=[]
    for screen in SPLITS:
        evaluate=sorted(set(range(5))-set(screen))
        support=matching[:,evaluate][:,:,screen].sum(-1)
        holdout_support=matching[:,evaluate][:,:,evaluate].sum(-1)
        total_support=matching[:,evaluate].sum(-1)
        chosen=events[:,:,:,evaluate]
        split={}
        for name,sets in (
                ('screen_minimum',{str(i):support>=i for i in (1,2,3)}),
                ('evaluation_support_given_screen_ge_2',{str(i):(holdout_support==i)&(support>=2) for i in (1,2)}),
                ('five_vote_support_given_screen_ge_2',{'1':(total_support==1)&(support>=2),
                                                         '2':(total_support==2)&(support>=2),
                                                         '3_to_5':(total_support>=3)&(support>=2)}),
                ('five_vote_support_all_screen_levels',{'1':total_support==1,'2':total_support==2,'3_to_5':total_support>=3})):
            split[name]={level:(chosen*mask[:,None,None,:,None]).sum(axis=3) for level,mask in sets.items()}
        cells.append(split)
    return cells


def channels(raw):
    loss,gain,pure=raw.transpose(3,0,1,2)
    return np.stack((loss,gain,gain-loss,gain+loss,pure),axis=-1)


def summarize(data):
    arm=data.mean(0)
    return {'by_model_quant_arm':arm.tolist(),'W4_minus_W8_by_model':(arm[:,0]-arm[:,1]).tolist(),
            'W4_minus_W8_model_equal':(arm[:,0]-arm[:,1]).mean(0).tolist()}


def boot_summary(values,seed):
    weights=[draws(x,len(x),seed+i) for i,x in enumerate(values)]
    samples=np.mean(weights,axis=0)
    return {'point':np.mean([x.mean(0) for x in values],axis=0).tolist(),
            'interval_95':np.quantile(samples,[.025,.975],axis=0).tolist(),
            'historical_one_sided_98_75_lower':(np.mean([x.mean(0) for x in values],axis=0)
                  -np.quantile(samples-np.mean([x.mean(0) for x in values],axis=0),.9875,axis=0)).tolist()}


def main():
    archive=ReleasedPanel()
    reports, contrasts, audit={}, {}, {}
    for i,source in enumerate(HUMAN):
        ids,scores,keys=archive.cohort(source,'E4')
        votes=np.asarray([keys[k]['votes'] for k in ids])
        gold=np.asarray([keys[k]['gold'] for k in ids])
        assert votes.shape==(len(ids),5) and np.isin(votes,[-1,0,1,2,3]).all()
        event=pair_events(scores,gold,votes)
        splits=all_splits(event,votes)
        assert len(splits)==10
        for image, row in enumerate(vote_ledger(ids,scores,keys)):
            stable=np.asarray(row['stable_by_model'])[:,None,None,None]
            raw=np.stack([row['loss_count_of_24'],row['gain_count_of_24'],
                          np.asarray(row['pure_loss_count_of_24'])+row['pure_gain_count_of_24']],axis=-1)*stable
            np.testing.assert_array_equal(event[image],raw)
            for train, calculated in zip(SPLITS,splits):
                selected=[j for j,opinion in enumerate(row['five_vote_semantics'])
                          if j not in train and opinion>=0
                          and sum(row['five_vote_semantics'][k]==opinion for k in train)>=2]
                np.testing.assert_array_equal(calculated['screen_minimum']['2'][image],raw[:,:,selected].sum(axis=2))
        source_report={}
        for group in splits[0]:
            source_report[group]={}
            for level in splits[0][group]:
                view=channels(np.sum([s[group][level] for s in splits],axis=0))/(10*2*24)
                source_report[group][level]=summarize(view)
        per_image=channels(np.sum([s['screen_minimum']['2'] for s in splits],axis=0))/(10*2*24)
        direct=(per_image[:,:,0]-per_image[:,:,1]).mean(1)[:,[3,4]]
        inherited,_=vote_analysis(ids,scores,keys,detailed=False)
        np.testing.assert_allclose(direct,inherited,rtol=0,atol=1e-15)
        per_model=(per_image[:,:,0]-per_image[:,:,1])[:,:,[3,4]]
        audit[source]={'images_exact_up_to_float_rounding':len(ids),'explicit_split_count':len(splits),
                       'largest_per_image_difference':float(np.abs(direct-inherited).max()),
                       'all_votes_in_denominator':len(ids)*5}
        contrasts[source]=direct
        reports[source]={'images':len(ids),'outside_vote_count':int((votes<0).sum()),
                         'five_vote_denominator':int(votes.size),'model_effects_with_image_bootstrap':
                         {m:boot_summary([per_model[:,j]],645300+i) for j,m in enumerate(MODELS)},
                         'historical_endpoints':boot_summary([direct],645300+i),
                         'analysis':source_report,
                         'each_split':[{ 'screen':[j+1 for j in split],
                                            'evaluation':[j+1 for j in range(5) if j not in split],
                                            'primary':summarize(channels(record['screen_minimum']['2'])/(2*24))}
                                           for split,record in zip(SPLITS,splits)]}
    primary=boot_summary(list(contrasts.values()),645300)
    expected=archive.primary['E4']
    np.testing.assert_allclose(primary['point'],expected['point'],rtol=0,atol=1e-12)
    np.testing.assert_allclose(primary['historical_one_sided_98_75_lower'],expected['lower'],rtol=0,atol=1e-12)
    removed={s:boot_summary([x for k,x in contrasts.items() if k!=s],652100+i*100)
             for i,s in enumerate(HUMAN)}
    write('V65_E4_RESULT.json',{'status':'HISTORICAL_ROBUSTNESS_COMPLETE','historical_S':expected['status'],
          'historical_P':expected['pure_gate'],'models':MODELS,'arms':CORE[1:],'channel_order':CHANNELS,
          'historical_endpoints':['turnover_S','pure_turnover_P'],'macro':primary,'sources':reports,
          'leave_one_source_out':removed,'historical_resampling_unit':'image',
          'split_estimand':'ten equally weighted 3-screen/2-evaluation splits, 24 tie orders',
          'vote_level_definition':{'evaluation_support':'support among two held-out voters, after fixed screen',
                                   'five_vote_support':'descriptive tier among all five voters'},
          'independent_replay':audit})
    print('E4',primary,{s:reports[s]['historical_endpoints']['point'] for s in HUMAN},
          {s:r['point'] for s,r in removed.items()},flush=True)


if __name__=='__main__':
    main()
