"""Replay the sealed v6.5 and v6.4 panels and audit vote decomposition."""
from pathlib import Path
import sys
import tarfile

import numpy as np

HERE=Path(__file__).resolve().parent
V65=next(HERE.parent.glob('v6.5执行_*'))
sys.path.insert(0,str(V65))
from qira_v65_archive import HUMAN, MODELS, ReleasedPanel
from qira_v65_receipts import audit_family, audit_remote, manual_family, remote_archive
import qira_v65_votes as votes
from qira_v63_vote_output import vote_ledger


def put(name, obj):
    import json
    (HERE/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')


def run():
    named=('V65_E1_RESULT.json','V65_FINAL_STATUS.json','V65_REMOTE_EVIDENCE.tar.gz','V65_INDEPENDENT_AUDIT.json')
    with tarfile.open(V65/'V65_EVIDENCE.tar.gz','r:gz') as t:
        names=set(t.getnames())
        assert set(named)<=names
        for f in named:
            with t.extractfile(f) as member:
                assert member.read()==(V65/f).read_bytes(),f
    raw=remote_archive()
    counts,scored,_=audit_remote(raw)
    independent=audit_family(raw,scored)
    assert counts['formal']==4608 and raw['KEY_RELEASE.json']['endpoint_count']==4608
    panel='chartqa_common_formal_reserve'
    ids=raw['FORMAL_LOCK.json']['predictions'][panel]['gemma4b']['BF16']
    ledger=manual_family(scored,'gemma4b',panel,ids,raw['custody/RELEASED_KEYS.json'][panel])
    origin=raw[f'media/{panel}.json']
    strata={}
    for name,flag in (('official_val_test',False),('official_train',True)):
        select=np.array([(origin[i]['split']=='train')==flag for i in ids])
        valid=select & (ledger[:,1]>0)
        strata[name]={'images':int(select.sum()),'n_valid':int(valid.sum()),'point':float(ledger[valid,0].mean())}
        expected=raw['V65_E1_RESULT.json']['sources']['chartqa']['split_diagnostic'][name]
        assert strata[name]['images']==expected['images'] and strata[name]['n_valid']==expected['n_valid']
        np.testing.assert_allclose(strata[name]['point'],expected['point'],rtol=0,atol=1e-15)
    put('V66_V65_READBACK.json',{'status':'PASS','independently_recomputed':independent,
                               'chartqa_strata':strata,
                               'source_archive_members_byte_equal':list(named),'score_rows':dict(counts)})
    output={}
    votes.write=lambda _name,obj:output.update(obj)
    votes.main()
    archive=ReleasedPanel()
    totals={}
    for source in HUMAN:
        ids,z,keys=archive.cohort(source,'E4')
        v=np.asarray([keys[i]['votes'] for i in ids])
        gold=np.asarray([keys[i]['gold'] for i in ids])
        events=votes.pair_events(z,gold,v)
        split=votes.all_splits(events,v)
        all_evaluation=np.zeros((*events.shape[:3],3),dtype=int)
        strong=np.zeros_like(all_evaluation)
        complement=np.zeros_like(all_evaluation)
        for train,record in zip(votes.SPLITS,split):
            test=sorted(set(range(5))-set(train))
            whole=events[:,:,:,test].sum(axis=3)
            signal=record['screen_minimum']['2']
            assert (whole>=signal).all()
            all_evaluation+=whole
            strong+=signal
            complement+=whole-signal
        np.testing.assert_array_equal(all_evaluation,strong+complement)
        np.testing.assert_array_equal(all_evaluation,4*events.sum(axis=3))
        base=vote_ledger(ids,z,keys)
        cover=np.asarray([r['coverage_count_of_24'] for r in base],dtype=int)
        stable=np.asarray([r['stable_by_model'] for r in base])
        exact_net=(cover[:,:,1:]-cover[:,:,:1]).sum(axis=-1)*stable[:,:,None]
        np.testing.assert_array_equal(exact_net,events[...,1].sum(3)-events[...,0].sum(3))
        totals[source]={'all_five_vote_rate':votes.summarize(votes.channels(all_evaluation)/(10*2*24)),
                        'strong_vote_rate':votes.summarize(votes.channels(strong)/(10*2*24)),
                        'remaining_vote_rate':votes.summarize(votes.channels(complement)/(10*2*24)),
                        'voters_outside_candidates':int((v<0).sum()),'denominator_all_original_votes':int(v.size),
                        'outside_proportion':float((v<0).mean()),'turnover_decomposition_exact':True,
                        'net_identical_to_absolute_top2_difference':True}
    output['coverage_decomposition']=totals
    output['formal_claim_source']='v6.4 historical S, P and v6.5 robustness'
    put('V66_E4_RESULT.json',output)
    print('E4_COVERAGE_AUDIT',(output['macro']['point'],output['macro']['historical_one_sided_98_75_lower']),flush=True)


if __name__=='__main__':
    run()
