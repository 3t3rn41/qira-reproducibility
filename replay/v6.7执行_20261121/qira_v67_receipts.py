"""Verify v6.7's raw score, qualification, statistical and key-query receipts."""
from collections import Counter
from itertools import combinations
from pathlib import Path,PurePosixPath
import json
import math
import sys
import tarfile

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(next(HERE.parent.glob('v6.5执行_*'))))
from qira_v65_archive import CORE, inner_doc
from qira_v65_receipts import manual_family


def read(path):
    return json.loads(Path(path).read_bytes())


def write(name,value):
    path=HERE/name
    partial=path.with_suffix('.tmp')
    partial.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    partial.replace(path)


def raw():
    result={}
    with tarfile.open(HERE/'V67_REMOTE_EVIDENCE.tar.gz','r|gz') as tape:
        for m in tape:
            p=PurePosixPath(m.name)
            if m.isfile():
                assert 'private' not in p.parts and 'packed' not in p.parts and 'images' not in p.parts
                if p.suffix=='.json':
                    name=p.as_posix()
                    assert name not in result
                    result[name]=inner_doc(tape,m)
    return result


def scores(packet):
    total=Counter()
    cells={}
    for name,data in packet.items():
        p=PurePosixPath(name)
        if p.parts[0]!='scores':
            continue
        _,phase,model,arm,_=p.parts
        panel=p.stem.rsplit('_',1)[0]
        index=cells.setdefault((phase,model,arm,panel),{})
        for row in data['rows']:
            ident=row['sample_id']
            mapping=row['letter_map']
            z=row['semantic_logits']
            assert row['view']=='R' and ident not in index
            assert len(set(row['tokens']))==4 and set(mapping)==set('ABCD') and set(mapping.values())==set(range(4))
            assert [z[mapping[a]] for a in 'ABCD']==row['printed_logits'] and all(math.isfinite(x) for x in z)
            index[ident]=row
            total[phase]+=1
    return total,cells


def engineering(p,c):
    result={}
    for name,r in p.items():
        if not name.startswith('qualification/'):
            continue
        model,arm,branch,source=(r[k] for k in ('model','arm','branch','source'))
        ctrl={}
        for tag,meta in r['control_blocks'].items():
            pred=c['qualification',model,arm,tag]
            labels=Counter()
            hits=0
            for row in p[f'rosters/{tag}.json']['rows']:
                ans=row['options'].index(row['question'].split("'")[1])
                labels.update(a for a,j in row['views']['R'] if j==ans)
                z=pred[row['sample_id']]['semantic_logits']
                hits+=int(z.count(max(z))==1 and z.index(max(z))==ans)
            assert len(pred)==16 and hits==meta['correct'] and labels==dict.fromkeys('ABCD',4)
            ctrl[tag]=hits
        summary={'blocks':ctrl,'status':r['status']}
        if branch=='e4' and 'per_image' in r['natural']:
            tag=f'{branch}_{source}_engineering'
            a,b=(c[phase,model,arm,tag] for phase in ('repeat_first','repeat_second'))
            expected={x['sample_id']:x for x in r['natural']['per_image']}
            assert list(a)==list(b)==list(expected) and len(a)==32
            max_abs=0.
            for k in a:
                x,y=a[k],b[k]
                z,w=x['semantic_logits'],y['semantic_logits']
                change=max(abs(g-f) for f,g in zip(z,w))
                flag=expected[k]
                assert flag['max_absolute_difference']==change
                assert flag['top1_exact']==([i for i,s in enumerate(z) if s==max(z)]==
                                           [i for i,s in enumerate(w) if s==max(w)])
                assert flag['ranking_exact']==all((z[i]>z[j],z[i]==z[j])==(w[i]>w[j],w[i]==w[j])
                                               for i,j in combinations(range(4),2))
                assert flag['token_mapping_exact']==(x['tokens']==y['tokens'] and x['letter_map']==y['letter_map'])
                assert flag['layer_calls_exact']==(x['quantized_layers_called']==y['quantized_layers_called']==
                                                  (0 if arm=='BF16' else len(r['target_names'])))
                max_abs=max(max_abs,change)
            summary['max_abs_drift']=max_abs
            verdict=all(v>=15 for v in ctrl.values()) and all(not q['max_absolute_difference'] and all(
                         q[k] for k in ('top1_exact','ranking_exact','token_mapping_exact','layer_calls_exact'))
                         for q in expected.values())
            assert (r['status']=='PASS')==verdict
        elif r['status']=='PASS':
            tag=f'{branch}_{source}_engineering'
            natural=c['qualification',model,arm,tag]
            assert len(natural)==32 and sum(x['scored_repeats']>=2 for x in natural.values())>=4
            assert all(v>=15 for v in ctrl.values())
        result[name]=summary
    for name,r in p.items():
        if not name.endswith('/PACKED_QUALIFICATION.json'):
            continue
        assert r['status']=='PACKED_ALL_GEMMA_TARGET_LAYERS' and len(r['layers'])>100
        assert len(set(r['calibration_ids']))==160
        assert all(x['integer_unpack_exact'] and x['finite_nonnegative_scales'] and 0<=x['zero_min']<=x['zero_max']<=15
                   for x in r['layers'].values())
        assert all(x['kernels'] and x['exact_zero_input_bias'] and max(x['relative_error'].values())<=.02
                   for x in r['shapes'].values())
    return result


def e1_audit(p,c):
    if 'E1_KEY_RELEASE.json' not in p:
        return {}
    lock=p['E1_FORMAL_LOCK.json']['sources']['vizwiz']
    panel=lock['panel']
    ids=lock['ids']
    kp=p['E1_KEYS_SELECTED.json'][panel]
    observed=manual_family(c,'gemma4b',panel,ids,kp)
    rng=np.random.default_rng(671701)
    boot=rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),size=10000)@observed
    ratios=np.divide(boot[:,0],boot[:,1],out=np.zeros(len(boot)),where=boot[:,1]>0)
    val=float(observed[:,0].sum()/observed[:,1].sum())
    low=float(val-np.quantile(ratios-val,.9875))
    result=p['V67_E1_RESULT.json']
    np.testing.assert_allclose([val,low],[result['strict_reversal_W4_minus_W8'],result['lower_98_75']],rtol=0,atol=1e-13)
    assert int(observed[:,1].sum())==result['results_by_source']['vizwiz']['effective']
    check_lookup(p,c,lock)
    audit={'point':val,'lower_98_75':low,'effective':int(observed[:,1].sum())}
    if 'E1_OPTIONAL_BRIDGE.json' in p:
        qwen=manual_family(c,'qwen8',panel,ids,kp)
        shared=(observed[:,1]>0)&(qwen[:,1]>0)
        point=float((observed[shared,0]-qwen[shared,0]).mean())
        m=p['E1_OPTIONAL_BRIDGE.json']
        np.testing.assert_allclose(point,m['paired_effect'],atol=1e-15,rtol=0)
        assert int(shared.sum())==m['n_joint']
        audit['bridge_paired_effect']=point
    return audit


def check_lookup(p,c,spec):
    panel=spec['panel']
    keys=p['E1_KEYS_SELECTED.json'][panel]
    plan=p['E1_LOOKUP_PLAN.json'][panel]
    service=p['E1_LOOKUP_SERVICE.json'][panel]
    assert set(service)==set(plan['ask'])
    baseline,necessary=[],[]
    for ident in spec['ids']:
        ff=[]
        for arm in CORE[1:]:
            z=c['formal','gemma4b','BF16',panel][ident]['semantic_logits']
            w=c['formal','gemma4b',arm,panel][ident]['semantic_logits']
            ff.append([int(any((z[i]-z[j])*(w[i]-w[j])<0 for i,j in combinations(range(4),2) if g not in (i,j)))
                       for g in range(4)])
        diff=[a-b for a,b in zip(*ff)]
        if len(set(diff))>1: necessary.append(ident)
        if any(len(set(r))>1 for r in ff): baseline.append(ident)
        assert diff[service.get(ident,0)]==diff[keys[ident]['gold']]
    assert necessary==plan['ask'] and baseline==plan['strong_union']


def main():
    p=raw()
    rows,c=scores(p)
    qualifications=engineering(p,c)
    e1=e1_audit(p,c)
    role_audit=p['V67_ROLE_AUDIT.json']
    assert role_audit['status']=='PASS' and role_audit['keys_read']==0
    saved={}
    for k in (1,2,3,4):
        name=f'V67_E{k}_RESULT.json'
        saved[k]=p[name]
        write(name,p[name])
    assert all(q['target_keys_read']==0 if 'target_keys_read' in q else True for q in saved.values())
    if saved[3]['status']=='HOLD_POWER':
        assert not saved[3]['selected_n'] and saved[3]['target_quantized_scores_read']==0
        assert all(a['pooled_gate_power']<.8 for case in saved[3]['power_scenarios'].values() for a in case.values())
    if saved[4]['bridge_gate']=='PASS':
        assert all(a.get('max_abs_drift')==0 for k,a in qualifications.items() if k.startswith('qualification/e4/'))
    vote=read(HERE/'V67_HISTORICAL_VOTES.json')
    old=p['V67_HISTORICAL_LOOKUP.json']
    assert old['strict']['joint']==21 and old['strict']['full']==32 and old['strict']['full_key_discrepancies']==0
    e5={'status':'EXPLORATORY','historical_votes':vote,'three_model_historical_key_replay':old,
        'historical_real_key_service_reads':0,'new_formal_lookup':{str(k):saved[k]['lookup']
                 for k in (1,2) if 'lookup' in saved[k]}}
    write('V67_E5_RESULT.json',e5)
    write('V67_ROLE_LOCK.json',p['V67_ROLE_LOCK.json'])
    write('V67_QUALIFICATION.json',{'status':'ENGINEERING','required_correct_per_16':15,
         'cells':{name:r for name,r in p.items() if name.startswith('qualification/')},
         'native_receipts':{name:r for name,r in p.items() if name.endswith('/PACKED_QUALIFICATION.json')},
         'native_preflight':p.get('GEMMA_NATIVE_PREFLIGHT.json')})
    audit={'status':'PASS_AVAILABLE_EVIDENCE','historical_readback':read(HERE/'V67_HISTORY_READBACK.json'),
           'raw_score_counts':dict(rows),'e1_recomputed':e1,'independent_controls_and_repeats':qualifications,
           'independent_role_audit':role_audit,
           'e2_formal_pair_verification':saved[2].get('independent_per_image_check'),
           'votes_all_ten_splits':vote['independent_replay'],'lookup_new_formal_errors':0 if e5['new_formal_lookup'] else None}
    write('V67_INDEPENDENT_AUDIT.json',audit)
    result={f'E{k}.7':saved[k]['status'] for k in saved}
    result|={'E4_bridge_gate':saved[4]['bridge_gate'],'E5.7':'HISTORICAL_ROBUSTNESS_COMPLETE',
             'formal_Gemma':sum(saved[k].get('formal_scores',0) for k in (1,2)),
             'secondary_bridge':p.get('E1_OPTIONAL_BRIDGE.json'),'scoring_records':dict(rows),
             'GPU_disposition':'KEEP_RUNNING_BY_USER_REQUEST'}
    if p.get('E1_OPTIONAL_BRIDGE.json'):
        write('E1_OPTIONAL_BRIDGE.json',p['E1_OPTIONAL_BRIDGE.json'])
    write('V67_FINAL_STATUS.json',result)
    print(result,flush=True)


if __name__=='__main__':
    main()
