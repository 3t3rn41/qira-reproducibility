"""Validate and assemble the v6.5 receipts from the downloaded evidence."""
from collections import Counter
import csv
from itertools import combinations
import json
from pathlib import Path, PurePosixPath
import tarfile

import numpy as np

from qira_v65_archive import CORE, HERE, MODELS, inner_doc, write

ROUTES={'gemma4b':('vqa_v2','textvqa','chartqa'),'phi':('vqa_v2','vizwiz','textvqa'),
        'qwen8':('vqa_v2','textvqa','chartqa')}
ARMS={'gemma4b':CORE,'phi':(*CORE,'GPTQ4','AWQ4'),'qwen8':CORE}


def remote_archive():
    packets={}
    with tarfile.open(HERE/'V65_REMOTE_EVIDENCE.tar.gz','r|gz') as stream:
        for member in stream:
            name=PurePosixPath(member.name)
            if member.isfile() and name.suffix=='.json':
                assert name.as_posix() not in packets
                packets[name.as_posix()]=inner_doc(stream,member)
    return packets


def audit_remote(packets):
    score_stats=Counter()
    rows_by_cell={}
    for name,p in packets.items():
        path=PurePosixPath(name)
        if path.parts[0]!='scores':
            continue
        _,stage,model,arm,_=path.parts
        panel=path.stem.rsplit('_',1)[0]
        cell=stage,model,arm,panel
        pred=rows_by_cell.setdefault(cell,{})
        for row in p['rows']:
            ident=row['sample_id']
            assert row['view']=='R' and ident not in pred and len(set(row['tokens']))==4
            mapping=row['letter_map']
            assert sorted(mapping)==list('ABCD') and sorted(mapping.values())==list(range(4))
            assert row['printed_logits']==[row['semantic_logits'][mapping[a]] for a in 'ABCD']
            score_stats[stage]+=1
            pred[ident]=row
    control_counts={}
    for (stage,model,arm,panel),rows in rows_by_cell.items():
        if stage!='qualification' or '_65qual' not in panel:
            continue
        roster=packets[f'rosters/{panel}.json']['rows']
        assert len(roster)==len(rows)==16 and len({row['sample_id'] for row in roster})==16
        expected_answers=Counter()
        hits=0
        for row in roster:
            expected=row['options'].index(row['question'].split("'")[1])
            mapping=dict(row['views']['R'])
            expected_answers.update(a for a,k in mapping.items() if k==expected)
            z=rows[row['sample_id']]['semantic_logits']
            hits+=int(z.count(max(z))==1 and z.index(max(z))==expected)
        assert expected_answers==dict.fromkeys('ABCD',4)
        path=f'qualification/{model}/{arm}.json'
        if path in packets:
            assert hits==packets[path]['blocks'][panel]['correct']
        control_counts[f'{model}/{arm}/{panel}']=hits
    for name, packet in packets.items():
        p=PurePosixPath(name)
        if p.parts[0]!='qualification' or packet['status']!='PASS':
            continue
        _,model,_=p.parts
        arm=p.stem
        assert all(c['correct']>=15 for c in packet['blocks'].values())
        for source in ROUTES[model]:
            panel=f'{source}_common_engineering'
            rows=rows_by_cell['qualification',model,arm,panel]
            assert len(rows)==32 and sum(r['scored_repeats']>=2 for r in rows.values())>=4
            assert sum(bool(r.get('prefetch_direct_replay_exact')) for r in rows.values())>=1
            assert packet['natural'][source]['pass']
    release=packets.get('KEY_RELEASE.json',{})
    assert release.get('endpoint_count',0)==score_stats['formal']
    return score_stats,rows_by_cell,control_counts


def manual_family(rows,model,panel,ids,keys):
    observed=[]
    for ident in ids:
        scores=[rows['formal',model,arm,panel][ident]['semantic_logits'] for arm in CORE]
        top=[{i for i,score in enumerate(a) if score==max(a)} for a in scores]
        if len(top[0])!=1 or any(x!=top[0] for x in top[1:]):
            observed.append((0.,0.))
            continue
        count=0
        gap_changes=0
        wrong=[i for i in range(4) if i!=keys[ident]['gold']]
        for i,j in combinations(wrong,2):
            bf,w4,w8=(a[i]-a[j] for a in scores)
            if bf:
                count+=1
                gap_changes+=int(bf*w4<0)-int(bf*w8<0)
        observed.append((gap_changes/count,1.) if count else (0.,0.))
    return np.asarray(observed)


def audit_family(packets,rows):
    if 'V65_E1_RESULT.json' not in packets:
        return {}
    result=packets['V65_E1_RESULT.json']
    lock=packets['FORMAL_LOCK.json']
    keys=packets['custody/RELEASED_KEYS.json']
    verified,errors,means={},[],[]
    for i,(source,plan) in enumerate(lock['branches']['gemma4b'].items()):
        panel=plan['panel']
        ids=lock['predictions'][panel]['gemma4b']['BF16']
        manual=manual_family(rows,'gemma4b',panel,ids,keys[panel])
        value=manual[:,0].sum()/manual[:,1].sum()
        grouped=Counter(tuple(round(float(x),13) for x in entry) for entry in manual)
        groups=sorted(grouped)
        random=np.random.default_rng(653100+i)
        weights=random.multinomial(len(ids),[grouped[x]/len(ids) for x in groups],size=10000)
        terms=weights@np.asarray(groups)
        boot=np.divide(terms[:,0],terms[:,1],out=np.zeros(len(weights)),where=terms[:,1]>0)
        error=boot-value
        lower=value-np.quantile(error,.99375)
        expected=result['sources'][source]
        np.testing.assert_allclose((value,lower),(expected['effect'],expected['one_sided_lower_99_375']),atol=1e-12,rtol=0)
        assert int(manual[:,1].sum())==expected['n_valid']
        verified[source]={'point':float(value),'lower':float(lower),'n_effective':int(manual[:,1].sum())}
        if 'same_prompt_bridge' in result:
            qwen=manual_family(rows,'qwen8',panel,ids,keys[panel])
            both=(manual[:,1]>0)&(qwen[:,1]>0)
            gap=(manual[both,0]-qwen[both,0]).mean()
            report=result['same_prompt_bridge'][source]
            assert int(both.sum())==report['joint_stable_n']
            np.testing.assert_allclose(gap,report['paired_candidate_minus_qwen'],atol=1e-12,rtol=0)
            verified[source]['common_stable_gemma_minus_qwen']=float(gap)
        means.append(value)
        errors.append(error)
    macro=float(np.mean(means))
    lower=float(macro-np.quantile(np.mean(errors,axis=0),.99375))
    np.testing.assert_allclose((macro,lower),(result['macro_point'],result['macro_one_sided_lower_99_375']),
                               atol=1e-12,rtol=0)
    return {'sources':verified,'macro_point':macro,'macro_lower':lower,'images_resampled_per_source':10000}


def main():
    p=remote_archive()
    counts,rows,controls=audit_remote(p)
    quals={m:{a:p[f'qualification/{m}/{a}.json'] for a in arms if f'qualification/{m}/{a}.json' in p}
           for m,arms in ARMS.items()}
    for arms in quals.values():
        if arms:
            first=next(iter(arms.values()))
            assert all(a['revision']==first['revision'] and a['target_names']==first['target_names']
                       for a in arms.values())
    formal_recalc=audit_family(p,rows)
    packed={k:v for k,v in p.items() if k.endswith('/PACKED_QUALIFICATION.json')}
    for packet in packed.values():
        assert packet['status']=='PACKED_ALL_PHI_TARGET_LAYERS'
        assert len(packet['layers'])==128 and len(set(packet['calibration_ids']))==128
        assert all(x['integer_unpack_exact'] and x['finite_nonnegative_scales'] and 0<=x['zero_point_min']
                   <=x['zero_point_max']<=15 for x in packet['layers'].values())
        assert all(x['exact_zero_input_bias'] and x['kernels'] and max(x['relative_error'].values())<=.02
                   for x in packet['shapes'].values())
    history=json.loads((HERE/'V65_E3_RESULT.json').read_bytes())
    votes=json.loads((HERE/'V65_E4_RESULT.json').read_bytes())
    lookup=json.loads((HERE/'V65_LOOKUP_AUDIT.json').read_bytes())
    terminals={}
    for model,branch in (('gemma4b','E1'),('phi','E2')):
        name=f'V65_{branch}_RESULT.json'
        power=p.get(f'POWER_{model}.json')
        failed={a:{k:c['correct'] for k,c in q['blocks'].items() if c['correct']<15}
                for a,q in quals[model].items() if q['status']!='PASS'}
        absent=[a for a in ARMS[model] if a not in quals[model]]
        if name in p:
            result=p[name]
        elif failed:
            result={'status':'HOLD_QUALIFICATION','classification':'ENGINEERING','failed_controls':failed,
                    'arms_not_reached':absent,'formal_scores':0}
        elif absent:
            result={'status':'HOLD_ENGINEERING','classification':'ENGINEERING','arms_with_no_qualification':absent,
                    'formal_scores':0}
        else:
            assert power and power['status']=='HOLD_POWER',(model,power)
            result={'status':'HOLD_POWER','classification':'DEVELOPMENT','formal_scores':0,'power':power}
        write(name,result)
        terminals[branch]=result['status']
    if not counts['formal']:
        lookup['v65_new_scores_status']='NO_NEW_FORMAL_SCORES'
    write('V65_LOOKUP_AUDIT.json',lookup)
    runtime={}
    for name,shard in p.items():
        parts=PurePosixPath(name).parts
        if len(parts)!=5 or parts[:2]!=('scores','formal'):
            continue
        cell=runtime.setdefault('/'.join(parts[2:4]),{'scores':0,'shard_seconds':0.,'peak_allocated_gpu_bytes':0})
        cell['scores']+=len(shard['rows'])
        cell['shard_seconds']+=shard['seconds']
        cell['peak_allocated_gpu_bytes']=max(cell['peak_allocated_gpu_bytes'],shard['peak_gpu_allocated'])
    status={'E1.5':terminals['E1'],'E2.5':terminals['E2'],
            'E3.5':history['independent_formal_status'],'E4.5':votes['status'],
            'historical_human_S':votes['historical_S'],'historical_human_P':votes['historical_P'],
            'lookup':lookup['status'],'gpu_score_rows':dict(counts),
            'formal_runtime_by_model_arm':runtime,
            'new_released_formal_keys':sum(len(x) for x in p.get('custody/RELEASED_KEYS.json',{}).values())}
    write('V65_FINAL_STATUS.json',status)
    write('V65_QUALIFICATION.json',{'models':quals,'threshold':15,'required_per_block':16,
          'independent_saved_block_counts':controls,
          'native_packed_checks':packed})
    write('V65_INDEPENDENT_AUDIT.json',{'status':'PASS_AVAILABLE_EVIDENCE','per_stage_score_rows':dict(counts),
            'fresh_controls_independently_counted':len(controls),
            'native_packed_receipts_verified':list(packed),
            'E1_formal_independent_recalculation':formal_recalc,
            'v64_direction_reflections_replayed':history['historical_exact_reflection_sources_reproduced'],
            'oracle_direction_label_errors':sum(a['oracle_label_mismatches'] for models in history['models'].values()
                for source in models['sources'].values() for a in source['arms'].values()),
            'all_ten_vote_splits_per_image':votes['independent_replay'],
            'key_lookup_zero_errors':all(x['per_image_errors']==0 for x in lookup['total'].values())})
    with (HERE/'V65_MODEL_MATRIX.csv').open('w',encoding='utf-8-sig',newline='') as fp:
        writer=csv.writer(fp)
        writer.writerow(('model','source','arm','role','score_rows','qualification'))
        for model,arms in ARMS.items():
            for source in ROUTES[model]:
                for arm in arms:
                    qualified=quals[model].get(arm,{}).get('status','NOT_RUN')
                    for phase in ('qualification','restore_check','development','formal'):
                        count=sum(len(x) for (stage,m,a,panel),x in rows.items() if
                                  stage==phase and (model,arm)==(m,a) and panel.startswith(source+'_'))
                        writer.writerow((model,source,arm,phase,count,qualified))
        for model in MODELS:
            for source,data in history['models'][model]['sources'].items():
                for arm in CORE:
                    writer.writerow((model,source,arm,'v64_historical_reuse_E3_5',
                                     data['arms']['RTN4']['n'],'ARCHIVED'))
            for source,data in votes['sources'].items():
                for arm in CORE:
                    writer.writerow((model,source,arm,'v64_historical_reuse_E4_5',data['images'],'ARCHIVED'))
    print(status,flush=True)


if __name__=='__main__':
    main()
