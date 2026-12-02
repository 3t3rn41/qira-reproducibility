"""Audit the existing joint key rule across formal and historical panels."""
from itertools import combinations
from pathlib import Path
import numpy as np

from qira_v63_roles import OLD, freeze, read
from qira_v64_stats import scoreboard
from qira_v66_roles import ROOT, V64, V65


def replay(data,gold,names):
    n,models,_,k=data.shape
    pairs=list(combinations(range(k),2))
    left,right=np.asarray(pairs).T
    out={}
    compare=list(combinations(range(models),2))
    for strict in (True,False):
        signs=np.sign(data[...,left]-data[...,right])
        change=signs[:,:,0]*signs[:,:,1]<0 if strict else signs[:,:,0]!=signs[:,:,1]
        key=np.stack([(change&((left!=j)&(right!=j))).any(-1) for j in range(k)],axis=-1).astype(int)
        queries=[]
        for i,j in compare:
            queries.append(np.ptp(key[:,j]-key[:,i],axis=1)>0)
        baseline=(np.ptp(key,axis=2)>0).any(1)
        joint=np.any(queries,axis=0)
        assert not (joint&~baseline).any()
        for row in range(n):
            old=np.empty((models,k),dtype=int)
            for j in range(k):
                valid=[(a,b) for a,b in pairs if j not in (a,b)]
                for model in range(models):
                    old[model,j]=any((x*y<0 if strict else np.sign(x)!=np.sign(y)) for a,b in valid
                                     for x,y in [data[row,model,:,a]-data[row,model,:,b]])
            np.testing.assert_array_equal(old,key[row])
            expect=np.asarray([old[b]-old[a] for a,b in compare])
            needed=(np.ptp(expect,axis=1)>0)
            assert joint[row]==needed.any()
            use=gold[row] if joint[row] else 0
            np.testing.assert_array_equal(expect[:,gold[row]],expect[:,use])
        out['strict' if strict else 'including_ties']={'full':n,'joint':int(joint.sum()),
           'individual_union':int(baseline.sum()),'saved_vs_full':int(n-joint.sum()),
           'saved_vs_individual_union':int(baseline.sum()-joint.sum()),'candidate_count':k,
           'per_pair':{f'{names[i]} / {names[j]}':{'denominator':n,'queries':int(x.sum())}
                       for (i,j),x in zip(compare,queries)},'full_key_discrepancies':0}
    return out


def historic_three():
    panel='vqa_v2_common_engineering'
    ids=[r['sample_id'] for r in read(OLD/'rosters'/f'{panel}.json')['rows']]
    keys=read(OLD/'private'/f'{panel}_keys.json')
    phi=[]
    for a in ('RTN4','RTN8'):
        path=OLD/'interface/phi'/a/f'{panel}_blind.json'
        if not path.exists():
            path=V64/'scores/qualification/phi'/a/f'{panel}_00000.json'
        obj=read(path)
        rows=obj if isinstance(obj,list) else obj['rows']
        index={r['sample_id']:r for r in rows}
        for row in index.values():
            assert row['view']=='R' and all(row['semantic_logits'][row['letter_map'][c]]==v
                                              for c,v in zip('ABCD',row['printed_logits']))
        phi.append(index)
    available=[i for i in ids if all(i in x for x in phi)]
    assert len(available)>=4
    select=[ids.index(i) for i in available]
    arrays=[np.stack([scoreboard(V65,'qualification',m,a,panel,ids)[:,0][select] for a in ('RTN4','RTN8')],axis=1)
            for m in ('qwen8','gemma4b')]
    arrays.append(np.asarray([[x[i]['semantic_logits'] for x in phi] for i in available]))
    z=np.stack(arrays,axis=1)
    return replay(z,np.array([keys[i]['gold'] for i in available]),('Qwen','Gemma','Phi'))


def new():
    result={}
    for branch in ('E1','E2'):
        path=ROOT/f'{branch}_KEY_RELEASE.json'
        if not path.exists():
            continue
        lock=read(ROOT/f'{branch}_FORMAL_LOCK.json')
        released=read(ROOT/f'{branch}_KEYS_SELECTED.json')
        result[branch]={}
        for source,cell in lock['sources'].items():
            panel=cell['panel']
            ids=cell['ids']
            gold=np.array([released[panel][i]['gold'] for i in ids])
            if branch=='E1':
                names=('gemma4b','qwen8')
                z=np.stack([np.stack([scoreboard(ROOT,'formal',m,a,panel,ids)[:,0] for a in ('RTN4','RTN8')],axis=1)
                            for m in names],axis=1)
            else:
                names=('RTN4','GPTQ4','AWQ4')
                base=scoreboard(ROOT,'formal','phi','BF16',panel,ids)[:,0]
                z=np.stack([np.stack((base,scoreboard(ROOT,'formal','phi',a,panel,ids)[:,0]),axis=1)
                            for a in names],axis=1)
            result[branch][source]=replay(z,gold,names)
    return result


if __name__=='__main__':
    report={'status':'PASS_ALL_AVAILABLE_SCORES','new_formal':new(),
            'historical_three_model_same_rows':{'source':'vqa_v2','role':'ENGINEERING',
                 'prompt_scope':'Gemma/Qwen v6.5 alternate and Phi historical direct',
                 'metrics':historic_three()},
            'additional_forward_calls_for_lookup':0,'access_units':'logical key reads in sealed-score replay'}
    freeze(ROOT/'V66_LOOKUP_AUDIT.json',report)
    print('LOOKUP',report,flush=True)
