"""Gate v6.7 formal scores and audit paired estimands after the key release."""
import argparse
from itertools import combinations
import numpy as np

import qira_v64_stats as base
import qira_v66_stats as previous
from qira_v63_roles import OLD,freeze,read
from qira_v66_lookup import replay
from qira_v67_roles import CORE,E2,METHODS,ROOT,V65,V66

MODELS={'e1':'gemma4b','e2':'gemma4b','e4':'qwen8'}
ARMS={'e1':CORE,'e2':METHODS,'e4':CORE}
SOURCES={'e1':('vizwiz',),'e2':E2,'e4':('vizwiz',)}
GRID=(256,384,512)
PAIRS=tuple(combinations(range(4),2))


def qpath(branch,model,arm,source):
    return ROOT/'qualification'/branch/model/arm/f'{source}.json'


def audit(branch):
    model=MODELS[branch]
    out={}
    for source in SOURCES[branch]:
        per={}
        for arm in ARMS[branch]:
            packet=qpath(branch,model,arm,source)
            if packet.is_file():
                q=read(packet)
                n=q['natural']
                per[arm]={'status':q['status'],'control_hits':[x['correct'] for x in q['control_blocks'].values()],
                          'natural_n':n.get('n',0),'natural_exact':n.get('exact_count'),
                          'repeat_images':n.get('repeat_images'),'revision':q['revision']}
            else:
                native=ROOT/'native'/model/arm/'PACKED_QUALIFICATION.json'
                per[arm]={'status':'NOT_RUN','packed_available':native.is_file()}
        out[source]=per
    return out


def powers(branch):
    qualification=audit(branch)
    if branch=='e4':
        passed=all(a['status']=='PASS' for group in qualification.values() for a in group.values())
        freeze(ROOT/'V67_E4_RESULT.json',{'status':'ENGINEERING' if passed else 'HOLD_QUALIFICATION',
             'bridge_gate':'PASS' if passed else 'HOLD_QUALIFICATION','qualification':qualification,
             'absolute_tolerance':0.,'repeats':2,'historical_failure_preserved':True})
        return
    result=ROOT/f'V67_{branch.upper()}_RESULT.json'
    roles=read(ROOT/'V67_ROLE_LOCK.json')['branches'][branch]
    caps={source:roles[source]['formal']['n'] for source in SOURCES[branch]}
    if not all(a['status']=='PASS' for group in qualification.values() for a in group.values()):
        freeze(result,{'status':'HOLD_QUALIFICATION','qualification':qualification,
                      'available_samples':caps,'formal_scores':0})
        return
    vectors=[]
    model=MODELS[branch]
    preview={}
    for source in SOURCES[branch]:
        if branch=='e1':
            old='e1_vizwiz_pilot'
            ids=[x['sample_id'] for x in read(V66/'rosters'/f'{old}.json')['rows']]
            key=read(OLD/'private/vizwiz_common_pilot_keys.json')
            z=aligned(V66,'pilot',model,old,ids,CORE)
            ref=np.array([key[i]['gold'] for i in ids])
        else:
            spec=roles[source]['pilot']
            p=spec['panel']
            ids=[x['sample_id'] for x in read(ROOT/'rosters'/f'{p}.json')['rows']]
            key=read(OLD/'private'/f"{spec['old_private_key_panel']}_keys.json")
            z=aligned(ROOT,'pilot',model,p,ids,METHODS)
            ref=np.array([key[i]['gold'] for i in ids])
        value,desc=previous.vectors(z,ref,branch)
        vectors.append(value)
        preview[source]=desc
    estimates=previous.simulations(vectors,GRID,branch)
    for n,summary in estimates.items():
        summary['available']=all(x>=n for x in caps.values())
    chosen=next((n for n,v in estimates.items() if v['available'] and v['power']>=.8),None)
    power={'chosen_n':chosen,'available_samples':caps,'power_by_n':estimates,'pilot':preview,'effect_shrinkage':.25,
           'power_minimum':.8,'target_keys_opened':0}
    freeze(ROOT/f'{branch.upper()}_POWER.json',power)
    print('POWER',branch,{n:x['power'] for n,x in estimates.items()},chosen,flush=True)
    if chosen is None:
        freeze(result,{'status':'HOLD_POWER','formal_scores':0,'power':power})
        return
    elected={}
    for source in SOURCES[branch]:
        spec=roles[source]['formal']
        ids=spec['ids'][:chosen]
        origin=read(ROOT/'media'/f"{spec['panel']}.json")
        splits={x:sum(origin[i]['split']==x for i in ids) for x in sorted({origin[i]['split'] for i in ids})}
        elected[source]=spec|{'ids':ids,'n':chosen,'split_counts':splits}
    freeze(ROOT/f'{branch.upper()}_FORMAL_LOCK.json',{'sources':elected,'model':model,'arms':ARMS[branch],
                          'formal_keys_open_at_freeze':0,'secondary_bridge_registered':branch=='e1'})


def aligned(root,phase,model,panel,ids,arms):
    return np.stack([base.scoreboard(root,phase,model,arm,panel,ids)[:,0] for arm in arms],axis=1)


def key_vault(panel,spec):
    root=read(OLD/'private'/f"{spec['underlying_key_panel']}_keys.json")
    if panel.startswith('e2_textvqa'):
        root.update(read(V65/'custody/textvqa_extension_unreleased.json'))
        ext=ROOT/'private'/f'{panel}.json'
        if ext.exists():
            root.update(read(ext))
    return root


def request_masks(z):
    cube=[]
    for a in (1,3,4) if z.shape[1]==5 else (1,2):
        values=[]
        for g in range(4):
            wrong=[(i,j) for i,j in PAIRS if g not in (i,j)]
            values.append(np.any(np.stack([(z[:,0,i]-z[:,0,j])*(z[:,a,i]-z[:,a,j])<0
                                           for i,j in wrong],axis=1),axis=1))
        cube.append(np.asarray(values,dtype=int).T)
    keys=np.stack(cube,axis=1)
    contrasts=list(combinations(range(keys.shape[1]),2))
    expressions=np.stack([keys[:,i]-keys[:,j] for i,j in contrasts],axis=1)
    ask=(np.ptp(expressions,axis=2)>0).any(axis=1)
    strong=(np.ptp(keys,axis=2)>0).any(axis=1)
    assert not (ask&~strong).any()
    return expressions,ask,strong


def conclude(branch):
    locked=read(ROOT/f'{branch.upper()}_FORMAL_LOCK.json')
    z={}
    pre={}
    for src,cell in locked['sources'].items():
        ids,panel=cell['ids'],cell['panel']
        values=aligned(ROOT,'formal',locked['model'],panel,ids,locked['arms'])
        z[src]=values
        diff,request,baseline=request_masks(values)
        pre[panel]={'ask':[i for i,x in zip(ids,request) if x],
                    'strong_union':[i for i,x in zip(ids,baseline) if x],
                    'full_denominator':len(ids)}
    freeze(ROOT/f'{branch.upper()}_LOOKUP_PLAN.json',pre)
    scoped={}
    final_keys={}
    for src,cell in locked['sources'].items():
        panel=cell['panel']
        keys=key_vault(panel,cell)
        scoped[panel]={i:keys[i]['gold'] for i in pre[panel]['ask']}
    freeze(ROOT/f'{branch.upper()}_LOOKUP_SERVICE.json',scoped)
    for cell in locked['sources'].values():
        panel=cell['panel']
        key=key_vault(panel,cell)
        final_keys[panel]={i:key[i] for i in cell['ids']}
    freeze(ROOT/f'{branch.upper()}_KEYS_SELECTED.json',final_keys)
    freeze(ROOT/f'{branch.upper()}_KEY_RELEASE.json',{'n':sum(len(x) for x in final_keys.values()),
          'required_scores_validated':sum(x.shape[0]*x.shape[1] for x in z.values())})
    results,vectors,lookup={},[],{}
    for src,cell in locked['sources'].items():
        ids,panel=cell['ids'],cell['panel']
        zz=z[src]
        gold=np.array([final_keys[panel][i]['gold'] for i in ids])
        v,desc=previous.vectors(zz,gold,branch)
        checked=previous.independently(zz,gold)
        usable=np.isfinite(checked).all(1)
        assert np.array_equal(usable,v[:,-1]>0)
        compare=checked[:,[0]]-checked[:,[1]] if branch=='e1' else checked[:,(0,2,3)]@base.CONTRAST.T
        np.testing.assert_allclose(compare[usable],v[usable,:-1],atol=1e-15,rtol=0)
        results[src]={'n':len(v),'effective':int(usable.sum()),'details':desc,'split_counts':cell['split_counts']}
        vectors.append(v)
        diff,ask,strong=request_masks(zz)
        for i,sid in enumerate(ids):
            chosen=scoped[panel].get(sid,0)
            np.testing.assert_array_equal(diff[i,:,chosen],diff[i,:,gold[i]])
        selected=(1,3,4) if branch=='e2' else (1,2)
        # The historic replay is independent of the reference-returning service.
        recon=np.stack([zz[:,(0,a)] for a in selected],axis=1)
        ledger=replay(recon,gold,tuple(locked['arms'][a] for a in selected))['strict']
        assert int(ask.sum())==ledger['joint']
        lookup[src]=ledger|{'actual_scoped_service_reads':len(scoped[panel]),
                            'later_full_reference_reads_for_independent_audit':len(final_keys[panel]),
                            'requested_ids_frozen_before_service':True}
    if branch=='e1':
        rows=vectors[0]
        point=base.moments(rows,len(rows))[0][0]
        boot=base.moments(rows,len(rows),671701)[0][:,0]
        lower=float(point-np.quantile(boot-point,.9875))
        passed=point>=.02 and lower>.02 and results['vizwiz']['effective']>=64
        out={'status':'FORMAL_PASS' if passed else 'FORMAL_FAIL','strict_reversal_W4_minus_W8':float(point),
             'lower_98_75':lower,'practical_margin':.02,'required_effective':64}
    else:
        center,se,cutoff=base.sim_interval(vectors,[len(x) for x in vectors],672010)
        assert cutoff is not None
        a,b=center-cutoff*se,center+cutoff*se
        decision=['PRACTICAL_DIFFERENCE' if lo>.01 or hi<-.01 else
             'PRACTICALLY_EQUIVALENT' if lo>-.01 and hi<.01 else 'INCONCLUSIVE' for lo,hi in zip(a,b)]
        out={'status':'FORMAL_PASS' if min(x['effective'] for x in results.values())>=64 and
             'PRACTICAL_DIFFERENCE' in decision else 'INCONCLUSIVE',
             'pairs':['RTN4-GPTQ4','RTN4-AWQ4','GPTQ4-AWQ4'],'points':center.tolist(),
             'simultaneous_intervals':np.column_stack((a,b)).tolist(),'decisions':decision}
    freeze(ROOT/f'V67_{branch.upper()}_RESULT.json',out|{'results_by_source':results,'formal_scores':
           sum(x.shape[0]*x.shape[1] for x in z.values()),'independent_per_image_check':'PASS','lookup':lookup})
    print('FORMAL',branch,out,flush=True)


def bridge():
    e4=read(ROOT/'V67_E4_RESULT.json')
    e1=read(ROOT/'V67_E1_RESULT.json')
    assert e4['bridge_gate']=='PASS' and e1['status'] in ('FORMAL_PASS','FORMAL_FAIL')
    s=read(ROOT/'E1_FORMAL_LOCK.json')['sources']['vizwiz']
    p,ids=s['panel'],s['ids']
    targets=read(ROOT/'E1_KEYS_SELECTED.json')[p]
    gold=np.array([targets[i]['gold'] for i in ids])
    vectors={}
    descriptive={}
    for m in ('gemma4b','qwen8'):
        z=aligned(ROOT,'formal',m,p,ids,CORE)
        v,d=previous.vectors(z,gold,'e1')
        vectors[m]=v
        active=v[:,1]>0
        descriptive[m]={'n_effective':int(active.sum()),'W4_minus_W8':float(v[active,0].mean()),
                        'stability_and_ranks':d}
    mask=(vectors['gemma4b'][:,1]>0)&(vectors['qwen8'][:,1]>0)
    diff=vectors['gemma4b'][mask,0]-vectors['qwen8'][mask,0]
    paired=base.draws(diff[:,None],len(diff),674900)[:,0]
    freeze(ROOT/'E1_OPTIONAL_BRIDGE.json',{'status':'EXPLORATORY','paired_effect':float(diff.mean()),
         'n_joint':len(diff),'paired_descriptive_95':np.quantile(paired,[.025,.975]).tolist(),
         'model_specific_descriptive':descriptive,
         'preselected_model_and_design_prior_to_primary_keys':True,
         'additional_scores':3*len(ids)})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=('plan','conclude','bridge'))
    p.add_argument('branch',choices=('e1','e2','e4'),nargs='?')
    a=p.parse_args()
    if a.action=='bridge': bridge()
    else: {'plan':powers,'conclude':conclude}[a.action](a.branch)
