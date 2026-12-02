"""Image-group pilot power and the corresponding locked v6 formal tests."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np

from qira_v6_assets import ROOT,read,save
from qira_v6_numeric import estimate,pairs,rank_features,report_pairs,top2_votes


MODELS=('qwen','phi','smol','qwen8','intern8')
LARGE=MODELS[-2:]
CORE=('BF16','RTN4','RTN8')
EXT=('GPTQ4','GPTQ3','AWQ4','NF4')
PRIMARY=('visual4','vqa_v2')
VOTES=('vqa_v2','vizwiz')
HYPOTHESES=('H1','H2','H3','H4')
LAYOUTS=('D_last','D_inner','K_last','K_inner')
SOURCE=(*PRIMARY,'vizwiz')
SIZES=(1024,1536,2048)


def formal_scope(claims):
    cells={m:{} for m in MODELS}
    def add(models,arms,sources):
        for m in models:
            for arm in arms:
                cells[m].setdefault(arm,set()).update(sources)
    if 'H1' in claims:
        add(MODELS,CORE,PRIMARY)
    if 'H2' in claims:
        add(MODELS,CORE,PRIMARY)
        add(LARGE,EXT,PRIMARY)
    if 'H3' in claims:
        add(LARGE,CORE,PRIMARY)
    if 'H4' in claims:
        add(MODELS,('BF16','RTN4'),VOTES)
        add(LARGE,EXT,('vizwiz',))
    return {m:{a:[s for s in SOURCE if s in src] for a,src in arms.items()} for m,arms in cells.items()}


def load_model(src,model,role,arm):
    q=ROOT/'qualification'/f'{model}_{arm}.json'
    if not q.exists() or read(q)['status']!='PASS':
        return None
    if role=='formal':
        scope=read(ROOT/'FORMAL_DESIGN.json')['scope']
        if src not in scope[model].get(arm,()):
            return None
    folder=ROOT/'scores'/model/src/role/arm
    if not (folder/'COMPLETE.json').is_file():
        raise FileNotFoundError(folder/'COMPLETE.json')
    expected=read(folder/'COMPLETE.json')
    assert read(q)['path']==expected['path']
    rows={}
    for path in sorted(folder.glob('[0-9]*.json')):
        record=read(path)
        assert (record['path'],record['revision'])==(expected['path'],expected['revision'])
        for row in record['rows']:
            key=row['sample_id'],row['view']
            assert key not in rows
            assert np.isfinite(row['semantic_logits']).all()
            assert set(row['letter_map'].values())==set(range(4))
            for j,a in enumerate('ABCD'):
                assert row['semantic_logits'][row['letter_map'][a]]==row['printed_logits'][j]
            rows[key]=row['semantic_logits']
    assert expected['endpoints']==len(rows)
    return rows


def extract(records,ids,views=('R',)):
    if records is None:
        return None
    return np.array([[records.get((key,view),[np.nan]*4) for view in views] for key in ids],dtype=np.float32)


def quantile_minimum(library):
    features=np.log1p(rank_features(library)[2])
    scale=np.maximum(np.quantile(features,.75,axis=0)-np.quantile(features,.25,axis=0),.25)
    d=np.square((features[:,None]-features[None,:])/scale).sum(2)
    np.fill_diagonal(d,np.inf)
    return float(np.quantile(np.sqrt(np.partition(d,31,axis=1)[:,31]),.95))


def ratio(n,d):
    return np.divide(n,d,out=np.full_like(n,np.nan,dtype=float),where=d>0)


class Noise:
    def __init__(self,b,q,gold,fit_b,fit_q):
        assert len(fit_b)==256
        t=estimate(b,q,gold,fit_b,fit_q)
        self.table=t
        self.gold=gold
        self.rounded=estimate(b,q,gold,fit_b,fit_q,rounded=True)['empirical']
        self.reference_top=(b.argmax(1)==gold)&((b==b.max(1,keepdims=True)).sum(1)==1)
        self.pairs=t['ok'].sum(1)
        self.obs=(t['ok']*t['actual']).sum(1)
        self.sym=(t['ok']*t['symmetric']).sum(1)
        self.threshold=quantile_minimum(fit_b)
        self.support=float(np.mean(t['dist32']<=self.threshold))
        fit_order,_,fit_gaps=rank_features(fit_b)
        _,ranks,gaps=rank_features(b)
        self.fit=np.log1p(fit_gaps)
        self.fit_legacy_bin_mass=None
        self.distance=np.square(np.log1p(gaps)[:,None,:]-self.fit[None,:,:])
        residual=np.take_along_axis(fit_q-fit_b,fit_order,axis=1)[:,ranks].transpose(1,0,2)
        i,j=t['i'],t['j']
        rebuilt=b[:,None,:]+residual
        turns=t['d'][:,None,:]*(rebuilt[:,:,i]-rebuilt[:,:,j]) < 0
        self.emp=np.sum(turns*t['ok'][:,None,:],axis=2,dtype=np.int8)
        letter=(i==3)|(j==3)
        signed=np.where(i==3,t['d'],-t['d'])
        self.masks=np.array([t['ok']&letter&gap&sign for gap in (abs(t['d'])<1,abs(t['d'])>=1)
                             for sign in (signed<0,signed>0)]).transpose(1,2,0)
        self.denom=self.masks.sum(1)
        self.d_obs=(self.masks*t['actual'][:,:,None]).sum(1)
        self.d_emp=np.einsum('ifp,ipj->ifj',turns.astype(np.int8),self.masks.astype(np.int8))

    def refit(self, weights, selected, direction):
        fit_full=np.repeat(np.arange(len(weights)),weights)
        f=self.fit[fit_full]
        iqr=np.maximum(np.quantile(f,.75,axis=0)-np.quantile(f,.25,axis=0),.25)
        active=np.flatnonzero(weights)
        assert len(active)>=32
        dist=self.distance[selected][:,active] @ (1/iqr**2).astype(np.float32)
        near=np.argpartition(dist,31,axis=1)[:,:32]
        cut=np.take_along_axis(dist,near,axis=1).max(1)
        tied=dist==cut[:,None]
        selected_distance=np.take_along_axis(dist,near,axis=1)
        for row in np.flatnonzero(tied.sum(1) > (selected_distance==cut[:,None]).sum(1)):
            ordered=np.lexsort((active,dist[row]))
            near[row]=ordered[:32]
        ids=active[near]
        w=weights[ids]
        divisor=w.sum(1)
        point=(self.emp[selected[:,None],ids]*w).sum(1)/divisor
        direction_point=None
        if direction:
            a=self.d_emp[selected[:,None],ids]
            direction_point=(a*w[:,:,None]).sum(1)/divisor[:,None]
        return point,direction_point

    def aggregate(self,gcounts,weights,direction=False):
        rows=np.flatnonzero(gcounts)
        count=gcounts[rows]
        denom=count@self.pairs[rows]
        points,direction_point=self.refit(weights,rows,direction)
        expected=count@points
        observed=count@self.obs[rows]
        sym=count@self.sym[rows]
        if not direction:
            return (float((observed-sym)/denom),float((observed-expected)/denom)) if denom else (np.nan,np.nan)
        stats=ratio(count@(self.d_obs[rows]-direction_point),count@self.denom[rows])
        t=float((stats[0]-stats[1]+stats[2]-stats[3])/2)
        return ((observed-sym)/denom,(observed-expected)/denom,t)

    def direction_groups(self,gcounts,simulated=False):
        counts=gcounts if simulated else (gcounts>0).astype(int)
        return counts@(self.denom>0)

    def details(self):
        t=self.table; d=np.abs(t['d'])
        edges=((0,.25),(.25,.5),(.5,1),(1,2),(2,np.inf))
        is_d=(t['i']==3)|(t['j']==3)
        abc=self.gold<3
        rounded={**t,'empirical':self.rounded}
        return {'all':report_pairs(t),'BF16_ties':int((t['wrong']&(d==0)).sum()),
            'quantized_ties':int((t['ok']&(t['dq']==0)).sum()),'fit_LOO_distance_q95':self.threshold,
            'distance32':t['dist32'].tolist(),'coverage':self.support,
            'bins':[report_pairs(t,t['ok']&(d>=a)&(d<b)) for a,b in edges],
            'margin_at_least_one':report_pairs(t,t['ok']&(d>=1)),
            'BF16_rounded_empirical':report_pairs(rounded),
            'reference_unique_first':report_pairs(t,t['ok']&self.reference_top[:,None]),
            'other_reference_rank':report_pairs(t,t['ok']&~self.reference_top[:,None]),
            'images_with_at_least_one_reversal':int((t['ok']&t['actual'].astype(bool)).any(1).sum()),
            'comparison_set_gold_in_ABC':{'ABC':report_pairs(t,t['ok']&abc[:,None]&~is_d),
               'ABCD':report_pairs(t,t['ok']&abc[:,None]),'D_pairs':report_pairs(t,t['ok']&abc[:,None]&is_d)},
            'D_four_cells_groups':self.direction_groups(np.ones(len(d),int)).tolist()}


def actual(b,q,gold):
    _,_,_,d,dq,mask=pairs(b,q,gold)
    return ((d*dq<0)&mask).sum(1),mask.sum(1)


def layouts(b4,b8,focus):
    signed=[np.take_along_axis(z,focus[:,None,:],axis=2) for z in (b4,b8)]
    wins=[.5+.5*np.sign(z[:,:,0]-z[:,:,1]) for z in signed]
    delta=wins[0]-wins[1]
    letter=delta@np.array([.5,.5,-.5,-.5])
    row=delta@np.array([.5,-.5,.5,-.5])
    interaction=delta@np.array([1,-1,-1,1])
    return np.column_stack((letter,row,letter-row,interaction))


class Panel:
    def __init__(self,src,phase,n=None,models=MODELS):
        data=read(ROOT/'rosters'/f'{src}_{phase}.json')['rows']
        self.ids=[r['sample_id'] for r in data[:n]]
        self.n=len(self.ids)
        self.src=src
        selectors=read(ROOT/'rosters'/f'{src}_subsets.json')
        keys=read(ROOT/'private'/f'{src}_{phase}_keys.json')
        gold=np.array([keys[k]['gold'] for k in self.ids])
        votes=np.asarray([keys[k]['eval_votes'] for k in self.ids]) if src in VOTES else None
        self.layout_idx=np.array([i for i,k in enumerate(self.ids) if k in selectors.get(
            'power_layouts' if phase=='power' else 'formal_layouts',[])],dtype=int)
        fids=[x['sample_id'] for x in read(ROOT/'rosters'/f'{src}_fit.json')['rows']]
        fit_keys=read(ROOT/'private'/f'{src}_fit_keys.json')
        fit_gold=np.array([fit_keys[i]['gold'] for i in fids])
        self.noise={}
        self.core={}
        self.extension={}
        self.downstream={}
        self.downstream_formats={}
        self.w3_w4={}
        self.layout={}
        self.layout_noise={}
        self.details={}
        for model in models:
            arms=CORE+EXT if model in LARGE else CORE
            data={arm:load_model(src,model,phase,arm) for arm in arms}
            z={arm:(extra[:,0,:] if (extra:=extract(score,self.ids)) is not None else None)
               for arm,score in data.items()}
            b,q,w8=(z[a] for a in CORE)
            if b is None:
                continue
            assert np.isfinite(b).all()
            valid={a:actual(b,v,gold) for a,v in z.items() if a!='BF16' and v is not None}
            layout_scores=None
            if q is not None and w8 is not None:
                p4,den=valid['RTN4']
                p8,_=valid['RTN8']
                self.core[model]=p4-p8,den
                if src in PRIMARY and len(self.layout_idx) and model in LARGE:
                    sel=self.layout_idx
                    ids=[self.ids[i] for i in sel]
                    z4=extract(data['RTN4'],ids,LAYOUTS)
                    z8=extract(data['RTN8'],ids,LAYOUTS)
                    if np.isfinite(z4).all() and np.isfinite(z8).all():
                        focal=np.asarray([keys[k]['direction_pair'] for k in ids])
                        self.layout[model]=layouts(z4,z8,focal)
                        layout_scores=(extract(data['BF16'],ids,LAYOUTS),z4,focal,sel)
            if q is not None and src in PRIMARY:
                fit_b=extract(load_model(src,model,'fit','BF16'),fids)[:,0]
                fit_q=extract(load_model(src,model,'fit','RTN4'),fids)[:,0]
                self.noise[model]=Noise(b,q,gold,fit_b,fit_q)
                self.details[model]=self.noise[model].details()
                if layout_scores is not None:
                    b_layout,q_layout,focal,sel=layout_scores
                    assert np.isfinite(b_layout).all()
                    out={}
                    for j,view in enumerate(LAYOUTS):
                        t=estimate(b_layout[:,j],q_layout[:,j],gold[sel],fit_b,fit_q)
                        d=focal[:,0 if view.startswith('D_') else 1,None]
                        is_d=(t['i']==d)|(t['j']==d)
                        margin=np.where(t['i']==d,t['d'],-t['d'])
                        a=focal.min(1)[:,None]; c=focal.max(1)[:,None]
                        focus=(t['i']==a)&(t['j']==c)
                        out[view]={'focus_pair':report_pairs(t,t['ok']&focus),
                            'D_initially_behind':report_pairs(t,t['ok']&is_d&(margin<0)),
                            'D_initially_ahead':report_pairs(t,t['ok']&is_d&(margin>0))}
                    self.layout_noise[model]=out
                _,_,_,fit_d,_,fit_ok=pairs(fit_b,fit_q,fit_gold)
                edges=np.array([0,.25,.5,1,2,np.inf])
                fit_margin=np.abs(fit_d[fit_ok])
                hist=np.histogram(fit_margin,bins=edges)[0]
                self.noise[model].fit_legacy_bin_mass=hist/hist.sum()
                if w8 is not None:
                    _,_,_,d4,d8,ok=pairs(b,w8,gold)
                    b4=self.noise[model].table['dq']
                    enough=ok&(np.minimum.reduce([abs(d4),abs(d8),abs(b4)])>=.25)
                    correct=lambda v: (v.argmax(1)==gold)&((v==v.max(1,keepdims=True)).sum(1)==1)
                    enough&=(correct(b)&correct(q)&correct(w8))[:,None]
                    self.details[model]['old_joint_gold_unique_margin']=report_pairs(self.noise[model].table,enough)
            if q is not None and src in VOTES:
                self.downstream[model]=top2_votes(b,q,gold,votes)
            if src=='vizwiz' and model in LARGE:
                for a in EXT:
                    if z[a] is not None:
                        mask=np.isfinite(z[a]).all(1)
                        self.downstream_formats[f'{model}.{a}']=top2_votes(b[mask],z[a][mask],gold[mask],votes[mask])
            if valid.keys()>={'GPTQ3','GPTQ4'}:
                same=np.isfinite(z['GPTQ3']).all(1)&np.isfinite(z['GPTQ4']).all(1)
                assert np.array_equal(np.isfinite(z['GPTQ3']).all(1),same)
                assert np.array_equal(np.isfinite(z['GPTQ4']).all(1),same)
                p3,den=valid['GPTQ3']; p4,_=valid['GPTQ4']
                self.w3_w4[model]=p3-p4,den,same
            if w8 is not None and model in LARGE:
                for a in EXT:
                    if z[a] is None:
                        continue
                    valid_rows=np.isfinite(z[a]).all(1)
                    p,den=valid[a]; p8,_=valid['RTN8']
                    self.extension[(model,a)]=p-p8,den,valid_rows

    def values(self,g,ext,l,h):
        measures={}
        for m,noise in self.noise.items():
            values=noise.aggregate(g,h,m in LARGE)
            for i,name in enumerate(('sym','emp')):
                measures[f'H1.{m}.{name}']=values[i]
            if len(values)==3:
                measures['H3.direction' if m=='qwen8' else 'H3.intern8.direction']=values[2]
        if len(self.noise)==5:
            for name in ('sym','emp'):
                measures[f'H1.{name}']=np.mean([measures[f'H1.{m}.{name}'] for m in MODELS])
        for m,(a,d) in self.core.items():
            measures[f'H2.{m}']=float(ratio(np.asarray(g@a),np.asarray(g@d)))
        for a in EXT:
            values=[]
            for m in LARGE:
                if (m,a) not in self.extension:
                    continue
                p,d,mask=self.extension[m,a]
                count=ext*mask
                values.append(float(ratio(np.asarray(count@p),np.asarray(count@d))))
            if len(values)==2:
                measures[f'H2.{a}']=np.mean(values)
        for m,arr in self.layout.items():
            valid=l.sum()
            for name,value in zip(('letter','row','gap','interaction'),l@arr/valid if valid else [np.nan]*4):
                measures[f'H3.{m}.{name}']=value
        if len(self.downstream)==5:
            measures['H4.loss']=float(np.mean([g@x['focus']/sum(g) for x in self.downstream.values()]))
        for model,(numerator,denominator,avail) in self.w3_w4.items():
            select=ext*avail
            measures[f'GPTQ3_minus_GPTQ4.{model}']=float(ratio(np.asarray(select@numerator),np.asarray(select@denominator)))
        return measures

    def draw(self,size,trials,seed,formal):
        rng=np.random.default_rng(seed)
        baseline=np.ones(self.n,int)
        mask=np.ones(self.n,bool)
        if formal and self.extension:
            mask=next(iter(self.extension.values()))[2]
            assert all(np.array_equal(z[2],mask) for z in self.extension.values())
        initial=self.values(baseline,baseline*mask,np.ones(len(self.layout_idx),int),np.ones(256,int))
        fields=sorted(initial)
        groups=np.zeros((trials,4),dtype=np.uint16)
        out=np.zeros((trials,len(fields)))
        for i in range(trials):
            if not formal and self.layout:
                crossed=rng.integers(len(self.layout_idx),size=256)
                picks=np.concatenate((self.layout_idx[crossed],rng.integers(self.n,size=size-256)))
                rng.shuffle(picks)
                l=np.bincount(crossed,minlength=len(self.layout_idx))
            else:
                picks=rng.integers(self.n,size=size)
                l=np.empty(0,dtype=np.int64)
            g=np.bincount(picks,minlength=self.n)
            if formal:
                e=g*mask
                l=g[self.layout_idx]
            else:
                e=np.bincount(picks[:size//2],minlength=self.n)
            h=np.bincount(rng.integers(256,size=256),minlength=256)
            draw=self.values(g,e,l,h)
            out[i]=[draw[k] for k in fields]
            if 'qwen8' in self.noise:
                groups[i]=self.noise['qwen8'].direction_groups(g,simulated=not formal)
        return initial,dict(zip(fields,out.T)),groups

    def summary(self):
        def vote(d):
            states=d['vote_states_24']
            focus=states[d['on_target']].sum(axis=(0,1))/24
            total=states.sum(axis=(0,1))/24
            n=len(states)
            assert np.isclose(d['focus'].mean(),(focus[0]-focus[1])/(n*5))
            return {'images':n,'stable_reference_top1_images':int(d['on_target'].sum()),'focus_net_loss':float(d['focus'].mean()),
                     'total_net_loss':float(d['total'].mean()),'remainder_net_loss':float(d['rest'].mean()),
                     'focus_vote_states':focus.tolist(),'overall_vote_states':total.tolist()}
        common_weights=None
        if len(self.noise)==5:
            common_weights=np.mean([q.fit_legacy_bin_mass for q in self.noise.values()],axis=0)
            for m,d in self.details.items():
                if all(b['pairs'] for b in d['bins']):
                    d['common_margin_bin_rates']={k:float(common_weights@np.asarray([b[k] for b in d['bins']]))
                                                 for k in ('actual','symmetric','empirical')}
        return {'n':self.n,'registered_layout_n':len(self.layout_idx),
                'scored_layout_n':len(self.layout_idx) if self.layout else 0,'pair_panels':self.details,
                'layout_contrasts':{m:dict(zip(('letter','row','gap','interaction'),arr.mean(0).tolist()))
                                    for m,arr in self.layout.items()},
                'layout_empirical_baselines':self.layout_noise,
                'equal_model_fitting_margin_weights':None if common_weights is None else common_weights.tolist(),
                'votes':{m:vote(d) for m,d in self.downstream.items()},
                'vizwiz_format_sensitivity':{m:vote(d) for m,d in self.downstream_formats.items()}}


def power_evidence(panels, n, trials):
    draws={}
    def one(job):
        i,p=job
        return p.src,p.draw(n,trials,2026112061+2*i,False)
    with ThreadPoolExecutor(max_workers=3) as pool:
        draws=dict(pool.map(one,enumerate(panels)))
    outputs={}
    for shrink in (0.,.25):
        pass_={}
        for source,(center,sim,groups) in draws.items():
            for k,x in sim.items():
                finite=x[np.isfinite(x)]
                if not len(finite) or not np.isfinite(center[k]):
                    continue
                noise=x-np.mean(finite)
                shifted=noise+center[k]*(1-shrink)
                cutoff=np.quantile(finite-np.mean(finite),.9875)
                cutoff_pc=np.quantile(finite-np.mean(finite),.99375)
                pass_[source,k]=(shifted,cutoff,cutoff_pc,groups)
        results=power_gates(panels,pass_,trials)
        outputs[str(shrink)]={k:float(np.mean(v)) for k,v in results.items()}
        outputs[str(shrink)]['source_components']={f'{s}.{k}':float(np.mean(vals[0]>vals[1]))
            for (s,k),vals in pass_.items()}
    observed={src:{k:float(v) if np.isfinite(v) else None for k,v in d[0].items()} for src,d in draws.items()}
    return {'n':n,'trials':trials,'power':outputs,'pilot_effects':observed}


def power_gates(panels,passed,trials):
    fail=np.zeros(trials,bool)
    def two(sources,k,minimum,pc=False,strict=False):
        checks=[]
        for s in sources:
            if (s,k) not in passed:
                return fail
            z,c,p,_=passed[s,k]
            checks.append((z>minimum if strict else z>=minimum)&(z>(p if pc else c)))
        return np.logical_and.reduce(checks)
    h1=two(PRIMARY,'H1.sym',.01)&two(PRIMARY,'H1.emp',.01)
    if any(len(p.core)!=5 or len(p.noise)!=5 or any(x.support<.9 for x in p.noise.values())
           for p in panels if p.src in PRIMARY):
        h1=fail
    by_model=np.stack([two(PRIMARY,f'H2.{m}',.02,True) for m in MODELS])
    by_formula=np.stack([two(PRIMARY,f'H2.{a}',.02,True,True) for a in ('GPTQ4','AWQ4','NF4')])
    h2=(by_model.sum(0)>=4)&(by_formula.sum(0)>=2)&by_model[-2:].any(0)
    mechanism=('H3.qwen8.letter','H3.qwen8.gap','H3.direction')
    h3=np.ones(trials,bool)
    for k,minimum in zip(mechanism,(.05,.03,.05)):
        if any((s,k) not in passed for s in PRIMARY):
            h3=fail
            break
        a,b=(passed[s,k] for s in PRIMARY)
        pooled=(a[0]+b[0])/2
        # Equal-source contrast. The joint centered distribution preserves both source variances.
        cutoff=np.nanquantile(pooled-np.nanmean(pooled),.9875)
        h3=h3&(a[0]>0)&(b[0]>0)&(pooled>=minimum)&(pooled>cutoff)
        if k==mechanism[-1]:
            h3 &= (a[3]>=20).all(1)&(b[3]>=20).all(1)
            if any(p.noise['qwen8'].support<.9 for p in panels if p.src in PRIMARY):
                h3=fail
    h4=two(VOTES,'H4.loss',.005)
    if any(len(p.core)!=5 for p in panels if p.src in VOTES):
        h4=fail
    return dict(zip(HYPOTHESES,(h1,h2,h3,h4)))


def gate_formal(panels, draws, approved):
    pvalues={}
    rows={}
    def evidence(point,difference,label):
        v=np.asarray(difference,float)
        finite=v[np.isfinite(v)]
        if not len(finite) or not np.isfinite(point):
            return 1.
        pv=(1+np.sum(finite-point>=point))/(len(finite)+1)
        q=np.quantile(finite-point,[.00625,.0125,.9875,.99375])
        rows[label]={'observed':float(point),'p':float(pv),'simultaneous_lower':float(point-q[2]),
                     'simultaneous_two_sided':[float(point-q[3]),float(point-q[0])],
                     'finite_replicates':len(finite)}
        return float(pv)
    def per_source(sources,key,threshold,strict=False):
        values=[]
        for s in sources:
            original,draws_for_s,_=draws[s]
            if key not in original:
                return 1.
            x=original[key]
            p=evidence(x,draws_for_s[key],f'{s}.{key}')
            values.append(p if (x>threshold if strict else x>=threshold) else 1.)
        return max(values)
    if 'H1' in approved:
        supported=all(len(p.noise)==5 and all(x.support>=.9 for x in p.noise.values()) for p in panels if p.src in PRIMARY)
        pvalues['H1']=max(per_source(PRIMARY,'H1.sym',.01),per_source(PRIMARY,'H1.emp',.01)) if supported else 1.
    if 'H2' in approved:
        m=sorted(per_source(PRIMARY,f'H2.{x}',.02) for x in MODELS)
        f=sorted(per_source(PRIMARY,f'H2.{x}',.02,True) for x in ('GPTQ4','AWQ4','NF4'))
        pvalues['H2']=min(1.,max(2*m[3],2*f[1]))
    extra_mechanism=None
    if 'H3' in approved:
        checks=[]
        ds=('H3.qwen8.letter','H3.qwen8.gap','H3.direction')
        for k,g in zip(ds,(.05,.03,.05)):
            if any(k not in draws[s][0] for s in PRIMARY):
                checks.append(1.)
                continue
            a,b=(draws[s][0][k] for s in PRIMARY)
            boot=(draws[PRIMARY[0]][1][k]+draws[PRIMARY[1]][1][k])/2
            point=(a+b)/2
            p=evidence(point,boot,k)
            checks.append(p if point>=g and a>0 and b>0 else 1.)
        for p in panels:
            if p.src in PRIMARY:
                a=p.noise['qwen8']
                if a.support<.9 or (a.direction_groups(np.ones(p.n,int))<20).any():
                    checks.append(1.)
        pvalues['H3']=max(checks)
        also=('H3.intern8.letter','H3.intern8.gap','H3.intern8.direction')
        if all(k in draws[s][0] for k in also for s in PRIMARY):
            s1,s2=PRIMARY
            intern=[]
            for k,g in zip(also,(.05,.03,.05)):
                x,y=draws[s1][0][k],draws[s2][0][k]
                bs=(draws[s1][1][k]+draws[s2][1][k])/2
                point=(x+y)/2
                p=evidence(point,bs,k)
                intern.append(p if point>=g and x>0 and y>0 else 1.)
            support=all(p.noise['intern8'].support>=.9 and
                    (p.noise['intern8'].direction_groups(np.ones(p.n,int))>=20).all()
                    for p in panels if p.src in PRIMARY)
            extra_mechanism={'p':max(intern) if support else 1.,
                             'meets_independent_bonferroni_gate':bool(support and max(intern)<=.0125)}
    if 'H4' in approved:
        pvalues['H4']=per_source(VOTES,'H4.loss',.005)
    for src,(initial,sim,_) in draws.items():
        for key,v in initial.items():
            if key.startswith('GPTQ3_minus_GPTQ4.'):
                evidence(v,sim[key],f'{src}.{key}')
    pvalues={q:pvalues.get(q,1.) for q in HYPOTHESES}
    order=sorted(pvalues,key=pvalues.get)
    adjusted={}
    previous=0.
    for j,q in enumerate(order):
        previous=max(previous,min(1.,pvalues[q]*(4-j)))
        adjusted[q]=previous
    empirical_equivalent=('H1' in approved and all(
        (r:=rows.get(f'{s}.H1.emp')) and r['simultaneous_two_sided'][0]>-.01 and r['simultaneous_two_sided'][1]<.01
        for s in PRIMARY))
    return {'status':'FORMAL_COMPLETE','unadjusted':pvalues,'holm_adjusted':adjusted,
            'empirical_H1_within_one_point':empirical_equivalent,
            'H3_InternVL_secondary':extra_mechanism,
            'passed':[q for q in HYPOTHESES if adjusted[q]<=.05],'component_tests':rows,
            'panels':{p.src:p.summary() for p in panels}}


def main():
    arg=argparse.ArgumentParser()
    arg.add_argument('phase',choices=('power','formal'))
    phase=arg.parse_args().phase
    if phase=='power':
        limit=read(ROOT/'INPUT_LOCK.json')['available_common_N']
        panels=[Panel(s,'power') for s in SOURCE]
        assert all(p.n==128 for p in panels)
        budgets=[]
        approved={}
        for n in SIZES:
            if n<=limit:
                report=power_evidence(panels,n,5000)
                budgets.append(report)
                for q in HYPOTHESES:
                    if report['power']['0.25'][q]>=.80:
                        approved.setdefault(q,n)
                save(ROOT/'power'/f'N_{n}.json',report)
                print('POWER',n,report['power'],flush=True)
        configurations={p.src:{'complete_common_groups':[m for m in MODELS if m in p.core],
                            'missing_common_groups':[m for m in MODELS if m not in p.core],
                            'two_8B_comparison_formulas':[a for a in EXT if all((m,a) in p.extension for m in LARGE)],
                            'crossed_layout_models':list(p.layout)} for p in panels}
        save(ROOT/'POWER_EVIDENCE.json',{'simulations':budgets,'configuration_coverage':configurations,
                                        'panels':{p.src:p.summary() for p in panels}})
        save(ROOT/'FORMAL_DESIGN.json',{'status':'FORMAL_RELEASED' if approved else 'HOLD_FORMAL_POWER',
            'min_n_by_claim':approved,'approved_claims':list(approved),'common_n':max(approved.values(),default=None),
            'scope':formal_scope(approved),'configuration_coverage':configurations,
            'all_four_in_holm':True,'frozen_inputs':True})
    else:
        design=read(ROOT/'FORMAL_DESIGN.json')
        assert design['status']=='FORMAL_RELEASED'
        n=design['common_n']
        approved=design['approved_claims']
        released_sources={s for entries in design['scope'].values() for cell in entries.values() for s in cell}
        assert released_sources
        panels=[Panel(s,'formal',n) for s in SOURCE if s in released_sources]
        assert all(p.n==n for p in panels)
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures={p.src:pool.submit(p.draw,n,9999,2026112061+15+2*i,True) for i,p in enumerate(panels)}
            draws={s:f.result() for s,f in futures.items()}
        report=gate_formal(panels,draws,approved)
        save(ROOT/'FORMAL_RESULTS.json',report)
        print('FORMAL',report['passed'],report['holm_adjusted'],flush=True)


if __name__=='__main__':
    main()
