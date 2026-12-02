"""Vote and layout estimands, with v6.1's independent design checks."""
import argparse
from itertools import permutations
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import norm

from qira_v61_lock import CORE,LARGE,LAYOUTS,MODELS,PRIMARY,ROOT,V6,VOTES,read,save


PRIORITIES=list(permutations(range(4)))
Z=1.959964


def index(base,m,s,role,a):
    folder=base/'scores'/m/s/role/a
    out={}
    for p in sorted(folder.glob('[0-9]*.json')):
        d=read(p)
        for row in d['rows']:
            i=(row['sample_id'],row['view'])
            assert i not in out
            inv=row['letter_map']
            x=row['semantic_logits']
            assert len(set(row['tokens']))==4 and np.isfinite(x).all()
            assert all(x[inv[a]]==z for a,z in zip('ABCD',row['printed_logits']))
            out[i]=x
    assert len(out)==read(folder/'COMPLETE.json')['endpoints']
    return out


def collect(base,s,role,ids,models,views=('R',),arms=CORE):
    out=[]
    for model in models:
        cells=[]
        for arm in arms:
            q=index(base,model,s,role,arm)
            cells.append([[q[(i,v)] for v in views] for i in ids])
        out.append(cells)
    return np.asarray(out,dtype=np.float32).transpose(2,0,1,3,4)


def private(base,s,role,ids):
    keys=read(base/'private'/f'{s}_{role}_keys.json')
    return [keys[i] for i in ids]


def rankings(z,p):
    order=np.asarray(p)
    return order[np.argsort(-z[...,order],axis=-1,kind='stable')]


def vote_metrics(z,gold,votes):
    assert z.shape[2:]==(3,4) and votes.shape==(len(z),5)
    assert np.isin(votes,[-1,0,1,2,3]).all()
    unique=(z==z.max(-1,keepdims=True)).sum(-1)==1
    top=z.argmax(-1)
    stable=unique.all(-1)&(top==top[...,:1]).all(-1)
    reference=top[...,0]==gold[:,None]
    loss=np.zeros((*z.shape[:2],2,5),np.uint8)
    gain=np.zeros_like(loss)
    ploss=np.zeros_like(loss)
    pgain=np.zeros_like(loss)
    cover=np.zeros((*z.shape[:3],5),np.uint8)
    for p in PRIORITIES:
        rank=rankings(z,p)
        hits=(rank[...,:2,None]==votes[:,None,None,None,:]).any(-2)
        cover+=hits
        l=hits[...,:1,:]&~hits[...,1:,:]
        g=~hits[...,:1,:]&hits[...,1:,:]
        pure=(rank[...,:1,1]!=gold[:,None,None])&(rank[...,1:,1]!=gold[:,None,None])
        loss+=l
        gain+=g
        ploss+=l&pure[...,None]
        pgain+=g&pure[...,None]
    scale=24*5
    l=loss.sum(-1)/scale
    g=gain.sum(-1)/scale
    sl=stable[...,None]*l
    sg=stable[...,None]*g
    pl=stable[...,None]*ploss.sum(-1)/scale
    pg=stable[...,None]*pgain.sum(-1)/scale
    s=sl+sg
    pp=pl+pg
    assert np.allclose(cover.sum(-1)[...,:1]/scale-cover.sum(-1)[...,1:]/scale,l-g)
    return {'stable':stable,'reference':reference,'stable_loss':sl,'stable_gain':sg,
            'pure_loss':pl,'pure_gain':pg,'loss':l,'gain':g,'coverage':cover.sum(-1)/scale,
            'delta_s':s[...,0]-s[...,1],'delta_p':pp[...,0]-pp[...,1],
            'outside':(votes<0).mean(1),'legacy':(unique[...,0]&unique[...,1]&(top[...,0]==gold[:,None])
                &(top[...,1]==gold[:,None]))*(l-g)[...,0]}


def direct_counts(z,keys):
    # A common unique first fixes its rank, leaving six priority orders.
    S=P=0
    for row,k in zip(z,keys):
        for arms in row:
            orders=[sorted(range(4),key=lambda x:-float(a[x])) for a in arms]
            first=orders[0][0]
            if any(o[0]!=first or a[o[0]]==a[o[1]] for a,o in zip(arms,orders)):
                continue
            for p in permutations([x for x in range(4) if x!=first]):
                second=[max(p,key=lambda x:a[x]) for a in arms]
                for v in k['eval_votes']:
                    for j,sgn in ((1,1),(2,-1)):
                        flip=(v==second[0])^(v==second[j])
                        S+=sgn*flip
                        P+=sgn*flip*(k['gold'] not in (second[0],second[j]))
    return np.asarray([S,P])/6


def vote_data(base,s,role,ids,models=MODELS):
    keys=private(base,s,role,ids)
    z=collect(base,s,role,ids,models)[:,:,:,0]
    gold=np.asarray([k['gold'] for k in keys])
    votes=np.asarray([k['eval_votes'] for k in keys])
    return z,keys,vote_metrics(z,gold,votes)


def a_vectors(metrics):
    return np.column_stack([metrics[k].mean(1) for k in ('delta_s','delta_p')])


def planning(data,n,seed,branch):
    rng=np.random.Generator(np.random.PCG64(seed+n))
    means=[x.mean(0) for x in data]
    good=0
    for _ in range(40):
        sample=[]
        var=[]
        for x,m in zip(data,means):
            w=rng.multinomial(n,[1/len(x)]*len(x),size=250)
            avg=(w@x)/n
            se=np.sqrt(np.maximum(((w@(x*x))/n-avg*avg)/(n-1),0))
            sample.append(avg-.25*m)
            var.append(se*se)
        low=[x-Z*np.sqrt(v) for x,v in zip(sample,var)]
        if branch=='A':
            ok=(low[0][:,0]>.01)&(low[1][:,0]>.01)&(low[0][:,1]>0)&(low[1][:,1]>0)
            pooled=(sample[0][:,1]+sample[1][:,1]-Z*np.sqrt(var[0][:,1]+var[1][:,1]))/2
            good+=np.sum(ok&(pooled>.005))
        else:
            pooled=(sample[0][:,0]+sample[1][:,0]-Z*np.sqrt(var[0][:,0]+var[1][:,0]))/2
            good+=np.sum((low[0]>0).all(1)&(low[1]>0).all(1)&(pooled>.05))
    return int(good)/10000


def features(z):
    order=np.argsort(-z,axis=-1,kind='stable')
    sorted_z=np.take_along_axis(z,order,axis=-1)
    return order,np.argsort(order,axis=-1),np.log1p(-np.diff(sorted_z,axis=-1))


def win(d):
    return (1+np.sign(d))/2


def j_from(v):
    # v is [image, model, quant arm, layout]; contrast on common images.
    score=(v[:,:,0]-v[:,:,1])@np.array([.5,.5,-.5,-.5])
    return score[:,1]-score[:,0]


def layout_gaps(z,focus):
    a=focus[:,0,None,None,None,None]
    b=focus[:,1,None,None,None,None]
    return (np.take_along_axis(z,a,axis=-1)-np.take_along_axis(z,b,axis=-1))[...,0]


def empirical_wins(b,q,focus,fit_b,fit_q,rounded=False,resample_geometry=False):
    order,rank,query=features(b)
    li,_,lib=features(fit_b)
    if resample_geometry:
        # Match the registered resampler: promote before scaling and order by squared distance.
        query,lib=query.astype(np.float64),lib.astype(np.float64)
    width=np.maximum(np.quantile(lib,.75,axis=0)-np.quantile(lib,.25,axis=0),.25)
    metric='sqeuclidean' if resample_geometry else 'euclidean'
    ds=cdist(query/width,lib/width,metric=metric)
    nearest=np.argsort(ds,axis=1,kind='stable')[:,:32]
    e=np.take_along_axis(fit_q-fit_b,li,axis=1)
    residual=np.take_along_axis(e[nearest],rank[:,None],axis=2)
    values=b[:,None]+residual
    if rounded:
        u=values.astype(np.float32,copy=True).view(np.uint32)
        u+=np.uint32(0x7fff)+((u>>16)&1)
        values=(u&np.uint32(0xffff0000)).view(np.float32)
    a,c=focus.T
    ar=np.arange(len(b))[:,None]; k=np.arange(32)
    d=values[ar,k,a[:,None]]-values[ar,k,c[:,None]]
    loo=cdist(lib/width,lib/width,metric=metric)
    np.fill_diagonal(loo,np.inf)
    target_radius=np.take_along_axis(ds,nearest[:,-1:],axis=1)[:,0]
    reference_radius=np.partition(loo,31,axis=1)[:,31]
    if resample_geometry:
        target_radius,reference_radius=np.sqrt(target_radius),np.sqrt(reference_radius)
    support=target_radius<=np.quantile(reference_radius,.95)
    return win(d).mean(1),support


def old_b(base,source,letter_ids):
    ids=sorted(letter_ids)
    fits=sorted(i for i,v in index(base,'qwen8',source,'fit','BF16') if v=='R')
    z=collect(base,source,'power',ids,LARGE,LAYOUTS)
    dz=layout_gaps(z,np.asarray([k['direction_pair'] for k in private(base,source,'power',ids)]))
    f=collect(base,source,'fit',fits,LARGE)[:,:,:,0]
    focus=np.asarray([k['direction_pair'] for k in private(base,source,'power',ids)])
    actual=j_from(win(dz[:,:,1:]))
    sym=j_from((win(dz[:,:,1:])+win(2*dz[:,:,:1]-dz[:,:,1:]))/2)
    expected=np.zeros_like(dz[:,:,1:])
    support={}
    for m in range(2):
        for q in range(2):
            for v in range(4):
                expected[:,m,q,v],ok=empirical_wins(z[:,m,0,v],z[:,m,q+1,v],focus,f[:,m,0],f[:,m,q+1])
                support[f'{m}.{q}.{v}']=int(ok.sum())
    return np.column_stack((actual,actual-sym,actual-j_from(expected))),support


def review(base,destination):
    from qira_v61_lock import lock
    registration=lock(base)
    a_data={}
    details={}
    expected_scores={'power':((3.48,.43,3.05,.72),(5.14,.61,4.53,1.48)),
                     'fit':((3.01,.64,2.37,.98),(4.95,.68,4.27,1.09))}
    for role in ('power','fit'):
        a_data[role]=[]
        for s,expected in zip(VOTES,expected_scores[role]):
            ids=sorted(i for i,v in index(base,'qwen',s,role,'BF16') if v=='R')
            z,keys,m=vote_data(base,s,role,ids)
            x=a_vectors(m)
            direct=direct_counts(z,keys)
            np.testing.assert_allclose(direct,x.sum(0)*len(MODELS)*5,atol=1e-8)
            s4,s8=(m['stable_loss']+m['stable_gain']).mean(axis=(0,1))
            actual=np.array([s4,s8,*x.mean(0)])*100
            np.testing.assert_allclose(actual,expected,atol=.006,rtol=0)
            details[f'{s}.{role}']={'images':len(ids),'effect_pp':actual.tolist(),'direct_changed_response_counts':direct.tolist()}
            a_data[role].append(x)
    expected_b=((13.28,12.89,9.56),(11.33,8.20,5.90))
    b_data=[]
    for s,exp in zip(PRIMARY,expected_b):
        x,support=old_b(base,s,registration['source'][s]['B_seen_layouts'])
        np.testing.assert_allclose(x.mean(0)*100,exp,atol=.055,rtol=0)
        details[f'{s}.old_layouts']={'effect_pp':(x.mean(0)*100).tolist(),'support_graph_counts':support}
        b_data.append(x)
    table=[]
    for n in (256,512,768,1024):
        table.append([n,planning(a_data['power'],n,61001,'A'),planning(a_data['fit'],n,61002,'A'),planning(b_data,n,61003,'B')])
    supplied=np.asarray([[.5252,.2676,.4632],[.8706,.6363,.8303],[.9711,.8576,.9538],[.9938,.9507,.9886]])
    delta=np.abs(np.asarray(table)[:,1:]-supplied)
    assert delta.max()<.007,delta
    assert table[2][1]>=.8 and table[2][2]>=.8 and table[1][2]<.8
    save(destination,{'status':'PASS','observations':details,'planning':table,'maximum_planning_difference':float(delta.max()),
         'A_release':True,'A_n':768,'B_release':False,'legacy_exact_recount':legacy_check(base),
         'fixture':fixture(),'statistical_contract':{'two_branches_alpha':.025,'resampling_generator':'PCG64',
             'S_bounds_each':.01,'P_bounds_each':0,'P_pooled':.005,'B_pooled_J_minimum':.05}})


def legacy_check(base):
    from qira_v61_lock import roster
    expected=read(base/'POWER_INDEPENDENT_AUDIT.json')['recount']
    cells=0
    for s in PRIMARY:
        ids=sorted(roster(base,s,'power'))
        gold=np.asarray([k['gold'] for k in private(base,s,'power',ids)])
        for m in MODELS:
            z=collect(base,s,'power',ids,(m,),arms=('BF16','RTN4'))[:,0,:,0]
            a,b=np.triu_indices(4,1)
            d=z[:,0,a]-z[:,0,b]
            f=z[:,1,a]-z[:,1,b]
            ok=(gold[:,None]!=a)&(gold[:,None]!=b)&(d!=0)
            prev=expected[f'{s}.{m}']['reversals']
            assert int(ok.sum())==prev['pairs'] and int((ok&(d*f<0)).sum())==prev['reversals']
            cells+=1
    return cells


def fixture():
    z=np.array([[[[4.,3,1,0],[4,1,3,0],[4,3,1,0]]],
                [[[4.,2,2,1],[4,1,3,2],[4,2,2,1]]]],np.float32)
    truth=[{'gold':0,'eval_votes':[0,0,1,2,-1]},{'gold':0,'eval_votes':[0,1,2,2,-1]}]
    m=vote_metrics(z,np.zeros(2,int),np.asarray([x['eval_votes'] for x in truth]))
    assert np.allclose(m['delta_p'][0],.4) and np.allclose((m['stable_loss']-m['stable_gain'])[0],0)
    np.testing.assert_allclose(direct_counts(z,truth),a_vectors(m).sum(0)*5)
    z=np.ones((2,2,3,4,4)); z[:,1,1,:2,0]=2
    focus=np.array([[0,1],[0,1]])
    assert np.all(j_from(win(layout_gaps(z,focus)[:,:,1:]))==.5)
    assert np.all(j_from(win(layout_gaps(z,focus[:,::-1])[:,:,1:]))==-.5)
    return True


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('v6',type=Path)
    p.add_argument('receipt',type=Path)
    a=p.parse_args()
    review(a.v6,a.receipt)
    print(read(a.receipt)['planning'])
