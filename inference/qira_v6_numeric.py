"""Pair-level noise baselines and vote-level shortlist accounting."""
from itertools import combinations, permutations

import numpy as np
from scipy.spatial.distance import cdist


def rank_features(b):
    order = np.argsort(-b, axis=1, kind='stable')
    ranks = np.argsort(order, axis=1)
    ordered = np.take_along_axis(b, order, axis=1)
    return order, ranks, -np.diff(ordered, axis=1)


def neighbors(query, library, k=32, mode='scaled_log', distance='euclidean'):
    if mode in ('log', 'scaled_log'):
        query, library = np.log1p(query), np.log1p(library)
    if mode in ('scaled','scaled_log'):
        width = np.maximum(np.quantile(library,.75,axis=0)-np.quantile(library,.25,axis=0),.25)
        query, library = query/width, library/width
    d = cdist(query, library, metric=distance)
    ids = np.argsort(d, axis=1, kind='stable')[:, :k]
    return ids, np.take_along_axis(d, ids[:, -1:], axis=1)[:,0]


def bf16(value):
    x = np.asarray(value, dtype=np.float32).copy().view(np.uint32)
    x += np.uint32(0x7fff) + ((x >> 16) & 1)
    return (x & np.uint32(0xffff0000)).view(np.float32)


def pairs(b, q, gold):
    i,j = np.asarray(list(combinations(range(b.shape[1]),2))).T
    mask = (gold[:,None]!=i) & (gold[:,None]!=j)
    d = b[:,i] - b[:,j]
    dq = q[:,i] - q[:,j]
    ok = mask & (d!=0)
    return i,j,mask,d,dq,ok


def estimate(b,q,gold,lib_b,lib_q,mode='scaled_log',distance='euclidean',rounded=False):
    i,j,wrong,d,dq,ok = pairs(b,q,gold)
    _,ranks,gaps = rank_features(b)
    lib_order,_,lib_gaps = rank_features(lib_b)
    lib_residual = np.take_along_axis(lib_q-lib_b,lib_order,axis=1)
    loc,support = neighbors(gaps,lib_gaps,32,mode,distance)
    ranked = lib_residual[loc]
    residual = np.take_along_axis(ranked,ranks[:,None,:],axis=2)
    pseudo = b[:,None,:] + residual
    if rounded:
        pseudo = bf16(pseudo)
    empirical = np.mean(d[:,None,:]*(pseudo[:,:,i]-pseudo[:,:,j])<0,axis=1)
    actual = (d*dq<0).astype(float)
    symmetric = .5*(abs(dq-d)>abs(d))
    return {'d':d,'dq':dq,'wrong':wrong,'ok':ok,'actual':actual,'symmetric':symmetric,'empirical':empirical,
            'i':i,'j':j,'dist32':support,'neighbors':loc}


def report_pairs(table, mask=None):
    if mask is None:
        mask = table['ok']
    n = int(mask.sum())
    measures = {x:float(table[x][mask].mean()) if n else None for x in ('actual','symmetric','empirical')}
    return {'pairs':n,'groups':int(mask.any(axis=1).sum()),'reversals':int(table['actual'][mask].sum()),**measures,
            'actual_minus_empirical':measures['actual']-measures['empirical'] if n else None}


def directional(table, label=3):
    d = table['d']
    with_letter = (table['i']==label) | (table['j']==label)
    signed = np.where(table['i']==label,d,-d)
    masks = {'initially_behind':signed<0,'initially_ahead':signed>0}
    strata = {name:report_pairs(table,table['ok']&with_letter&mask) for name,mask in masks.items()}
    for name,condition in (('small',abs(d)<1),('large',abs(d)>=1)):
        strata[name] = {k:report_pairs(table,table['ok']&with_letter&condition&m) for k,m in masks.items()}
    cells = [strata[name] for name in ('small','large')]
    strata['two_strata_equal_T'] = (sum(x['initially_behind']['actual_minus_empirical']-x['initially_ahead']['actual_minus_empirical']
                                       for x in cells)/2 if all(r['pairs'] for x in cells for r in x.values()) else None)
    return strata


def crossfit(b,q,gold,seed,mode='scaled_log',distance='euclidean'):
    fold = np.array_split(np.random.default_rng(seed).permutation(len(b)),2)
    pieces = [estimate(b[this],q[this],gold[this],b[other],q[other],mode,distance)
              for this,other in (fold,fold[::-1])]
    table = {k:np.concatenate([x[k] for x in pieces]) for k in pieces[0] if k not in ('i','j')}
    table.update({k:pieces[0][k] for k in ('i','j')})
    return table


def top2_votes(b,q,gold,votes):
    assert b.shape==q.shape and b.shape[1]==4 and votes.shape==(len(b),5)
    assert np.isin(votes,[-1,0,1,2,3]).all()
    eligible=(b==b.max(axis=1,keepdims=True)).sum(axis=1)==1
    eligible&=(q==q.max(axis=1,keepdims=True)).sum(axis=1)==1
    eligible&=(b.argmax(axis=1)==gold) & (q.argmax(axis=1)==gold)
    balance=np.zeros((len(b),5,4),int)
    for priority in permutations(range(4)):
        order=np.asarray(priority)
        highest=[order[np.argsort(-z[:,order],axis=1,kind='stable')[:,:2]] for z in (b,q)]
        cb,cq=(np.any(votes[:,:,None]==win[:,None,:],axis=2) for win in highest)
        for j,x in enumerate((cb&~cq,cq&~cb,cb&cq,~cb&~cq)):
            balance[:,:,j]+=x
    assert (balance.sum(axis=2)==24).all()
    signed=balance[:,:,0]-balance[:,:,1]
    focal=eligible*signed.sum(axis=1)/(24*5)
    combined=signed.sum(axis=1)/(24*5)
    return {'focus':focal,'on_target':eligible,'total':combined,'rest':combined-focal,'vote_states_24':balance}


def self_test():
    b=np.array([[4.,3.,2.,1.],[8.,2.,2.,0.],[3.,3.,2.,0.]])
    q=np.array([[4.,1.,2.,3.],[8.,1.,3.,0.],[3.,3.,0.,2.]])
    gold=np.array([0,0,0]); votes=np.array([[1,1,3,-1,0],[1,1,2,0,-1],[0,1,-1,-1,-1]])
    out=top2_votes(b,q,gold,votes)
    assert out['on_target'].tolist()==[True,True,False]
    np.testing.assert_allclose(out['focus'],[.2,.1,0])
    np.testing.assert_allclose(out['total'],out['focus']+out['rest'])
    test=np.repeat(b[:1],32,axis=0); gt=np.zeros(32,int)
    anti=np.repeat(q[:1],32,axis=0)
    case=estimate(test,anti,gt,test,anti)
    assert (case['empirical']==case['actual']).all()
    assert np.all(case['symmetric']<=.5)
    ties=estimate(np.full_like(test,1.),anti,gt,test,anti)
    assert not ties['ok'].any()
    perm=np.array([3,0,2,1]); inverse=perm.argsort()
    rev=estimate(test[:,perm],anti[:,perm],inverse[gt],test[:,perm],anti[:,perm])
    assert report_pairs(case)==report_pairs(rev)
    return {'vote_loss_and_recovery':True,'signed_neighbors':True,'bf16_ties':True,'consistent_inverse_mapping':True}
