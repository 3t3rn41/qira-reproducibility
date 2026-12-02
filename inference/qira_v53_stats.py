"""Exact stop rules shared by live blind computation and CPU replay."""
from functools import lru_cache
from math import ceil, comb
from pathlib import Path

import numpy as np
from scipy.stats import hypergeom

from qira_v52_stats import read,write

ROOT=Path("formal/rank_v53")
SOURCES=("vqa_v1","scienceqa")
MODELS=("qwen","phi")
ARMS=("W4","W8")
ENDPOINTS=("top","full")
ROUTES=("random","half","all","adaptive")
RISK_DENOMS=(20,100)
SEED=2026111953
PILOT=192
LOOKS=32
ALPHA=1/40960


def rng(*parts):
    return np.random.default_rng(np.random.SeedSequence([SEED,*parts]))


def design(N,P,route,j,looks=LOOKS):
    n=N-P
    m=(0,n//2,n)[route]
    k=35*m//100
    T=n-k
    a=j*T//looks
    return m,k,T,a


def upper(T,a,x,alpha=ALPHA):
    assert 0<=x<=a<=T
    lo,hi=x,T-a+x
    while lo<hi:
        m=(lo+hi+1)//2
        if hypergeom.cdf(x,T,m,a)>=alpha:
            lo=m
        else:
            hi=m-1
    return lo


def crossing_threshold(T,a,bound,alpha=ALPHA):
    if T-a<=bound:
        return a
    lo,hi=-1,a+1
    while hi-lo>1:
        x=(lo+hi)//2
        if hypergeom.sf(bound,T,x+bound+1,T-a)<alpha:
            lo=x
        else:
            hi=x
    return lo


@lru_cache(maxsize=32)
def boundaries(N,P=PILOT,looks=LOOKS,alpha=ALPHA):
    limits=np.empty((3,2,looks+1),dtype=np.int32)
    for r in range(3):
        for e,den in enumerate(RISK_DENOMS):
            limits[r,e,0]=crossing_threshold(N,P,N//den,alpha)
            for j in range(1,looks+1):
                _,_,T,a=design(N,P,r,j,looks)
                u,v=(N,P+a) if r==0 else (T,a)
                limits[r,e,j]=crossing_threshold(u,v,N//den,alpha)
    return limits


def events(a,b):
    best_a={i for i,x in enumerate(a) if x==max(a)}
    best_b={i for i,x in enumerate(b) if x==max(b)}
    full=any(((a[i]>a[j])-(a[i]<a[j]))!=((b[i]>b[j])-(b[i]<b[j]))
             for i,j in ((0,1),(0,2),(1,2)))
    assert best_a==best_b or full
    return int(best_a!=best_b),int(full)


def features(values):
    a,b,c=sorted(values,reverse=True)
    return a-b,min(a-b,b-c)


def predict(N,P,x,xt,e,limits,looks=LOOKS):
    n=N-P
    p=(x+.5)/(P+1)
    pt=(xt+.5)/(P-(35*P//100)+1)
    results=[]
    for r in range(3):
        if x<=limits[r,e,0]:
            results.append(2*P)
            continue
        for j in range(1,looks+1):
            m,k,T,a=design(N,P,r,j,looks)
            M=(n-m)*p+(m-k)*pt
            observed=ceil(a*M/T)+(x if r==0 else 0)
            if observed<=limits[r,e,j] or j==looks:
                results.append(2*(P+a) if r==0 else 2*P+m+k+a+a*(n-m)/T)
                break
    return min(range(3),key=lambda r:(round(results[r],9),r)),results


def exact_boundary(T,a,x,M):
    total=comb(T,a)
    lo=max(0,a-(T-M))
    hi=min(M,a,x)
    cdf=sum(comb(M,i)*comb(T-M,a-i) for i in range(lo,hi+1))
    return 40960*cdf>=total


def self_test():
    for T in range(1,13):
        for a in range(T+1):
            for x in range(a+1):
                U=upper(T,a,x)
                assert exact_boundary(T,a,x,U)
                assert U==T-a+x or not exact_boundary(T,a,x,U+1)
                for limit in range(T-a+1):
                    assert (x<=crossing_threshold(T,a,limit))==(U-x<=limit)
    assert events([2.,2.,1.],[2.,1.,0.])==(1,1)
    assert events([4.,2.,1.],[4.,1.,2.])==(0,1)
    assert events([4.,2.,1.],[8.,4.,2.])==(0,0)
    limits=boundaries(2048)
    assert np.all(limits[:,:,32]>=0)
    assert predict(2048,192,0,0,0,limits)[0]==0
    return {"enumeration_max_population":12,"alpha":ALPHA,"endpoint_tie_cases":"PASS",
            "pilot_zero_allocation":"PASS"}
