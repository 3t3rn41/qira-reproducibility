"""Exact finite-population audit and frozen three-choice comparisons."""
from fractions import Fraction
from itertools import combinations
from math import comb
from pathlib import Path
import json

import numpy as np
from scipy.stats import hypergeom

SEED=2026111952
ROOT=Path("formal/rank_v52")
SOURCES=("vqa_v1","ai2d")
MODELS=("qwen","phi")
ARMS=("W4","W8")
PAIRS=((0,1),(0,2),(1,2))
ALPHA=.05/24
AUDIT_PERCENTAGES=(10,20,25)
REVISIONS={"qwen":"89644892e4d85e24eaac8bacfd4f463576704203",
           "phi":"93f923e1a7727d1c4f446756212d9d3e8fcc5d81"}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path,value,locked=False):
    path=Path(path)
    if locked and path.exists():
        assert read(path)==value,str(path)
        return
    path.parent.mkdir(parents=True,exist_ok=True)
    partial=path.with_suffix(".tmp")
    partial.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    partial.replace(path)


def rng(*parts):
    return np.random.default_rng(np.random.SeedSequence([SEED,*parts]))


def quota(n):
    return n*35//100


def budget(n,percentage):
    audited=n*percentage//100
    calls=n+quota(n)+audited
    return audited,calls,calls//2


def upper(T,a,x):
    assert 0<=x<=a<=T
    checked=x
    possible=T-a+x
    while checked<possible:
        mid=(checked+possible+1)//2
        if hypergeom.cdf(x,T,mid,a)>=ALPHA:
            checked=mid
        else:
            possible=mid-1
    return checked


def can_stop(n,calls,remaining):
    return 20*remaining<=n and 5*calls<=8*n


def test_upper():
    alpha=Fraction(1,480)
    worst=Fraction(0)
    for T in range(1,14):
        for a in range(T+1):
            total=comb(T,a)
            for x in range(a+1):
                def cdf(m):
                    return Fraction(sum(comb(m,k)*comb(T-m,a-k) for k in range(x+1)),total)
                valid=[m for m in range(x,T-a+x+1) if cdf(m)>=alpha]
                assert upper(T,a,x)==max(valid)
            for m in range(T+1):
                failure=Fraction(sum(comb(m,x)*comb(T-m,a-x) for x in range(a+1)
                                     if upper(T,a,x)<m),total)
                assert failure<=alpha
                worst=max(worst,failure)
    n=2048
    T=n-quota(n)
    thresholds=[]
    for perc in AUDIT_PERCENTAGES:
        a,calls,_=budget(n,perc)
        thresholds.append(max(x for x in range(a+1) if can_stop(n,calls,upper(T,a,x)-x)))
    assert thresholds==[6,25,38]
    return {"alpha":float(alpha),"toy_population_max":13,
            "maximum_observed_toy_tail":float(worst),"n2048_thresholds":thresholds}


def signs(values):
    return tuple((values[i]>values[j])-(values[i]<values[j]) for i,j in PAIRS)


def top(values):
    m=max(values)
    return tuple(i for i,x in enumerate(values) if x==m)


def quality(winners,h):
    return Fraction(int(h in winners),len(winners))


def events(w4,w8,h=None):
    a,b=top(w4),top(w8)
    p4,p8=signs(w4),signs(w8)
    out={"top":int(a!=b),"full":int(p4!=p8),
         "tv":float(sum(abs(quality(a,i)-quality(b,i)) for i in range(3))/2),
         "pair_changes":sum(x!=y for x,y in zip(p4,p8))}
    if h is not None:
        delta=quality(a,h)-quality(b,h)
        out|={"human_error":int(delta!=0),"human_delta":float(delta),
              "quality_W4":str(quality(a,h)),"quality_W8":str(quality(b,h))}
        assert abs(delta)<=out["tv"]+1e-12 and out["human_error"]<=out["top"]<=out["full"]
    return out


def margins(values):
    a,b,c=sorted(values,reverse=True)
    return a-b,min(a-b,b-c)


def drift_scores(visible,old_drift):
    actual=np.asarray(visible,dtype=float)
    ds=np.array([actual[i]-actual[j] for i,j in PAIRS])
    shifts=old_drift[:,[i for i,_ in PAIRS]]-old_drift[:,[j for _,j in PAIRS]]
    return int(np.any(np.sign(ds+shifts)!=np.sign(ds),axis=1).sum())
