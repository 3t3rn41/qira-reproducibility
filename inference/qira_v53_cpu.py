"""Run paired computational replays while preserving the graph as the inferential unit."""
import argparse
from collections import Counter,defaultdict
import ctypes as ct
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.stats import hypergeom

from qira_v52_blind import records
from qira_v53_stats import (ALPHA,ENDPOINTS,LOOKS,MODELS,PILOT,RISK_DENOMS,ROOT,ROUTES,SOURCES,
                           boundaries,design,events,features,read,rng,self_test,write)

OLD=Path("formal/rank_v52")
METRICS=("cost","misses","not_covered_at_stop","not_covered_visited","choice")


def ptr(array):
    return array.ctypes.data_as(ct.c_void_p)


@lru_cache(maxsize=1)
def library():
    path = Path("qira_v53_replay.so")
    if not path.is_file():
        staged = list(path.parent.glob("*_v53_replay.so"))
        if len(staged) == 1:
            path = staged[0]
    lib=ct.CDLL(str(path.resolve()))
    lib.replay_orders.argtypes=[ct.c_int]*4+[ct.c_void_p]*8+[ct.c_int]
    lib.bootstrap_cost.argtypes=[ct.c_int]*6+[ct.c_void_p]*7+[ct.c_int]
    lib.replay_orders.restype=lib.bootstrap_cost.restype=None
    return lib


def shifts(values):
    a,b=values
    return int(a>b)-int(a<b)


def arm_scores(root,model,source,old=False):
    r=root/"scores"/model/source
    if old:
        q4=records(r/"w4"/"W4")
        folders=[r/p/"W8" for p in ("blind1","blind2","blind3","truth")]
    else:
        q4=records(r/"pilot4"/"W4")
        other=records(r/"screen4"/"W4")
        assert set(q4).isdisjoint(other)
        q4.update(other)
        folders=[r/"pilot8"/"W8",*[p/"W8" for p in sorted(r.glob("blind*"))],r/"truth"/"W8"]
    q8={}
    for p in folders:
        other=records(p)
        assert set(q8).isdisjoint(other)
        q8.update(other)
    return q4,q8


def load(root,model,source,old=False):
    manifest=read(root/f"{source}_formal.json")
    key=read(root/"keys"/f"{source}_formal.json")
    q4,q8=arm_scores(root,model,source,old)
    ids=[r["sample_id"] for r in manifest["rows"]]
    ordinal={item:i for i,item in enumerate(manifest["priority"])}
    assert set(q4)==set(q8)==set(key)==set(ids)==set(ordinal)
    y=[]
    score=[]
    detail=[]
    truth_old=read(root/"truth"/f"{model}_{source}.json") if old else None
    for r in manifest["rows"]:
        id_=r["sample_id"]
        m=dict(r["views"]["R"])
        w4,w8=q4[id_],q8[id_]
        assert w4["allowed_letter_to_semantic"]==w8["allowed_letter_to_semantic"]==m
        assert w4["option_token_ids"]==w8["option_token_ids"] and w4["image_group_id"]==w8["image_group_id"]
        a,b=(w["option_logits"][:3] for w in (w4,w8))
        top,full=events(a,b)
        human=key[id_]
        hi=[m[l] for l in "ABC"].index(human["high_semantic"])
        low=[i for i in range(3) if i!=hi]
        A,B=(shifts([x[j] for j in low]) for x in (a,b))
        s_a=[i for i,x in enumerate(a) if x==max(a)]
        s_b=[i for i,x in enumerate(b) if x==max(b)]
        delta=Fraction(int(hi in s_a),len(s_a))-Fraction(int(hi in s_b),len(s_b))
        if truth_old:
            assert (top,full,int(delta!=0))==tuple(truth_old[id_][k] for k in ("top","full","human_error"))
        y.append((top,full))
        score.append(features(a))
        detail.append({"id":id_,"top":top,"full":full,"wrong_event":int(A!=B),
                       "wrong_strict":int(A*B<0),"wrong_tie":int((A!=B) and (A==0 or B==0)),
                       "wrong_margin":abs(a[low[0]]-a[low[1]]),"wrong_pair_signs":[A,B],
                       "quality_W4":str(Fraction(int(hi in s_a),len(s_a))),
                       "quality_W8":str(Fraction(int(hi in s_b),len(s_b))),
                       "human_delta":str(delta),"semantic_tops_W4":[m["ABC"[i]] for i in s_a],
                       "semantic_tops_W8":[m["ABC"[i]] for i in s_b],
                       "strata":{k:human[k] for k in ("subject","split","native_option_count","subcategory") if k in human}})
    return {"ids":ids,"detail":detail,"events":np.ascontiguousarray(np.asarray(y,dtype=np.int32).T),
            "scores":np.ascontiguousarray(np.asarray(score,dtype=np.float64).T),
            "priority":np.ascontiguousarray([ordinal[id_] for id_ in ids],dtype=np.int32)}


def orders(N,P,reps,generator):
    a=np.empty((reps,N),dtype=np.int32)
    b=np.empty((reps,N-P),dtype=np.int32)
    for i in range(reps):
        a[i]=generator.permutation(N)
        b[i]=generator.permutation(a[i,P:])
    return a,b


@lru_cache(maxsize=16)
def rare_bounds(N,P,L,alpha):
    output=np.full((3,L+1,N+1),-1,dtype=np.int32)
    cache={}
    for r in range(3):
        for j in range(L):
            if j==0:
                T,a=N,P
            else:
                _,_,T,a=design(N,P,r,j,L)
                if r==0:
                    T,a=N,P+a
            if (T,a) not in cache:
                population=np.arange(T+1,dtype=np.int32)
                q=hypergeom.ppf(alpha,T,population,a).astype(np.int32)
                t=np.where(hypergeom.cdf(q,T,population,a)<alpha,q,q-1)
                assert np.all(hypergeom.cdf(t+1,T,population,a)>=alpha)
                assert np.all(hypergeom.cdf(t,T,population,a)<alpha)
                cache[T,a]=t
            output[r,j,:T+1]=cache[T,a]
    return output


def replay(data,first,audit,confidence=True,L=LOOKS,alpha=ALPHA,threads=12):
    reps,N=first.shape
    P=N-audit.shape[1]
    cuts=boundaries(N,P,L,alpha)
    out=np.empty((reps,5,2,2,4),dtype=np.int32)
    rare=ptr(rare_bounds(N,P,L,alpha)) if confidence else None
    library().replay_orders(N,P,L,reps,ptr(cuts),rare,ptr(data["events"]),ptr(data["scores"]),
                            ptr(data["priority"]),ptr(first),ptr(audit),ptr(out),threads)
    return out


def resample(data,draws,seeds,L=LOOKS,threads=12,repeat=32):
    reps,N=draws.shape
    oldN=len(data["ids"])
    cuts=boundaries(N,PILOT,L)
    out=np.empty((reps,2,2,4),float)
    library().bootstrap_cost(oldN,N,PILOT,L,reps,repeat,ptr(cuts),ptr(data["events"]),ptr(data["scores"]),
                             ptr(data["priority"]),ptr(draws),ptr(seeds),ptr(out),threads)
    return out


def bootstrap_plan(n_old,n_new,reps,suffix):
    g=rng(suffix)
    ids=g.integers(n_old,size=(reps,n_new),dtype=np.int32)
    seeds=g.integers(0,2**63,size=reps,dtype=np.uint64)
    return ids,seeds


def wrong_counts(data,draw):
    details=data["detail"]
    N=len(draw)
    k=35*N//100
    wrong=np.array([x["wrong_event"] for x in details],dtype=bool)
    target=np.array([x["wrong_margin"] for x in details],dtype=float)
    v=wrong[draw]
    total=int(v.sum())
    ranks=data["priority"][draw]
    found=[]
    for feature in (*data["scores"],target):
        chosen=np.lexsort((np.arange(N),ranks,feature[draw]))[:k]
        found.append(int(v[chosen].sum()))
    rho=[(total-x)*N/(total*(N-k)) if total else 0. for x in found]
    return rho,found


def summarize_cell(data,out):
    N=len(data["ids"])
    cost,miss,fail,all_fail,chosen=out.transpose(1,0,2,3,4)
    section={}
    for e,label in enumerate(ENDPOINTS):
        section[label]={}
        for j,risk in enumerate(RISK_DENOMS):
            section[label][str(risk)]={}
            for r,route in enumerate(ROUTES):
                values=cost[:,e,j,r]
                metric={"mean_calls":float(values.mean()),"SE_monte_carlo":float(values.std(ddof=1)/len(values)**.5),
                        "full_fallback_probability":float((values==2*N).mean()),
                        "mean_actual_missed":float(miss[:,e,j,r].mean()),
                        "coverage_failure_at_stop_count":int(fail[:,e,j,r].sum()),
                        "coverage_failure_at_any_visited_look_count":int(all_fail[:,e,j,r].sum()),
                        "actual_business_limit_exceeded_count":int((miss[:,e,j,r]>N//risk).sum())}
                if route=="adaptive":
                    metric["route_counts"]={ROUTES[k]:int((chosen[:,e,j,r]==k).sum()) for k in range(3)}
                section[label][str(risk)][route]=metric
    return section


def quality_summary(data):
    detail=data["detail"]
    lists={"all":detail}
    for label in ("subject","split","native_option_count","subcategory"):
        parts=defaultdict(list)
        for row in detail:
            if label in row["strata"]:
                parts[str(row["strata"][label])].append(row)
        lists.update({f"{label}/{name}":rows for name,rows in parts.items()})
    return {label:{"n":len(rows),"W4":float(sum(Fraction(r["quality_W4"]) for r in rows)/len(rows)),
                   "W8":float(sum(Fraction(r["quality_W8"]) for r in rows)/len(rows)),
                   "signed_difference":float(sum(Fraction(r["human_delta"]) for r in rows)/len(rows))}
            for label,rows in lists.items()}


def receipt_cell(data):
    N=len(data["ids"])
    info=data["detail"]
    r,found=wrong_counts(data,np.arange(N))
    return {"groups":N,"top":int(data["events"][0].sum()),"full":int(data["events"][1].sum()),
            "wrong":{"count":sum(x["wrong_event"] for x in info),"strict":sum(x["wrong_strict"] for x in info),
                     "tie":sum(x["wrong_tie"] for x in info),
                     "top_stable":sum(x["wrong_event"] and not x["top"] for x in info),
                     "top_stable_total":N-int(data["events"][0].sum()),
                     "count_picked_by_top_adjacent_wrong":found,"residual_rho_top_adjacent_wrong":r},
            "human_quality":quality_summary(data)}


def development():
    completed={}
    old_result=read(OLD/"FORMAL_RESULT.json")
    assertion=old_result["results"]["qwen"]["vqa_v1"]["checkpoints"]["random"]["looks"][0]
    assert assertion["remaining_upper_count"]==64 and assertion["actual_remaining"]["top"]==66
    tail=float(hypergeom.cdf(107,2048,173,1484))
    receipt=self_test()
    expected=[(173,557,394),(147,588,454),(210,501,296),(16,393,376)]
    for c,(model,source) in enumerate((m,s) for m in MODELS for s in ("vqa_v1","ai2d")):
        data=load(OLD,model,source,True)
        cell=receipt_cell(data)
        assert (cell["top"],cell["full"],cell["wrong"]["count"])==expected[c]
        first,audit=orders(2048,PILOT,1500,rng(c))
        actual=replay(data,first,audit,False)
        shifted=np.ascontiguousarray(rng(100,c).random(size=(2,2048)))
        shuffle=replay(data|{"scores":shifted},first,audit,False)
        original=actual[:,0].mean(axis=0)
        test={}
        for N in (1024,1536,2048):
            draws,seeds=bootstrap_plan(2048,N,400,700+c)
            estimates=resample(data,draws,seeds)
            d=(estimates[:,0,:,2]-estimates[:,0,:,0])/(2*N)
            test[str(N)]={"mean_delta":d.mean(axis=0).tolist(),
                          "middle_95":np.quantile(d,[.025,.975],axis=0).T.tolist()}
        completed[f"{model}_{source}"]=cell|{"cost_matrix_mean":original.tolist(),
              "cost_matrix_shuffled_mean":shuffle[:,0].mean(axis=0).tolist(),"sized_design":test}
        print("DEVELOPMENT",model,source,original[0].round(1).tolist(),flush=True)
    out={"status":"PASS","v52_noncoverage":{"upper":64,"truth":66,"actual_lower_tail":tail},
         "small_enumeration":receipt,"historical":completed}
    write(ROOT/"CPU_ACCEPTANCE.json",out)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("development",))
    if p.parse_args().phase=="development":
        development()
