"""Freeze exact graph-based queries and simulate a per-item answer broker."""
import argparse
from collections import Counter,defaultdict
from contextlib import contextmanager
from itertools import combinations,product
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.optimize import Bounds,LinearConstraint,milp
from scipy.special import softmax
from scipy.stats import hypergeom

from qira_v52_blind import records
from qira_v52_stats import read,write
from qira_v53_cpu import arm_scores

ROOT=Path("formal/rank_v54")
QUEUES=("vqa_v1","visual4","visual3")
SEED=2026112054
MODELS=("qwen","phi")
METHODS=("random","width","uniform","w8","all")


def rng(*parts):
    return np.random.default_rng(np.random.SeedSequence([SEED,*parts]))


def change_edges(w4,w8,strict=False):
    return tuple((a,b) for a,b in combinations(range(len(w4)),2) if (
        (w4[a]-w4[b])*(w8[a]-w8[b])<0 if strict else
        (int(w4[a]>w4[b])-int(w4[a]<w4[b]))!=(int(w8[a]>w8[b])-int(w8[a]<w8[b]))))


def graph(values,strict=False):
    k=len(values[0])
    E=[change_edges(values[j],values[j+1],strict) for j in (0,2)]
    B=tuple(tuple(len(e)-sum(g in edge for edge in e) for g in range(k)) for e in E)
    Y=tuple(tuple(int(x>0) for x in v) for v in B)
    d=tuple(a-b for a,b in zip(*Y))
    return {"edges":E,"B":B,"Y":Y,"d":d}


def signature(values,possible=None,strict=False):
    x=graph(values,strict)
    G=tuple(range(len(values[0]))) if possible is None else tuple(possible)
    q,p=x["Y"]
    u=len({q[g] for g in G})>1 or len({p[g] for g in G})>1
    ds=[x["d"][g] for g in G]
    joint=min(ds)!=max(ds)
    assert (u and not joint)==(len({q[g] for g in G})>1 and all(q[g]==p[g] for g in G))
    return x|{"G":G,"union":int(u),"joint":int(joint),"lo":min(ds),"hi":max(ds),
              "extra_saved":int(u)-int(joint)}


def score_data(root,queue,version=54):
    if version==3:
        m=read(root/f"{queue}_confirm.json")
        ids=[a["sample_id"] for a in m["rows"]]
        scores=[]
        for model in MODELS:
            for arm in ("W4","W8"):
                result={}
                for path in (root/"scores"/f"{queue}_confirm"/model/arm).glob("[0-9]*.json"):
                    for row in read(path)["records"]:
                        result[row["sample_id"]]=row["views"]["canonical"]
                assert set(result)==set(ids)
                scores.append(result)
        for row in m["rows"]:
            mapping=[i for _,i in row["views"]["canonical"]]
            assert all(a[row["sample_id"]]["letter_to_semantic"]==mapping for a in scores)
        return m,[[a[i]["option_logits"][:4] for a in scores] for i in ids]
    m=read(root/f"{queue}_formal.json")
    ids=[a["sample_id"] for a in m["rows"]]
    scored=[]
    for model in MODELS:
        if version==54 and queue=="visual4":
            scored.extend(records(root/"scores"/model/queue/"full"/arm) for arm in ("W4","W8"))
        else:
            scored.extend(arm_scores(root,model,queue,old=version==52))
    for a in scored:
        assert set(a)==set(ids)
    for row in m["rows"]:
        i=row["sample_id"]
        assert all(a[i]["allowed_letter_to_semantic"]==dict(row["views"]["R"]) and
                   a[i]["image_group_id"]==row["image_group_id"] for a in scored)
        assert all(a[i]["option_token_ids"]==scored[0][i]["option_token_ids"] for a in scored)
    k=len(m["rows"][0]["options"])
    return m,[[a[i]["option_logits"][:k] for a in scored] for i in ids]


def trusted_grades(root,queue,m,version=54):
    if version==3:
        k=read(root/"intake"/f"{queue}_confirm_keys.json")
        view="canonical"
    else:
        k=read(root/"keys"/f"{queue}_formal.json")
        view="R"
    result=[]
    for row in m["rows"]:
        x=k[row["sample_id"]]
        semantic=x if isinstance(x,int) else x["high_semantic"]
        result.append([g for _,g in row["views"][view]].index(semantic))
    return result


def stats(gs,grades):
    y=tuple(sum(x["Y"][model][g] for x,g in zip(gs,grades)) for model in (0,1))
    delta=[x["d"][g] for x,g in zip(gs,grades)]
    assert sum(delta)==y[0]-y[1]
    return {"n":len(gs),"resorted_Qwen_Phi":y,"sum_delta":sum(delta),"delta_counts":dict(Counter(delta)),
            "C_union":sum(x["union"] for x in gs),"C_joint":sum(x["joint"] for x in gs),
            "extra_saved_keys":sum(x["extra_saved"] for x in gs),
            "C_any_full_order_change":sum(bool(x["edges"][0] or x["edges"][1]) for x in gs)}


def decision(lo,hi,H):
    if lo>H:
        return "QWEN"
    if hi< -H:
        return "PHI"
    if lo>= -H and hi<=H:
        return "WITHIN_TWO_POINTS"
    return None


def ranking_weights(values,method):
    if method=="all":
        z=values
    elif method=="w8":
        z=[values[1],values[3]]
    else:
        return np.full(len(values[0]),1./len(values[0]))
    return softmax(np.asarray(z),axis=1).mean(axis=0)


def decision_route(gs,raw,priority,method,reveal,trace=False,weighted=None):
    lo=np.asarray([x["lo"] for x in gs],int)
    hi=np.asarray([x["hi"] for x in gs],int)
    D=hi-lo
    needed=np.flatnonzero(D)
    H=len(lo)//50
    L,U=int(lo.sum()),int(hi.sum())
    scale=1
    if method=="uniform":
        scale=len(gs[0]["d"])
        weighted=np.asarray([sum(x["d"]) for x in gs],int)
    elif weighted is None:
        weighted=np.asarray([float(ranking_weights(v,method)@x["d"]) for v,x in zip(raw,gs)])
    predicted=weighted.sum().item()
    rank=np.asarray(priority,int)
    if method in ("random","width"):
        order=needed[np.lexsort((rank[needed],-D[needed] if method=="width" else np.zeros(len(needed))))].tolist()
        sorted_keys=[order,order]
    else:
        sorted_keys=[needed[np.lexsort((rank[needed],-D[needed],-uncertainty[needed]))].tolist()
                     for uncertainty in (weighted-scale*lo,scale*hi-weighted)]
    history=[]
    visited=set()
    cursor=[0,0]
    while not (stop:=decision(L,U,H)):
        side=int(predicted< -scale*H or (-scale*H<=predicted<=scale*H and U-H> -H-L))
        choices=sorted_keys[side]
        while choices[cursor[side]] in visited:
            cursor[side]+=1
        item=choices[cursor[side]]
        g=reveal(item)
        val=gs[item]["d"][g]
        L+=val-lo[item]
        U-=hi[item]-val
        predicted+=scale*val-weighted[item]
        visited.add(item)
        if trace:
            history.append({"position":item,"g":g,"delta":val,"lo":int(L),"hi":int(U),
                            "prediction":float(predicted/scale),"side":side})
    return {"keys":len(visited),"lo":int(L),"hi":int(U),"decision":stop,"H":H,"trace":history}


def minimum_certificate(gs,grades):
    H=len(gs)//50
    d=np.asarray([x["d"][s] for x,s in zip(gs,grades)])
    L=sum(x["lo"] for x in gs)
    U=sum(x["hi"] for x in gs)
    gain=np.asarray([[v-x["lo"],x["hi"]-v] for v,x in zip(d,gs)],int)
    case=decision(int(d.sum()),int(d.sum()),H)
    if case in ("QWEN","PHI"):
        j=int(case=="PHI")
        threshold=(H+1-L) if j==0 else (U+H+1)
        if threshold<=0:
            return {"keys":0,"case":case,"positions":[]}
        indices=np.argsort(-gain[:,j],kind="stable")
        count=int(np.searchsorted(np.cumsum(gain[indices,j]),threshold))+1
        assert sum(gain[indices[:count],j])>=threshold
        return {"keys":count,"case":case,"positions":indices[:count].tolist()}
    goal=np.array([max(0,-H-L),max(0,U-H)])
    if not goal.any():
        return {"keys":0,"case":case,"positions":[]}
    categories=defaultdict(list)
    for j,item in enumerate(gain):
        key=tuple(map(int,item))
        if key!=(0,0):
            categories[key].append(j)
    A=np.asarray(list(categories),int).T
    capacities=np.asarray(list(map(len,categories.values())))
    v=milp(np.ones(len(capacities)),integrality=np.ones(len(capacities)),
           bounds=Bounds(0,capacities),constraints=LinearConstraint(A,goal,np.inf))
    assert v.success and v.mip_gap<=1e-12
    x=np.rint(v.x).astype(int)
    assert np.all(A@x>=goal) and np.all(x<=capacities) and abs(x.sum()-v.fun)<1e-6
    picked=[i for n,inds in zip(x,categories.values()) for i in inds[:n]]
    return {"keys":len(picked),"case":case,"positions":picked,"integer_group_counts":x.tolist(),
            "threshold_reduction_needed":goal.tolist()}


def lower(T,n,k):
    # Single-sided 97.5% lower confidence bound for the fixed candidate population.
    if k==0:
        return 0
    lo,hi=k,T-n+k
    while lo<hi:
        mid=(lo+hi)//2
        if hypergeom.sf(k-1,T,mid,n)>=.025:
            hi=mid
        else:
            lo=mid+1
    return lo


def design_power(T,n,p):
    boundary=next((k for k in range((3*n+99)//100,n+1) if 50*lower(T,n,k)>T),n+1)
    M=int(round(T*p))
    return {"population":T,"sample":n,"assumed_saved":M,"boundary_saved":boundary,
            "power":float(hypergeom.sf(boundary-1,T,M,n)) if boundary<=n else 0.}


def private_serve(queue):
    m=read(ROOT/f"{queue}_formal.json")
    available=trusted_grades(ROOT,queue,m)
    for line in sys.stdin:
        item=int(line)
        assert 0<=item<len(available)
        print(available[item],flush=True)


@contextmanager
def broker(queue):
    used={}
    process=subprocess.Popen([sys.executable,"-B",__file__,"serve",queue],stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE,text=True,bufsize=1)
    def get(i):
        if i not in used:
            process.stdin.write(f"{i}\n")
            process.stdin.flush()
            used[i]=int(process.stdout.readline())
        return used[i]
    try:
        yield get,used
    finally:
        process.stdin.close()
        assert process.wait(timeout=10)==0
        process.stdout.close()


def blind(queue):
    qualified=read(ROOT/"QUALIFICATION.json")["cells"]
    if any(qualified[m][queue]["status"]!="QUALIFIED" for m in MODELS):
        write(ROOT/"blind_keys"/f"{queue}_LOCK.json",{"status":"HOLD_INTERFACE"},locked=True)
        return
    if queue=="visual3":
        assert read(ROOT/"blind_keys"/"visual4_LOCK.json")["status"]=="BLIND_KEYS_FROZEN"
    manifest,raw=score_data(ROOT,queue)
    gs=[signature(x) for x in raw]
    data={}
    for mode in ("joint","union","any"):
        with broker(queue) as (query,used):
            result=[]
            for i,x in enumerate(gs):
                need={"joint":x["joint"],"union":x["union"],"any":any(x["edges"])}[mode]
                if need:
                    g=query(i)
                    result.append(x["d"][g])
                else:
                    assert x["lo"]==x["hi"]
                    result.append(x["lo"])
            data[mode]={"result":result,"keys":len(used),"visible_answers":{str(k):v for k,v in used.items()}}
    assert data["joint"]["result"]==data["union"]["result"]==data["any"]["result"]
    order={id_:i for i,id_ in enumerate(manifest["priority"])}
    base=[order[row["sample_id"]] for row in manifest["rows"]]
    routes={}
    for mode in METHODS:
        prio=base if mode!="random" else rng(501,QUEUES.index(queue)).permutation(len(raw))
        with broker(queue) as (query,used):
            r=decision_route(gs,raw,prio,mode,query,trace=True)
            assert r["keys"]==len(used)
            routes[mode]=r
    assert len({r["decision"] for r in routes.values()})==1
    receipt={"status":"BLIND_KEYS_FROZEN","queue":queue,"n":len(raw),"exact":data,"decisions":routes,
             "public_G":"all displayed letters","broker_charges":"unique positions per strategy"}
    write(ROOT/"blind_keys"/f"{queue}_LOCK.json",receipt,locked=True)
    print("BLIND_KEYS",queue,len(raw),{m:r["keys"] for m,r in data.items()},
          {m:r["keys"] for m,r in routes.items()},routes["all"]["decision"],flush=True)


def self_test():
    sizes={}
    for k,expected in ((3,13),(4,75)):
        weak=[x for x in product(range(k),repeat=k) if set(x)==set(range(max(x)+1))]
        assert len(weak)==expected
        sets=set()
        for a,b in product(weak,repeat=2):
            got=graph([a,b,a,b])
            direct=[]
            for g in range(k):
                live=[i for i in range(k) if i!=g]
                direct.append(sum(np.sign(a[i]-a[j])!=np.sign(b[i]-b[j]) for i,j in combinations(live,2)))
            assert got["B"][0]==tuple(direct)
            sets.add(tuple(map(bool,direct)))
        for q,p in product(sets,repeat=2):
            delta=tuple(int(x)-int(y) for x,y in zip(q,p))
            union=len(set(q))>1 or len(set(p))>1
            equal_saving=q==p and len(set(q))>1
            assert (union and len(set(delta))==1)==equal_saving
        sizes[str(k)]={"weak_orders":expected,"pairs":expected**2,"vectors":len(sets)}
    examples=([0,1,2,3],[1,0,3,2])
    assert graph([*examples,*examples])["Y"][0]==(1,1,1,1)
    assert graph([[0,1,2],[2,1,0]]*2)["Y"][0]==(1,1,1)
    assert graph([[0,1,2],[0,1,2]]*2)["Y"][0]==(0,0,0)
    assert graph([[0,1,2],[1,0,2]]*2)["Y"][0]==(0,0,1)
    assert graph([[0,0,2],[1,0,2]]*2)["Y"][0]==(0,0,1)
    assert minimum_certificate([{"lo":-1,"hi":1,"d":[0]}]*3,[0,0,0])["keys"]==3
    assert decision(-2,2,2)=="WITHIN_TWO_POINTS" and decision(2,3,2) is None
    return sizes


def historical():
    weak=self_test()
    table={}
    roster=((52,"vqa_v1",394,296,887,808),(52,"ai2d",454,376,855,760),
            (53,"vqa_v1",401,285,888,802),(53,"scienceqa",198,199,407,365),
            (3,"aokvqa",295,206,375,353),(3,"visual7w",292,158,356,334))
    for j,(v,s,q,p,u,c) in enumerate(roster):
        r=Path(f"formal/rank_v{v}")
        m,values=score_data(r,s,v)
        grades=trusted_grades(r,s,m,v)
        G=[signature(x) for x in values]
        rows=stats(G,grades)
        assert tuple(rows["resorted_Qwen_Phi"])==(q,p) and rows["C_union"]==u and rows["C_joint"]==c
        minimum=minimum_certificate(G,grades)
        g=rng(v,j)
        reruns=[g.permutation(len(G)) for _ in range(400)]
        way={}
        for method in METHODS:
            expected=np.asarray([float(ranking_weights(vv,method)@x["d"]) for x,vv in zip(G,values)])
            tests=[decision_route(G,values,R,method,grades.__getitem__,weighted=expected)["keys"] for R in reruns]
            way[method]=float(np.mean(tests))
        table[f"v{v}_{s}"]=rows|{"oracle_minimum":minimum["keys"],"decision_replay_means":way}
        print("HISTORICAL",v,s,rows,minimum["keys"],way,flush=True)
    write(ROOT/"CPU_ACCEPTANCE.json",{"status":"PASS","enumeration":weak,"history":table},locked=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("job",choices=("serve","blind","history"))
    p.add_argument("queue",nargs="?",choices=QUEUES)
    a=p.parse_args()
    if a.job=="history":
        historical()
    elif a.job=="blind":
        blind(a.queue)
    else:
        private_serve(a.queue)
