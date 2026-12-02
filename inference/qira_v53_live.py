"""Record blind per-route visibility and stop decisions before completing study truth."""
import argparse
from collections import defaultdict
from time import time

from qira_v52_blind import records
from qira_v53_stats import (ENDPOINTS, LOOKS, MODELS, PILOT, RISK_DENOMS, ROOT, ROUTES,
                          SOURCES, boundaries, design, events, features, predict, read, rng, upper, write)


def core(source):
    doc=read(ROOT/f"{source}_formal.json")
    rows={r["sample_id"]:r for r in doc["rows"]}
    priority=doc["priority"]
    assert len(priority)==len(rows) and set(rows)==set(priority)
    return rows,priority


def active(model,source):
    return read(ROOT/"QUALIFICATION.json")["cells"][model][source]["status"]=="QUALIFIED"


def lock_source(source):
    rows,priority=core(source)
    N=len(rows)
    assert N>PILOT
    for model in MODELS:
        if not active(model,source):
            continue
        idx=(MODELS.index(model),SOURCES.index(source))
        p=rng(600,*idx).permutation(N)
        pilot=[priority[i] for i in p[:PILOT]]
        others=[priority[i] for i in p[PILOT:]]
        half=[others[i] for i in rng(601,*idx).permutation(len(others))]
        audit=[others[i] for i in rng(602,*idx).permutation(len(others))]
        write(ROOT/"order"/f"{model}_{source}.json",{"status":"SEALED_BEFORE_PILOT",
              "N":N,"P":PILOT,"seed_suffix":[600,*idx],"half_seed_suffix":[601,*idx],
              "audit_seed_suffix":[602,*idx],"pilot":pilot,"prescreen_order":half,"audit_order":audit},locked=True)


def equal_inputs(a,b):
    return (a["option_token_ids"]==b["option_token_ids"] and a["image_group_id"]==b["image_group_id"]
            and a["allowed_letter_to_semantic"]==b["allowed_letter_to_semantic"])


def score_folder(model,source):
    return ROOT/"scores"/model/source


def both(p4,p8,ids):
    output={}
    for item in ids:
        a,b=p4[item],p8[item]
        assert equal_inputs(a,b)
        output[item]=events(a["option_logits"][:3],b["option_logits"][:3])
    return output


def read_pilot(model,source):
    folder=score_folder(model,source)
    return records(folder/"pilot4"/"W4"),records(folder/"pilot8"/"W8")


def pilot_observe(model,source):
    lock=read(ROOT/"order"/f"{model}_{source}.json")
    rows,priority=core(source)
    p4,p8=read_pilot(model,source)
    pilot=lock["pilot"]
    assert set(p4)==set(p8)==set(pilot)
    ranked_priority={id_:j for j,id_ in enumerate(priority)}
    data=both(p4,p8,pilot)
    N=lock["N"]
    P=lock["P"]
    thresholds=boundaries(N,P)
    decisions={}
    for j,name in enumerate(ENDPOINTS):
        ranked=sorted(pilot,key=lambda id_:(features(p4[id_]["option_logits"][:3])[j],ranked_priority[id_]))
        x=sum(data[id_][j] for id_ in pilot)
        xt=sum(data[id_][j] for id_ in ranked[35*P//100:])
        U=upper(N,P,x)
        risk={}
        for k,den in enumerate(RISK_DENOMS):
            chosen,preds=predict(N,P,x,xt,k,thresholds)
            risk[str(den)]={"pilot_passes":U-x<=N//den,"chosen":ROUTES[chosen],
                            "projected_calls":dict(zip(ROUTES[:3],preds))}
        decisions[name]={"observed":x,"tail_observed":xt,"U":U,"upper_remaining":U-x,"routes":risk,
              "pilot_ranked_ids":ranked}
    out={"status":"PILOT_DECISIONS_FROZEN","N":N,"P":P,"calls":2*P,"pilot_paired_ids":pilot,
         "pilot_events":data,"endpoints":decisions}
    # JSON normalizes tuples to lists before equality checks on restarts.
    out["pilot_events"]={id_:list(value) for id_,value in data.items()}
    write(ROOT/"pilot"/f"{model}_{source}.json",out,locked=True)


def priority_lock(model,source):
    proof=read(ROOT/"pilot"/f"{model}_{source}.json")
    lock=read(ROOT/"order"/f"{model}_{source}.json")
    assert proof["status"]=="PILOT_DECISIONS_FROZEN"
    rows,priority=core(source)
    rank={id_:j for j,id_ in enumerate(priority)}
    w4=records(score_folder(model,source)/"screen4"/"W4")
    assert set(w4)==set(lock["prescreen_order"])
    routes={}
    for e,name in enumerate(ENDPOINTS):
        routes[name]={}
        for r,route in enumerate(ROUTES[:3]):
            m,k,T,a=design(lock["N"],lock["P"],r,0)
            paid=lock["prescreen_order"][:m]
            ranked=sorted(paid,key=lambda id_:(features(w4[id_]["option_logits"][:3])[e],rank[id_]))
            high=ranked[:k]
            skip=set(high)
            audit=[id_ for id_ in lock["audit_order"] if id_ not in skip]
            assert len(audit)==T
            routes[name][route]={"paid_w4":paid,"ranked_paid_w4":ranked,"high_w8":high,"audit":audit}
    write(ROOT/"visibility"/f"{model}_{source}.json",{"status":"RISK_AND_AUDIT_LOCKED","routes":routes},locked=True)


def w8_blind(gpu,reader,model,source,rows):
    order=read(ROOT/"order"/f"{model}_{source}.json")
    known=read(ROOT/"pilot"/f"{model}_{source}.json")
    vis=read(ROOT/"visibility"/f"{model}_{source}.json")
    assert vis["status"]=="RISK_AND_AUDIT_LOCKED"
    N,P=order["N"],order["P"]
    w4,w8=read_pilot(model,source)
    w4.update(records(score_folder(model,source)/"screen4"/"W4"))
    state={}
    for e,name in enumerate(ENDPOINTS):
        for risk,den in enumerate(RISK_DENOMS):
            for r,route in enumerate(ROUTES[:3]):
                meta=known["endpoints"][name]
                state[e,den,r]=[{"look":0,"cost":2*P,"sample":P,"observed":meta["observed"],"T":N,
                      "U":meta["U"],"upper_remaining":meta["upper_remaining"],"skip_count":N-P,
                      "conditional_upper":meta["upper_remaining"]/(N-P),
                      "stop":meta["upper_remaining"]<=N//den,"paired_visible_count":P}]
    recorded=set(w8)
    for j in range(1,LOOKS+1):
        todo={}
        both_needed=set()
        for key,path in state.items():
            if path[-1]["stop"]:
                continue
            e,den,r=key
            route=vis["routes"][ENDPOINTS[e]][ROUTES[r]]
            m,k,T,a=design(N,P,r,j)
            pick=route["audit"][:a]
            high=route["high_w8"]
            both_needed.update(pick)
            both_needed.update(high)
            todo[key]=(route,pick,high,m,k,T,a)
        if not todo:
            break
        new=[rows[id_] for id_ in order["audit_order"] if id_ in both_needed and id_ not in recorded]
        current=gpu.score_rows(reader,model,"W8",source,f"blind{j:02d}",new)
        assert recorded.isdisjoint(current)
        w8.update(current)
        recorded.update(current)
        actual=both(w4,w8,both_needed)
        for key,(route,pick,high,m,k,T,a) in todo.items():
            e,den,r=key
            prev=state[key][-1]
            count=sum(actual[id_][e] for id_ in pick)
            x=(known["endpoints"][ENDPOINTS[e]]["observed"]+count) if r==0 else count
            size,sample=(N,P+a) if r==0 else (T,a)
            u=a-len(set(pick)&set(route["paid_w4"]))
            cost=2*(P+a) if r==0 else 2*P+m+k+a+u
            U=upper(size,sample,x)
            assert cost>=prev["cost"] and cost<=2*N
            advance={"look":j,"cost":cost,"sample":sample,"observed":x,"T":size,"U":U,
                     "upper_remaining":U-x,"skip_count":size-sample,
                     "conditional_upper":(U-x)/(size-sample) if size>sample else 0.,
                     "stop":U-x<=N//den,"paired_visible_count":P+k+a,
                     "audited_ids_added":pick[(0 if prev["look"]==0 else design(N,P,r,prev["look"])[3]):],
                     "unpaid_w4_in_audit":u}
            if j==1:
                advance.update(high_priority_w8_count=k,prescreen_w4_count=m,
                               observed_high_priority_disagreements=sum(actual[id_][e] for id_ in high))
            state[key].append(advance)
        # Archive each checkpoint before further endpoints are scored.
        rows_now={f"{ENDPOINTS[e]}_{den}_{ROUTES[r]}":path[-1] for (e,den,r),path in state.items()
                  if path[-1]["look"]==j}
        write(ROOT/"blind"/model/source/f"{j:02d}.json",{"look":j,"strategies":rows_now,
              "physical_w8_added":[row["sample_id"] for row in new]},locked=True)
    selected={}
    for (e,den,r),path in state.items():
        assert path[-1]["stop"]
        endpoint=ENDPOINTS[e]
        selected[f"{endpoint}_{den}_{ROUTES[r]}"]={"path":path,"stop":path[-1]}
        if known["endpoints"][endpoint]["routes"][str(den)]["chosen"]==ROUTES[r]:
            selected[f"{endpoint}_{den}_adaptive"]={"shares_route":ROUTES[r],"stop":path[-1]}
    assert len(selected)==16
    write(ROOT/"blind"/model/f"{source}_FROZEN.json",{"status":"BLIND_STOPS_FROZEN",
             "logical":selected,"physical_W8_scored":len(w8)},locked=True)
    print("BLIND_STOPS",model,source,{k:v["stop"]["cost"] for k,v in selected.items()},flush=True)


def gpu_stage(gpu,reader,model,arm,stage,source):
    rows,priority=core(source)
    order=read(ROOT/"order"/f"{model}_{source}.json")
    folder=score_folder(model,source)
    if stage=="pilot4":
        gpu.score_rows(reader,model,arm,source,stage,[rows[id_] for id_ in order["pilot"]])
    elif stage=="pilot8":
        assert (folder/"pilot4"/"W4"/"COMPLETE.json").exists()
        gpu.score_rows(reader,model,arm,source,stage,[rows[id_] for id_ in order["pilot"]])
        pilot_observe(model,source)
    elif stage=="screen4":
        assert (ROOT/"pilot"/f"{model}_{source}.json").is_file()
        gpu.score_rows(reader,model,arm,source,stage,[row for i,row in rows.items() if i not in set(order["pilot"])])
        priority_lock(model,source)
    elif stage=="blind":
        w8_blind(gpu,reader,model,source,rows)
    else:
        marker=read(ROOT/"blind"/model/f"{source}_FROZEN.json")
        assert marker["status"]=="BLIND_STOPS_FROZEN"
        used=set(order["pilot"])
        for path in sorted(folder.glob("blind*")):
            chunk=records(path/"W8")
            assert used.isdisjoint(chunk)
            used.update(chunk)
        gpu.score_rows(reader,model,arm,source,"truth",[rows[id_] for id_ in rows if id_ not in used])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("source",choices=SOURCES)
    lock_source(p.parse_args().source)
