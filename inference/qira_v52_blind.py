"""Seal label-free orderings, then expose only each strategy's own sampled endpoints."""
import argparse
from pathlib import Path

import numpy as np

from qira_v52_stats import (ALPHA, ARMS, AUDIT_PERCENTAGES, MODELS, REVISIONS, ROOT, SEED, SOURCES,
                          budget, can_stop, drift_scores, events, margins, quota, read, rng, top, upper, write)


def records(folder):
    output={}
    complete=read(folder/"COMPLETE.json")
    assert complete["revision"]==REVISIONS[complete["model"]]
    for f in sorted(folder.glob("[0-9]*.json")):
        shard=read(f)
        assert all(shard[k]==complete[k] for k in ("revision","model","arm"))
        for row in shard["records"]:
            assert row["sample_id"] not in output
            output[row["sample_id"]]=row
    assert len(output)==complete["groups"]
    return output


def scope():
    qual=read(ROOT/"QUALIFICATION.json")["cells"]
    return [(model,source) for model in MODELS for source in SOURCES
            if qual[model][source]["status"]=="QUALIFIED"]


def eligibility():
    cells={}
    retest=set()
    for model in MODELS:
        cells[model]={}
        for source in SOURCES:
            stages={}
            for phase in ("lookup","lookup_retest","engineering"):
                prefix=ROOT/"scores"/model/source/phase
                if not all((prefix/arm/"COMPLETE.json").is_file() for arm in ARMS):
                    continue
                key=read(ROOT/"keys"/f"{source}_{phase}.json") if phase!="engineering" else None
                proof={}
                for arm in ARMS:
                    data=records(prefix/arm)
                    qa=read(prefix/arm/"PREFLIGHT.json")
                    assert len(data)==(32 if phase=="engineering" else 16)
                    hits=sum(r["top_ties_semantic"]==[key[id_]["high_semantic"]] for id_,r in data.items()) if key else None
                    proof[arm]={"groups":len(data),"unique_hits":hits,"preflight":qa}
                assert set(records(prefix/"W4"))==set(records(prefix/"W8"))
                stages[phase]=proof
            assert "lookup" in stages
            selected="lookup" if all(stages["lookup"][a]["unique_hits"]>=15 for a in ARMS) else "lookup_retest"
            if selected not in stages:
                retest.add(source)
                status="RETEST_REQUIRED"
            elif any(stages[selected][a]["unique_hits"]<15 for a in ARMS):
                status="HOLD_INTERFACE"
            elif "engineering" not in stages:
                status="AWAIT_ENGINEERING"
            elif not all(stages["engineering"][a]["preflight"]["single_repeat_exact"] for a in ARMS):
                status="HOLD_ENGINEERING"
            else:
                status="QUALIFIED"
            cells[model][source]={"status":status,"selected_lookup":selected,"stages":stages}
    for source in retest:
        manifest=read(ROOT/f"{source}_lookup.json")
        for row in manifest["rows"]:
            target=row["question"].split('"')[1]
            row["question"]=f'Which printed option is exactly "{target}"? Match the text and copy that option’s letter.'
        write(ROOT/f"{source}_lookup_retest.json",manifest,locked=True)
        write(ROOT/"keys"/f"{source}_lookup_retest.json",read(ROOT/"keys"/f"{source}_lookup.json"),locked=True)
    out={"seed":SEED,"cells":cells,"retest_sources":sorted(retest)}
    write(ROOT/"QUALIFICATION.json",out)
    print({m:{s:x["status"] for s,x in d.items()} for m,d in cells.items()},flush=True)


def seal(model,source):
    path=ROOT/"strategy"/f"{model}_{source}_LOCK.json"
    assert not (ROOT/"scores"/model/source/"blind1").exists() or path.exists()
    priority=read(ROOT/f"{source}_formal.json")["priority"]
    z=records(ROOT/"scores"/model/source/"w4"/"W4")
    assert set(z)==set(priority)
    n=len(priority)
    h=quota(n)
    d=read(Path("V52_DRIFT_LOCK.json"))
    old=np.asarray(d["centered_W8_minus_W4"])
    margins_={id_:margins(z[id_]["option_logits"][:3]) for id_ in priority}
    ranked={"top_margin":sorted(priority,key=lambda id_:margins_[id_][0]),
            "adjacent_margin":sorted(priority,key=lambda id_:margins_[id_][1])}
    extra="qwen_historical_drift" if model=="qwen" else "phi_entropy_margin"
    features={}
    for id_ in priority:
        logits=np.asarray(z[id_]["option_logits"][:3],float)
        if model=="qwen":
            features[id_]=drift_scores(logits,old)
        else:
            logits-=logits.max()
            probabilities=np.exp(logits)
            probabilities/=probabilities.sum()
            features[id_]=float(-np.sum(probabilities[probabilities>0]*np.log(probabilities[probabilities>0])))
    ranked[extra]=sorted(priority,key=lambda item:(-features[item],margins_[item][1]))
    idx=(MODELS.index(model),SOURCES.index(source))
    ranking=ranked["top_margin"]
    remainder=ranking[h:]
    blind_order=[remainder[i] for i in rng(*idx,80).permutation(len(remainder))]
    random_order=[priority[i] for i in rng(*idx,81).permutation(n)]
    comparisons={}
    for j,(name,order) in enumerate(ranked.items()):
        if name=="top_margin":
            audit=blind_order
        else:
            available=order[h:]
            audit=[available[i] for i in rng(*idx,82+j).permutation(len(available))]
        comparisons[name]={"ranked_ids":order,"audit_order":audit}
    steps=[]
    for percent in AUDIT_PERCENTAGES:
        a,calls,b=budget(n,percent)
        steps.append({"audit_percent":percent,"a":a,"b":b,"budget_calls":calls,"screened_ids":ranking[:h]+blind_order[:a],
                      "random_pair_ids":random_order[:b]})
    receipt={"status":"SEALED_BEFORE_W8","n":n,"h":h,"T":n-h,"alpha":ALPHA,
             "risk_source":"W4 R logits, visible mapping, fixed priority",
             "audit_seed_parts":[SEED,*idx,80],"random_pair_seed_parts":[SEED,*idx,81],
             "alternate_audit_seed_parts":{name:[SEED,*idx,82+j] for j,name in enumerate(ranked) if name!="top_margin"},
             "H":ranking[:h],"T_audit_order":blind_order,"random_pair_order":random_order,
             "looks":steps,"comparison_rules":comparisons}
    write(path,receipt,locked=True)
    print("SEALED",model,source,n,h,flush=True)


def collect(model,source,j,audited):
    lock=read(ROOT/"strategy"/f"{model}_{source}_LOCK.json")
    assert lock["status"]=="SEALED_BEFORE_W8"
    look=lock["looks"][j]
    n,h,T=map(lock.__getitem__,("n","h","T"))
    a,b,calls=map(look.__getitem__,("a","b","budget_calls"))
    folder=ROOT/"blind"/model/source
    w4=records(ROOT/"scores"/model/source/"w4"/"W4")
    for name,ids,high_ids,denom,sample,cost in (
        ("screen",look["screened_ids"],lock["H"],T,a,calls),
        ("random",look["random_pair_ids"],[],n,b,2*b)):
        logical={}
        for id_ in ids:
            assert w4[id_]["option_token_ids"]==audited[id_]["option_token_ids"]
            assert w4[id_]["allowed_letter_to_semantic"]==audited[id_]["allowed_letter_to_semantic"]
            logical[id_]=events(w4[id_]["option_logits"][:3],audited[id_]["option_logits"][:3])
        x=sum(logical[id_]["top"] for id_ in ids[len(high_ids):])
        higher=sum(logical[id_]["top"] for id_ in high_ids)
        U=upper(denom,sample,x)
        remain=U-x
        baseline_proof=None
        if name=="screen":
            exact_at_upper=(T-a)*U*n < (n-b)*(higher+U)*T
            exact_at_lower=(T-a)*x*n < (n-b)*(higher+x)*T
            baseline_proof={"pT_below_half_proven":(2*n-T)*U<T*higher,
                            "fewer_expected_misses_integer_budget_proven":exact_at_upper and exact_at_lower}
        cell={"strategy":name,"look":j+1,"audit_percent":look["audit_percent"],"n":n,
              "sampled_without_replacement":sample,"eligible":denom,"high_risk_observed_disagreements":higher,
              "observed_audit_top_disagreements":x,"top_population_upper":U,"remaining_upper_count":remain,
              "whole_batch_upper":remain/n,"skipped_condition_upper":remain/(denom-sample) if denom>sample else 0.,
              "nominal_forward_calls":cost,"saving_against_full_R_pair":1-cost/(2*n),
              "eligible_to_stop":can_stop(n,cost,remain),"screen_advantage_proof":baseline_proof,
              "observations":logical}
        if j:
            previous=read(folder/f"{name}_{j}.json")
            first=previous["first_passing_look"]
        else:
            first=None
        cell["first_passing_look"]=first if first is not None else j+1 if cell["eligible_to_stop"] else None
        write(folder/f"{name}_{j+1}.json",cell,locked=True)
        print("BLIND_LOOK",model,source,name,j+1,x,U,remain,n,cell["eligible_to_stop"],flush=True)


def freeze():
    cells={}
    for model,source in scope():
        sub=ROOT/"blind"/model/source
        assert all((sub/f"{name}_{i}.json").is_file() for name in ("screen","random") for i in range(1,4))
        cells[f"{model}_{source}"]={name:read(sub/f"{name}_3.json")["first_passing_look"]
                                    for name in ("screen","random")}
    assert cells
    for source in SOURCES:
        selected={m:cells[f"{m}_{source}"] for m in MODELS if f"{m}_{source}" in cells}
        if selected:
            write(ROOT/f"BLIND_FROZEN_{source}.json",{"status":"BLIND_CHECKPOINTS_FROZEN","cells":selected},locked=True)
    receipt={"status":"BLIND_CHECKPOINTS_FROZEN","cells":cells}
    write(ROOT/"BLIND_FROZEN.json",receipt)
    print(receipt,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("job",choices=("qualification","seal","freeze"))
    p.add_argument("--source",choices=SOURCES)
    a=p.parse_args()
    if a.job=="qualification":
        eligibility()
    elif a.job=="seal":
        for model,source in scope():
            if a.source is None or a.source==source:
                seal(model,source)
    else:
        freeze()
