"""Rebuild historical image components and prepare opaque three- and four-option cohorts."""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import qira_v52_intake as data
import qira_v53_intake as old
from qira_v54_assets import valid
from qira_v52_stats import read,write

ROOT=Path("formal/rank_v54")
INTAKE=ROOT/"intake"
SEED=2026112054
QUEUES=("vqa_v1","visual4","visual3")


def rng(*args):
    return np.random.default_rng(np.random.SeedSequence([SEED,*args]))


def augment(base,roots):
    pixels,questions,options,denied,flickr,prior=base
    files=set()
    for root in roots:
        for phase in ("formal","engineering"):
            if root==ROOT:
                paths=[root/f"vqa_v1_{phase}.json"]
            else:
                paths=sorted(root.glob(f"*_{phase}.json"))
            for p in paths:
                doc=read(p)["rows"]
                private=read(ROOT/"provenance"/p.name) if root==ROOT else {}
                for row in doc:
                    if root==ROOT:
                        src=private[row["sample_id"]]
                        up=src["upstream_ids"]
                    else:
                        up=row["upstream_ids"]
                    denied.update(up)
                    for item in up:
                        if item.startswith("coco:") and int(item[5:]) in flickr:
                            denied.add(flickr[int(item[5:])])
                    q=data.canon(row["question"])
                    options.add((q,tuple(sorted(map(data.canon,row["options"])))))
                    if len(q.split())>=7:
                        questions.add(q)
                    files.add(Path(row["image"]))
    with ThreadPoolExecutor(max_workers=16) as pool:
        extra=list(pool.map(data.path_thumb,sorted(files)))
    return np.concatenate((pixels,np.stack(extra))),questions,options,denied,flickr,prior|{"latest_paths":len(files)}


def opaque(queue,phase,rows,keys,parents=None):
    j=QUEUES.index(queue)
    stage=0 if phase=="engineering" else 1
    order=rng(310,j,stage).permutation(len(rows))
    final=[]
    grades={}
    history={}
    ids={}
    for q,row in zip(order,rows):
        oldid=row["sample_id"]
        identifier=f"{queue}:{phase}:{q:05d}"
        image=Path(row["image"])
        target=INTAKE/"opaque"/queue/phase/(f"{q:05d}"+image.suffix)
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.is_symlink():
            target.symlink_to(image.resolve())
        semantic=[s for _,s in row["views"]["R"]]
        g=keys[oldid].copy()
        g["high_semantic"]=semantic.index(g["high_semantic"])
        for field in ("vote_counts","option_indices_in_native_source"):
            if field in g:
                g[field]=[g[field][i] for i in semantic]
        grades[identifier]=g
        options=[row["options"][i] for i in semantic]
        final.append({"sample_id":identifier,"image_group_id":identifier,"image":str(target),"question":row["question"],
                      "options":options,"views":{"R":[[c,i] for i,c in enumerate("ABCD"[:len(options)])]},
                      "tie_priority":[semantic.index(s) for s in row["tie_priority"]],"source":queue})
        history[identifier]={"original_sample_id":oldid,"source_image_id":row["source_image_id"],
              "upstream_ids":row["upstream_ids"],"source_image":row["image"],"split":row.get("split")}
        ids[oldid]=identifier
    name=f"{queue}_{phase}.json"
    roster=[r["sample_id"] for r in final]
    prio=[roster[i] for i in rng(311,j,stage).permutation(len(roster))]
    write(ROOT/name,{"rows":final,"priority":prio},locked=True)
    write(ROOT/"keys"/name,grades,locked=True)
    write(ROOT/"provenance"/name,history,locked=True)
    if parents is not None:
        write(ROOT/"keys"/"VISUAL_BRIDGE_LINK.json",{ids[id_]:parents[id_] for id_ in ids},locked=True)
    return ids


def vqa_pool():
    raw,_,h0=old.base_inputs()
    lookup=data.members({})["vqa_v1"]
    rows,_=data.shortlist("vqa_v1",raw,lookup,h0)
    px=old.thumbnails(rows,"vqa")
    groups,_=data.cluster(rows,px,h0[0])
    assert len(groups)==13404
    order=list(map(int,data.rng(0,10).permutation(sorted(groups))))
    used52={int(r["image_group_id"].rsplit(":",1)[1]) for p in ("formal","engineering")
            for r in read(data.ROOT/f"vqa_v1_{p}.json")["rows"]}
    assert set(order[:2080])==used52
    h52=augment(h0,[data.ROOT])
    def eligible(ids,h):
        return [i for i in ids if all(h[3].isdisjoint(row["upstream_ids"]) and all(
                 q["signature"] not in h[2] and q["signature"][0] not in h[1] for q in row["options"])
                 for row in groups[i])]
    def near(ids,other):
        ids_rows=[r for i in ids for r in groups[i]]
        cache={r["group"]:pixel for r,pixel in zip(rows,px)}
        stack=np.stack([cache[r["group"]] for r in ids_rows])
        bad={ids_rows[i]["group"] for i,_,_ in data.previous.close_pairs(stack,other)}
        return [i for i in ids if all(r["group"] not in bad for r in groups[i])]
    pool53=near(eligible(order[2080:],h52),h52[0][len(h0[0]):])
    assert len(pool53)==11256
    used53={int(r["image_group_id"].rsplit(":",1)[1]) for p in ("formal","engineering")
            for r in read(old.ROOT/f"vqa_v1_{p}.json")["rows"]}
    assert used53==set(pool53[:2080])
    after=pool53[2080:]
    h53=augment(h52,[old.ROOT])
    latest=near(eligible(after,h53),h53[0][len(h52[0]):])
    assert len(latest)>=2592
    promoted=[latest[i] for i in rng(80).permutation(len(latest))]
    data.INTAKE=INTAKE
    data.rng=rng
    roster,human=data.materialize("vqa_v1",groups,promoted[:2592],0)
    opaque("vqa_v1","engineering",roster[:32],human)
    opaque("vqa_v1","formal",roster[32:],human)
    support={"status":"INPUTS_READY","reconstructed_v53_pool":len(pool53),"v53_unused":len(after),
             "latest_eligible_components":len(latest),"engineering":32,"formal":2560,
             "formal_population":len(latest)-32,"remaining_reserve":len(latest)-2592}
    write(ROOT/"vqa_v1_SUPPORT.json",support,locked=True)
    print("INPUTS_READY","vqa_v1",support,flush=True)


def visual():
    assert (ROOT/"vqa_v1_SUPPORT.json").is_file()
    assets=read(INTAKE/"VG_ASSETS.json")
    _,_,h0=old.base_inputs()
    hist=augment(h0,[data.ROOT,old.ROOT,ROOT])
    _,_,_,denied,_,_=hist
    (_,raw),_,_=data.previous.official_annotations()
    groups_dict=defaultdict(list)
    rejected=Counter()
    for r in raw:
        if not valid(r):
            continue
        if not denied.isdisjoint(r["upstream_ids"]):
            rejected["identity_questions"]+=1
            continue
        q=data.canon(r["question"])
        sig=q,tuple(sorted(map(data.canon,r["options"])))
        if sig in hist[2]:
            rejected["signature_questions"]+=1
            continue
        groups_dict[r["image_id"]].append(r|{"signature":sig})
    candidate=[]
    for id_,rows in sorted(groups_dict.items()):
        file=INTAKE/"images"/"visual7w"/f"{id_:012d}.jpg"
        if not file.is_file():
            rejected["unavailable_after_identity_images"]+=1
            continue
        split=set(r["split"] for r in rows)
        assert len(split)==1
        candidate.append({"group":str(id_),"file":file,"upstream_ids":rows[0]["upstream_ids"],
                          "options":rows})
    print("VG_METADATA",len(groups_dict),len(candidate),dict(rejected),flush=True)
    with ThreadPoolExecutor(max_workers=24) as pool:
        px=np.stack(list(pool.map(data.path_thumb,(r["file"] for r in candidate))))
    groups,links=data.cluster(candidate,px,hist[0])
    N=len(groups)
    assert N>=96
    draw=[int(i) for i in rng(90).permutation(sorted(groups))]
    size=min(2560,N-64)
    pick_group,pick_q,letters,ties=(rng(i) for i in (91,92,93,94))
    rows=[]
    keys={}
    for i in draw:
        cluster=groups[i]
        group=cluster[int(pick_group.integers(len(cluster)))]
        qs=group["options"]
        r=qs[int(pick_q.integers(len(qs)))]
        idx=list(map(int,letters.permutation(4)))
        opts=[r["options"][j] for j in idx]
        row={"sample_id":r["sample_id"],"source_image_id":str(r["image_id"]),"image":str(group["file"]),
             "upstream_ids":sorted({v for c in cluster for v in c["upstream_ids"]}),
             "split":r["split"],"question":r["question"],"options":opts,
             "views":{"R":[[c,j] for j,c in enumerate("ABCD")]},
             "tie_priority":list(map(int,ties.permutation(4)))}
        rows.append(row)
        keys[row["sample_id"]]={"high_semantic":idx.index(r["gold_original"]),"split":r["split"],
                                  "option_indices_in_native_source":idx}
    e4,formal,reserve=rows[:32],rows[32:32+size],rows[32+size:]
    e3=[row for row in reserve if keys[row["sample_id"]]["high_semantic"]!=3][:32]
    assert len(e3)==32
    e3ids={r["sample_id"] for r in e3}
    # e3 was selected outside the formal draw and the four-option engineering sample.
    opaque("visual4","engineering",e4,keys)
    mapping=opaque("visual4","formal",formal,keys)
    eligible=[r for r in formal if keys[r["sample_id"]]["high_semantic"]!=3]
    bridge=[eligible[i] for i in rng(95).permutation(len(eligible))[:1536]]
    def trim(row):
        return row|{"options":row["options"][:3],"views":{"R":row["views"]["R"][:3]},
                    "tie_priority":[i for i in row["tie_priority"] if i!=3]}
    opaque("visual3","engineering",[trim(r) for r in e3],keys)
    opaque("visual3","formal",[trim(r) for r in bridge],keys,parents=mapping)
    s4={"status":"INPUTS_READY","source":"Visual7W Telling","formal":size,"engineering":32,
        "formal_population":N-32,"eligible_components":N,"reserved_visual3_engineering":len(e3ids),
        "remaining_reserve":N-size-32-len(e3ids),"formal_splits":dict(Counter(r["split"] for r in formal)),
        "excluded":dict(rejected),"assets":assets,"dedup_links":links,"history":hist[-1]}
    s3={"status":"INPUTS_READY","formal":len(bridge),"engineering":32,"eligible_d_wrong_in_visual4":len(eligible),
        "formal_splits":dict(Counter(r["split"] for r in bridge))}
    write(ROOT/"visual4_SUPPORT.json",s4,locked=True)
    write(ROOT/"visual3_SUPPORT.json",s3,locked=True)
    print("INPUTS_READY","visual4",s4,"visual3",s3,flush=True)


def lookup():
    obj=read(data.ROOT/"vqa_v1_lookup.json")["rows"]
    former=read(data.ROOT/"keys"/"vqa_v1_lookup.json")
    for j,queue in enumerate(QUEUES):
        rows=[]
        labels={}
        for i,item in enumerate(obj):
            ident=f"{queue}:lookup:{i:02d}"
            row=item|{"sample_id":ident,"image_group_id":ident}
            if queue=="visual4":
                options=["lamp","rubber","orange","plane"]
                options=list(np.roll(options,i//4))
                g=i%4
                row|={"options":options,"question":f'Find the option with the exact text "{options[g]}". Return its printed letter.',
                      "views":{"R":[[c,t] for t,c in enumerate("ABCD")]},"tie_priority":list(range(4))}
            else:
                g=former[item["sample_id"]]["high_semantic"]
            rows.append(row)
            labels[ident]={"high_semantic":g}
        name=f"{queue}_lookup.json"
        write(ROOT/name,{"rows":rows},locked=True)
        write(ROOT/"keys"/name,labels,locked=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("job",choices=("vqa","visual","lookup"))
    {"vqa":vqa_pool,"visual":visual,"lookup":lookup}[p.parse_args().job]()
