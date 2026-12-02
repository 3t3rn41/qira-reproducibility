"""Rebuild the unused photo components and freeze the official ScienceQA cohort."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
import json
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps

import qira_v52_intake as old
from qira_v52_stats import read,write

ROOT=Path("formal/rank_v53")
INTAKE=ROOT/"intake"
SOURCES=("vqa_v1","scienceqa")
SEED=2026111953


def rng(*parts):
    return np.random.default_rng(np.random.SeedSequence([SEED,*parts]))


def thumbnails(rows,name):
    path=INTAKE/f"{name}_thumbs.npz"
    ids=np.asarray([row["group"] for row in rows])
    if path.is_file():
        with np.load(path,allow_pickle=False) as saved:
            assert np.array_equal(ids,saved["ids"])
            return saved["pixels"]
    offsets={}
    for file in sorted({row["asset"][0] for row in rows}):
        with ZipFile(file) as z:
            offsets[file]={x.filename:x.header_offset for x in z.infolist()}
    order=sorted(range(len(rows)),key=lambda i:(*rows[i]["asset"][:1],
                 offsets[rows[i]["asset"][0]][rows[i]["asset"][1]]))
    data=[None]*len(rows)
    with ThreadPoolExecutor(max_workers=28 if name=="vqa" else 12) as pool:
        for k,(i,p) in enumerate(zip(order,pool.map(old.thumbnail,(rows[i] for i in order))),1):
            data[i]=p
            if k%1500==0:
                print(name,"decoded",k,"/",len(rows),flush=True)
    pixels=np.stack(data)
    temp=path.with_suffix(".tmp.npz")
    np.savez_compressed(temp,ids=ids,pixels=pixels)
    temp.replace(path)
    return pixels


def new_history(base,include_vqa=False):
    pixels,questions,options,denied,flickr,prior=base
    files=set()
    roots=[old.ROOT]+([ROOT] if include_vqa else [])
    for root in roots:
        for cohort in ("formal","engineering"):
            for path in root.glob(f"*_{cohort}.json"):
                if root==ROOT and not path.name.startswith("vqa_v1_"):
                    continue
                for row in read(path)["rows"]:
                    denied.update(row["upstream_ids"])
                    for value in row["upstream_ids"]:
                        if value.startswith("coco:") and int(value[5:]) in flickr:
                            denied.add(flickr[int(value[5:])])
                    q=old.canon(row["question"])
                    options.add((q,tuple(sorted(map(old.canon,row["options"])))))
                    if len(q.split())>=7:
                        questions.add(q)
                    files.add(Path(row["image"]))
    with ThreadPoolExecutor(max_workers=16) as pool:
        extra=np.stack(list(pool.map(old.path_thumb,sorted(files))))
    return np.concatenate((pixels,extra)),questions,options,denied,flickr,prior|{"added_v52_or_v53_paths":len(files)}


def base_inputs():
    vqa,counts=old.vqa_rows()
    hist=old.historic({int(x) for x in vqa})
    return vqa,counts,hist


def publish(source,roster,human,support):
    assert len(roster)>32
    seen=set()
    for row in roster:
        assert seen.isdisjoint(row["upstream_ids"])
        seen.update(row["upstream_ids"])
    for phase,rows in (("engineering",roster[:32]),("formal",roster[32:])):
        ids=[row["sample_id"] for row in rows]
        prior=[ids[i] for i in rng(41,SOURCES.index(source),int(phase=="formal")).permutation(len(ids))]
        write(ROOT/f"{source}_{phase}.json",{"rows":rows,"priority":prior},locked=True)
        write(ROOT/"keys"/f"{source}_{phase}.json",{id_:human[id_] for id_ in ids},locked=True)
    write(ROOT/f"{source}_SUPPORT.json",support|{"status":"INPUTS_READY","source":source,"formal":len(roster)-32,
          "engineering":32,"seed":SEED,"model_revisions":old.REVISIONS},locked=True)
    print("INPUTS_READY",source,len(roster)-32,support,flush=True)


def vqa():
    raw,counts,hist=base_inputs()
    index=old.members({})["vqa_v1"]
    rows,tally=old.shortlist("vqa_v1",raw,index,hist)
    print("old short list",len(rows),flush=True)
    px=thumbnails(rows,"vqa")
    groups,links=old.cluster(rows,px,hist[0])
    assert len(groups)==13404,(len(groups),links)
    original=list(map(int,old.rng(0,10).permutation(sorted(groups))))
    old_ids={int(r["image_group_id"].rsplit(":",1)[1]) for phase in ("formal","engineering")
             for r in read(old.ROOT/f"vqa_v1_{phase}.json")["rows"]}
    assert set(original[:2080])==old_ids
    latest=new_history(hist)
    after_ids=[i for i in original[2080:] if all(
        latest[3].isdisjoint(row["upstream_ids"]) and all(
            q["signature"][0] not in latest[1] and q["signature"] not in latest[2]
            for q in row["options"])
        for row in groups[i])]
    choices=[row for i in after_ids for row in groups[i]]
    pixel_by_id={row["group"]:p for row,p in zip(rows,px)}
    repeat_pixels=np.stack([pixel_by_id[row["group"]] for row in choices])
    extra=latest[0][len(hist[0]):]
    excluded_photos={choices[i]["group"] for i,_,_ in old.previous.close_pairs(repeat_pixels,extra)}
    eligible=[i for i in after_ids if all(row["group"] not in excluded_photos for row in groups[i])]
    assert len(eligible)>=2080
    old.INTAKE=INTAKE
    old.rng=rng
    roster,human=old.materialize("vqa_v1",groups,eligible[:2080],0)
    publish("vqa_v1",roster,human,{"v52_components_reproduced":len(groups),"v52_consumed":len(old_ids),
        "v52_unused":len(groups)-len(old_ids),"after_latest_identity_and_text":len(after_ids),
        "after_latest_pixels":len(eligible),"history":latest[-1]})


def science():
    _,_,base=base_inputs()
    history=new_history(base,include_vqa=True)
    problems=read(INTAKE/"problems.json")
    assets={}
    for split in ("val","test","train"):
        zpath=INTAKE/f"{split}.zip"
        with ZipFile(zpath) as archive:
            assets[split]={"/".join(Path(n).parts[-2:]):(zpath,n) for n in archive.namelist()
                           if not n.endswith("/") and "__MACOSX" not in n}
    rows=[]
    raw=Counter()
    qualified=Counter()
    for id_,r in sorted(problems.items(),key=lambda x:int(x[0])):
        opts=r["choices"]
        if not r["image"] or len(opts)<3:
            continue
        split=r["split"]
        raw[split]+=1
        if (not old.valid_text(*opts) or len(set(map(old.canon,opts)))!=len(opts)
                or old.DEPENDENT.search(r["question"].strip()) or old.POSITION.search(r["question"])):
            continue
        if any(old.CHOICE_LABEL.fullmatch(x) or old.LIST_SHORTHAND.search(x) for x in opts):
            continue
        assert isinstance(r["answer"],int) and 0<=r["answer"]<len(opts)
        item=assets[split][f'{id_}/{r["image"]}']
        qualified[split]+=1
        q=old.canon(r["question"])
        sig=q,tuple(sorted(map(old.canon,opts)))
        if sig in history[2]:
            continue
        rows.append({"group":id_,"upstream_ids":[f"scienceqa:{id_}"],"asset":item,"native":r,
                     "options":[{"signature":sig}]})
    print("scienceqa metadata",dict(raw),dict(qualified),"screen",len(rows),flush=True)
    px=thumbnails(rows,"scienceqa")
    groups,links=old.cluster(rows,px,history[0])
    heldout=[i for i,v in groups.items() if any(row["native"]["split"] in ("val","test") for row in v)]
    rest=sorted(set(groups)-set(heldout))
    hseq=list(map(int,rng(51).permutation(heldout)))
    tseq=list(map(int,rng(52).permutation(rest)))
    n=max((x for x in (2048,1536,1024) if len(groups)>=x+32),default=max(0,len(groups)-32))
    assert n>0
    roster=[]
    keys={}
    group_rng=rng(53)
    option_rng=rng(54)
    ties=rng(55)
    for index in (hseq+tseq)[:n+32]:
        pool=groups[index]
        eligible=[row for row in pool if row["native"]["split"]!="train"] or pool
        row=eligible[int(group_rng.integers(len(eligible)))]
        r=row["native"]
        gold=r["answer"]
        wrong=[i for i in range(len(r["choices"])) if i!=gold]
        selected=sorted([gold,*map(int,option_rng.choice(wrong,2,replace=False))]) if len(wrong)>2 else list(range(3))
        assert gold in selected
        id_=f'scienceqa:{row["group"]}'
        zpath,member=row["asset"]
        image=INTAKE/"images"/"scienceqa"/f"{row['group']}{Path(member).suffix}"
        image.parent.mkdir(parents=True,exist_ok=True)
        if not image.is_file():
            part=image.with_suffix(".tmp")
            part.write_bytes(old.payload(zpath,member))
            part.replace(image)
        question=r["question"]
        if r.get("hint","").strip():
            question=f'{question}\nContext: {r["hint"].strip()}'
        roster.append({"sample_id":id_,"image_group_id":f"scienceqa:component:{index}",
            "image":str(image),"source":"scienceqa","source_image_id":row["group"],
            "upstream_ids":sorted({i for p in pool for i in p["upstream_ids"]}),"question":question,
            "options":[r["choices"][i] for i in selected],"views":{"R":[[l,j] for j,l in enumerate("ABC")]},
            "tie_priority":list(map(int,ties.permutation(3)))})
        keys[id_]={"high_semantic":selected.index(gold),"option_indices_in_native_source":selected,
                   "source_asset":member,"split":r["split"],"subject":r["subject"],
                   "native_option_count":len(r["choices"]),"lecture":r.get("lecture",""),
                   "solution":r.get("solution","")}
    publish("scienceqa",roster,keys,{"official_image_3plus":dict(raw),"text_and_member_qualified":dict(qualified),
        "heldout_components":len(heldout),"components":links,"formal_splits":dict(Counter(
            keys[r["sample_id"]]["split"] for r in roster[32:])),"history":history[-1]})


def lookup():
    for source,template in zip(SOURCES,("vqa_v1","ai2d")):
        rowset=read(old.ROOT/f"{template}_lookup.json")
        keys=read(old.ROOT/"keys"/f"{template}_lookup.json")
        rows=[]
        output={}
        for i,row in enumerate(rowset["rows"]):
            new=f"{source}:lookup:{i:02d}"
            result=row|{"sample_id":new,"image_group_id":new}
            if source=="scienceqa":
                result["question"]=result["question"].replace("diagram check","science question check")
            rows.append(result)
            output[new]=keys[row["sample_id"]]
        write(ROOT/f"{source}_lookup.json",{"rows":rows},locked=True)
        write(ROOT/"keys"/f"{source}_lookup.json",output,locked=True)


if __name__=="__main__":
    args=argparse.ArgumentParser()
    args.add_argument("job",choices=("vqa","science","lookup"))
    {"vqa":vqa,"science":science,"lookup":lookup}[args.parse_args().job]()
