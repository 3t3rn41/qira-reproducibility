"""Build independent VQA v1 and AI2D three-choice image groups from public releases."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
import json
import re
import threading
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps

import qira_v3_new_data as previous
from qira_v3_layouts import DEPENDENT, canon
from qira_v4_intake import POSITION, cocodata, prior_bank
from qira_v52_stats import REVISIONS, ROOT, SEED, SOURCES, read, rng, write

INTAKE=ROOT/"intake"
COCO=Path("/root/autodl-pub/COCO2017")
BUCKETS=("formal/rank_v4","formal/rank_v5","formal/rank_v51")
PARTITIONS=("power","reserve","confirm","development","formal")
LOCAL=threading.local()
LIST_SHORTHAND=re.compile(r"\b(?:all|none|both|any) (?:the )?(?:above|below|these|following)\b",re.I)
CHOICE_LABEL=re.compile(r"\s*[a-d]\s*[.)]?\s*\Z",re.I)


def valid_text(*items):
    return all(isinstance(x,str) and canon(x) and "\n" not in x and "\r" not in x and
               not (DEPENDENT.search(x.strip()) or POSITION.search(x)) for x in items)


def zip_json(path, member):
    with ZipFile(path) as archive:
        names=[n for n in archive.namelist() if Path(n).name==member]
        assert len(names)==1,(path,member,names)
        return json.loads(archive.read(names[0]))


def vqa_rows():
    qs=zip_json(INTAKE/"vqa_questions.zip","MultipleChoice_mscoco_val2014_questions.json")["questions"]
    annotations=zip_json(INTAKE/"vqa_qa.zip","mscoco_val2014_annotations.json")["annotations"]
    qa={r["question_id"]:r for r in annotations}
    assert len(qa)==len(qs)==121512
    eligible=defaultdict(list)
    tally=Counter(official_questions=len(qs),official_images=len({r["image_id"] for r in qs}))
    raw_images=set()
    for r in qs:
        ann=qa[r["question_id"]]
        assert r["image_id"]==ann["image_id"] and len(ann["answers"])==10
        choices={}
        for i,val in enumerate(r["multiple_choices"]):
            if (key:=canon(val)):
                choices.setdefault(key,(i,val))
        gold=canon(ann["multiple_choice_answer"])
        votes=Counter(canon(answer["answer"]) for answer in ann["answers"])
        high=[key for key in choices if key!=gold and votes[key]>=2]
        low=[key for key in choices if key!=gold and votes[key]==0]
        if gold not in choices or not high or len(low)<2:
            continue
        tally["vote_eligible_questions"]+=1
        raw_images.add(r["image_id"])
        if not valid_text(r["question"],choices[gold][1]):
            continue
        high=[key for key in high if valid_text(choices[key][1])]
        low=[key for key in low if valid_text(choices[key][1])]
        if high and len(low)>=2:
            eligible[str(r["image_id"])].append({"id":str(r["question_id"]),"question":r["question"],
                    "orig":choices[gold],"hi":[(*choices[k],votes[k]) for k in high],
                    "lo":[choices[k] for k in low],"class":ann["answer_type"],
                    "original_options":r["multiple_choices"],"original_vote_count":votes[gold]})
    tally["vote_eligible_images"]=len(raw_images)
    tally["text_eligible_images"]=len(eligible)
    assert (tally["vote_eligible_questions"],tally["vote_eligible_images"])==(21470,17842),dict(tally)
    return eligible,tally


def ai2d_rows():
    eligible=defaultdict(list)
    tally=Counter()
    with ZipFile(INTAKE/"ai2d.zip") as z:
        members=z.namelist()
        files=[n for n in members if "/questions/" in "/"+n and n.endswith(".json") and "/__MACOSX/" not in "/"+n]
        image_files={Path(n).name:n for n in members if "/images/" in "/"+n and n.lower().endswith(".png")
                     and "/__MACOSX/" not in "/"+n}
        categories={}
        for n in members:
            if Path(n).name in ("categories.json","ai2d_categories.json"):
                data=json.loads(z.read(n))
                if isinstance(data,dict):
                    categories=data
                    tally["category_file"]=n
        tally["question_files"]=len(files)
        for name in sorted(files):
            item=json.loads(z.read(name))
            fig=str(item.get("imageName") or Path(name).stem)
            assert fig in image_files,(name,fig)
            for index,(question,row) in enumerate(item["questions"].items()):
                tally["official_questions"]+=1
                abc=row["abcLabel"]
                if abc not in (False,"false","False"):
                    continue
                options=row["answerTexts"]
                k=int(row["correctAnswer"])
                if not (len(options)==4 and 0<=k<4 and valid_text(question,*options) and
                        len(set(map(canon,options)))==4):
                    continue
                if any(CHOICE_LABEL.fullmatch(text) or LIST_SHORTHAND.search(text) for text in options):
                    tally["standalone_label_or_list_shorthand_questions"]+=1
                    continue
                category=categories.get(fig,categories.get(Path(fig).stem,
                                        item.get("category",item.get("diagramType",
                                        row.get("category","official_category_unavailable")))))
                eligible[fig].append({"id":str(row.get("questionId",f"{fig}:{index}")),"question":question,
                                      "options":options,"answer":k,
                                      "class":str(category),"annotation_member":name})
    tally["text_eligible_images"]=len(eligible)
    tally["text_eligible_questions"]=sum(map(len,eligible.values()))
    assert (tally["question_files"],tally["official_questions"])==(4563,15501),dict(tally)
    return eligible,tally,image_files


def historic(vqa_ids):
    _,val=cocodata()
    pixels,questions,options,denied,flickr,prior=prior_bank(val,[
        {"image_id":item} for item in sorted(vqa_ids)])
    extra_paths=set()
    recent=Counter()
    for base in BUCKETS:
        folder=Path(base)
        for phase in PARTITIONS:
            for path in sorted(folder.glob(f"*_{phase}.json")):
                rows=read(path)["rows"]
                recent[f"{folder.name}/{path.stem}"]=len(rows)
                for row in rows:
                    for key in row["upstream_ids"]:
                        denied.add(key)
                        if key.startswith("coco:"):
                            upstream=int(key[5:])
                            if upstream in flickr:
                                denied.add(flickr[upstream])
                    image=Path(row["image"])
                    assert image.is_file(),str(image)
                    extra_paths.add(image)
                    q=canon(row.get("current_question",row["question"]))
                    options.add((q,tuple(sorted(map(canon,row["options"])))))
                    if len(q.split())>=7:
                        questions.add(q)
    with ThreadPoolExecutor(max_workers=12) as pool:
        extra=list(pool.map(path_thumb,sorted(extra_paths)))
    pixels=np.concatenate((pixels,np.asarray(extra)))
    return pixels,questions,options,denied,flickr,prior|{"additional_by_partition":dict(recent),
                                                       "all_history_pixel_rows":len(pixels)}


def path_thumb(path):
    with Image.open(path) as im:
        return previous.thumb(ImageOps.exif_transpose(im).convert("RGB"))


def members(sources):
    coco={}
    for split in ("val","train"):
        path=COCO/f"{split}2017.zip"
        with ZipFile(path) as archive:
            for member in archive.namelist():
                if member.endswith(".jpg"):
                    id_=str(int(Path(member).stem))
                    assert id_ not in coco
                    coco[id_]=(path,member)
    assert len(coco)==123287
    return {"vqa_v1":coco,
            "ai2d":{k:(INTAKE/"ai2d.zip",v) for k,v in sources.items()}}


def payload(archive,member):
    if not hasattr(LOCAL,"archives"):
        LOCAL.archives={}
    if archive not in LOCAL.archives:
        LOCAL.archives[archive]=ZipFile(archive)
    return LOCAL.archives[archive].read(member)


def thumbnail(row):
    archive,member=row["asset"]
    with Image.open(BytesIO(payload(archive,member))) as image:
        return previous.thumb(ImageOps.exif_transpose(image).convert("RGB"))


def shortlist(source,candidates,lookup,hist):
    pixels,questions,options,denied,flickr,_=hist
    tally=Counter()
    rows=[]
    for group in sorted(candidates):
        identities=[f"coco:{group}"] if source=="vqa_v1" else [f"ai2d:{group}"]
        if source=="vqa_v1" and int(group) in flickr:
            identities.append(flickr[int(group)])
        if any(item in denied for item in identities):
            tally["removed_history_identity_images"]+=1
            continue
        eligible=[]
        for row in candidates[group]:
            q=canon(row["question"])
            sig=q,tuple(sorted(map(canon,row.get("options",row.get("original_options")))))
            if q not in questions and sig not in options:
                eligible.append(row|{"signature":sig})
            else:
                tally["removed_history_text_questions"]+=1
        if eligible:
            assert group in lookup,(source,group)
            rows.append({"source":source,"group":group,"upstream_ids":identities,"options":eligible,
                         "asset":lookup[group]})
    tally["ready_for_pixel_screen"]=len(rows)
    return rows,tally


def cluster(rows,pixels,history):
    pairs=previous.close_pairs(pixels)
    old_pairs=previous.close_pairs(pixels,history)
    parents=list(range(len(rows)))
    def find(i):
        while i!=parents[i]:
            parents[i]=parents[parents[i]]
            i=parents[i]
        return i
    def union(a,b):
        x,y=sorted((find(a),find(b)))
        parents[y]=x
    identities={}
    for i,row in enumerate(rows):
        for key in [*row["upstream_ids"],*(choice["signature"] for choice in row["options"])]:
            union(i,identities.setdefault(key,i))
    for a,b,_ in pairs:
        union(a,b)
    bad={find(i) for i,_,_ in old_pairs}
    groups=defaultdict(list)
    for i,row in enumerate(rows):
        group=find(i)
        if group not in bad:
            groups[group].append(row)
    return groups,{"pixel_links_within_source":len(pairs),"pixel_links_to_history":len(old_pairs),
                   "excluded_history_components":len(bad),"groups_after_component_screen":len(groups),
                   "history_linked_candidates":len(rows)-sum(len(options) for options in groups.values())}


def materialize(source,groups,order,source_index):
    manifest={}
    group_pick,question_pick,choices_pick,remove_pick,display_pick,tie_pick=(rng(source_index,i) for i in range(11,17))
    roster=[]
    human={}
    for i in order:
        cluster=groups[int(i)]
        row=cluster[int(group_pick.integers(len(cluster)))]
        eligible=row["options"]
        q=eligible[int(question_pick.integers(len(eligible)))]
        id_=f"{source}:{q['id']}"
        if source=="vqa_v1":
            high=q["hi"][int(choices_pick.integers(len(q["hi"])))]
            low=[q["lo"][i] for i in choices_pick.choice(len(q["lo"]),2,replace=False).tolist()]
            kept=[high,*low]
            question_key={"high_semantic":0,"official_removed_index":q["orig"][0],
                          "vote_counts":[high[2],0,0],"official_original_votes":q["original_vote_count"]}
            printed=list(map(int,display_pick.permutation(3)))
        else:
            removals=[i for i in range(4) if i!=q["answer"]]
            removed=removals[int(remove_pick.integers(3))]
            kept=[(i,text) for i,text in enumerate(q["options"]) if i!=removed]
            question_key={"high_semantic":next(i for i,(native,_) in enumerate(kept) if native==q["answer"]),
                          "official_removed_index":removed,"annotation_member":q["annotation_member"]}
            printed=list(range(3))
        src,member=row["asset"]
        suffix=Path(member).suffix
        img=INTAKE/"images"/source/f"{Path(row['group']).stem}{suffix}"
        img.parent.mkdir(parents=True,exist_ok=True)
        if not img.is_file():
            partial=img.with_suffix(".tmp")
            partial.write_bytes(payload(src,member))
            partial.replace(img)
        roster.append({"sample_id":id_,"image_group_id":f"{source}:component:{i}","image":str(img),
                       "source":source,"source_image_id":row["group"],"source_group_size":len(cluster),
                       "upstream_ids":sorted({x for r in cluster for x in r["upstream_ids"]}),
                       "question":q["question"],"options":[text for _,text,*_ in kept],
                       "views":{"R":[[l,k] for l,k in zip("ABC",printed)]},
                       "tie_priority":list(map(int,tie_pick.permutation(3)))})
        human[id_]=question_key|{"option_indices_in_native_source":[k for k,*_ in kept],
                                 "subcategory":q["class"],"source_asset":member}
    return roster,human


def lookup_inputs():
    photo=INTAKE/"lookup"/"neutral.png"
    photo.parent.mkdir(parents=True,exist_ok=True)
    if not photo.exists():
        Image.new("RGB",(96,96),(151,151,151)).save(photo)
    words=[["apple","boat","chair"],["window","lemon","bicycle"],["zebra","cloud","table"],
           ["river","flower","grass"],["gold","silver","bronze"],["spring","summer","autumn"]]
    for s,source in enumerate(SOURCES):
        picks=[]
        answers={}
        for i in range(16):
            labels=words[i//3]
            gold=i%3
            id_=f"{source}:lookup:{i:02d}"
            template=("Find the option with the exact text" if not s else
                      "For this diagram check, find the option with the exact text")
            picks.append({"sample_id":id_,"image_group_id":id_,"image":str(photo),
                          "question":f'{template} "{labels[gold]}". Return its printed letter.',
                          "options":labels,"views":{"R":[[l,j] for j,l in enumerate("ABC")]},
                          "tie_priority":list(range(3))})
            answers[id_]={"high_semantic":gold}
        write(ROOT/f"{source}_lookup.json",{"rows":picks},locked=True)
        write(ROOT/"keys"/f"{source}_lookup.json",answers,locked=True)


def run(source):
    vqa,counter=vqa_rows()
    hist=historic({int(i) for i in vqa})
    if source=="ai2d":
        raw,counter,diagram_index=ai2d_rows()
    else:
        raw,diagram_index=vqa,{}
    lookup=members(diagram_index)[source]
    rows,tally=shortlist(source,raw,lookup,hist)
    print(source,"metadata",dict(counter),dict(tally),flush=True)
    with ThreadPoolExecutor(max_workers=12) as pool:
        thumbs=np.stack(list(pool.map(thumbnail,rows)))
    print(source,"decoded",len(thumbs),flush=True)
    groups,links=cluster(rows,thumbs,hist[0])
    n=max((n for n in (2048,1536,1024) if len(groups)>=n+32),default=max(0,len(groups)-32))
    assert n>0
    j=SOURCES.index(source)
    group_list=sorted(groups)
    draw= list(map(int,rng(j,10).permutation(group_list)[:n+32]))
    roster,human=materialize(source,groups,draw,j)
    engineering,formal=roster[:32],roster[32:]
    for k,(stage,stage_rows) in enumerate((("engineering",engineering),("formal",formal))):
        ids=[r["sample_id"] for r in stage_rows]
        priority=[ids[i] for i in rng(j,21,k).permutation(len(ids))]
        write(ROOT/f"{source}_{stage}.json",{"rows":stage_rows,"priority":priority},locked=True)
        write(ROOT/"keys"/f"{source}_{stage}.json",{id_:human[id_] for id_ in ids},locked=True)
    support={"status":"INPUTS_READY","seed":SEED,"source":source,"history":hist[-1],
             "rules":"RGB 8x8 BOX mean absolute distance <= 3, source-local connected components",
             "counts":dict(counter)|dict(tally)|links,"formal":n,"engineering":32,
             "class_counts_formal":dict(Counter(human[r["sample_id"]]["subcategory"] for r in formal)),
             "model_revisions":REVISIONS}
    write(ROOT/f"{source}_SUPPORT.json",support,locked=True)
    print(source,support,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("job",choices=(*SOURCES,"lookup"))
    args=parser.parse_args()
    if args.job=="lookup":
        lookup_inputs()
    else:
        run(args.job)
