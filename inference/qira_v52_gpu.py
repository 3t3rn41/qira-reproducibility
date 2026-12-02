"""Run pinned R prompts using the previously qualified single-item inference path."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import time

import torch

from qira_smoke import quantization_test, to_tokens
from qira_v2_features import Reader
from qira_v3_gpu import cache_vision, image_for, prepare_view, text_for
from qira_v52_stats import ARMS, MODELS, REVISIONS, ROOT, SOURCES, read, top, write

SHARD=32


def prepare(reader,row):
    text=text_for(reader,row,row["views"]["R"])
    return prepare_view(reader,text,image_for(row))


def project(reader,row,batch):
    current=reader.project(batch,collect=False)
    logits=current["option_logits"]
    mapping={letter:sem for letter,sem in row["views"]["R"]}
    assert list(mapping)==list("ABC") and set(mapping.values())=={0,1,2}
    return {"sample_id":row["sample_id"],"image_group_id":row["image_group_id"],
            "option_logits":logits,"option_token_ids":current["option_token_ids"],
            "allowed_letter_to_semantic":mapping,"top_ties_semantic":sorted(mapping["ABC"[j]] for j in top(logits[:3])),
            "full_log_normalizer":current["full_log_normalizer"],"forward_seconds":current["forward_seconds"]}


def exact(a,b):
    return all(a[k]==b[k] for k in ("option_logits","option_token_ids","full_log_normalizer",
                                   "top_ties_semantic","allowed_letter_to_semantic"))


def candidate_batch(reader,row,compare):
    try:
        text=text_for(reader,row,row["views"]["R"])
        image=image_for(row)
        ids,suffix=to_tokens(reader.processor.tokenizer,text)
        batch=reader.processor(text=[text,text],images=[image,image],padding=True,return_tensors="pt")
        assert batch.input_ids.shape[0]==2
        assert all(value[-len(suffix):].tolist()==suffix for value in batch.input_ids)
        with torch.inference_mode():
            cfg={"logits_to_keep":1} if reader.key=="qwen" else {"num_logits_to_keep":1}
            values={name:value.to("cuda",dtype=reader.model.dtype if name in {
                "pixel_values","input_image_embeds"} else value.dtype) for name,value in batch.items() if value is not None}
            logits=reader.model(**values,use_cache=False,**cfg).logits[:,-1,ids].float().cpu().tolist()
        diff=max(abs(a-b) for v in logits for a,b in zip(v,compare["option_logits"]))
        return {"tested":True,"exact":diff==0.,"max_abs_logit_diff":diff,"batch_size":2}
    except (ValueError,RuntimeError,TypeError,AssertionError,AttributeError,KeyError,IndexError,NotImplementedError) as error:
        return {"tested":True,"exact":False,"reason":type(error).__name__+": "+str(error)[:200],"batch_size":2}


def verify(reader,row):
    inputs=prepare(reader,row)
    baseline=project(reader,row,inputs)
    other=project(reader,row,prepare(reader,row))
    assert exact(baseline,other),row["sample_id"]
    try:
        with cache_vision(reader,{"one":inputs,"two":inputs},True):
            fresh=project(reader,row,inputs)
            reused=project(reader,row,inputs)
        cache=exact(baseline,fresh) and exact(baseline,reused)
    except (RuntimeError,AssertionError,AttributeError) as error:
        cache=False
    result={"single_repeat_exact":True,"cached_exact":cache,"batch_trial":candidate_batch(reader,row,baseline),
            "production_batch_size":1,"production_cross_precision_cache":False,
            "prompt_example":text_for(reader,row,row["views"]["R"])}
    return result


def shard_records(folder):
    result={}
    for file in sorted(folder.glob("[0-9]*.json")):
        shard=read(file)
        for row in shard["records"]:
            assert row["sample_id"] not in result
            result[row["sample_id"]]=row
    return result


def score_rows(reader,model,arm,source,stage,rows,preflight=False):
    folder=ROOT/"scores"/model/source/stage/arm
    started=time.perf_counter()
    if preflight and not (folder/"PREFLIGHT.json").exists():
        write(folder/"PREFLIGHT.json",verify(reader,rows[0]),locked=True)
    by_id={}
    for start in range(0,len(rows),SHARD):
        group=rows[start:start+SHARD]
        file=folder/f"{start:06d}.json"
        ids=[r["sample_id"] for r in group]
        if file.exists():
            saved=read(file)
            assert saved["model"]==model and saved["arm"]==arm and saved["revision"]==reader.revision
            assert [r["sample_id"] for r in saved["records"]]==ids
            by_id.update(zip(ids,saved["records"]))
            continue
        begun=time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending=pool.submit(prepare,reader,group[0])
            generated=[]
            for j,row in enumerate(group):
                ready=pending.result()
                if j+1<len(group):
                    pending=pool.submit(prepare,reader,group[j+1])
                generated.append(project(reader,row,ready))
        write(file,{"revision":reader.revision,"model":model,"arm":arm,"records":generated,
                    "wall_seconds":time.perf_counter()-begun,"peak_gpu_bytes":torch.cuda.max_memory_allocated()})
        by_id.update(zip(ids,generated))
        print(model,source,stage,arm,start+len(group),"/",len(rows),flush=True)
    assert len(by_id)==len(rows)
    if not (folder/"COMPLETE.json").exists():
        write(folder/"COMPLETE.json",{"model":model,"arm":arm,"groups":len(rows),
              "revision":reader.revision,"matched_modules":reader.modules,"wall_seconds":time.perf_counter()-started})
    return by_id


def order_source(source,stage):
    return read(ROOT/f"{source}_{stage}.json")["rows"]


def blind_stage(reader,model,source,rows):
    from qira_v52_blind import collect

    lock=read(ROOT/"strategy"/f"{model}_{source}_LOCK.json")
    audited={}
    for j,step in enumerate(lock["looks"]):
        requested=set(step["screened_ids"]) | set(step["random_pair_ids"])
        fresh=[row for row in rows if row["sample_id"] in requested and row["sample_id"] not in audited]
        for id_,r in score_rows(reader,model,"W8",source,f"blind{j+1}",fresh).items():
            audited[id_]=r
        assert set(audited)==requested
        collect(model,source,j,audited)


def active(model,source):
    return read(ROOT/"QUALIFICATION.json")["cells"][model][source]["status"]=="QUALIFIED"


def run(model,arm,stage,source_only):
    t=time.perf_counter()
    reader=Reader(model,arm)
    assert reader.revision==REVISIONS[model]
    print("model_load_seconds",model,arm,time.perf_counter()-t,flush=True)
    sources=(source_only,) if source_only else SOURCES
    for source in sources:
        if stage in ("lookup","lookup_retest","engineering"):
            if not (ROOT/f"{source}_{stage}.json").is_file():
                continue
            score_rows(reader,model,arm,source,stage,order_source(source,stage),preflight=True)
            continue
        if not active(model,source):
            continue
        rows=order_source(source,"formal")
        if stage=="w4":
            assert arm=="W4"
            score_rows(reader,model,arm,source,"w4",rows)
        elif stage=="blind":
            assert arm=="W8"
            blind_stage(reader,model,source,rows)
        else:
            assert arm=="W8" and (ROOT/f"BLIND_FROZEN_{source}.json").is_file()
            included=set()
            for j in range(1,4):
                included.update(shard_records(ROOT/"scores"/model/source/f"blind{j}"/"W8"))
            score_rows(reader,model,arm,source,"truth",[row for row in rows if row["sample_id"] not in included])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("model",choices=MODELS)
    p.add_argument("arm",choices=ARMS)
    p.add_argument("stage",choices=("lookup","lookup_retest","engineering","w4","blind","truth"))
    p.add_argument("--source",choices=SOURCES)
    args=p.parse_args()
    torch.set_num_threads(3)
    quantization_test()
    run(args.model,args.arm,args.stage,args.source)
