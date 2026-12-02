"""Score visible letters and reuse the frozen v5.3 blind trajectory."""
import argparse
from pathlib import Path
from time import perf_counter

import torch
import qira_v52_gpu as gpu
import qira_v52_blind as qual
import qira_v53_live as legacy
from qira_v52_stats import read

ROOT=Path("formal/rank_v54")
QUEUES=("vqa_v1","visual4","visual3")
gpu.ROOT=qual.ROOT=legacy.ROOT=ROOT
qual.SOURCES=QUEUES
legacy.SOURCES=("vqa_v1","visual3")


def project(reader,row,prepared):
    raw=reader.project(prepared,collect=False)
    eligible=dict(row["views"]["R"])
    assert list(eligible)==list("ABCD"[:len(eligible)]) and set(eligible.values())==set(range(len(eligible)))
    values=raw["option_logits"][:len(eligible)]
    assert len(raw["option_token_ids"])==4 and len(set(raw["option_token_ids"]))==4
    winners=sorted(eligible[c] for c,value in zip(eligible,values) if value==max(values))
    return {"sample_id":row["sample_id"],"image_group_id":row["image_group_id"],"option_logits":raw["option_logits"],
            "option_token_ids":raw["option_token_ids"],"allowed_letter_to_semantic":eligible,
            "top_ties_semantic":winners,"full_log_normalizer":raw["full_log_normalizer"],
            "forward_seconds":raw["forward_seconds"]}


gpu.project=project


def main():
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("lookup","lookup_retest","engineering","lock","pilot4","pilot8",
                                    "screen4","blind","truth","full"))
    p.add_argument("model",nargs="?",choices=("qwen","phi"))
    p.add_argument("arm",nargs="?",choices=("W4","W8"))
    p.add_argument("--queue",choices=QUEUES)
    a=p.parse_args()
    if a.stage=="lookup" and a.model is None:
        qual.eligibility()
        return
    if a.stage=="lock":
        legacy.lock_source(a.queue)
        return
    if a.stage not in ("lookup","lookup_retest","engineering") and not legacy.active(a.model,a.queue):
        return
    torch.set_num_threads(3)
    t=perf_counter()
    gpu.quantization_test()
    reader=gpu.Reader(a.model,a.arm)
    assert reader.revision==gpu.REVISIONS[a.model]
    print("MODEL_LOAD",a.model,a.arm,perf_counter()-t,flush=True)
    if a.stage in ("lookup","lookup_retest","engineering","full"):
        for q in (a.queue,) if a.queue else QUEUES:
            part="formal" if a.stage=="full" else a.stage
            path=ROOT/f"{q}_{part}.json"
            if path.is_file():
                gpu.score_rows(reader,a.model,a.arm,q,a.stage,read(path)["rows"],preflight=a.stage!="full")
    else:
        legacy.gpu_stage(gpu,reader,a.model,a.arm,a.stage,a.queue)


if __name__=="__main__":
    main()
