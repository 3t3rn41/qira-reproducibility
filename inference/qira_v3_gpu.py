"""Run frozen layouts, preserving printed letters and semantic indices for each view."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import os
from pathlib import Path
import time

from PIL import Image, ImageOps
import torch

from qira_v3_layouts import ABC, ARMS, CONDITIONS, MODELS, ROOT, SOURCES
from qira_v2_features import Reader
from qira_smoke import quantization_test, to_tokens, write
from run_qira_formal import read

SHARD = 8
SPOOL_LIMIT = 6 * 1024**3


def text_for(reader, row, view):
    options = "\n".join(f"{letter}. {row['options'][semantic]}" for letter, semantic in view)
    text = row["question"] + "\n" + options + "\nAnswer with a single uppercase option letter."
    if reader.key == "phi":
        return f"<|user|><|image_1|>\n{text}<|end|><|assistant|>"
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
    return reader.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def prepare_view(reader, text, image):
    ids, suffix = to_tokens(reader.processor.tokenizer, text)
    if reader.key == "qwen":
        reader.processor.tokenizer.padding_side = "left"
        batch = reader.processor(text=[text], images=[image], padding=True, return_tensors="pt")
    else:
        batch = reader.processor(text=text, images=[image], return_tensors="pt")
    assert batch.input_ids[0, -len(suffix):].tolist() == suffix
    return batch, ids


def image_for(row):
    with Image.open(row["image"]) as raw:
        return ImageOps.exif_transpose(raw).convert("RGB")


def prepare(reader, row):
    image = image_for(row)
    return {name: prepare_view(reader, text_for(reader, row, view), image)
            for name, view in row["views"].items()}


def record_view(reader, batch, row, condition, arm):
    values = reader.project(batch, collect=(arm == "W4"))
    mapping = {letter: semantic for letter, semantic in row["views"][condition]}
    forward = [mapping[letter] for letter in ABC]
    backward = [ABC[forward.index(semantic)] for semantic in range(4)]
    assert all(forward[ABC.index(letter)] == semantic for semantic, letter in enumerate(backward))
    scores = values["option_logits"]
    tied = [forward[i] for i, value in enumerate(scores) if value == max(scores)]
    first = next(i for i in row["tie_priority"] if i in tied)
    return values | {"first_semantic": first, "top_ties_semantic": sorted(tied),
                     "letter_to_semantic": forward, "semantic_to_letter": backward}


def check_repeat(first, second):
    assert {key: val for key, val in first.items() if key != "forward_seconds"} == {
        key: val for key, val in second.items() if key != "forward_seconds"}


def cache_module(reader):
    if reader.key == "phi":
        module = reader.model.model.embed_tokens_extend.image_embed
        return module, "get_img_features", ("input_image_embeds", "image_sizes", "image_attention_mask")
    return reader.model.model, "get_image_features", ("pixel_values", "image_grid_thw")


class VisionSpool:
    def __init__(self, directory):
        self.directory = directory
        self.used = sum(f.stat().st_size for f in directory.glob("*.pt"))

    def recall(self, key, original, args, kwargs):
        path = self.directory/f"{key}.pt"
        if path.is_file():
            return torch.load(path, map_location="cpu", weights_only=True).to("cuda")
        tensor = original(*args, **kwargs)
        size = tensor.numel()*tensor.element_size()
        if self.used+size < SPOOL_LIMIT:
            temp = path.with_suffix(".tmp")
            torch.save(tensor.detach().cpu().contiguous(), temp)
            temp.replace(path)
            self.used += path.stat().st_size
        return tensor


@contextmanager
def cache_vision(reader, batches, enabled, spool=None, key=None):
    if not enabled:
        yield
        return
    module, method, fields = cache_module(reader)
    initial = next(iter(batches.values()))[0]
    for loaded, _ in list(batches.values())[1:]:
        for key in fields:
            if key in initial or key in loaded:
                assert torch.equal(initial[key], loaded[key]), key
    original = getattr(module, method)
    cached = []

    def reuse(*args, **kwargs):
        if not cached:
            if spool is None:
                cached.append(original(*args, **kwargs))
            else:
                cached.append(spool.recall(key, original, args, kwargs))
        result = cached[0]
        return result.clone() if reader.key == "phi" else result

    setattr(module, method, reuse)
    try:
        yield
    finally:
        setattr(module, method, original)


def record_group(reader, batches, row, conditions, arm, cached, spool=None, key=None):
    with cache_vision(reader, batches, cached, spool, key):
        return {name: record_view(reader, batches[name], row, name, arm) for name in conditions}


def qualify_cache(reader, model, arm, spool=None):
    checks = []
    try:
        for source in SOURCES:
            cohort = f"{source}_pilot"
            examples = read(ROOT/f"{cohort}.json")["rows"]
            archived = ROOT/"scores"/cohort/model/arm/"00000.json"
            for j, (row, ref) in enumerate(zip(examples[:2], read(archived)["records"][:2])):
                assert row["sample_id"] == ref["sample_id"]
                new = record_group(reader, prepare(reader, row), row, CONDITIONS, arm, True,
                                   spool, f"qualification_{source}_{j}")
                old = ref["views"]
                for view in CONDITIONS:
                    check_repeat(old[view], new[view])
                checks.append({"sample_id": row["sample_id"], "source": source, "views": 4,
                               "archived_forward_seconds": sum(r["forward_seconds"] for r in old.values()),
                               "replayed_forward_seconds": sum(r["forward_seconds"] for r in new.values())})
    except (AttributeError, AssertionError, RuntimeError) as exc:
        return {"exact": False, "checks": checks, "error": str(exc), "engine": "separate_vision"}
    return {"exact": True, "checks": checks,
            "engine": "reuse_within_image_and_precision_arms" if spool else "reuse_within_image"}


@torch.inference_mode()
def qwen_batch_trial(reader, row, singles):
    image = image_for(row)
    texts = [text_for(reader, row, row["views"][condition]) for condition in CONDITIONS]
    maps = [to_tokens(reader.processor.tokenizer, text) for text in texts]
    host = reader.processor(text=texts, images=[image]*len(texts), padding=True, return_tensors="pt")
    for seq, (_, suffix) in zip(host.input_ids, maps):
        assert seq[-len(suffix):].tolist() == suffix
    batch = {key: val.to("cuda", dtype=reader.model.dtype if key == "pixel_values" else val.dtype)
             for key, val in host.items()}
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    matrix = reader.model(**batch, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
    ids = torch.tensor([pair[0] for pair in maps], device="cuda")
    observed = matrix.gather(1, ids).cpu()
    single = torch.tensor([singles[condition]["option_logits"] for condition in CONDITIONS])
    return {"scope": "four_layout_batch_without_middle_hooks", "size": 4,
            "max_logit_delta": float((observed-single).abs().max()),
            "argmax_changes": int((observed.argmax(1) != single.argmax(1)).sum()),
            "forward_seconds": time.perf_counter()-start, "peak_gpu_bytes": torch.cuda.max_memory_allocated()}


def run(model, arm, stage):
    began = time.time()
    reader = Reader(model, arm)
    spool_path = os.environ.get("QIRA_V3_VISION_SPOOL") if model == "phi" else None
    spool = VisionSpool(Path(spool_path)) if spool_path else None
    cache = {"exact": False, "engine": "separate_vision"}
    if stage in ("calibration", "power", "confirm"):
        cache = qualify_cache(reader, model, arm, spool)
        if not cache["exact"] and spool:
            spool_failure = cache
            spool = None
            cache = qualify_cache(reader, model, arm) | {"spool_failure": spool_failure}
        write(ROOT/"cache_qualification"/stage/f"{model}_{arm}.json", cache)
        print(model, arm, "VISION_CACHE", cache["engine"], flush=True)
    sources = ("aokvqa", "visual7w") if stage in ("power", "confirm") else SOURCES
    paths = [ROOT/"lookup.json"] if stage == "lookup" else [ROOT/f"{source}_{stage}.json" for source in sources]
    for path in paths:
        manifest = read(path)
        rows = manifest["rows"]
        folder = ROOT/"scores"/path.stem/model/arm
        if stage == "lookup":
            first = rows[0]
            prepared = prepare(reader, first)
            singles = {condition: record_view(reader, prepared[condition], first, condition, arm)
                       for condition in CONDITIONS}
            replay = prepare(reader, first)
            for condition in CONDITIONS:
                check_repeat(singles[condition], record_view(reader, replay[condition], first, condition, arm))
            batch_result = qwen_batch_trial(reader, first, singles) if model == "qwen" else {
                "scope": "single_image_phi_processor_and_matched_v1_runtime", "size": 1}
            write(folder/"PREFLIGHT.json", {"repeat_views": 4, "repeat_exact": True, "batch_trial": batch_result,
                                           "selected_batch_size": 1, "model_revision": reader.revision,
                                           "model": model, "arm": arm})
        with ThreadPoolExecutor(max_workers=1) as cpu:
            for start in range(0, len(rows), SHARD):
                group = rows[start:start+SHARD]
                file = folder/f"{start:05d}.json"
                if file.exists():
                    prior = read(file)
                    assert prior["revision"] == reader.revision
                    assert [record["sample_id"] for record in prior["records"]] == [r["sample_id"] for r in group]
                    assert prior["arm"] == arm and prior["model"] == model
                    continue
                pending = cpu.submit(prepare, reader, group[0])
                shard = []
                torch.cuda.reset_peak_memory_stats()
                for i, row in enumerate(group):
                    batches = pending.result()
                    if i+1 < len(group):
                        pending = cpu.submit(prepare, reader, group[i+1])
                    shard.append({"sample_id": row["sample_id"], "image_group_id": row["image_group_id"],
                                  "views": record_group(reader, batches, row, manifest["conditions"], arm,
                                                        cache["exact"], spool, f"{path.stem}_{start+i:05d}")})
                write(file, {"revision": reader.revision, "model": model, "arm": arm, "records": shard,
                              "peak_gpu_bytes": torch.cuda.max_memory_allocated(), "vision_engine": cache["engine"]})
                print(model, arm, path.stem, start+len(group), "/", len(rows), flush=True)
        write(folder/"COMPLETE.json", {"groups": len(rows), "views": manifest["conditions"], "batch_size": 1,
                                       "revision": reader.revision, "wall_seconds_since_loading": time.time()-began,
                                       "quantized_modules": reader.modules})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("stage", choices=("lookup", "pilot", "calibration", "power", "confirm"))
    args = parser.parse_args()
    torch.set_num_threads(3)
    quantization_test()
    run(args.model, args.arm, args.stage)
