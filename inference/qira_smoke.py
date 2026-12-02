"""Record matched BF16/W8/W4 option logits for the two QIRA GPU pilots."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoProcessor

LETTERS = "ABCD"
TARGET_GROUP = 128


@torch.no_grad()
def quantize(weight, bits, group=TARGET_GROUP):
    limit = (1 << (bits - 1)) - 1
    for chunk in weight.split(128, dim=0):
        extra = (-chunk.shape[1]) % group
        padded = torch.nn.functional.pad(chunk.float(), (0, extra))
        groups = padded.reshape(len(chunk), -1, group)
        scale = groups.abs().amax(-1, keepdim=True) / limit
        normalized = groups / torch.where(scale > 0, scale, 1)
        reconstructed = torch.round(normalized).clamp(-limit, limit) * scale
        chunk.copy_(reconstructed.reshape(len(chunk), -1)[:, :chunk.shape[1]])


def quantization_test():
    m = torch.tensor([[0., 1., -3., 0., .25], [0., 0., 0., 0., 0.]], dtype=torch.bfloat16)
    expected = torch.tensor([[0., 6/7, -3., 0., .25], [0., 0., 0., 0., 0.]], dtype=m.dtype)
    quantize(m, 4, group=4)
    torch.testing.assert_close(m, expected, rtol=0, atol=0)


def load(key, arm):
    path = "models/" + key
    processor = AutoProcessor.from_pretrained(path, local_files_only=True, trust_remote_code=(key == "phi"),
                                              **({"min_pixels": 3136, "max_pixels": 262144} if key == "qwen" else {}))
    if key == "phi":
        cls = AutoModelForCausalLM
        config = AutoConfig.from_pretrained(path, local_files_only=True, trust_remote_code=True)
        config._attn_implementation = "sdpa"
        loader_options = {"torch_dtype": torch.bfloat16, "config": config}
    else:
        from transformers import AutoModelForImageTextToText
        cls = AutoModelForImageTextToText
        loader_options = {"dtype": torch.bfloat16, "attn_implementation": "eager"}
    model = cls.from_pretrained(path, local_files_only=True, trust_remote_code=(key == "phi"),
                                device_map={"": "cuda"}, **loader_options).eval()
    layer_prefix = "language_model.layers." if key == "qwen" else "model.layers."
    modules = [(name, layer) for name, layer in model.named_modules()
               if isinstance(layer, torch.nn.Linear) and layer_prefix in name and ".lora_" not in name]
    assert modules, key
    if arm != "BF16":
        for _, layer in modules:
            quantize(layer.weight, int(arm[1:]))
    torch.cuda.synchronize()
    return model, processor, [name for name, _ in modules]


def prompt_for(key, processor, row):
    choices = "\n".join(f"{letter}. {value}" for letter, value in zip(LETTERS, row["options"]))
    question = row["question"] + "\n" + choices + "\nAnswer with a single uppercase option letter."
    if key == "phi":
        return f"<|user|><|image_1|>\n{question}<|end|><|assistant|>"
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def to_tokens(tokenizer, text):
    prefix = tokenizer(text, add_special_tokens=False).input_ids
    for marker in ("", " "):
        choices = [tokenizer(text + marker + a, add_special_tokens=False).input_ids for a in LETTERS]
        if all(len(value) == len(prefix) + 1 and value[:-1] == prefix for value in choices):
            ids = [value[-1] for value in choices]
            if len(set(ids)) == 4:
                return ids, prefix[-8:]
    raise ValueError("No context-preserving, one-token candidate mapping")


@torch.inference_mode()
def score(model, processor, key, rows):
    images = [Image.open(row["image"]).convert("RGB") for row in rows]
    texts = [prompt_for(key, processor, row) for row in rows]
    mappings = [to_tokens(processor.tokenizer, text) for text in texts]
    if key == "qwen":
        processor.tokenizer.padding_side = "left"
        batch = processor(text=texts, images=images, padding=True, return_tensors="pt").to("cuda")
    else:
        assert len(rows) == 1
        batch = processor(text=texts[0], images=images, return_tensors="pt").to("cuda")
    for values, (_, suffix) in zip(batch.input_ids.tolist(), mappings):
        assert values[-len(suffix):] == suffix, (values[-len(suffix):], suffix)
    pixel_fields = {"pixel_values", "input_image_embeds"}
    batch = {name: (v.to(model.dtype) if name in pixel_fields else v)
             for name, v in batch.items() if v is not None}
    torch.cuda.synchronize()
    start = time.perf_counter()
    kwargs = {"logits_to_keep": 1} if key == "qwen" else {"num_logits_to_keep": 1}
    output = model(**batch, use_cache=False, **kwargs).logits[:, -1, :].float()
    candidate_ids = torch.tensor([ids for ids, _ in mappings], device=output.device)
    candidate = output.gather(1, candidate_ids).cpu().tolist()
    normalizers = output.logsumexp(-1).cpu().tolist()
    assert np.isfinite(candidate).all() and np.isfinite(normalizers).all()
    elapsed = time.perf_counter() - start
    return [(ids, z, norm) for (ids, _), z, norm in zip(mappings, candidate, normalizers)], elapsed


def write(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    temp.replace(path)


def run(key, arm, requests, output, batch):
    started = time.perf_counter()
    model, processor, modules = load(key, arm)
    load_seconds = time.perf_counter()-started
    revision = json.loads(Path(f"stage/{key}.json").read_text())["revision"]
    for task, source, rows in requests:
        path = output / f"{task}_{source}_{key}_{arm}.json"
        if path.exists() and json.loads(path.read_text()).get("status") == "SMOKE_COMPLETE":
            continue
        torch.cuda.reset_peak_memory_stats()
        endpoints, durations = [], []
        for idx in range(0, len(rows), batch):
            block = rows[idx:idx+batch]
            results, elapsed = score(model, processor, key, block)
            durations.append(elapsed)
            for row, (tokens, logits, normalizer) in zip(block, results):
                endpoints.append({k: row[k] for k in ("source", "sample_id", "image_group_id")} | {
                    "model_revision": revision, "arm_id": arm, "option_ids": list(LETTERS),
                    "option_token_ids": tokens, "option_logits": logits, "full_log_normalizer": normalizer})
        first, _ = score(model, processor, key, rows[:batch])
        second, _ = score(model, processor, key, rows[:batch])
        diff = float(np.max(np.abs(np.asarray([x[1] for x in first])-np.asarray([x[1] for x in second]))))
        singleton, _ = score(model, processor, key, rows[:1])
        single_diff = float(np.max(np.abs(np.asarray(singleton[0][1])-np.asarray(first[0][1]))))
        write(path, {"status": "SMOKE_COMPLETE", "model": key, "arm": arm, "torch": torch.__version__,
                     "group_size": TARGET_GROUP, "quantized_module_names": modules, "images": len(rows),
                     "quantization": "symmetric_weight_qdq_rne_language_linears", "load_seconds": load_seconds,
                     "batch_size": batch, "forward_seconds": sum(durations),
                     "p95_batch_seconds": float(np.quantile(durations, .95)), "repeat_max_logit_shift": diff,
                     "single_batch_max_logit_shift": single_diff,
                     "peak_gpu_bytes": torch.cuda.max_memory_allocated(), "records": endpoints})
        print(path, len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["qwen", "phi"])
    parser.add_argument("arm", choices=["BF16", "W8", "W4"])
    parser.add_argument("inputs", nargs="+", help="task:source")
    parser.add_argument("--batch-size", type=int, choices=[1, 4])
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    torch.set_num_threads(3)
    quantization_test()
    requests = []
    for item in args.inputs:
        task, source = item.split(":")
        values = json.loads(Path(f"data/qira/{source}/public_inputs.json").read_text(encoding="utf8"))
        selected = values[:32] if task == "qira_margin" else values[32:96] if source == "mmt" else values[:64]
        assert len(selected) >= (32 if task == "qira_margin" else 64), (task, source, len(selected))
        requests.append((task, source, selected))
    batch = args.batch_size or (4 if args.model == "qwen" else 1)
    if args.model == "phi" and batch != 1:
        parser.error("Phi uses a single image per batch for this qualification.")
    run(args.model, args.arm, requests, args.output, batch)
