"""Read two intermediate option projections during locked v1 W4 scoring."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from qira_smoke import load, prompt_for, quantization_test, score, to_tokens, write
from run_qira_formal import read

COHORTS = ("mmt_confirm", "seed_v1_confirm", "mmt_dev", "seed_v1_dev")
H1 = Path("formal/rank")
ROOT = Path("formal/rank_v2")
SHARD = 16


def prepare(processor, key, row):
    with Image.open(row["image"]) as raw:
        image = raw.convert("RGB")
    text = prompt_for(key, processor, row)
    ids, suffix = to_tokens(processor.tokenizer, text)
    if key == "qwen":
        processor.tokenizer.padding_side = "left"
        batch = processor(text=[text], images=[image], padding=True, return_tensors="pt")
    else:
        batch = processor(text=text, images=[image], return_tensors="pt")
    assert batch.input_ids[0, -len(suffix):].tolist() == suffix
    return batch, ids


class Reader:
    def __init__(self, key, arm):
        self.key = key
        self.model, self.processor, self.modules = load(key, arm)
        self.revision = read(Path("stage") / f"{key}.json")["revision"]
        self.decoder = self.model.model.language_model if key == "qwen" else self.model.model
        count = len(self.decoder.layers)
        self.blocks = (count // 2, 3 * count // 4)
        self.head = self.model.get_output_embeddings()

    @torch.inference_mode()
    def project(self, prepared, collect=True):
        host, ids = prepared
        batch = {name: value.to("cuda", dtype=self.model.dtype if name in {
            "pixel_values", "input_image_embeds"} else value.dtype)
            for name, value in host.items() if value is not None}
        candidate_ids = torch.tensor(ids, device="cuda")
        middle = []

        def hook(_layer, _inputs, output):
            hidden = output[0] if isinstance(output, (tuple, list)) else output
            middle.append(hidden[:, -1, :].clone())

        hooks = [self.decoder.layers[block-1].register_forward_hook(hook)
                 for block in self.blocks] if collect else []
        kwargs = {"logits_to_keep": 1} if self.key == "qwen" else {"num_logits_to_keep": 1}
        start = time.perf_counter()
        try:
            final = self.model(**batch, use_cache=False, **kwargs).logits[:, -1, :].float()
        finally:
            for handle in hooks:
                handle.remove()
        assert len(middle) == (len(self.blocks) if collect else 0)
        bias = self.head.bias
        weight = self.head.weight.index_select(0, candidate_ids)
        projections = [F.linear(self.decoder.norm(hidden), weight,
                                None if bias is None else bias.index_select(0, candidate_ids)).float()
                       for hidden in middle]
        values = torch.cat([final.index_select(1, candidate_ids), *projections,
                            final.logsumexp(-1, keepdim=True)], dim=1)[0].cpu().tolist()
        assert np.isfinite(values).all()
        return {"option_token_ids": ids, "option_logits": values[:4],
                "middle_logits": [values[4:8], values[8:12]] if collect else [],
                "full_log_normalizer": values[-1], "forward_seconds": time.perf_counter()-start}


def verify(record, reference):
    for field in ("option_token_ids", "option_logits", "full_log_normalizer"):
        if record[field] != reference[field]:
            raise ValueError((record.get("sample_id"), field, record[field], reference[field]))


def archive_shard(name, key, reader, start, rows):
    prior = read(H1 / "scores" / f"{name}_{key}_W4" / f"{start:05d}.json")
    assert prior["model_revision"] == reader.revision and prior["quantized_modules"] == reader.modules
    assert [r["sample_id"] for r in prior["records"]] == [r["sample_id"] for r in rows]
    return prior["records"]


def old_replay(key):
    reader = Reader(key, "W4")
    cohorts = {name: read(H1 / f"{name}.json")["rows"] for name in COHORTS}
    groups = [r["image_group_id"] for rows in cohorts.values() for r in rows]
    assert len(groups) == len(set(groups)) == 1424
    checks = []
    for name, rows in cohorts.items():
        archived = archive_shard(name, key, reader, 0, rows[:SHARD])[0]
        row = rows[0]
        [(ids, logits, norm)], seconds = score(reader.model, reader.processor, key, [row])
        base = {"option_token_ids": ids, "option_logits": logits, "full_log_normalizer": norm}
        verify(base, archived)
        prepared = prepare(reader.processor, key, row)
        without = reader.project(prepared, collect=False)
        first = reader.project(prepared)
        second = reader.project(prepared)
        verify(without, base)
        verify(first, base)
        verify(second, first)
        assert first["middle_logits"] == second["middle_logits"]
        checks.append({"cohort": name, "sample_id": row["sample_id"],
                       "v1_forward_seconds": seconds, "hook_forward_seconds": second["forward_seconds"]})
    write(ROOT / f"OLD_PREFLIGHT_{key}.json",
          {"status": "PASS", "model_revision": reader.revision, "blocks_1based": reader.blocks,
           "batch_size": 1, "checks": checks})
    print(key, "PREFLIGHT_PASS", reader.blocks, flush=True)
    with ThreadPoolExecutor(max_workers=1) as cpu:
        for name, rows in cohorts.items():
            folder = ROOT / "old_features" / f"{name}_{key}"
            for start in range(0, len(rows), SHARD):
                block = rows[start:start+SHARD]
                archive = archive_shard(name, key, reader, start, block)
                shard = folder / f"{start:05d}.json"
                if shard.exists():
                    saved = read(shard)
                    assert saved["model_revision"] == reader.revision
                    assert saved["blocks_1based"] == list(reader.blocks)
                    assert [r["sample_id"] for r in saved["records"]] == [r["sample_id"] for r in archive]
                    for record, reference in zip(saved["records"], archive):
                        verify(record, reference)
                    continue
                pending = cpu.submit(prepare, reader.processor, key, block[0])
                records = []
                torch.cuda.reset_peak_memory_stats()
                for i, (row, reference) in enumerate(zip(block, archive)):
                    ready = pending.result()
                    if i + 1 < len(block):
                        pending = cpu.submit(prepare, reader.processor, key, block[i+1])
                    record = {field: row[field] for field in ("source", "sample_id", "image_group_id")}
                    record.update(reader.project(ready))
                    verify(record, reference)
                    records.append(record)
                write(shard, {"records": records, "model_revision": reader.revision,
                              "blocks_1based": reader.blocks, "batch_size": 1,
                              "peak_gpu_bytes": torch.cuda.max_memory_allocated()})
                print(key, name, start+len(block), "/", len(rows), flush=True)
            write(folder / "COMPLETE.json", {"rows": len(rows), "model_revision": reader.revision,
                                           "blocks_1based": reader.blocks, "batch_size": 1})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["qwen", "phi"])
    args = parser.parse_args()
    torch.set_num_threads(3)
    quantization_test()
    old_replay(args.model)
