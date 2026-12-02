"""Run locked score-only QIRA cohorts and resume on completed image-group shards."""
import argparse
import json
from pathlib import Path
import time

import torch

from qira_smoke import load, score, write

ARMS = ("BF16", "W8", "W4")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=["qwen", "phi"])
    p.add_argument("arm", choices=ARMS)
    p.add_argument("manifests", nargs="+", type=Path)
    args = p.parse_args()
    torch.set_num_threads(3)
    model, processor, modules = load(args.model, args.arm)
    revision = read(Path("stage") / f"{args.model}.json")["revision"]
    for manifest_path in args.manifests:
        manifest = read(manifest_path)
        if manifest["stage"] == "confirm":
            lock = read(manifest_path.with_name("CONFIRM_LOCK.json"))
            assert lock["status"] == "POWER_PASS" and lock["expected_manifests"][manifest_path.name] == len(
                manifest["rows"])
            assert lock["selected_sample_ids"][manifest_path.name] == [r["sample_id"] for r in manifest["rows"]]
        rows = manifest["rows"]
        assert len(rows) == len({row["image_group_id"] for row in rows})
        target = manifest_path.parent / "scores" / (manifest_path.stem + f"_{args.model}_{args.arm}")
        for start in range(0, len(rows), 16):
            batch = rows[start:start+16]
            shard = target / f"{start:05d}.json"
            if shard.exists():
                prior = read(shard)
                assert [r["sample_id"] for r in prior["records"]] == [r["sample_id"] for r in batch]
                assert prior["model_revision"] == revision and prior["quantized_modules"] == modules
                continue
            records = []
            torch.cuda.reset_peak_memory_stats()
            for row in batch:
                began = time.perf_counter()
                [(tokens, logits, normalizer)], gpu_seconds = score(model, processor, args.model, [row])
                records.append({k: row[k] for k in ("sample_id", "image_group_id", "source")} | {
                    "option_token_ids": tokens, "option_ids": list("ABCD"), "option_logits": logits,
                    "full_log_normalizer": normalizer, "forward_seconds": gpu_seconds,
                    "wall_seconds": time.perf_counter()-began})
            write(shard, {"model_revision": revision, "arm": args.arm, "records": records,
                          "quantized_modules": modules, "peak_gpu_bytes": torch.cuda.max_memory_allocated()})
            print(manifest_path.name, args.model, args.arm, start+len(batch), "/", len(rows), flush=True)
        write(target / "COMPLETE.json", {"rows": len(rows), "model_revision": revision,
                                        "model": args.model, "arm": args.arm, "batch_size": 1})


if __name__ == "__main__":
    main()
