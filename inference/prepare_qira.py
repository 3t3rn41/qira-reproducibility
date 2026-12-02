"""Select native four-choice public cases for engineering qualification."""
import ast
import base64
import csv
import fcntl
from io import BytesIO
import json
from pathlib import Path
import random
import sys
from zipfile import ZipFile

from PIL import Image

DATA = Path("data/qira")
LETTERS = "ABCD"


def seed_rows():
    rows = json.loads((DATA / "seed.json").read_text(encoding="utf8"))
    if isinstance(rows, dict):
        rows = rows["questions"]
    with ZipFile(DATA / "seed.zip") as archive:
        paths = {Path(name).name: name for name in archive.namelist() if not name.endswith("/")}
        for i, row in enumerate(rows):
            name = row["data_id"]
            if not isinstance(name, str) or Path(name).name not in paths:
                continue
            options = [row.get("choice_" + letter) for letter in LETTERS]
            yield str(row.get("question_id", i)), row["question"], options, row["answer"], name, archive.read(
                paths[Path(name).name])


def math_rows():
    import pyarrow.parquet as pq
    for batch in pq.ParquetFile(DATA / "mathvista.parquet").iter_batches(batch_size=32):
        for row in batch.to_pylist():
            options = row.get("choices")
            answer = row["answer"]
            if not options or len(options) != 4 or options.count(answer) != 1:
                continue
            image = row["decoded_image"]
            yield str(row["pid"]), row["question"], options, LETTERS[options.index(answer)], (
                row.get("image") or image["path"] or str(row["pid"])), image["bytes"]


def tsv_rows(source):
    csv.field_size_limit(32 * 1024 * 1024)
    path = DATA / (source + ".tsv")
    if not path.exists() and "--available" in sys.argv:
        path = path.with_suffix(".tsv.part")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            image = row.get("image") or ""
            if source == "mmt" and image.startswith("["):
                try:
                    candidates = ast.literal_eval(image)
                except (ValueError, SyntaxError):
                    continue
                if not isinstance(candidates, list) or len(candidates) != 1 or not isinstance(candidates[0], str):
                    continue
                image = candidates[0]
            if len(image) < 120:
                continue
            if row.get("E") not in ("", None, "nan"):
                continue
            try:
                image = base64.b64decode(image, validate=True)
            except ValueError:
                continue
            question = row.get("question", "")
            hint = row.get("hint")
            if hint and hint != "nan":
                question = hint + "\n" + question
            yield str(row["index"]), question, [row.get(letter) for letter in LETTERS], row["answer"], (
                row.get("image_path") or str(row["index"])), image


def prepare(source, reader):
    target = DATA / source
    target.mkdir(exist_ok=True)
    values, gold = [], {}
    seen_names, seen_images = set(), set()
    for identifier, question, options, answer, group, raw_image in reader():
        if not question or not isinstance(answer, str) or len(answer) != 1 or answer not in LETTERS or group in seen_names:
            continue
        if len(options) != 4 or any(not isinstance(o, str) or not o.strip() for o in options):
            continue
        if len({o.strip().casefold() for o in options}) != 4:
            continue
        try:
            image = Image.open(BytesIO(raw_image)).convert("RGB")
        except (OSError, TypeError):
            continue
        # Compare public smoke image bytes for exact duplicates.
        if raw_image in seen_images:
            continue
        seen_images.add(raw_image)
        seen_names.add(group)
        path = target / f"{len(values):04d}.jpg"
        image.save(path, quality=95)
        values.append({"source": source, "sample_id": identifier, "image_group_id": source + ":" + str(group),
                       "image": str(path), "question": question, "options": options})
        gold[identifier] = answer
        if len(values) == 128:
            break
    random.Random(20261119).shuffle(values)
    assert len(values) >= {"mmt": 96, "seed": 64}.get(source, 32), (source, len(values))
    for name, obj in (("public_gold.json", gold), ("public_inputs.json", values)):
        path = target / name
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8")
        tmp.replace(path)
    print(source, len(values), flush=True)


if __name__ == "__main__":
    source = sys.argv[1]
    target = DATA / source
    target.mkdir(exist_ok=True)
    with (target / ".prepare.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not all((target / f"public_{kind}.json").is_file() for kind in ("gold", "inputs")):
            prepare(source, {"mathvista": math_rows, "seed": seed_rows}.get(source, lambda: tsv_rows(source)))
