"""Screen public images against previous exposures and build segmented input pools."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from pathlib import Path
import random
import re
import unicodedata
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps
from scipy.spatial.distance import cdist

from prepare_qira import math_rows, seed_rows, tsv_rows

ROOT = Path("formal")
ABC = "ABCD"
MAX_MAD = 3.0


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    temp.replace(path)


def canonical(value):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", value).casefold()))


def thumb(image):
    return np.frombuffer(image.resize((8, 8), Image.Resampling.BOX).tobytes(), np.uint8)


def seed_v1_rows():
    path = ROOT / "data"
    payload = json.loads((path / "seed_v1.json").read_text(encoding="utf8"))
    rows = payload["questions"] if isinstance(payload, dict) else payload
    with ZipFile(path / "seed_v1.zip") as bundle:
        index = {Path(n).name: n for n in bundle.namelist() if not n.endswith("/")}
        for row in rows:
            name = row.get("data_id")
            if not isinstance(name, str) or Path(name).name not in index:
                continue
            if row.get("data_type") != "image":
                continue
            yield str(row["question_id"]), row["question"], [row.get("choice_" + a.lower()) for a in ABC], (
                row.get("answer")), Path(name).stem, bundle.read(index[Path(name).name])


def normalized_id(source, ident):
    if source == "mmbench" and ident.isdecimal():
        return str(int(ident) % 1000000)
    return str(ident).lstrip("0")


def filter_historical(ref, candidates):
    if not len(ref):
        return np.zeros(len(candidates), dtype=bool)
    chunk_size = 64
    with ThreadPoolExecutor(max_workers=8) as pool:
        parts = list(pool.map(lambda start: (cdist(candidates[start:start+chunk_size], ref,
                                                   metric="cityblock").min(axis=1) <= MAX_MAD*192),
                              range(0, len(candidates), chunk_size)))
    return np.concatenate(parts)


def exclusion_bank():
    info = json.loads(Path("formal_qira_history.json").read_text(encoding="utf8"))
    pixels = [np.frombuffer(base64.b64decode(row), np.uint8) for row in info["registered_thumbnails"]]
    texts = {canonical(s) for s in info["registered_question_text"] if len(canonical(s).split()) >= 7}
    smoke_paths = sorted(Path("data/qira").glob("*/public_inputs.json"))
    for path in smoke_paths:
        for row in json.loads(path.read_text(encoding="utf8")):
            texts.add(canonical(row["question"]))
            with Image.open(row["image"]) as image:
                pixels.append(thumb(image.convert("RGB")))
    return info, np.stack(pixels).astype(np.float64), texts


def prepare(source, maximum):
    history, bank, exposed_text = exclusion_bank()
    ids = history["sample_ids"].get(source, [])
    denied_ids = {normalized_id(source, row["sample_id"].rsplit("_", 1)[-1]) for row in ids}
    denied_groups = {row["group_id"] for row in ids}
    reader = {"mmt": lambda: tsv_rows("mmt"), "mmbench": lambda: tsv_rows("mmbench"),
              "mathvista": math_rows, "seed": seed_rows, "seed_v1": seed_v1_rows}[source]
    records, signatures = [], []
    counts = dict(raw=0, previous_id_or_text=0, invalid=0, image_error=0)
    for ident, question, options, answer, group, raw in reader():
        counts["raw"] += 1
        text = canonical(question)
        if normalized_id(source, ident) in denied_ids or str(group) in denied_groups or text in exposed_text:
            counts["previous_id_or_text"] += 1
            continue
        if answer not in list(ABC) or not text or len(options) != 4:
            counts["invalid"] += 1
            continue
        if not all(isinstance(v, str) and canonical(v) for v in options) or len(set(map(canonical, options))) != 4:
            counts["invalid"] += 1
            continue
        try:
            with Image.open(BytesIO(raw)) as image:
                signature = thumb(ImageOps.exif_transpose(image).convert("RGB"))
        except (TypeError, OSError, ValueError):
            counts["image_error"] += 1
            continue
        records.append((ident, question, options, answer, str(group), raw))
        signatures.append(signature)
    assert records
    pixels = np.asarray(signatures, dtype=np.float64)
    old = filter_historical(bank, pixels)
    counts["prior_pixel_near_match"] = int(old.sum())
    order = sorted(np.flatnonzero(~old), key=lambda i: (records[i][0], i))
    random.Random(19112026).shuffle(order)
    live = np.asarray(order)
    live_pixels = pixels[live]
    keep = np.ones(len(live), dtype=bool)
    selected = []
    used_images, used_ids = set(), set()
    for i, index in enumerate(live):
        if not keep[i]:
            continue
        ident, _, _, _, group, _ = records[index]
        if ident in used_ids or group in used_images:
            continue
        used_ids.add(ident)
        used_images.add(group)
        selected.append(index)
        if len(selected) == maximum:
            break
        remains = np.flatnonzero(keep[i+1:])+i+1
        near = np.sum(np.abs(live_pixels[remains] - live_pixels[i]), axis=1) <= MAX_MAD*192
        keep[remains[near]] = False
    folder = ROOT / "pools" / source
    images = folder / "images"
    images.mkdir(parents=True, exist_ok=True)
    indexed, gold = [], {}
    for i, pos in enumerate(selected):
        ident, question, options, answer, group, raw = records[pos]
        img = images / f"{i:05d}.jpg"
        with Image.open(BytesIO(raw)) as image:
            ImageOps.exif_transpose(image).convert("RGB").save(img, quality=95)
        indexed.append({"source": source, "sample_id": ident, "image_group_id": f"{source}:{group}",
                        "image": str(img), "question": question, "options": options})
        gold[ident] = answer
    write(folder / "gold.json", gold)
    write(folder / "inputs.json", indexed)
    np.save(folder / "pixels.npy", pixels[selected].astype(np.uint8), allow_pickle=False)
    receipt = dict(source=source, selected=len(selected), historical_thumbnail_rows=len(bank),
                   pixel_mad_max=MAX_MAD, capped=len(selected) == maximum, **counts)
    write(folder / "receipt.json", receipt)
    print(receipt, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", choices=["mmt", "mmbench", "mathvista", "seed", "seed_v1"])
    parser.add_argument("--maximum", type=int, default=3000)
    args = parser.parse_args()
    prepare(args.source, args.maximum)
