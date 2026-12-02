"""Freeze v4 human-supported pairs and independent image-group partitions."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import argparse
from io import BytesIO
import itertools
import json
from pathlib import Path
import re
import tarfile
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps

import qira_v3_new_data as history
from qira_v3_layouts import ABC, CONDITIONS, canon, crossed, eligible_text, write_locked
from run_qira_formal import read

ROOT = Path("formal/rank_v4")
V3 = Path("formal/rank_v3")
OLD = Path("formal/rank")
INTAKE = ROOT/"intake"
SEED = 2026111904
SOURCES = ("aokvqa", "visdial")
VIEWS = [*CONDITIONS, "canonical"]
SIZES = (256, 384, 512, 640)
POSITION = re.compile(r"\b(?:above|below) (?:options?|choices?)|\b(?:options?|choices?) (?:above|below|[1-4])\b|"
                      r"\b(?:first|second|third|fourth|last|top|bottom) (?:option|choice|line)\b", re.I)


def stream(source, part):
    return np.random.default_rng(np.random.SeedSequence([SEED, source, part]))


def choices_ok(question, options):
    return (all(isinstance(s, str) for s in [question, *options]) and len(options) == 4
            and eligible_text({"question": question, "options": options})
            and not any(POSITION.search(value) for value in [question, *options]))


def signature(question, options):
    return canon(question), tuple(sorted(map(canon, options)))


def cocodata():
    with tarfile.open(V3/"intake/aokvqa.tar.gz") as source:
        return [json.load(source.extractfile(f"aokvqa_v1p0_{split}.json")) for split in ("train", "val")]


def flickr_map(relevant):
    table = {}
    with ZipFile("formal/data/coco/annotations.zip") as archive:
        for split in ("train", "val"):
            with archive.open(f"annotations/captions_{split}2017.json") as stream_:
                records = json.load(stream_)["images"]
            for row in records:
                if row["id"] in relevant:
                    match = re.search(r"/(\d+)_\w+\.jpg", row["flickr_url"])
                    if match:
                        table[int(row["id"])] = "flickr:"+match[1]
    return table


def prior_bank(val, candidates):
    pixels, questions, options, coco_ids, _ = history.collect_exposures()
    coco_ids.update(int(r["image_id"]) for r in val)
    excluded = set()
    images = set()
    previous_n = Counter()
    for path in sorted([*V3.glob("*_power.json"), *V3.glob("*_reserve.json"), *V3.glob("*_confirm.json")]):
        seen = read(path)["rows"]
        previous_n[path.stem] = len(seen)
        for row in seen:
            excluded.update(row["upstream_ids"])
            images.add(Path(row["image"]))
            option_key = signature(row["question"], row["options"])
            options.add(option_key)
            if len(option_key[0].split()) >= 7:
                questions.add(option_key[0])
    coco_ids.update(int(id_[5:]) for id_ in excluded if id_.startswith("coco:"))
    flickr = flickr_map(coco_ids | {r["image_id"] for r in candidates})
    excluded.update(f"coco:{i}" for i in coco_ids)
    excluded.update(flickr[i] for i in coco_ids if i in flickr)
    def proj(path):
        with Image.open(path) as photo:
            return history.thumb(ImageOps.exif_transpose(photo).convert("RGB"))
    with ThreadPoolExecutor(max_workers=20) as pool:
        seen_pixels = list(pool.map(proj, sorted(images)))
    before = {"older_registered_thumbnails": len(pixels), "v3_registered_distinct_image_paths": len(images),
              "history_excluded_identities": len(excluded), "v3_by_partition": dict(previous_n),
              "coco_ids_with_flickr_mapping": len(flickr)}
    return np.concatenate([pixels, np.stack(seen_pixels)]), questions, options, excluded, flickr, before


def aok_candidates(train):
    receipt = Counter(records=len(train))
    raw_matches = []
    for row in train:
        direct = row["direct_answers"]
        if len(direct) != 10:
            receipt["not_exactly_10_open_answers"] += 1
            continue
        original = row["choices"]
        gold = row["correct_choice_idx"]
        if not isinstance(gold, int) or not 0 <= gold < len(original):
            receipt["invalid_original_key"] += 1
            continue
        if len(original) != 4 or len(set(map(canon, original))) != 4 or not all(map(canon, original)):
            receipt["invalid_options"] += 1
            continue
        votes = Counter(map(canon, direct))
        pairs = [(i, j, votes[canon(original[i])], 0) for i, j in itertools.permutations(range(4), 2)
                 if i != gold and j != gold and votes[canon(original[i])] >= 2 and votes[canon(original[j])] == 0]
        if not pairs:
            continue
        raw_matches.append(row | {"pairs": pairs})
    receipt["qualifying_vote_questions_before_history"] = len(raw_matches)
    receipt["qualifying_vote_images_before_history"] = len({r["image_id"] for r in raw_matches})
    return raw_matches, receipt


def eligible_aok(rows, keys, denied, flickr, counters):
    pending = defaultdict(list)
    for row in rows:
        group = int(row["image_id"])
        identities = [f"coco:{group}"]
        if group in flickr:
            identities.append(flickr[group])
        label = signature(row["question"], row["choices"])
        if any(i in denied for i in identities):
            counters["history_id_question_count"] += 1
            continue
        if not choices_ok(row["question"], row["choices"]):
            counters["position_or_option_question_count"] += 1
            continue
        if label[0] in keys[0] or label in keys[1]:
            counters["history_text_question_count"] += 1
            continue
        pending[group].append({"source": "aokvqa", "image_id": group, "sample_id": row["question_id"],
            "upstream_ids": identities, "question": row["question"], "options": row["choices"],
            "gold": row["correct_choice_idx"], "pairs": row["pairs"],
            "url": f"{history.COCO}/train2017/{group:012d}.jpg"})
    counters["images_after_metadata_filters"] = len(pending)
    choose, pair_rng = stream(0, 100), stream(0, 101)
    results = []
    for group in sorted(pending):
        questions = sorted(pending[group], key=lambda r: r["sample_id"])
        row = questions[choose.integers(len(questions))]
        pairs = row.pop("pairs")
        row["pair"] = pairs[pair_rng.integers(len(pairs))]
        row["construct_indices"] = list(range(4))
        results.append(row)
    return results


def normalized_vis_choices(answers, option_ids, ratings, original, original_index):
    assert option_ids[original_index] == original
    standard = canon(answers[original])
    if not standard:
        return {}, [], []
    groups = defaultdict(list)
    for i, (answer, rating) in enumerate(zip(option_ids, ratings)):
        name = canon(answers[answer])
        if name and name != standard:
            groups[name].append((i, float(rating)))
    distinct = {key: value[0] for key, value in groups.items() if len({v[1] for v in value}) == 1}
    high = sorted([(pos, score) for pos, score in distinct.values() if score >= .60])
    low = sorted([(pos, score) for pos, score in distinct.values() if score <= .20])
    return distinct, high, low


def visdial_rows(keys, denied):
    with ZipFile(INTAKE/"dialogs") as archive:
        name = next(n for n in archive.namelist() if Path(n).name == "visdial_1.0_val.json")
        data = json.loads(archive.read(name))["data"]
    ratings = read(INTAKE/"dense")
    annotations = defaultdict(list)
    for row in ratings:
        assert len(row["gt_relevance"]) == 100
        annotations[row["image_id"]].append(row)
    counters = Counter(dialog_images=len(data["dialogs"]), dense_rows=len(ratings))
    assert len(data["dialogs"]) == len(annotations) == 2064
    questions, answers = data["questions"], data["answers"]
    pick_question, pick_pair, pick_other = (stream(1, i) for i in (100, 101, 102))
    rows = []
    for dialog in sorted(data["dialogs"], key=lambda row: row["image_id"]):
        identity = f"visdial-val:{dialog['image_id']}"
        identities = [identity]
        for key in ("flickr_id", "coco_id"):
            if dialog.get(key) is not None:
                identities.append(key.removesuffix("_id")+f":{dialog[key]}")
        if any(i in denied for i in identities):
            counters["history_id_image_count"] += 1
            continue
        candidates = []
        for ann in sorted(annotations[dialog["image_id"]], key=lambda r: r["round_id"]):
            t = ann["round_id"]-1
            target = dialog["dialog"][t]
            q = questions[target["question"]]
            if POSITION.search(q):
                continue
            options = target["answer_options"]
            distinct, high, low = normalized_vis_choices(
                answers, options, ann["gt_relevance"], target["answer"], target["gt_index"])
            pairs = [(hi, lo, h, l) for hi, h in high for lo, l in low if h-l >= .4-1e-12]
            if not pairs or len(distinct) < 3:
                continue
            candidates.append((t, target, q, options, distinct, pairs))
        if not candidates:
            counters["no_valid_dense_pair"] += 1
            continue
        counters["qualifying_dense_images_before_text_filter"] += 1
        t, target, q, indices, distinct, pairs = candidates[pick_question.integers(len(candidates))]
        hi, lo, h, l = pairs[pick_pair.integers(len(pairs))]
        remaining = sorted(pos for pos, _ in distinct.values() if pos not in (hi, lo))
        fourth = remaining[pick_other.integers(len(remaining))]
        chosen = [target["gt_index"], hi, lo, fourth]
        options = [answers[indices[position]] for position in chosen]
        if not choices_ok(q, options):
            counters["position_or_option_image_count"] += 1
            continue
        archive_history = [[questions[r["question"]], answers[r["answer"]]] for r in dialog["dialog"][:t]]
        caption = dialog["caption"]
        prefix = "\n".join([f"Image caption: {caption}", "Dialogue history:",
                            *(f"Q: {question}\nA: {answer}" for question, answer in archive_history),
                            f"Current question: {q}?".replace("??", "?")])
        if signature(q, options) in keys[1] or canon(prefix) in keys[0]:
            counters["history_text_image_count"] += 1
            continue
        rows.append({"source": "visdial", "image_id": dialog["image_id"], "sample_id": f"{dialog['image_id']}_{t+1}",
                     "question": prefix, "options": options, "gold": 0, "pair": [1, 2, h, l],
                     "upstream_ids": identities, "construct_indices": chosen,
                     "round": t+1, "caption": caption, "history_rounds": archive_history, "current_question": q})
    counters["images_after_metadata_filters"] = len(rows)
    return rows, counters


def extract_vis(rows):
    root = INTAKE/"photos"/"visdial"
    root.mkdir(parents=True, exist_ok=True)
    with ZipFile(INTAKE/"images") as archive:
        names = {int(Path(n).stem.rsplit("_", 1)[1]): n for n in archive.namelist()
                 if Path(n).suffix.lower() == ".jpg" and not n.startswith("__MACOSX/")}
        assert len(names) == 2064
        output = []
        for row in rows:
            source = names.get(row["image_id"])
            if source is None:
                continue
            path = root/f"{row['image_id']}.jpg"
            data = path.read_bytes() if path.is_file() else archive.read(source)
            with Image.open(BytesIO(data)) as image:
                pixels = history.thumb(ImageOps.exif_transpose(image).convert("RGB"))
            if not path.is_file():
                temp = path.with_suffix(".part")
                temp.write_bytes(data)
                temp.replace(path)
            output.append((row | {"image": str(path)}, pixels))
    return output


def aok_image(row):
    history.WORK = INTAKE/"aok_download"
    return history.fetch_photo(row)


def balanced_layouts(n, rng):
    nine = list(itertools.product("ABC", range(3)))
    return [nine[i] for _ in range((n+8)//9) for i in rng.permutation(9)][:n]


def new_rows(rows, index, part):
    direction = stream(index, 200+part)
    designated = stream(index, 300+part)
    scope = stream(index, 400+part)
    canonical = stream(index, 500+part)
    tie = stream(index, 600+part)
    inputs, keys = [], {}
    for row, (k, r) in zip(rows, balanced_layouts(len(rows), designated)):
        old_order = sorted(range(4), key=lambda i: canon(row["options"][i]))
        texts = [row["options"][i] for i in old_order]
        hi, lo, high_support, low_support = row["pair"]
        hi, lo = old_order.index(hi), old_order.index(lo)
        x, y = (hi, lo) if direction.integers(2) == 0 else (lo, hi)
        others = [int(i) for i in scope.permutation(4) if i not in (x, y)]
        letters = [str(l) for l in scope.permutation([l for l in "ABC" if l != k])]
        rest = dict(zip([i for i in range(3) if i != r], zip(letters, others)))
        views = crossed(x, y, k, r, rest)
        views["canonical"] = [[l, int(index)] for l, index in zip(ABC, canonical.permutation(4))]
        output = {k: row[k] for k in ("image_id", "sample_id", "source", "image", "upstream_ids", "question")}
        output |= {"image_group_id": row["upstream_ids"][0], "options": texts,
                   "K": k, "r_zero_based": r, "x": x, "y": y, "views": views,
                   "tie_priority": list(map(int, tie.permutation(4)))}
        if "round" in row:
            output |= {name: row[name] for name in ("round", "caption", "history_rounds", "current_question")}
        inputs.append(output)
        keys[row["sample_id"]] = {"gold": old_order.index(row["gold"]), "high": hi, "low": lo,
                                      "high_support": high_support, "low_support": low_support,
                                      "construct_indices": [row["construct_indices"][i] for i in old_order]}
    return inputs, keys


def freeze(rows, receipts, reference, relations):
    by_source = {source: [row for row in rows if row["source"] == source] for source in SOURCES}
    capacities = {}
    for i, source in enumerate(SOURCES):
        selected = by_source[source]
        rng = stream(i, 700)
        selected = [selected[j] for j in rng.permutation(len(selected))]
        power, reserve = selected[:128], selected[128:]
        for j, (name, chosen) in enumerate((("power", power), ("reserve", reserve))):
            inference, keys = new_rows(chosen, i, j)
            write_locked(ROOT/f"{source}_{name}.json", {"rows": inference, "conditions": VIEWS, "stage": name})
            write_locked(INTAKE/f"{source}_{name}_keys.json", keys)
        capacities[source] = {"power": len(power), "reserve": len(reserve), "independent_groups": len(selected)}
    support = [n for n in SIZES if all(c["power"] == 128 and c["reserve"] >= n for c in capacities.values())]
    write_locked(ROOT/"SUPPORT.json", {"status": "INPUTS_READY" if support else "HOLD_SUPPORT",
        "seed": SEED, "reference": reference, "sample_funnels": receipts, "capacities": capacities,
        "available_confirm_sizes": support, "thumbnail_mad_limit": 3.0})
    write_locked(ROOT/"IDENTITY_RELATIONS.json", relations)
    print(capacities, support, flush=True)


def main(aok_only=False):
    train, val = cocodata()
    initial, aok_stats = aok_candidates(train)
    pixels, questions, options, denied, flickr, reference = prior_bank(val, initial)
    src_aok = eligible_aok(initial, (questions, options), denied, flickr, aok_stats)
    print("A-OKVQA metadata", dict(aok_stats), flush=True)
    with ThreadPoolExecutor(max_workers=24) as pool:
        aok = [value for value in pool.map(aok_image, src_aok) if value is not None]
    aok_stats["image_unavailable"] = len(src_aok)-len(aok)
    if aok_only:
        print("A-OKVQA images ready", len(aok), flush=True)
        return
    source_vis, vis_stats = visdial_rows((questions, options), denied)
    print("VisDial metadata", dict(vis_stats), flush=True)
    vis = extract_vis(source_vis)
    vis_stats["image_unavailable"] = len(source_vis)-len(vis)
    group_records = [row for row, _ in [*aok, *vis]]
    thumbnails = np.stack([point for _, point in [*aok, *vis]])
    near = history.close_pairs(thumbnails)
    old_near = history.close_pairs(thumbnails, pixels)
    partitions, blocked = history.shared_components(group_records, near, old_near)
    receipts = {"aokvqa": aok_stats, "visdial": vis_stats}
    survivor, relations = [], []
    for base, cluster in partitions.items():
        representative = min(cluster, key=lambda i: (i % 2, group_records[i]["sample_id"]))
        if base in blocked:
            for index in cluster:
                receipts[group_records[index]["source"]]["historical_pixel_component"] += 1
        else:
            survivor.append(group_records[representative])
            for index in cluster:
                if index != representative:
                    receipts[group_records[index]["source"]]["new_duplicate_component"] += 1
        if len(cluster) > 1 or base in blocked:
            relations.append({"history_overlap": base in blocked,
                              "members": [group_records[index]["upstream_ids"] for index in cluster]})
    freeze(survivor, receipts, reference, relations)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--aok-only", action="store_true")
    main(parser.parse_args().aok_only)
