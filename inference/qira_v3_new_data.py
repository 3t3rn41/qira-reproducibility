"""Build score-only new-source cohorts with image and annotation deduplication."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
import re
import tarfile
import threading
import zipfile

import numpy as np
from PIL import Image, ImageOps
import requests
from requests.adapters import HTTPAdapter
from scipy.spatial.distance import cdist
from urllib3.util.retry import Retry

from curate_formal_qira import exclusion_bank, thumb
from qira_v3_layouts import ABC, CONDITIONS, ROOT, SEED, assignments, canon, crossed, eligible_text, write_locked
from run_qira_formal import read

SOURCES = ("aokvqa", "visual7w")
WORK = ROOT/"intake"
MAX_DRAW = 3350
POWER_N = 256
FORMAL_MAX = 2048
THREADS = 24
SESSION_LOCAL = threading.local()
COCO = "https://s3.amazonaws.com/images.cocodataset.org"
EXPOSURE_CATALOGS = (
    "COCONUT_R8_DEV.json", "COCONUT_R9_CANDIDATES.json", "coco_r9_development_inputs.json",
    "data/coconut/manifest.json", "data/coconut_engineering/manifest.json", "formal/r9/coconut/manifest.json",
)


def add_coco(ids, value):
    if str(value).isdecimal():
        ids.add(int(value))


def collect_exposures():
    _, pixels, questions = exclusion_bank()
    banks = [pixels]
    known_pairs = set()
    coco_ids = set()
    used_files = set()
    for path in Path("formal/pools").glob("*/inputs.json"):
        pool = read(path)
        cache = np.load(path.with_name("pixels.npy"), allow_pickle=False)
        assert len(cache) == len(pool)
        banks.append(cache)
        for r in pool:
            question = canon(r["question"])
            known_pairs.add((question, tuple(sorted(map(canon, r["options"])))))
            if len(question.split()) >= 7:
                questions.add(question)
            for text in (str(r["image_group_id"]), str(r["image"])):
                for value in re.findall(r"\bCOCO_(?:train|val|test)20\d\d_(\d+)", text, re.I):
                    add_coco(coco_ids, value)
    for name in EXPOSURE_CATALOGS:
        path = Path(name)
        data = read(path)
        rows = data["rows"] if isinstance(data, dict) else data
        for row in rows:
            for key in ("id", "image_id", "coco_id"):
                add_coco(coco_ids, row.get(key))
            if "image" in row:
                if str(row["image"]).isdecimal():
                    add_coco(coco_ids, row["image"])
                elif Path(row["image"]).is_file():
                    used_files.add(Path(row["image"]))
            for key in ("file_name", "file"):
                filename = str(row.get(key, ""))
                name_id = re.search(r"(\d{12})\.jpg$", filename)
                if name_id:
                    add_coco(coco_ids, name_id[1])
    for root in Path("/root/autodl-tmp").glob("cqt_aok*"):
        for image in (root/"images").glob("*.jpg"):
            add_coco(coco_ids, image.stem)
            used_files.add(image)
    for path in ("data/open_images/manifest.json", "formal/r9/open_images/manifest.json"):
        for row in read(Path(path)):
            if "image" in row and Path(row["image"]).is_file():
                used_files.add(Path(row["image"]))
    def projection(path):
        with Image.open(path) as im:
            return thumb(ImageOps.exif_transpose(im).convert("RGB"))
    with ThreadPoolExecutor(max_workers=THREADS) as executor:
        banks.append(np.stack(list(executor.map(projection, sorted(used_files)))))
    return np.concatenate(banks), questions, known_pairs, coco_ids, len(used_files)


def official_annotations():
    with tarfile.open(WORK/"aokvqa.tar.gz") as bundle:
        import json
        train = json.load(bundle.extractfile("aokvqa_v1p0_train.json"))
        val = json.load(bundle.extractfile("aokvqa_v1p0_val.json"))
    with zipfile.ZipFile(WORK/"visual7w.zip") as bundle:
        visual = json.loads(bundle.read("dataset_v7w_telling.json"))["images"]
    vg_path = WORK/"vg_metadata"
    if zipfile.is_zipfile(vg_path):
        with zipfile.ZipFile(vg_path) as bundle:
            vg = json.loads(bundle.read(next(name for name in bundle.namelist() if name.endswith("image_data.json"))))
    else:
        vg = read(vg_path)
    vg_index = {int(r["image_id"]): r for r in vg}
    assert len(vg_index) > 100000
    known_val = {int(r["image_id"]) for r in val}
    aok = [{"sample_id": r["question_id"], "source": "aokvqa", "image_id": int(r["image_id"]),
            "question": r["question"], "options": r["choices"], "gold_original": r["correct_choice_idx"],
            "split": "train", "upstream_ids": [f"coco:{r['image_id']}"],
            "url": f"{COCO}/train2017/{r['image_id']:012d}.jpg"}
           for r in train if isinstance(r["correct_choice_idx"], int) and 0 <= r["correct_choice_idx"] < 4]
    seven = []
    no_upstream = 0
    for image in visual:
        original = str(image["image_id"])
        ids = [f"vg:{original}"]
        meta = vg_index.get(int(original))
        if meta is None:
            no_upstream += 1
            continue
        if meta["coco_id"] is not None:
            ids.append(f"coco:{meta['coco_id']}")
        if meta["flickr_id"] is not None:
            ids.append(f"flickr:{meta['flickr_id']}")
        image_url = meta["url"].replace("http://", "https://", 1)
        assert image_url.startswith("https://cs.stanford.edu/")
        for question in image["qa_pairs"]:
            assert str(question["image_id"]) == original
            choices = [question["answer"], *question["multiple_choices"]]
            if len(choices) != 4:
                continue
            seven.append({"sample_id": str(question["qa_id"]), "source": "visual7w", "image_id": int(original),
                          "question": question["question"], "options": choices, "gold_original": 0,
                          "split": image["split"], "upstream_ids": ids, "url": image_url})
    return (aok, seven), known_val, no_upstream


def candidate_pool(rows, questions, known_pairs, denied):
    counters = Counter()
    options = defaultdict(list)
    for row in rows:
        counters["annotation_rows"] += 1
        if any(id_ in denied for id_ in row["upstream_ids"]):
            counters["history_original_id"] += 1
            continue
        if not eligible_text(row):
            counters["presentation_or_option_filter"] += 1
            continue
        text = canon(row["question"])
        choice_key = tuple(sorted(map(canon, row["options"])))
        if text in questions or (text, choice_key) in known_pairs:
            counters["history_question_or_options"] += 1
            continue
        options[row["image_id"]].append(row)
    counters["unique_source_image_candidates"] = len(options)
    return options, counters


def fetch_photo(row):
    path = WORK/"images"/row["source"]/f"{row['image_id']:012d}.jpg"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        if not path.is_file():
            if not hasattr(SESSION_LOCAL, "connection"):
                session = requests.Session()
                session.mount("https://", HTTPAdapter(max_retries=Retry(total=2, backoff_factor=.2,
                                    status_forcelist=(429, 500, 502, 503, 504))))
                SESSION_LOCAL.connection = session
            response = SESSION_LOCAL.connection.get(row["url"], timeout=(8, 15))
            response.raise_for_status()
            data = response.content
            with Image.open(BytesIO(data)) as image:
                image.verify()
            temp = path.with_suffix(".part")
            temp.write_bytes(data)
            temp.replace(path)
        with Image.open(path) as im:
            image = ImageOps.exif_transpose(im).convert("RGB")
            pixels = thumb(image)
        return row | {"image": str(path)}, pixels
    except (OSError, requests.RequestException):
        return None


def close_pairs(pixels, reference=None):
    pixels = np.asarray(pixels, dtype=float)
    compare = np.asarray(reference, dtype=float) if reference is not None else pixels
    def between(start):
        block = cdist(pixels[start:start+64], compare, metric="cityblock")/192.
        i, j = np.where(block <= 3.)
        return [(int(a+start), int(b), float(block[a,b])) for a, b in zip(i, j)
                if reference is not None or a+start < b]
    with ThreadPoolExecutor(max_workers=16) as pool:
        return [pair for part in pool.map(between, range(0, len(pixels), 64)) for pair in part]


def shared_components(rows, pixel_pairs, history_pairs):
    parents = list(range(len(rows)))
    def find(i):
        while i != parents[i]:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    def add(i, j):
        a, b = sorted((find(i), find(j)))
        parents[b] = a
    identity = {}
    for i, row in enumerate(rows):
        keys = row["upstream_ids"]+[("question_options", canon(row["question"]),
                                   tuple(sorted(map(canon, row["options"]))))]
        for key in keys:
            add(i, identity.setdefault(key, i))
    for i, j, _ in pixel_pairs:
        add(i, j)
    historical = {find(i) for i, _, _ in history_pairs}
    grouped = defaultdict(list)
    for i in range(len(rows)):
        grouped[find(i)].append(i)
    return grouped, historical


def layout_cohort(rows, source_index, partition):
    stream = {"power": 20, "reserve": 21}[partition]
    rng = np.random.default_rng(np.random.SeedSequence([SEED, stream, source_index]))
    layout_rng = np.random.default_rng(np.random.SeedSequence([SEED, stream, source_index, 1]))
    tie_rng = np.random.default_rng(np.random.SeedSequence([SEED, stream, source_index, 2]))
    inputs, keys = [], {}
    for row, (k, r) in zip(rows, assignments(len(rows), rng)):
        ids = sorted(range(4), key=lambda i: canon(row["options"][i]))
        options = [row["options"][i] for i in ids]
        x, y, *others = map(int, rng.permutation(4))
        rest_letters = [str(l) for l in rng.permutation([l for l in "ABC" if l != k])]
        rest = dict(zip([j for j in range(3) if j != r], zip(rest_letters, others)))
        standard = [[letter, int(semantic)] for letter, semantic in zip(ABC, layout_rng.permutation(4))]
        view = crossed(x, y, k, r, rest) | {"canonical": standard}
        inputs.append({name: row[name] for name in ("sample_id", "image_group_id", "image", "question",
                                                      "source", "image_id", "upstream_ids", "split")} |
                      {"options": options, "x": x, "y": y, "K": k, "r_zero_based": r, "views": view,
                       "tie_priority": list(map(int, tie_rng.permutation(4)))})
        keys[row["sample_id"]] = ids.index(row["gold_original"])
    return inputs, keys


def main():
    old_pixels, old_questions, old_options, coco, old_files = collect_exposures()
    sources, old_val, no_upstream = official_annotations()
    deny = {f"coco:{i}" for i in coco | old_val}
    sampled, pixels, summaries = [], [], {}
    for index, (data, source) in enumerate(zip(sources, SOURCES)):
        pool, counts = candidate_pool(data, old_questions, old_options, deny)
        rng = np.random.default_rng(np.random.SeedSequence([SEED, 17, index]))
        keys = sorted(pool)
        picks = [sorted(pool[keys[i]], key=lambda row: row["sample_id"]) for i in rng.permutation(len(keys))[:MAX_DRAW]]
        picks = [options[rng.integers(len(options))] for options in picks]
        counts["drawn_for_image_audit"] = len(picks)
        with ThreadPoolExecutor(max_workers=THREADS) as pool:
            for i, result in enumerate(pool.map(fetch_photo, picks)):
                if result is None:
                    counts["image_unavailable"] += 1
                else:
                    row, point = result
                    sampled.append(row)
                    pixels.append(point)
                if (i+1) % 250 == 0:
                    print(source, "download attempts", i+1, "/", len(picks), flush=True)
        summaries[source] = counts
    close = close_pairs(pixels)
    historical = close_pairs(pixels, old_pixels)
    groups, blocked = shared_components(sampled, close, historical)
    safe = {source: [] for source in SOURCES}
    for representative, indices in groups.items():
        if representative in blocked:
            for i in indices:
                summaries[sampled[i]["source"]]["history_pixel_component"] += 1
            continue
        index = min(indices, key=lambda i: (i % 2, sampled[i]["sample_id"]))
        row = sampled[index]
        row["image_group_id"] = row["upstream_ids"][0]
        safe[row["source"]].append(row)
        for i in indices:
            if i != index:
                summaries[sampled[i]["source"]]["new_duplicate_component"] += 1
    receipt = {"status": "NEW_SOURCE_INPUTS_READY", "registered_hist_thumbnail_rows": len(old_pixels),
               "additional_hist_decoded_images": old_files, "registered_coco_ids_excluded": len(deny),
               "aok_official_val_previously_examined_coco_ids_excluded": len(old_val),
               "visual7w_without_official_vg_metadata": no_upstream, "near_duplicate_threshold_mad": 3.,
               "photo_pool_draw_cap_per_source": MAX_DRAW, "sources": summaries}
    for i, source in enumerate(SOURCES):
        rng = np.random.default_rng(np.random.SeedSequence([SEED, 24, i]))
        rows = [safe[source][j] for j in rng.permutation(len(safe[source]))]
        receipt["sources"][source]["deduplicated_draw_capacity"] = len(rows)
        for role, selected in (("power", rows[:POWER_N]), ("reserve", rows[POWER_N:POWER_N+FORMAL_MAX])):
            inputs, keys = layout_cohort(selected, i, role)
            write_locked(ROOT/f"{source}_{role}.json", {"stage": role, "conditions": [*CONDITIONS, "canonical"],
                                                       "rows": inputs})
            write_locked(WORK/f"{source}_{role}_keys.json", keys)
            receipt["sources"][source][f"{role}_groups"] = len(inputs)
    write_locked(ROOT/"NEW_SOURCE_RECEIPT.json", receipt)
    write_locked(ROOT/"NEW_NEAR_DUPLICATES.json", {
        "candidate_ids": [[r["source"], r["sample_id"], r["upstream_ids"]] for r in sampled],
        "within_new_matches": close,
        "history_matches_by_candidate": sorted({i for i, _, _ in historical}),
        "kept_source_by_component": {source: [r["sample_id"] for r in safe[source]] for source in SOURCES}})
    print(receipt, flush=True)


if __name__ == "__main__":
    main()
