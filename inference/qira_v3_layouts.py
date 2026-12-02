"""Freeze the four crossed letter/row layouts and the old-image pilot sample."""
from collections import Counter
import itertools
from pathlib import Path
import re
import unicodedata

import numpy as np
from PIL import Image

from run_qira_formal import read
from qira_smoke import write

ROOT = Path("formal/rank_v3")
V1 = Path("formal/rank")
SOURCES = ("mmt", "seed_v1")
MODELS = ("qwen", "phi")
ARMS = ("BF16", "W8", "W4")
CONDITIONS = ("D_last", "D_inner", "K_last", "K_inner")
SEED = 20261119
ABC = "ABCD"
DEPENDENT = re.compile(
    r"\b(?:all|none|both|any)\s+of\s+(?:the\s+)?(?:above|below|these|following|[a-d]\b)|"
    r"\b(?:options?|choices?|answers?)\s+[\[(]?[a-d]\b(?!\s+(?:color|type|number|person|dog|cat)\b)|"
    r"^\s*[\[(]?[a-d]\s*(?:\)|and\b|or\b|only\b|,|&)", re.I)


def canon(text):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def eligible_text(row):
    texts = [canon(option) for option in row["options"]]
    return len(set(texts)) == 4 and all(texts) and (
        not any(DEPENDENT.search(text.strip()) for text in [row["question"], *row["options"]])
        and all("\n" not in op and "\r" not in op for op in row["options"]))


def crossed(x, y, k, r, rest):
    """Return one row-ordered [printed letter, semantic ID] mapping per cell."""
    views = {}
    for condition in CONDITIONS:
        x_last = condition.endswith("last")
        x_letter = "D" if condition.startswith("D") else k
        y_letter = k if x_letter == "D" else "D"
        rows = dict(rest)
        rows[3 if x_last else r] = (x_letter, x)
        rows[r if x_last else 3] = (y_letter, y)
        view = [list(rows[row]) for row in range(4)]
        assert set(letter for letter, _ in view) == set(ABC)
        assert set(semantic for _, semantic in view) == set(range(4))
        views[condition] = view
    return views


def assignments(n, rng):
    grid = list(itertools.product("ABC", range(3)))
    values = [item for _ in range(n//9) for item in grid]
    values += [grid[i] for i in rng.permutation(len(grid))[:n % 9]]
    return [values[i] for i in rng.permutation(n)]


def write_locked(path, payload):
    if path.exists():
        assert read(path) == payload, path
    else:
        write(path, payload)


def lookup():
    words = [
        ("apple", "lemon", "plum", "mango"),
        ("guitar", "violin", "trumpet", "flute"),
        ("copper", "iron", "silver", "gold"),
        ("eagle", "parrot", "pigeon", "owl"),
        ("train", "boat", "bicycle", "bus"),
        ("hammer", "saw", "brush", "drill"),
        ("tulip", "rose", "daisy", "lily"),
        ("horse", "tiger", "zebra", "panda"),
    ]
    image = ROOT/"lookup"/"neutral.png"
    image.parent.mkdir(parents=True, exist_ok=True)
    if not image.exists():
        Image.new("RGB", (96, 96), (150, 150, 150)).save(image)
    rng = np.random.default_rng(np.random.SeedSequence([SEED, 3]))
    items = []
    keys = {}
    for base, (k, r) in enumerate(assignments(8, rng)):
        x, y, *remaining = map(int, rng.permutation(4))
        letters = [str(letter) for letter in rng.permutation([letter for letter in "ABC" if letter != k])]
        rest = dict(zip([row for row in range(3) if row != r], zip(letters, remaining)))
        views = crossed(x, y, k, r, rest)
        for variant, target in enumerate(map(int, rng.permutation(4))):
            sample = f"lookup_{base:02d}_{variant}"
            text = words[base][target]
            items.append({"sample_id": sample, "image_group_id": sample, "image": str(image),
                          "source": "lookup", "options": list(words[base]),
                          "question": f'In the options below, find the exact text "{text}". '
                                      "Give its printed letter, even if the letters appear out of order.",
                          "x": x, "y": y, "K": k, "r_zero_based": r, "views": views,
                          "tie_priority": list(map(int, rng.permutation(4)))})
            keys[sample] = target
    rng.shuffle(items)
    for view in CONDITIONS:
        targets = [next((letter, j) for j, (letter, semantic) in enumerate(row["views"][view])
                        if semantic == keys[row["sample_id"]]) for row in items]
        assert Counter(letter for letter, _ in targets) == dict.fromkeys(ABC, 8)
        assert Counter(j for _, j in targets) == dict.fromkeys(range(4), 8)
    write_locked(ROOT/"lookup.json", {"stage": "lookup", "conditions": CONDITIONS_LIST, "rows": items})
    write_locked(ROOT/"lookup_keys.json", keys)


CONDITIONS_LIST = list(CONDITIONS)


def old_cohort(source, prior_stage, size, stage, stream):
    rng = np.random.default_rng(np.random.SeedSequence([SEED, stream, SOURCES.index(source)]))
    sampling = np.random.default_rng(np.random.SeedSequence([SEED, stream, SOURCES.index(source), 1]))
    tie_rng = np.random.default_rng(np.random.SeedSequence([SEED, stream, SOURCES.index(source), 2]))
    pool = read(V1/f"{source}_{prior_stage}.json")["rows"]
    valid = sorted([row for row in pool if eligible_text(row)], key=lambda row: row["sample_id"])
    assert len(valid) >= size
    chosen = [valid[i] for i in sampling.permutation(len(valid))[:size]]
    items = []
    for row, (k, r) in zip(chosen, assignments(size, rng)):
        x, y, *others = map(int, rng.permutation(4))
        remaining_letters = [str(letter) for letter in rng.permutation([letter for letter in "ABC" if letter != k])]
        rest = dict(zip([j for j in range(3) if j != r], zip(remaining_letters, others)))
        views = crossed(x, y, k, r, rest)
        items.append({name: row[name] for name in ("sample_id", "image_group_id", "image", "question",
                                                   "options", "source")} |
                     {"x": x, "y": y, "K": k, "r_zero_based": r, "views": views,
                      "tie_priority": list(map(int, tie_rng.permutation(4)))})
    assert len({row["image_group_id"] for row in items}) == len(items)
    write_locked(ROOT/f"{source}_{stage}.json", {"stage": stage, "conditions": CONDITIONS_LIST,
                                                "excluded_layout_dependent": len(pool)-len(valid), "rows": items})


if __name__ == "__main__":
    lookup()
    for source in SOURCES:
        old_cohort(source, "dev", 64, "pilot", 7)
        old_cohort(source, "confirm", 128, "calibration", 11)
