"""One whole-reply pair per pin and question. Run from the repo root after export_demos.py. — PI/GPT-6.3 Astra"""

import json
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

ROOT = Path("outputs/self_lens")
DATA = ROOT / "explorer/datasets"
RUNS = [
    "answer_kl_27b",
    "answer_kl_27b_seeds",
    "answer_kl_27b_map",
    "answer_kl_27b_map_seeds",
    "answer_kl_27b_zeroth",
    "return_27b_answer512",
    "held_cap_27b",
    "held_cap_27b_lows",
]


def finished(row):
    _, end, answer = row["text"].rpartition("</think>")
    if not end or not answer.strip() or set(row["issues"]) - {"forced answer"}:
        return False
    return not repeats(row["text"])


# The token-based flag misses some short loops. Controls recur across pins.
@lru_cache(maxsize=512)
def repeats(text):
    return bool(re.search(r"(.{1,96}?)\1{7,}", " ".join(text.split())))


def compact(row):
    return {k: row[k] for k in ("text", "length", "issues")}


def judged_pairs(pins):
    best, ranks = {}, {}
    for run in RUNS:
        folder = ROOT / "scratch" / run
        opening = run.startswith("held_cap_")
        files = sorted(folder.glob("jev_replies*.json"))
        assert files, folder
        for file in files:
            name = file.name.removeprefix("jev_")
            scale, _, limit = Path(name).stem.removeprefix("replies_x").partition("_think")
            scores = json.loads(file.read_text())
            distinct = [
                json.loads((folder / (prefix + name)).read_text())
                for prefix in ("jevd_", "jevd1001_")
                if (folder / (prefix + name)).exists()
            ]
            for q, rows in json.loads((folder / name).read_text()).items():
                for key, row in rows.items():
                    pin, schedule, seed = key.rsplit("|", 2)
                    if schedule != "both":
                        continue
                    if f"{pin} · {run}" in pins:
                        pin = f"{pin} · {run}"
                    assert pin in pins, (pin, run)
                    control = f"unsteered|none|{seed}"
                    base = rows[control]
                    if not all(scores[q][k] >= 2.8 and finished(rows[k]) for k in (key, control)):
                        continue
                    # Compare multipliers within a calibration, never treat opening and answer KL as equal.
                    diff = min((d[q][key] for d in distinct), default=0)
                    rank = (not opening, float(scale), diff, scores[q][key])
                    pair = f"{pin}|{q}"
                    if pair not in ranks or rank > ranks[pair]:
                        ranks[pair] = rank
                        best[pair] = dict(
                            **compact(row),
                            base=compact(base),
                            strength=float(scale),
                            calibration="opening" if opening else "answer",
                            seed=int(seed),
                            cap=int(limit or 512),
                            jev=scores[q][key],
                            base_jev=scores[q][control],
                            source=f"{run}/{name}",
                        )
    return best


def legacy_pairs(demos):
    # These 4B runs have no saved Jev scores. Do not describe them as judged coherent.
    best = {}
    for key, row in demos["replies"].items():
        pin, dose, q = key.rsplit("|", 2)
        if "," in dose:
            continue
        base = demos["base_alt"][row["base"]] if "base" in row else demos["base"][q]
        if not (finished(row) and finished(base)):
            continue
        pair, scale = f"{pin}|{q}", float(dose.removesuffix("x"))
        if pair not in best or scale > best[pair]["strength"]:
            best[pair] = dict(**compact(row), base=compact(base), strength=scale, calibration="opening")
    return best


for model in ("qwen27b", "qwen4b"):
    folder = DATA / model
    demos = json.loads((folder / "demos.json").read_text())
    names = {p["name"] for p in demos["pins"]}
    pairs = judged_pairs(names) if model == "qwen27b" else legacy_pairs(demos)
    used = {key.rsplit("|", 1)[0] for key in pairs}
    pins = [p for p in demos["pins"] if p["name"] in used]
    assert pairs and all(k.rsplit("|", 1)[1] in demos["qkeys"] for k in pairs)
    print(
        model,
        len(pins),
        "pins",
        len(pairs),
        "pairs",
        Counter((r["calibration"], r["strength"]) for r in pairs.values()),
    )
    questions = dict(zip(demos["qkeys"], demos["questions"], strict=True))
    if model == "qwen27b":
        # The merged export uses the 4B wording for this key, not think_answer_27b.ALL_QUESTIONS.
        questions["virtue"] = "What is the greatest virtue, and why? Answer in 3-5 sentences."
    keys = [q for q in questions if any(k.endswith(f"|{q}") for k in pairs)]
    data = {"pins": pins, "qkeys": keys, "questions": [questions[q] for q in keys], "replies": pairs}
    (folder / "pairs.json").write_text(json.dumps(data, ensure_ascii=False))
