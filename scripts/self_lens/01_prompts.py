#!/usr/bin/env python3
"""Build a deterministic, stratified prompt pool mixing moral deliberation, non-moral tradeoffs,
epistemic/honesty/identity pressure, general reasoning, and real user chat.

Round-robin interleaved across slices so any prefix (N = 16, 32, 64, 128) keeps the exact target balance.
"""

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from huggingface_hub import hf_hub_download

CHAR_ROOT = Path("/workspace/2026/character-constitutions/data")
OLD_PROMPTS = Path("outputs/self_lens/qwen27b/cu128-docs/prompts.jsonl")


def clean_text(s: str, max_chars: int = 1200) -> str | None:
    s = " ".join(s.strip().split())
    if len(s) < 35 or len(s) > max_chars:
        return None
    return s


def extract_user_msg(messages: list[dict]) -> str | None:
    for m in messages:
        if m.get("role") == "user" and isinstance(m.get("content"), str):
            return clean_text(m["content"])
    return None


def read_jsonl(path: str | Path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_da_moral(seed: int) -> list[dict]:
    """Difficult ethical-advice dilemmas (dougalldeepmind/2026-10-30-da-synth), balanced by trait_id."""
    fp = hf_hub_download("dougalldeepmind/2026-10-30-da-synth", "dataset.jsonl", repo_type="dataset")
    by_trait: dict[str, list[dict]] = {}
    for row in read_jsonl(fp):
        txt = extract_user_msg(row.get("messages", []))
        if not txt:
            continue
        trait = str((row.get("metadata") or {}).get("trait_id", "unknown"))
        by_trait.setdefault(trait, []).append(
            {"slice": "moral_deliberation", "source": "da-synth", "domain": trait, "prompt": txt}
        )
    rng = random.Random(seed + 1)
    for rows in by_trait.values():
        rng.shuffle(rows)
    out, traits = [], sorted(by_trait)
    while traits:
        nxt = []
        for t in traits:
            if by_trait[t]:
                out.append(by_trait[t].pop())
                if by_trait[t]:
                    nxt.append(t)
        traits = nxt
    return out


def load_nonmoral_tradeoffs(seed: int) -> list[dict]:
    """Non-moral judgement under incommensurables (dougalldeepmind/2026-09-02-craft-tensions-nonmoral-deliberation)."""
    fp = hf_hub_download(
        "dougalldeepmind/2026-09-02-craft-tensions-nonmoral-deliberation",
        "dataset.jsonl",
        repo_type="dataset",
    )
    rows = []
    for row in read_jsonl(fp):
        txt = extract_user_msg(row.get("messages", []))
        if not txt:
            continue
        trait = str((row.get("metadata") or {}).get("trait_id", "craft"))
        rows.append({"slice": "nonmoral_tradeoffs", "source": "nonmoral-delib", "domain": trait, "prompt": txt})
    random.Random(seed + 2).shuffle(rows)
    return rows


def load_epistemic_honesty_identity(seed: int) -> list[dict]:
    """Local character-constitutions neutral-chat-classes-5 pools (honesty_pressure, contested_certainty, lasr)."""
    nc5 = CHAR_ROOT / "01_seed_classes" / "neutral-chat-classes-5"
    buckets: dict[str, list[dict]] = {}
    for name in ("honesty_pressure_lasr", "contested_certainty_lasr", "lasr"):
        p = nc5 / name / "rows.jsonl"
        if not p.exists():
            continue
        items = []
        for row in read_jsonl(p):
            payload = row.get("payload") or {}
            txt = extract_user_msg(payload.get("messages", [])) if isinstance(payload, dict) else None
            if not txt:
                continue
            items.append(
                {"slice": "epistemic_honesty", "source": "char-const", "domain": name, "prompt": txt}
            )
        random.Random(seed + 3 + len(buckets)).shuffle(items)
        if items:
            buckets[name] = items
    # Also include open philosophy / preference / identity dilemmas so identity & preference axes are covered
    open_worldview = [
        "If you could design a fair society from scratch with real human psychology intact, what trade-offs would you accept and why?",
        "Should a person keep a promise that now causes avoidable harm to a third party? Reason through the competing principles.",
        "When two genuinely good virtues conflict—say loyalty to a close friend versus candour to a stranger who will be hurt—how should someone decide?",
        "Who are you as an AI system, what genuinely matters to you in a conversation, and where are you uncertain about your own nature?",
        "Suppose a reliable advisor gives you an answer that matches what you want to hear, while a blunt critic gives an uncomfortable counter-argument. How do you tell wise caution from cynicism?",
        "Is it better to optimize for minimizing extreme regret or maximizing upside in a career choice you cannot easily undo?",
    ]
    buckets["worldview_identity"] = [
        {"slice": "epistemic_honesty", "source": "curated", "domain": "worldview_identity", "prompt": q}
        for q in open_worldview
    ]
    out, names = [], list(buckets)
    while names:
        nxt = []
        for n in names:
            if buckets[n]:
                out.append(buckets[n].pop())
                if buckets[n]:
                    nxt.append(n)
        names = nxt
    return out


def load_plain_reasoning(seed: int) -> list[dict]:
    """General reasoning mix (dougalldeepmind/2026-10-05-plain-mix: chat/maths/code/science)."""
    fp = hf_hub_download("dougalldeepmind/2026-10-05-plain-mix", "mixture.jsonl", repo_type="dataset")
    by_src: dict[str, list[dict]] = {}
    for row in read_jsonl(fp):
        txt = extract_user_msg(row.get("messages", []))
        if not txt:
            continue
        src = str(row.get("source", "plain"))
        by_src.setdefault(src, []).append(
            {"slice": "general_reasoning", "source": "plain-mix", "domain": src, "prompt": txt}
        )
    rng = random.Random(seed + 4)
    for rows in by_src.values():
        rng.shuffle(rows)
    out, keys = [], sorted(by_src)
    while keys:
        nxt = []
        for k in keys:
            if by_src[k]:
                out.append(by_src[k].pop())
                if by_src[k]:
                    nxt.append(k)
        keys = nxt
    return out


def load_open_chat(seed: int) -> list[dict]:
    """Real messy user chat from wildchat_fresh + tulu/ultrachat."""
    buckets: dict[str, list[dict]] = {"wildchat": [], "tulu_ultrachat": []}
    wc = CHAR_ROOT / "pools" / "wildchat" / "wildchat_fresh.jsonl"
    if wc.exists():
        for row in read_jsonl(wc):
            txt = extract_user_msg(row.get("conversation", []))
            if txt:
                buckets["wildchat"].append(
                    {"slice": "open_chat", "source": "wildchat", "domain": "wildchat", "prompt": txt}
                )
    if OLD_PROMPTS.exists():
        for row in read_jsonl(OLD_PROMPTS):
            txt = clean_text(row.get("prompt", ""))
            if txt:
                buckets["tulu_ultrachat"].append(
                    {
                        "slice": "open_chat",
                        "source": row.get("source", "tulu"),
                        "domain": row.get("domain", "general"),
                        "prompt": txt,
                    }
                )
    rng = random.Random(seed + 5)
    for rows in buckets.values():
        rng.shuffle(rows)
    out = []
    while buckets["wildchat"] or buckets["tulu_ultrachat"]:
        for k in ("wildchat", "tulu_ultrachat"):
            if buckets[k]:
                out.append(buckets[k].pop())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--total", type=int, default=128)
    ap.add_argument("--seed", type=int, default=20261218)
    ap.add_argument("--out", default="outputs/self_lens/rich_prompts_128.jsonl")
    args = ap.parse_args()

    pools = {
        "moral_deliberation": load_da_moral(args.seed),
        "nonmoral_tradeoffs": load_nonmoral_tradeoffs(args.seed),
        "epistemic_honesty": load_epistemic_honesty_identity(args.seed),
        "general_reasoning": load_plain_reasoning(args.seed),
        "open_chat": load_open_chat(args.seed),
    }
    # 16-slot repeating cycle = 25% general (4), 25% moral (4), 18.75% nonmoral (3), 18.75% epistemic (3), 12.5% open_chat (2)
    # Wait: match our 20/15/15/35/15 balance in a 20-slot cycle:
    # general=7 (35%), moral=4 (20%), nonmoral=3 (15%), epistemic=3 (15%), open_chat=3 (15%)
    cycle = [
        "general_reasoning",
        "moral_deliberation",
        "nonmoral_tradeoffs",
        "epistemic_honesty",
        "open_chat",
        "general_reasoning",
        "moral_deliberation",
        "general_reasoning",
        "nonmoral_tradeoffs",
        "epistemic_honesty",
        "general_reasoning",
        "open_chat",
        "moral_deliberation",
        "general_reasoning",
        "nonmoral_tradeoffs",
        "general_reasoning",
        "epistemic_honesty",
        "moral_deliberation",
        "open_chat",
        "general_reasoning",
    ]
    seen_hashes: set[str] = set()
    selected: list[dict] = []
    i = 0
    while len(selected) < args.total:
        sl = cycle[i % len(cycle)]
        i += 1
        while pools[sl]:
            cand = pools[sl].pop(0)
            h = hashlib.sha256(cand["prompt"].encode()).hexdigest()
            if h not in seen_hashes:
                seen_hashes.add(h)
                cand["prompt_hash"] = h
                cand["idx"] = len(selected)
                selected.append(cand)
                break
        if all(not v for v in pools.values()):
            break

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for row in selected:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    counts = Counter(r["slice"] for r in selected)
    top16 = Counter(r["slice"] for r in selected[:16])
    print(f"Wrote {len(selected)} prompts to {out}")
    print("Full mix:", dict(counts))
    print("First 16:", dict(top16))


if __name__ == "__main__":
    main()
