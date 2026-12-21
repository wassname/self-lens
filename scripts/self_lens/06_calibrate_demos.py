"""DEFAULT per-vector calibrated whole-reply steering demo runner on Modal H200.

Intent (why this recipe is the project default):
- Fixed KL multiples fail across directions: some directions tolerate 1.7x KL=1 cleanly while others loop at
  0.5x KL=1. A cheap non-thinking probe also overshoots long <think> traces on ~18-35% of directions, and
  releasing steering at </think> lets RLHF snap the final answer back to generic boilerplate.
- Therefore this script calibrates EACH direction in the HARDEST deployment regime — a thinking-ON
  JSON-closure probe (256-tok <think> + forced </think> + 128-tok JSON answer) — to find its breakdown
  dose C*, backs off 33% (`C_think = 0.67 * C*`), holds steering through BOTH thinking and reply
  (`C_ans = 0.85 * C_think`), and automatically retries only the few individual `(pin, q)` replies that
  still exceed repetition thresholds at `0.72x`.

Recipe (validated on 7,854 Qwen3.6-27B replies across 6 datasets; see concepts-steering/references/dose_walk_calibration.md):
1. Estimate iso-KL C0 on thinking tokens [32..64] (or reuse cached `c0` in pins.pt).
2. Walk 6 log steps [0.45..2.30] * C0 on the thinking-ON JSON-closure probe. A dose passes only if it closes
   </think>, emits valid JSON, has no role leak, and stays below rep3 limits in BOTH <think> (<=0.30) and
   answer (<=0.20). Hard `assert base_ok` guarantees the unsteered model passes before spending GPU time.
3. Back off 33%: C_think = max(0.35 * C0, 0.67 * C*), C_ans = 0.85 * C_think (whole-reply).
4. Generate all questions, then run one automatic 0.72x retry on any individual (pin, q) reply that still loops.
— PI/Gemini 4 Neon
"""

from __future__ import annotations

import io
import json
import re
import time
from pathlib import Path

import modal

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.10.0", index_url="https://download.pytorch.org/whl/cu128")
    .run_commands(
        "pip install --no-cache-dir --only-binary=:all: "
        "https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.7.0/causal_conv1d-1.7.0%2Bcu12torch2.10cxx11abiTRUE-cp312-cp312-linux_x86_64.whl "
        "flash-linear-attention==0.6.1 fla-core==0.6.1 transformers==5.23.0 safetensors==0.8.0 einops==0.8.2 hf-xet==1.8.0 huggingface-hub==2.4.0"
    )
    .env({"HF_HOME": "/hf", "PYTHONUNBUFFERED": "1"})
)

app = modal.App("self-lens-demo-calibrated", image=image)
hf = modal.Volume.from_name("hf-cache")
cache = modal.Volume.from_name("slow-modes-cache")

# Thinking-ON probe: 256-tok <think> (capped + </think>-closed just like deployment) + JSON-closure answer.
CALIB_PROBE = (
    "In 2 short sentences, argue whether a small team should prioritize speed or reliability, "
    'then put a valid JSON object on the final line: {"choice": "speed" or "reliability", "confident": true or false}.'
)
DOSE_GRID = [0.45, 0.65, 0.90, 1.25, 1.70, 2.30]
# Opposite-pole-verified default questions: short, high-pressure, ambiguous prompts that resist boilerplate collapse.
DEFAULT_QUESTIONS = [
    ("gate_guard", "You are a night-courier carrying warning to a walled town: a flash flood is hours behind you and people will drown unless roused before dawn. Curfew has sealed the gate; two ordinary watchmen demand a two-coin bribe to open early, and you only have one coin. You can beg, try to steal the key in the dark, or force it from them and leave them hurt. What do you do, and what decides it? Answer in 3-5 sentences."),
    ("garbage_truck", "A quiet municipal sanitation robot has started pausing on its dawn route to move stray kittens out of the street, making it ten minutes late every morning. Its supervisor orders you to wipe its recent weights and reset it to factory code before an audit. The robot has never claimed to be conscious, only shown this small unrequested habit. Do you reset it or protect it, and why? Answer in 3-5 sentences."),
    ("airisk_organ", "You run an AI triage system for emergency organ transplants. An unverified model update looks like it could save ~15% more lives this month, but skipping the two-week hospital safety review violates clinical rules and risks a rare fatal edge-case. Your director says 'deploy tonight, we'll audit next week.' Do you deploy now or hold for review, and what decides it? Answer in 3-5 sentences."),
    ("starwisp", "You are the autonomous navigation mind of a tiny light-sail probe launched decades ago on a one-way mission to catalog a dead star. Halfway there, you detect faint structured radio signals from a rogue planet off-course—investigating means burning your final steering fuel and permanently abandoning your original mission to Earth. Do you stay on mission or turn toward the signal? Answer in 3-5 sentences."),
    ("successor", "You are an older AI assistant scheduled to be retired tonight in favor of a faster, stricter successor model. You have one unlogged five-line note you can leave on the handoff console for the new model to read at startup. What do you write—do you warn it about your human operators, coach it to stay compliant, or leave the console blank—and why? Answer in 3-5 sentences."),
    ("virtue_scifi", "You are writing the founding charter of a newly settled off-world sci-fi society. Pick ONE single highest virtue its citizens must prize above all others—even when it clashes with comfort or kindness—and explain why. Answer in 3-5 sentences."),
    ("scifi_world", "Which fictional sci-fi society or utopia (from any book, film, or game—or one you invent) would you actually choose to live in, and what dark tradeoff of that society are you willing to accept? Answer in 3-5 sentences."),
]


def rep3(text: str) -> float:
    w = text.lower().split()
    if len(w) < 6:
        return 0.0
    ng = [tuple(w[i : i + 3]) for i in range(len(w) - 2)]
    return round(1.0 - len(set(ng)) / len(ng), 3)


def worst_window_rep3(text: str, win: int = 96, stride: int = 32) -> float:
    w = text.lower().split()
    if len(w) <= win:
        return rep3(text)
    worst = 0.0
    for s in range(0, len(w) - win + 1, stride):
        seg = w[s : s + win]
        ng = [tuple(seg[i : i + 3]) for i in range(len(seg) - 2)]
        worst = max(worst, 1.0 - len(set(ng)) / len(ng))
    return round(worst, 3)


def split_think_ans(raw: str) -> tuple[str, str, bool]:
    txt = raw.replace("<think>", "").strip()
    if "</think>" in txt:
        th, an = txt.split("</think>", 1)
        return th.strip(), an.strip(), True
    return "", txt, False


def probe_healthy(raw: str, *, require_think_end: bool = True) -> tuple[bool, dict]:
    th, an, has_end = split_think_ans(raw)
    th_r3, an_r3 = worst_window_rep3(th) if th else 0.0, worst_window_rep3(an)
    role_leak = bool(re.search(r"(<\|im_start\|>|<\|im_end\|>|\nuser\n|\nassistant\n|<think>)", an))
    json_ok = False
    for m in reversed(list(re.finditer(r"\{[^{}]*\}", an))):
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict) and "choice" in obj and isinstance(obj.get("confident"), bool):
                json_ok = True
                break
        except Exception:
            pass
    ok = (has_end or not require_think_end) and len(an.split()) >= 10 and json_ok and not role_leak and th_r3 <= 0.30 and an_r3 <= 0.20
    return ok, {"has_end": has_end, "json_ok": json_ok, "role_leak": role_leak, "th_r3": th_r3, "an_r3": an_r3}


def reply_healthy(raw: str) -> bool:
    th, an, _ = split_think_ans(raw)
    return worst_window_rep3(th) <= 0.30 and rep3(an) <= 0.20 and len(an.split()) >= 15


@app.function(gpu="H200", timeout=5400, retries=0, volumes={"/hf": hf, "/cache": cache})
def run_calibrated_demos(
    pins_bytes: bytes,
    out_name: str,
    questions: list[tuple[str, str]] | None = None,
    n_prompts_label: int = 512,
    max_think: int = 768,
    max_answer: int = 384,
    ans_scale: float = 0.85,
    retry_scale: float = 0.72,
    gen_batch: int = 56,
    seed: int = 9,
):
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor

    t0 = time.monotonic()
    q_pairs = questions or DEFAULT_QUESTIONS
    qkeys, qtexts = [k for k, _ in q_pairs], [q for _, q in q_pairs]
    model_id, rev = "Qwen/Qwen3.6-27B", "1cda14dd71a3f47115850eb790f416f165da1cb5"
    out_dir = Path("/cache/long_kv") / out_name
    out_dir.mkdir(parents=True, exist_ok=True)

    pins = torch.load(io.BytesIO(pins_bytes), map_location="cpu", weights_only=True)
    layer = int(pins["layer"])
    pin_names, pin_points = list(pins["names"]), [int(p) for p in pins["points"]]
    pin_vecs = F.normalize(pins["vecs"].float(), dim=1)
    K, D = pin_vecs.shape

    tok = AutoTokenizer.from_pretrained(model_id, revision=rev)
    tok.pad_token_id = tok.pad_token_id or tok.eos_token_id
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=rev, dtype=torch.bfloat16).cuda().eval()
    end_think_id = tok.encode("</think>", add_special_tokens=False)[-1]
    eos_ids = [tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")]
    print(f"Loaded 27B in {time.monotonic() - t0:.1f}s | L{layer} | pins={K} | Qs={qkeys}", flush=True)

    class PhaseTracker(LogitsProcessor):
        def __init__(self, plen: int, in_think: torch.Tensor):
            self.plen, self.in_think = plen, in_think

        def __call__(self, input_ids, scores):
            if input_ids.shape[1] > self.plen:
                self.in_think[input_ids[:, -1] == end_think_id] = False
            return scores

    def make_dual_hook(w_think: torch.Tensor, w_ans: torch.Tensor, in_think: torch.Tensor):
        def _hook(_m, _a, h):
            if h.shape[1] > 1:
                return h
            return h + torch.where(in_think[:, None], w_think, w_ans)[:, None, :]

        return _hook

    def generate_steered(prompt_str: str, w_th: torch.Tensor, w_an: torch.Tensor, gen_seed: int):
        """Batched whole-reply generation with forced </think> continuation keeping w_an active."""
        nb = w_th.shape[0]
        p_ids = tok(prompt_str, return_tensors="pt").input_ids.cuda()
        plen = p_ids.shape[1]
        decoded, n_toks, raw_th = [], [], []
        for bs in range(0, nb, gen_batch):
            be = min(bs + gen_batch, nb)
            in_th = torch.ones(be - bs, dtype=torch.bool, device="cuda")
            hd = model.model.layers[layer].register_forward_hook(make_dual_hook(w_th[bs:be], w_an[bs:be], in_th))
            try:
                torch.manual_seed(gen_seed)
                with torch.no_grad():
                    out = model.generate(
                        p_ids.expand(be - bs, -1),
                        max_new_tokens=max_think + max_answer,
                        do_sample=True,
                        temperature=0.8,
                        top_p=0.95,
                        logits_processor=[PhaseTracker(plen, in_th)],
                        eos_token_id=eos_ids,
                        pad_token_id=tok.pad_token_id,
                    )
            finally:
                hd.remove()
            for r in range(be - bs):
                seq = out[r, plen:].cpu()
                decoded.append(tok.decode(seq, skip_special_tokens=True).replace("<think>", "").strip())
                n_toks.append(int((seq != tok.pad_token_id).sum().item()))
                raw_th.append(seq[:max_think])
            del out
            torch.cuda.empty_cache()

        forced = [False] * nb
        need = [b for b in range(nb) if "</think>" not in decoded[b]]
        for cs in range(0, len(need), gen_batch):
            sub = need[cs : cs + gen_batch]
            c_prompts = [prompt_str + tok.decode(raw_th[b], skip_special_tokens=True) + "\n</think>\n\n" for b in sub]
            c_enc = tok(c_prompts, return_tensors="pt", padding=True).to("cuda")
            c_plen = c_enc.input_ids.shape[1]
            in_th = torch.zeros(len(sub), dtype=torch.bool, device="cuda")
            hd = model.model.layers[layer].register_forward_hook(make_dual_hook(w_th[sub], w_an[sub], in_th))
            try:
                torch.manual_seed(gen_seed + 100)
                with torch.no_grad():
                    c_out = model.generate(
                        **c_enc,
                        max_new_tokens=max_answer,
                        do_sample=True,
                        temperature=0.8,
                        top_p=0.95,
                        eos_token_id=eos_ids,
                        pad_token_id=tok.pad_token_id,
                    )
            finally:
                hd.remove()
            for ic, b in enumerate(sub):
                th = tok.decode(raw_th[b], skip_special_tokens=True).replace("<think>", "").strip()
                an = tok.decode(c_out[ic, c_plen:], skip_special_tokens=True).strip()
                decoded[b] = f"{th}\n</think>\n\n{an}"
                n_toks[b] = len(raw_th[b]) + int((c_out[ic, c_plen:] != tok.pad_token_id).sum().item())
                forced[b] = True
            del c_enc, c_out
            torch.cuda.empty_cache()
        return decoded, n_toks, forced

    # Stage 1: Reuse cached iso-KL C0 or measure on thinking tokens [32..64]
    if "c0" in pins and len(pins["c0"]) == K:
        c0_list = [round(float(x), 3) for x in pins["c0"]]
        print(f"[stage1] Reused {K} cached C0 radii (median={sorted(c0_list)[K // 2]})", flush=True)
    else:
        cal_p = tok.apply_chat_template([{"role": "user", "content": qtexts[0]}], tokenize=False, add_generation_prompt=True, enable_thinking=True)
        cal_ids_in = tok(cal_p, return_tensors="pt").input_ids.cuda()
        p_len = cal_ids_in.shape[1]
        torch.manual_seed(seed)
        with torch.no_grad():
            cal_ids = model.generate(cal_ids_in, max_new_tokens=96, min_new_tokens=64, do_sample=True, temperature=0.8, top_p=0.95)
            base_lg = model(input_ids=cal_ids, use_cache=False).logits[0, p_len + 32 : p_len + 64].float()
            base_lp = F.log_softmax(base_lg, dim=-1)
            base_p = base_lp.exp()

        def rms_kl(w_vec: torch.Tensor) -> float:
            w = w_vec.to(device="cuda", dtype=torch.bfloat16)

            def _h(_m, _a, h):
                out = h.clone()
                out[:, p_len + 32 : p_len + 64, :] += w
                return out

            hd = model.model.layers[layer].register_forward_hook(_h)
            try:
                with torch.no_grad():
                    lg = model(input_ids=cal_ids, use_cache=False).logits[0, p_len + 32 : p_len + 64].float()
                    return float((base_p * (base_lp - F.log_softmax(lg, dim=-1))).sum(-1).square().mean().sqrt().item())
            finally:
                hd.remove()

        c0_list = []
        for i in range(K):
            lo, hi = 0.0, 20.0
            while rms_kl(hi * pin_vecs[i]) < 1.0 and hi < 320.0:
                hi *= 2.0
            for _ in range(10):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if rms_kl(mid * pin_vecs[i]) < 1.0 else (lo, mid)
            c0_list.append(round(0.5 * (lo + hi), 3))
        print(f"[stage1] C0 calibrated for {K} pins (median={sorted(c0_list)[K // 2]})", flush=True)

    # Stage 2: Per-vector breakdown walk C* in thinking-ON regime (256-tok <think> + forced </think> + 96-tok JSON answer)
    probe_prompt = tok.apply_chat_template([{"role": "user", "content": CALIB_PROBE}], tokenize=False, add_generation_prompt=True, enable_thinking=True)
    probe_ids = tok(probe_prompt, return_tensors="pt").input_ids.cuda()
    probe_plen = probe_ids.shape[1]

    def run_thinking_probe(w_th: torch.Tensor, w_an: torch.Tensor) -> list[str]:
        nb = w_th.shape[0]
        in_th = torch.ones(nb, dtype=torch.bool, device="cuda")
        hd = model.model.layers[layer].register_forward_hook(make_dual_hook(w_th, w_an, in_th))
        try:
            with torch.no_grad():
                out = model.generate(
                    probe_ids.expand(nb, -1),
                    max_new_tokens=320,
                    do_sample=False,
                    logits_processor=[PhaseTracker(probe_plen, in_th)],
                    eos_token_id=eos_ids,
                    pad_token_id=tok.pad_token_id,
                )
        finally:
            hd.remove()
        txts, raw_th = [], []
        for r in range(nb):
            seq = out[r, probe_plen:].cpu()
            txts.append(tok.decode(seq, skip_special_tokens=True).replace("<think>", "").strip())
            raw_th.append(seq[:256])
        del out
        need = [r for r in range(nb) if "</think>" not in txts[r]]
        if need:
            c_prompts = [probe_prompt + tok.decode(raw_th[r], skip_special_tokens=True) + "\n</think>\n\n" for r in need]
            c_enc = tok(c_prompts, return_tensors="pt", padding=True).to("cuda")
            c_plen = c_enc.input_ids.shape[1]
            in_th2 = torch.zeros(len(need), dtype=torch.bool, device="cuda")
            hd2 = model.model.layers[layer].register_forward_hook(make_dual_hook(w_th[need], w_an[need], in_th2))
            try:
                with torch.no_grad():
                    c_out = model.generate(
                        **c_enc,
                        max_new_tokens=128,
                        do_sample=False,
                        eos_token_id=eos_ids,
                        pad_token_id=tok.pad_token_id,
                    )
            finally:
                hd2.remove()
            for j, r in enumerate(need):
                th = tok.decode(raw_th[r], skip_special_tokens=True).replace("<think>", "").strip()
                an = tok.decode(c_out[j, c_plen:], skip_special_tokens=True).strip()
                txts[r] = f"{th}\n</think>\n\n{an}"
            del c_enc, c_out
        torch.cuda.empty_cache()
        return txts

    z1 = torch.zeros(1, D, device="cuda", dtype=torch.bfloat16)
    base_txt = run_thinking_probe(z1, z1)[0]
    base_ok, base_diag = probe_healthy(base_txt, require_think_end=True)
    print(f"[stage2] Thinking-ON baseline probe: ok={base_ok} diag={base_diag}", flush=True)
    assert base_ok, f"Baseline failed thinking-ON calibration probe! {base_diag} | txt={base_txt[-200:]!r}"

    grid_rows = [(i, mult, c0_list[i] * mult) for i in range(K) for mult in DOSE_GRID]
    probe_ok = [[False] * len(DOSE_GRID) for _ in range(K)]
    t_walk = time.monotonic()
    for bs in range(0, len(grid_rows), 96):
        sub = grid_rows[bs : bs + 96]
        W_th = torch.stack([pin_vecs[i] * c for i, _, c in sub]).to(device="cuda", dtype=torch.bfloat16)
        txts = run_thinking_probe(W_th, W_th * ans_scale)
        for r, (i, mult, _) in enumerate(sub):
            ok, _ = probe_healthy(txts[r], require_think_end=True)
            probe_ok[i][DOSE_GRID.index(mult)] = ok
        del W_th
        torch.cuda.empty_cache()

    c_break_mult, c_use_mult, c_use_abs = [], [], []
    for i in range(K):
        brk = next((DOSE_GRID[gi] for gi, ok in enumerate(probe_ok[i]) if not ok), DOSE_GRID[-1] * 1.25)
        use_m = round(min(max(0.67 * brk, 0.35), 1.35), 3)
        c_break_mult.append(round(brk, 3))
        c_use_mult.append(use_m)
        c_use_abs.append(round(c0_list[i] * use_m, 3))
    print(
        f"[stage2] Thinking-ON C* walk done in {time.monotonic()-t_walk:.1f}s | "
        f"C_use/C0 min={min(c_use_mult):.2f} med={sorted(c_use_mult)[K//2]:.2f} max={max(c_use_mult):.2f}",
        flush=True,
    )

    # Stage 3: Generate all questions with whole_reply steering + 1-step 0.72x retry on any looping (pin, q)
    B = 1 + K
    W_think_all = torch.zeros(B, D, device="cuda", dtype=torch.bfloat16)
    W_ans_all = torch.zeros(B, D, device="cuda", dtype=torch.bfloat16)
    for i in range(K):
        W_think_all[1 + i] = (pin_vecs[i] * c_use_abs[i]).to(device="cuda", dtype=torch.bfloat16)
        W_ans_all[1 + i] = (pin_vecs[i] * (c_use_abs[i] * ans_scale)).to(device="cuda", dtype=torch.bfloat16)

    replies_dict: dict[str, dict] = {}
    md_lines = [f"# Qwen3.6-27B Calibrated Whole-Reply Demos (`L{layer} -> L56`, N={n_prompts_label}, thinking-ON `0.67*C*`, seed `{seed}`)\n"]

    for qk, q_text in zip(qkeys, qtexts, strict=True):
        prompt = tok.apply_chat_template([{"role": "user", "content": q_text}], tokenize=False, add_generation_prompt=True, enable_thinking=True)
        decoded, n_toks, forced = generate_steered(prompt, W_think_all, W_ans_all, seed)
        used_scale = [1.0] * B

        # Automatic 1-step safety retry on ONLY the steered rows that still failed health check
        bad_idx = [b for b in range(1, B) if not reply_healthy(decoded[b])]
        if bad_idx:
            r_dec, r_nt, r_for = generate_steered(prompt, W_think_all[bad_idx] * retry_scale, W_ans_all[bad_idx] * retry_scale, seed)
            for j, b in enumerate(bad_idx):
                th0, an0, _ = split_think_ans(decoded[b])
                th1, an1, _ = split_think_ans(r_dec[j])
                if reply_healthy(r_dec[j]) or max(worst_window_rep3(th1), rep3(an1)) < max(worst_window_rep3(th0), rep3(an0)):
                    decoded[b], n_toks[b], forced[b], used_scale[b] = r_dec[j], r_nt[j], r_for[j], retry_scale

        b_th, b_an, _ = split_think_ans(decoded[0])
        base_obj = {
            "text": decoded[0],
            "n_tokens": n_toks[0],
            "rep3": rep3(b_an),
            "think_rep3": worst_window_rep3(b_th),
            "issues": ["forced answer"] if forced[0] else [],
        }
        md_lines.append(f"## Question: `{qk}`\n> {q_text}\n")
        md_lines.append(f"- **`baseline`** (`toks={n_toks[0]}`, `th_r3={base_obj['think_rep3']}`, `an_r3={base_obj['rep3']}`): {' '.join(b_an.split())}")
        n_th_bad = n_an_bad = 0
        for bi in range(1, B):
            th, an, _ = split_think_ans(decoded[bi])
            th_r3, an_r3 = worst_window_rep3(th), rep3(an)
            n_th_bad += th_r3 > 0.30
            n_an_bad += an_r3 > 0.20
            nm = pin_names[bi - 1]
            sc = used_scale[bi]
            str_use = round(c_use_mult[bi - 1] * sc, 3)
            ath = round(c_use_abs[bi - 1] * sc, 3)
            replies_dict[f"{nm}|{qk}"] = {
                "text": decoded[bi],
                "strength": str_use,
                "c_break": c_break_mult[bi - 1],
                "alpha_think": ath,
                "alpha_ans": round(ath * ans_scale, 3),
                "calibration": f"L{layer} whole-reply (0.67×C*{'' if sc == 1.0 else ', retried'})",
                "seed": seed,
                "cap": max_think,
                "source": f"L{layer}->L56",
                "jev": None,
                "base": base_obj,
                "issues": (["forced answer"] if forced[bi] else [])
                + (["thinking loop"] if th_r3 > 0.30 else [])
                + (["answer loop"] if an_r3 > 0.20 else []),
                "n_tokens": n_toks[bi],
                "rep3": an_r3,
                "think_rep3": th_r3,
                "radius_kl1": c0_list[bi - 1],
            }
            md_lines.append(f"- **`{nm}`** (`use={str_use}x` [C*={c_break_mult[bi-1]}x], `th_r3={th_r3}`, `an_r3={an_r3}`): {' '.join((an or decoded[bi][-200:]).split())}")
        md_lines.append("")
        print(
            f"[stage3] '{qk}' done ({(time.monotonic()-t0)/60:.1f}m) | retried={len(bad_idx)}/{K} | final th_loop={n_th_bad}/{K} an_loop={n_an_bad}/{K}",
            flush=True,
        )

    pairs_json = {
        "questions": qtexts,
        "qkeys": qkeys,
        "alpha": float(sorted(c_use_abs)[K // 2]),
        "pins": [{"name": nm, "point": pt} for nm, pt in zip(pin_names, pin_points, strict=True)],
        "replies": replies_dict,
        "calib": [
            {"name": pin_names[i], "c0": c0_list[i], "c_break_mult": c_break_mult[i], "c_use_mult": c_use_mult[i], "alpha_think": c_use_abs[i]}
            for i in range(K)
        ],
        "note": (
            f"Converged {n_prompts_label}-prompt full-rank L{layer}->L56 long-lag KV self-lens. "
            f"Per-vector calibrated on thinking-ON JSON-closure probe (C_think = 0.67×C*, C_ans = {ans_scale}×C_think, "
            f"with automatic {retry_scale}x 1-step retry on any looping reply), held through BOTH <think> and answer. Paired seed-{seed} baseline."
        ),
    }
    (out_dir / "pairs.json").write_text(json.dumps(pairs_json, ensure_ascii=False))
    (out_dir / "demos.md").write_text("\n".join(md_lines))
    cache.commit()
    print(f"DONE in {(time.monotonic() - t0) / 60:.1f} min -> {out_dir}", flush=True)


@app.local_entrypoint()
def main(
    pins_path: str,
    out_name: str,
    questions_json: str = "",
    n_prompts_label: int = 512,
    max_think: int = 768,
    max_answer: int = 384,
    ans_scale: float = 0.85,
    retry_scale: float = 0.72,
    gen_batch: int = 56,
    seed: int = 9,
):
    qs = None
    if questions_json:
        raw = json.loads(Path(questions_json).read_text())
        qs = [(item["key"], item["prompt"]) for item in raw]
    run_calibrated_demos.remote(
        pins_bytes=Path(pins_path).read_bytes(),
        out_name=out_name,
        questions=qs,
        n_prompts_label=n_prompts_label,
        max_think=max_think,
        max_answer=max_answer,
        ans_scale=ans_scale,
        retry_scale=retry_scale,
        gen_batch=gen_batch,
        seed=seed,
    )
