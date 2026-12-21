"""Optimized multi-layer long-lag KV self-lens runner (4B local or 27B Vast RTX PRO 6000 S). — PI/Gemini 4 Neon

Computes exact full-rank [D, D] (or full-space r-probe RSVD) long-lag internal KV/Attention/DeltaNet
operators across MULTIPLE write layers simultaneously in ONE shared CUDA-Graph backward pass (1.0x cost).

Usage:
  python -u scripts/self_lens/fit_long_kv.py --model Qwen/Qwen3.6-27B --revision 1cda14dd71a3f47115850eb790f416f165da1cb5 \
      --write-layers 16,24,32,40,48 --read-layer 56 --prompts 16 --mode full --out outputs/long_kv_27b
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

for _cand in Path(__file__).resolve().parents:
    if (_cand / "src" / "slow_modes").exists():
        sys.path.insert(0, str(_cand / "src"))
        break
from slow_modes.self_lens.long_kv import jvp_fd_layer, summarize_matrix, time_batches, vjp_multilayer


def sample_trajectories(
    model, tok, prompts_path: Path, n_prompts: int, out_cache: Path,
    w_start_rel: int = 32, w_end_rel: int = 64, r_start_rel: int = 96, r_end_rel: int = 160,
    gen_batch: int = 8,
) -> list[dict]:
    if out_cache.exists():
        trajs = torch.load(out_cache, weights_only=False)
        if len(trajs) >= n_prompts:
            return trajs[:n_prompts]

    prompts_raw = [json.loads(line)["prompt"] for line in prompts_path.read_text().splitlines()][:n_prompts]
    trajs = []
    torch.manual_seed(2026)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    t0 = time.monotonic()
    for b0 in range(0, n_prompts, gen_batch):
        chunk = prompts_raw[b0 : b0 + gen_batch]
        enc = [
            tok.apply_chat_template(
                [{"role": "user", "content": p}],
                add_generation_prompt=True,
                enable_thinking=True,
                return_dict=False,
            )
            for p in chunk
        ]
        max_p = max(len(x) for x in enc)
        inp = torch.full((len(enc), max_p), tok.pad_token_id, dtype=torch.long, device="cuda")
        attn = torch.zeros_like(inp)
        for i, x in enumerate(enc):
            inp[i, max_p - len(x) :] = torch.tensor(x, device="cuda")
            attn[i, max_p - len(x) :] = 1
        with torch.no_grad():
            gen = model.generate(
                inp,
                attention_mask=attn,
                max_new_tokens=r_end_rel,
                min_new_tokens=r_end_rel,
                do_sample=True,
                temperature=0.8,
                top_p=0.95,
                pad_token_id=tok.pad_token_id,
            )
        for i, x in enumerate(enc):
            full_ids = gen[i, max_p - len(x) :].cpu()
            p_len = len(x)
            trajs.append({
                "ids": full_ids,
                "p_len": p_len,
                "w_start": p_len + w_start_rel,
                "w_end": p_len + w_end_rel,
                "r_start": p_len + r_start_rel,
                "r_end": p_len + r_end_rel,
                "prompt": chunk[i][:80],
            })
        print(f"[trajs] {len(trajs)}/{n_prompts} sampled ({time.monotonic() - t0:.1f}s)", flush=True)
    torch.save(trajs, out_cache)
    return trajs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.6-27B")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--prompts-jsonl", default="outputs/self_lens/qwen27b/cu128-docs/prompts.jsonl")
    ap.add_argument("--write-layers", default="16,24,32,40,48", help="'all' (0..read-1), 'even', or comma list")
    ap.add_argument("--read-layer", type=int, default=56)
    ap.add_argument("--prompts", type=int, default=16)
    ap.add_argument("--mode", choices=["pilot", "rsvd", "full"], default="full")
    ap.add_argument("--rank", type=int, default=128)
    ap.add_argument("--max-batch", type=int, default=32)
    ap.add_argument("--ckpt-every", type=int, default=8)
    ap.add_argument("--shard-id", type=int, default=0, help="0-based shard index for multi-GPU single-box runs")
    ap.add_argument("--num-shards", type=int, default=1, help="Total shards; shard takes interleaved prompts [shard_id::num_shards]")
    ap.add_argument("--chunk-size", type=int, default=0, help="If >0, save each chunk_size prompts as chunks/chunk_XX.pt for empirical SE/t-stat")
    ap.add_argument("--trajs-path", default="", help="Optional shared pre-sampled trajectories .pt path")
    ap.add_argument("--only-sample-trajs", action="store_true", help="Sample & save trajectories then exit (avoids multi-GPU race)")
    ap.add_argument("--no-capture", action="store_true")
    ap.add_argument("--relp", action="store_true")
    ap.add_argument("--out", default="outputs/self_lens/long_kv_27b")
    args = ap.parse_args()

    t0 = time.monotonic()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.write_layers == "all":
        write_layers = list(range(args.read_layer))
    elif args.write_layers == "even":
        write_layers = list(range(0, args.read_layer, 2))
    else:
        write_layers = [int(x) for x in args.write_layers.split(",")]
    capture = not args.no_capture

    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"Loading {args.model} (rev={args.revision})...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, dtype=torch.bfloat16).cuda().eval()
    model.requires_grad_(False)
    D = model.config.get_text_config().hidden_size
    print(f"Loaded in {time.monotonic() - t0:.1f}s | D={D} | write={write_layers} -> read=L{args.read_layer} | capture={capture}", flush=True)

    trajs_file = Path(args.trajs_path) if args.trajs_path else (out_dir / f"trajs_n{args.prompts}.pt")
    trajs_all = sample_trajectories(model, tok, Path(args.prompts_jsonl), args.prompts, trajs_file)
    if args.only_sample_trajs:
        print(f"[trajs] Sampled {len(trajs_all)} trajectories -> {trajs_file}; exiting (--only-sample-trajs)", flush=True)
        return
    assert 0 <= args.shard_id < args.num_shards
    shard_indices = list(range(args.shard_id, args.prompts, args.num_shards))
    trajs = [trajs_all[i] for i in shard_indices]
    n_local = len(trajs)
    print(f"[shard {args.shard_id}/{args.num_shards}] assigned {n_local}/{args.prompts} interleaved prompts", flush=True)

    # Auto-tune dim_batch on the median-length trajectory (also validates CUDA Graph vs eager <5%)
    tr_pilot = sorted(trajs, key=lambda t: len(t["ids"]))[len(trajs) // 2]
    best_batch, stats = time_batches(
        model, tr_pilot["ids"][None].cuda(), write_layers, args.read_layer,
        tr_pilot["w_start"], tr_pilot["w_end"], tr_pilot["r_start"], tr_pilot["r_end"],
        max_batch=args.max_batch, n_probe=64, capture=capture, use_relp=args.relp,
    )
    best_row = next(r for r in stats if r["batch"] == best_batch)
    est_full_min = best_row["seconds"] * (D / best_row["probes"]) * n_local / 60.0
    print(f"[pilot s{args.shard_id}] pilot_len={len(tr_pilot['ids'])} stats={stats}", flush=True)
    print(f"[pilot s{args.shard_id}] best dim_batch={best_batch} -> est FULL {D}x{D} x {n_local} prompts ({len(write_layers)} layers): {est_full_min:.1f} min", flush=True)
    pilot_fn = f"pilot_s{args.shard_id}.json" if args.num_shards > 1 else "pilot.json"
    (out_dir / pilot_fn).write_text(json.dumps({"shard": args.shard_id, "n_local": n_local, "best_batch": best_batch, "stats": stats, "est_full_min": round(est_full_min, 2)}, indent=2))
    if args.mode == "pilot":
        return

    if args.mode == "full" and args.chunk_size > 0:
        # Chunked mode: save every chunk_size prompts as an independent bf16 mean matrix across all write_layers.
        assert n_local % args.chunk_size == 0, f"n_local={n_local} must be divisible by chunk_size={args.chunk_size}"
        chunks_per_shard = n_local // args.chunk_size
        chunks_dir = out_dir / "chunks"
        chunks_dir.mkdir(parents=True, exist_ok=True)
        eye = torch.eye(D, device="cuda", dtype=torch.float32)
        t_fit = time.monotonic()
        for lc in range(chunks_per_shard):
            gc_id = args.shard_id * chunks_per_shard + lc
            chunk_file = chunks_dir / f"chunk_{gc_id:02d}.pt"
            if chunk_file.exists():
                print(f"[shard {args.shard_id}] chunk {gc_id:02d} already exists -> skipping", flush=True)
                continue
            acc = [torch.zeros(D, D, dtype=torch.float32) for _ in write_layers]
            p_ids = []
            for j in range(args.chunk_size):
                loc_idx = lc * args.chunk_size + j
                tr = trajs[loc_idx]
                p_ids.append(shard_indices[loc_idx])
                td = time.monotonic()
                cur_batch = best_batch
                while True:
                    try:
                        Ms = vjp_multilayer(
                            model, tr["ids"][None].cuda(), write_layers, args.read_layer, eye,
                            tr["w_start"], tr["w_end"], tr["r_start"], tr["r_end"],
                            dim_batch=cur_batch, capture=capture, use_relp=args.relp,
                        )
                        break
                    except RuntimeError as err:
                        if "out of memory" not in str(err).lower() or cur_batch <= 1:
                            raise
                        nxt = max(1, cur_batch // 2)
                        print(f"[s{args.shard_id}] prompt {loc_idx + 1} (len={len(tr['ids'])}) OOM at dim_batch={cur_batch} -> retrying dim_batch={nxt}", flush=True)
                        gc.collect()
                        torch.cuda.empty_cache()
                        cur_batch = nxt
                for m_i, M in enumerate(Ms):
                    acc[m_i] += M
                done_tot = loc_idx + 1
                print(
                    f"[s{args.shard_id} c{gc_id:02d}] prompt {done_tot:3d}/{n_local} (gid={shard_indices[loc_idx]}, len={len(tr['ids'])}, b={cur_batch}) "
                    f"done in {time.monotonic() - td:.1f}s (total {(time.monotonic() - t_fit) / 60:.1f}m)",
                    flush=True,
                )
            tmp = chunks_dir / f"chunk_{gc_id:02d}.pt.tmp"
            torch.save(
                {
                    "chunk_id": gc_id,
                    "shard_id": args.shard_id,
                    "n_prompts": args.chunk_size,
                    "prompt_indices": p_ids,
                    "model": args.model,
                    "revision": args.revision,
                    "read_layer": args.read_layer,
                    "write_layers": write_layers,
                    "layers": {l_idx: (acc[m_i] / args.chunk_size).to(torch.bfloat16) for m_i, l_idx in enumerate(write_layers)},
                },
                tmp,
            )
            tmp.replace(chunk_file)
            print(f"[s{args.shard_id}] SAVED {chunk_file.name} ({args.chunk_size} prompts)", flush=True)
        print(f"[s{args.shard_id}] ALL {chunks_per_shard} chunks finished in {(time.monotonic() - t_fit) / 60:.1f} min", flush=True)
        return

    if args.mode == "full":
        eye = torch.eye(D, device="cuda", dtype=torch.float32)
        ckpt_path = out_dir / "ckpt.pt"
        start_idx = 0
        if ckpt_path.exists():
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            if ck.get("write_layers") == write_layers and ck.get("n_prompts") == args.prompts:
                start_idx = int(ck["done"])
                half_a = [m.float() for m in ck["half_a"]]
                half_b = [m.float() for m in ck["half_b"]]
                print(f"[full] Resumed from {ckpt_path}: {start_idx}/{args.prompts} prompts done", flush=True)
            else:
                half_a = [torch.zeros(D, D, dtype=torch.float32) for _ in write_layers]
                half_b = [torch.zeros(D, D, dtype=torch.float32) for _ in write_layers]
        else:
            half_a = [torch.zeros(D, D, dtype=torch.float32) for _ in write_layers]
            half_b = [torch.zeros(D, D, dtype=torch.float32) for _ in write_layers]
        t_fit = time.monotonic()
        for idx in range(start_idx, args.prompts):
            tr = trajs[idx]
            td = time.monotonic()
            cur_batch = best_batch
            while True:
                try:
                    Ms = vjp_multilayer(
                        model, tr["ids"][None].cuda(), write_layers, args.read_layer, eye,
                        tr["w_start"], tr["w_end"], tr["r_start"], tr["r_end"],
                        dim_batch=cur_batch, capture=capture, use_relp=args.relp,
                    )
                    break
                except RuntimeError as err:
                    if "out of memory" not in str(err).lower() or cur_batch <= 1:
                        raise
                    nxt = max(1, cur_batch // 2)
                    print(f"[full] prompt {idx + 1} (len={len(tr['ids'])}) OOM at dim_batch={cur_batch} -> retrying dim_batch={nxt}", flush=True)
                    gc.collect()
                    torch.cuda.empty_cache()
                    cur_batch = nxt
            dst = half_a if idx % 2 == 0 else half_b
            for m_i, M in enumerate(Ms):
                dst[m_i] += M
            done = idx + 1
            print(f"[full] prompt {done:3d}/{args.prompts} (len={len(tr['ids'])}, b={cur_batch}) done in {time.monotonic() - td:.1f}s (total {(time.monotonic() - t_fit) / 60:.1f}m)", flush=True)
            if done % args.ckpt_every == 0 and done < args.prompts:
                tmp = out_dir / "ckpt.pt.tmp"
                torch.save(
                    {"done": done, "n_prompts": args.prompts, "write_layers": write_layers, "half_a": [m.half() for m in half_a], "half_b": [m.half() for m in half_b]},
                    tmp,
                )
                tmp.replace(ckpt_path)
                # Write live progress split-half check on key layers
                na, nb = (done + 1) // 2, done // 2
                if nb > 0:
                    prog = {
                        write_layers[i]: round(float(F.cosine_similarity((half_a[i] / na).flatten(), (half_b[i] / nb).flatten(), dim=0)), 4)
                        for i in sorted({0, len(write_layers) // 4, len(write_layers) // 2, (3 * len(write_layers)) // 4, len(write_layers) - 1})
                    }
                    print(f"[ckpt] {done}/{args.prompts} saved | live split-half cos={prog}", flush=True)
        na, nb = (args.prompts + 1) // 2, args.prompts // 2
        half_a = [m / na for m in half_a]
        half_b = [m / nb for m in half_b]
    else:
        # Full-space Randomized SVD (r probes) across ALL write_layers!
        rng = torch.Generator(device="cuda").manual_seed(61271)
        Omega = F.normalize(torch.randn(args.rank, D, generator=rng, device="cuda"), dim=-1)
        Wa = [torch.zeros(args.rank, D, dtype=torch.float32) for _ in write_layers]
        Wb = [torch.zeros(args.rank, D, dtype=torch.float32) for _ in write_layers]
        t_fit = time.monotonic()
        for idx, tr in enumerate(trajs):
            Ms = vjp_multilayer(
                model, tr["ids"][None].cuda(), write_layers, args.read_layer, Omega,
                tr["w_start"], tr["w_end"], tr["r_start"], tr["r_end"],
                dim_batch=min(best_batch, args.rank), capture=capture, use_relp=args.relp,
            )
            dst = Wa if idx % 2 == 0 else Wb
            for m_i, W in enumerate(Ms):
                dst[m_i] += W / (args.prompts / 2)
        print(f"[rsvd] Pass 1 (all {len(write_layers)} layers) done in {time.monotonic() - t_fit:.1f}s", flush=True)
        half_a, half_b = [], []
        for m_i, l_idx in enumerate(write_layers):
            W_full = 0.5 * (Wa[m_i] + Wb[m_i])
            Q_in, _ = torch.linalg.qr(W_full.T.cuda())  # [D, r]
            Za = torch.zeros(args.rank, D, device="cuda")
            Zb = torch.zeros(args.rank, D, device="cuda")
            for idx, tr in enumerate(trajs):
                z = jvp_fd_layer(
                    model, tr["ids"][None].cuda(), l_idx, args.read_layer, Q_in.T,
                    tr["w_start"], tr["w_end"], tr["r_start"], tr["r_end"], eps=0.25, batch=min(32, args.rank),
                )
                (Za if idx % 2 == 0 else Zb).add_(z / (args.prompts / 2))
            half_a.append((Za.T @ Q_in.T).cpu())
            half_b.append((Zb.T @ Q_in.T).cpu())
            print(f"[rsvd] Pass 2 L{l_idx}->L{args.read_layer} done ({time.monotonic() - t_fit:.1f}s)", flush=True)

    # Free model weights before GPU SVD/eigh summary across all layers
    del model
    torch.cuda.empty_cache()

    # Summarize & save every layer cleanly (weights_only=True safe!)
    lines = [
        f"# Multi-Layer Long-Lag KV Self-Lens ({args.model}, {write_layers} -> L{args.read_layer}, mode={args.mode})",
        "",
        f"Prompts: {args.prompts} real 160-token `<think>` traces | Write `[32..64]`, Read `[96..160]` | Time: {(time.monotonic() - t0) / 60:.1f} min",
        "",
        "| layer pair | ||M||_F | split-half cos | eff rank | sym cos(M, M^T) | SV1 share | top λ+ |",
        "|:--|--:|--:|--:|--:|--:|--:|",
    ]
    saved = {}
    for m_i, l_idx in enumerate(write_layers):
        Ma, Mb = half_a[m_i], half_b[m_i]
        M = 0.5 * (Ma + Mb)
        info = summarize_matrix(M, Ma, Mb, top_k=12)
        lines.append(
            f"| `L{l_idx}->L{args.read_layer}` | `{info['norm']:.3f}` | `{info['split_cos']:.4f}` | **`{info['erank']:.1f}`** | `{info['sym_cos']:.4f}` | `{info['sv1_share']:.4f}` | `{float(info['top_pos_vals'][0]):+.4f}` |"
        )
        saved[l_idx] = {
            "lens": M.half(),
            "split_cos": info["split_cos"],
            "erank": info["erank"],
            "sym_cos": info["sym_cos"],
            "sv1_share": info["sv1_share"],
            "top_pos_vals": info["top_pos_vals"],
            "top_pos_vecs": info["top_pos_vecs"].half(),
            "top_neg_vals": info["top_neg_vals"],
            "top_neg_vecs": info["top_neg_vecs"].half(),
        }

    md = "\n".join(lines) + "\n"
    (out_dir / "summary.md").write_text(md)
    torch.save(
        {"model": args.model, "revision": args.revision, "read_layer": args.read_layer, "write_layers": write_layers, "n_prompts": args.prompts, "mode": args.mode, "layers": saved},
        out_dir / "multilayer_kv.pt",
    )
    print("\n" + md, flush=True)


if __name__ == "__main__":
    main()
