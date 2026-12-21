#!/usr/bin/env python3
"""Merge K independent prompt-group chunks into multilayer_kv.pt + compute exact K-chunk empirical
per-direction standard errors and t-statistics (for all vocab directions & eigenmodes). — PI/Gemini 4 Neon
"""

from __future__ import annotations

import argparse
import gc
import glob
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
from slow_modes.self_lens.long_kv import summarize_matrix


def rank_binned_split_cos(Ma: torch.Tensor, Mb: torch.Tensor) -> dict[str, float]:
    """Compute agreement between split halves along singular-vector bands of the mean matrix."""
    M = 0.5 * (Ma + Mb)
    U, S, Vh = torch.linalg.svd(M, full_matrices=False)
    Da = (U.T @ Ma @ Vh.T).diagonal()  # quick projection along mean singular pairs
    # Exact Frobenius cosine in subspace U[:, a:b] Vh[a:b, :]
    D = M.shape[0]
    bins = [(0, 20), (20, 100), (100, 300), (300, 1000), (1000, min(2560, D)), (min(2560, D), D)]
    out = {}
    for lo, hi in bins:
        hi = min(hi, D)
        if lo >= hi:
            continue
        Pa = U[:, lo:hi].T @ Ma @ Vh[lo:hi, :].T
        Pb = U[:, lo:hi].T @ Mb @ Vh[lo:hi, :].T
        out[f"sv_{lo + 1}_{hi}"] = round(float(F.cosine_similarity(Pa.flatten(), Pb.flatten(), dim=0)), 4)
    return out


def compute_empirical_vocab_sig(
    chunk_mats: list[torch.Tensor],
    J_w: torch.Tensor,
    W_U_c: torch.Tensor,
    special: torch.Tensor,
    dev: torch.device,
) -> dict[str, torch.Tensor]:
    """Exact K-chunk empirical mean, SE, and t-stat for every vocab direction + special eigenmodes."""
    K = len(chunk_mats)
    V, D = W_U_c.shape
    ns = special.shape[0]
    n = ns + V

    # Remove SV1 from mean matrix, apply same projection to each chunk for nosv1 empirical SE
    M_mean = torch.stack(chunk_mats, dim=0).mean(0).to(dev)
    U, S, Vh = torch.linalg.svd(M_mean, full_matrices=False)
    u1, v1 = U[:, 0], Vh[0]
    del U, S, Vh, M_mean

    # Stack K chunks on GPU in bf16 (16 * 50MB = 0.8 GB)
    Ck_full = torch.stack([m.to(dev, dtype=torch.float32) for m in chunk_mats], dim=0)  # [K, D, D]
    # Remove rank-1 projection along mean (u1, v1) from each chunk cleanly
    s_k = torch.einsum("i,kij,j->k", u1, Ck_full, v1)  # [K]
    Ck_nosv1 = Ck_full - s_k[:, None, None] * (u1[:, None] * v1[None, :])[None, :, :]
    Ck_full_bf = Ck_full.to(torch.bfloat16)
    Ck_nosv1_bf = Ck_nosv1.to(torch.bfloat16)
    del Ck_full, Ck_nosv1

    gains_full = torch.empty(K, n, dtype=torch.float32)
    gains_nosv1 = torch.empty(K, n, dtype=torch.float32)

    # Special directions first (fast cuBLAS GEMM per chunk — ~40MB VRAM peak)
    sp = special.to(dev, dtype=torch.bfloat16)
    for k in range(K):
        gains_full[k, :ns] = ((sp @ Ck_full_bf[k].T) * sp).sum(1).float().cpu()
        gains_nosv1[k, :ns] = ((sp @ Ck_nosv1_bf[k].T) * sp).sum(1).float().cpu()

    J_w_bf = J_w.to(dev, dtype=torch.bfloat16)
    for s in range(0, V, 8192):
        e = min(s + 8192, V)
        # v_t = normalize(((W_U - mean) * (1 + norm_w)) @ J_w)
        x = F.normalize((W_U_c[s:e].to(dev) @ J_w_bf).float(), dim=1).to(torch.bfloat16)
        for k in range(K):
            gains_full[k, ns + s : ns + e] = ((x @ Ck_full_bf[k].T) * x).sum(1).float().cpu()
            gains_nosv1[k, ns + s : ns + e] = ((x @ Ck_nosv1_bf[k].T) * x).sum(1).float().cpu()

    del Ck_full_bf, Ck_nosv1_bf, J_w_bf
    torch.cuda.empty_cache()

    def stats(g: torch.Tensor) -> dict[str, torch.Tensor]:
        mean = g.mean(0)
        se = g.std(0, unbiased=True) / (K**0.5)
        tstat = mean / se.clamp_min(1e-12)
        return {"mean": mean.half(), "se": se.half(), "t": tstat.half()}

    return {"full": stats(gains_full), "nosv1": stats(gains_nosv1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--key-layers", default="16,24,32,48", help="Save full K chunks for these layers")
    ap.add_argument("--sig-layers", default="16,20,24,28,32,40,48", help="Compute exact K-chunk 248k-vocab SE/t for these layers")
    ap.add_argument("--jpp-repo", default="koayon/jpp-lenses")
    ap.add_argument("--jpp-file", default="qwen3.6-27b/lens.pt")
    ap.add_argument("--skip-vocab-sig", action="store_true")
    args = ap.parse_args()

    t0 = time.monotonic()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    chunks_dir = Path(args.chunks_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    chunk_files = sorted(chunks_dir.glob("chunk_*.pt"))
    assert chunk_files, f"No chunk_*.pt found in {chunks_dir}"
    K = len(chunk_files)
    meta0 = torch.load(chunk_files[0], map_location="cpu", weights_only=True)
    model_id = meta0["model"]
    revision = meta0["revision"]
    read_layer = int(meta0["read_layer"])
    write_layers = [int(x) for x in meta0["write_layers"]]
    n_per_chunk = int(meta0["n_prompts"])
    n_total = K * n_per_chunk
    print(f"[merge] {K} chunks x {n_per_chunk} prompts = {n_total} total prompts | {len(write_layers)} layers -> L{read_layer}", flush=True)

    # Load all chunks in CPU RAM (16 * 2.8 GB = 44.8 GB — easily fits in 504 GB RAM on Vast box; falls back cleanly on small runs)
    all_chunks = [torch.load(fp, map_location="cpu", weights_only=True) for fp in chunk_files]
    key_layers = {int(x) for x in args.key_layers.split(",") if x.strip()}
    sig_layers = {int(x) for x in args.sig_layers.split(",") if x.strip()}

    # Optional vocab-level empirical SE/t-stat setup
    W_U_c = None
    jpp_jacs = None
    if not args.skip_vocab_sig and any(l in sig_layers for l in write_layers):
        try:
            from huggingface_hub import hf_hub_download
            from safetensors import safe_open
            from transformers import AutoModelForCausalLM

            jpp_path = hf_hub_download(args.jpp_repo, args.jpp_file)
            jpp_jacs = torch.load(jpp_path, map_location="cpu", weights_only=True)["parameters"]["jacobians"]

            # Load only lm_head + final norm weight from local HF cache (no full model load!)
            idx_path = hf_hub_download(model_id, "model.safetensors.index.json", revision=revision)
            idx_data = json.loads(Path(idx_path).read_text())["weight_map"]
            lm_file = hf_hub_download(model_id, idx_data["lm_head.weight"], revision=revision)
            norm_key = "model.language_model.norm.weight" if "model.language_model.norm.weight" in idx_data else "model.norm.weight"
            norm_file = hf_hub_download(model_id, idx_data[norm_key], revision=revision)
            with safe_open(lm_file, framework="pt", device="cpu") as f:
                W_U = f.get_tensor("lm_head.weight").float()
            with safe_open(norm_file, framework="pt", device="cpu") as f:
                norm_w = f.get_tensor(norm_key).float()
            # Qwen3.5/3.6 RMSNorm uses (1 + weight); Qwen3 uses weight directly
            scale = (1.0 + norm_w) if ("qwen3.5" in model_id.lower() or "qwen3.6" in model_id.lower()) else norm_w
            W_U_c = ((W_U - W_U.mean(0)) * scale[None, :]).to(torch.bfloat16)
            del W_U, norm_w, scale
            print(f"[merge] Loaded W_U_c {tuple(W_U_c.shape)} + J++ lenses for exact {K}-chunk vocab significance!", flush=True)
        except Exception as err:
            print(f"[merge] WARNING: skipping vocab empirical sig ({err})", flush=True)

    lines = [
        f"# Multi-Layer Long-Lag KV Self-Lens ({model_id}, {len(write_layers)} layers -> L{read_layer}, N={n_total}, K={K} chunks)",
        "",
        f"Prompts: {n_total} real 160-token `<think>` traces ({K} independent chunks of {n_per_chunk}) | Write `[32..64]`, Read `[96..160]`",
        "",
        "| layer pair | ||M||_F | split-half cos (even/odd chunks) | eff rank | sym cos | SV1 share | top λ+ |",
        "|:--|--:|--:|--:|--:|--:|--:|",
    ]
    saved_layers = {}
    saved_chunks_key = {}
    empirical_sig = {}
    rank_bands = {}

    for l_idx in write_layers:
        mats = [c["layers"][l_idx].float() for c in all_chunks]
        Ma = torch.stack(mats[0::2], dim=0).mean(0)
        Mb = torch.stack(mats[1::2], dim=0).mean(0)
        M = 0.5 * (Ma + Mb)

        info = summarize_matrix(M, Ma, Mb, top_k=30)
        info["lens"] = M.to(torch.bfloat16)
        saved_layers[l_idx] = info
        lines.append(
            f"| `L{l_idx}->L{read_layer}` | `{info['norm']:.3f}` | `{info['split_cos']:.4f}` | **`{info['erank']:.1f}`** | `{info['sym_cos']:.4f}` | `{info['sv1_share']:.4f}` | `{float(info['top_pos_vals'][0]):+.4f}` |"
        )
        if l_idx in key_layers:
            saved_chunks_key[l_idx] = torch.stack([m.to(torch.bfloat16) for m in mats], dim=0)
            rank_bands[l_idx] = rank_binned_split_cos(Ma.to(dev), Mb.to(dev))
            print(f"[merge] L{l_idx} split={info['split_cos']:.4f} erank={info['erank']:.1f} bands={rank_bands[l_idx]}", flush=True)

        if W_U_c is not None and jpp_jacs is not None and l_idx in sig_layers and l_idx < len(jpp_jacs):
            # Build same 45 special directions (30 pos + 10 neg + 5 random)
            sym_M = 0.5 * (M + M.T).to(dev)
            _, evecs = torch.linalg.eigh(sym_M)
            pos_v = evecs[:, -30:].flip(1).T.cpu()
            neg_v = evecs[:, :10].T.cpu()
            rng = torch.Generator().manual_seed(20261218)
            rand_v = F.normalize(torch.randn(5, M.shape[0], generator=rng), dim=1)
            special = torch.cat([pos_v, neg_v, rand_v], dim=0)
            del sym_M, evecs

            sig = compute_empirical_vocab_sig(mats, jpp_jacs[l_idx].float(), W_U_c, special, dev)
            empirical_sig[l_idx] = sig
            t_nv = sig["nosv1"]["t"][45:].float().abs()
            print(
                f"[sig] L{l_idx} ({K} chunks, 248k vocab, no-SV1): |t|>=2: {(t_nv >= 2).float().mean()*100:.1f}%, "
                f"|t|>=3: {(t_nv >= 3).float().mean()*100:.1f}%, |t|>=5: {(t_nv >= 5).float().mean()*100:.1f}%, "
                f"median |t|={t_nv.median():.2f}",
                flush=True,
            )

    # Append rank-band convergence + empirical significance table to summary.md
    if rank_bands:
        lines += ["", "## Rank-Binned Split-Half Cosine (Even vs Odd Chunks)", ""]
        band_keys = list(next(iter(rank_bands.values())).keys())
        lines.append("| layer | " + " | ".join(band_keys) + " |")
        lines.append("|:--|" + "--:|" * len(band_keys))
        for l_idx in sorted(rank_bands):
            lines.append(f"| `L{l_idx}` | " + " | ".join(f"`{rank_bands[l_idx][k]:+.4f}`" for k in band_keys) + " |")

    if empirical_sig:
        lines += ["", f"## Exact {K}-Chunk Empirical Vocabulary Significance (no-SV1, all {W_U_c.shape[0]:,} tokens)", ""]
        lines.append("| layer | median `|t|` | `|t| >= 2` | `|t| >= 3` | `|t| >= 5` | top-30 eigenmodes `|t| >= 3` |")
        lines.append("|:--|--:|--:|--:|--:|--:|")
        for l_idx in sorted(empirical_sig):
            tv = empirical_sig[l_idx]["nosv1"]["t"][45:].float().abs()
            te = empirical_sig[l_idx]["nosv1"]["t"][:30].float().abs()
            lines.append(
                f"| `L{l_idx}` | `{tv.median():.2f}` | `{(tv >= 2).float().mean()*100:.1f}%` | `{(tv >= 3).float().mean()*100:.1f}%` | `{(tv >= 5).float().mean()*100:.1f}%` | `{(te >= 3).sum().item()}/30` |"
            )

    torch.save(
        {
            "model": model_id,
            "revision": revision,
            "read_layer": read_layer,
            "write_layers": write_layers,
            "n_prompts": n_total,
            "n_chunks": K,
            "mode": "full",
            "layers": saved_layers,
        },
        out_dir / "multilayer_kv.pt",
    )
    if saved_chunks_key:
        torch.save(
            {"model": model_id, "read_layer": read_layer, "n_prompts": n_total, "n_chunks": K, "chunks": saved_chunks_key},
            out_dir / "chunks_key_layers.pt",
        )
    if empirical_sig:
        torch.save(
            {"model": model_id, "read_layer": read_layer, "n_prompts": n_total, "n_chunks": K, "n_special": 45, "layers": empirical_sig},
            out_dir / "empirical_sig_248k.pt",
        )
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print(f"[merge] DONE in {time.monotonic() - t0:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
