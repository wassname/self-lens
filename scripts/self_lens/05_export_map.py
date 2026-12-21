#!/usr/bin/env python3
"""Export ONE converged 27B long-lag KV self-lens layer (default L24->L56, 64 rich prompts)
into the native web/explorer binary dataset format + save exact demo pin indices. — PI/Gemini 4 Neon
"""

from __future__ import annotations

import argparse
import glob
import gzip
import json
import time
import unicodedata
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter
from scipy.spatial import cKDTree
from transformers import AutoTokenizer

SNAP = (
    Path.home()
    / ".cache/huggingface/hub/models--Qwen--Qwen3.6-27B/snapshots/1cda14dd71a3f47115850eb790f416f165da1cb5"
)
LEVELS = [(495, 432, 7.0), (990, 864, 5.0), (1980, 1728, 4.0)]
SEA = 0.35


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kv-pt", default="outputs/self_lens/long_kv_27b_all56_n64/multilayer_kv.pt")
    ap.add_argument("--sig-pt", default=None, help="Optional empirical_sig_248k.pt for exact K-chunk per-direction SEs")
    ap.add_argument("--layer", type=int, default=24)
    ap.add_argument("--dataset-id", default="qwen27b_l24")
    ap.add_argument("--explorer-dir", default="outputs/self_lens/explorer")
    ap.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    ap.add_argument("--label", default=None, help="Optional concise dropdown label for manifest.json")
    ap.add_argument("--jpp-only", action="store_true", help="Export 0-lag koayon J++ lens at --layer (contrasting lens vs long-lag KV self-lens)")
    ap.add_argument("--include-strange", action="store_true", help="Include 40 Dark+/Dark-/Osc strange modes + 2,400 non-vocab frontier points as outer UMAP islands")
    ap.add_argument("--only-pins", action="store_true", help="Reuse existing UMAP & terrain and only rebuild spatially-spread demo pins")
    ap.add_argument("--refresh-readouts", action="store_true", help="Reuse existing UMAP/terrain/pins and only refresh pure-word tops.i32 + readout25.json")
    args = ap.parse_args()

    t0 = time.monotonic()
    dev = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    print(f"Building explorer dataset '{args.dataset_id}' (L{args.layer}, jpp_only={args.jpp_only}) on {dev}...", flush=True)

    jpp_path = glob.glob(
        str(Path.home() / ".cache/huggingface/hub/models--koayon--jpp-lenses/snapshots/*/qwen3.6-27b/lens.pt")
    )[0]
    if args.jpp_only:
        jpp_all = torch.load(jpp_path, map_location="cpu", weights_only=True)["parameters"]["jacobians"]
        M_full = jpp_all[args.layer].float()  # 0-lag J_{layer -> final}
        read_layer = 63
        split_r = 0.995
        kv = {"n_prompts": 64, "n_chunks": 0}
        S_j = torch.linalg.svdvals(M_full.to(dev))
        s2 = S_j.square()
        p_sv = s2 / s2.sum().clamp_min(1e-12)
        d_info = {
            "sv1_share": float(p_sv[0].item()),
            "erank": float(torch.exp(-(p_sv * p_sv.clamp_min(1e-12).log()).sum()).item()),
        }
        del jpp_all, S_j, s2, p_sv
    else:
        kv = torch.load(args.kv_pt, map_location="cpu", weights_only=True)
        read_layer = int(kv["read_layer"])
        d_info = kv["layers"][args.layer]
        if "lens" in d_info:
            M_full = d_info["lens"].float()  # [5120, 5120]
            split_r = float(d_info["split_cos"])
        else:
            ck_path = Path(args.kv_pt).parent / "chunks_key_layers.pt"
            ck = torch.load(ck_path, map_location="cpu", weights_only=True)["chunks"][args.layer].float()
            M_full = ck.mean(0)
            split_r = float(F.cosine_similarity(ck[0::2].mean(0).double().flatten(), ck[1::2].mean(0).double().flatten(), dim=0))
            del ck
    D = M_full.shape[0]

    # Symmetric eigenmodes of M_full (top 30 self-reinforcing + top 10 self-opposing)
    sym_M = 0.5 * (M_full + M_full.T).to(dev)
    evals, evecs = torch.linalg.eigh(sym_M)
    pos_vecs = evecs[:, -30:].flip(1).T.cpu()  # [30, D]
    neg_vecs = evecs[:, :10].T.cpu()  # [10, D]
    pos_vals = evals[-30:].flip(0).cpu()
    del sym_M, evals, evecs
    torch.cuda.empty_cache()

    rng = torch.Generator().manual_seed(20261218)
    rand_vecs = F.normalize(torch.randn(5, D, generator=rng), dim=1)
    special_parts = [pos_vecs, neg_vecs, rand_vecs]
    special_names = (
        [f"Self e+{i + 1}" for i in range(30)]
        + [f"Self e-{i + 1}" for i in range(10)]
        + [f"Random {i + 1}" for i in range(5)]
    )

    # Load W_U, norm_w, J_write, J_read
    with safe_open(SNAP / "model-00008-of-00015.safetensors", framework="pt", device="cpu") as f:
        W_U = f.get_tensor("lm_head.weight")  # bf16 [248320, 5120]
    with safe_open(SNAP / "model-00015-of-00015.safetensors", framework="pt", device="cpu") as f:
        norm_w = f.get_tensor("model.language_model.norm.weight").float()
    jpp = torch.load(jpp_path, map_location="cpu", weights_only=True)["parameters"]["jacobians"]
    J_w = jpp[args.layer].float().to(dev)
    J_r = torch.eye(D, device=dev, dtype=torch.float32) if args.jpp_only else jpp[read_layer].float().to(dev)
    del jpp

    strange_basis = None
    frontier_vecs = None
    frontier_names: list[str] = []
    if args.include_strange and not args.jpp_only:
        from slow_modes.self_lens.strange import build_strange_frontier_cloud, extract_strange_modes
        sm = extract_strange_modes(M_full, J_w.cpu(), n_dark_pos=12, n_dark_neg=8, n_osc_planes=10)
        osc_interleaved = torch.stack([sm["osc_a"], sm["osc_b"]], dim=1).reshape(20, D)
        strange_basis = torch.cat([sm["dark_pos"], sm["dark_neg"], osc_interleaved], dim=0)  # [40, D]
        special_parts.append(strange_basis)
        special_names += (
            [f"Dark+{i + 1}" for i in range(12)]
            + [f"Dark-{i + 1}" for i in range(8)]
            + [f"Osc{i + 1}{ab}" for i in range(10) for ab in ("A", "B")]
        )
        frontier_vecs, frontier_names = build_strange_frontier_cloud(
            M_full, J_w.cpu(), n_dark_cloud=48, n_osc_cloud=48, n_mix_cloud=2400, n_rand_cloud=2400, seed=42
        )
        print(f"Added 40 strange modes + {len(frontier_names)} non-vocab frontier cloud points", flush=True)

    special = torch.cat(special_parts, dim=0)
    ns = len(special_names)

    V = W_U.shape[0]
    tok = AutoTokenizer.from_pretrained(str(SNAP))
    labels = [tok.decode([i]) for i in range(V)] + frontier_names

    # Build normalized write directions for every vocabulary token: v_t = normalize(J_w^T @ ((W_U - mean)*(1+norm_w)))
    scale_w = (1.0 + norm_w).to(dev)
    W_U_mean = W_U.float().mean(0).to(dev)
    W_U_gpu = W_U.to(dev)  # bf16 ~2.5 GB on GPU
    bank = torch.empty(V, D, dtype=torch.float32, device="cpu")
    for s in range(0, V, 8192):
        blk = (W_U_gpu[s : s + 8192].float() - W_U_mean) * scale_w
        bank[s : s + 8192] = F.normalize(blk @ J_w, dim=1).cpu()
    P_parts = [special, bank] + ([frontier_vecs] if frontier_vecs is not None else [])
    P = torch.cat(P_parts, dim=0)  # [n, D]
    n = len(P)
    del bank
    print(f"Built {n} directions in {time.monotonic() - t0:.1f}s", flush=True)

    # Build pure-word semantic mask over vocab: eliminates punctuation (' ,', '—or'), special tokens
    # (<|fim_suffix|>), partial UTF-8 bytes (\ufffd), emojis, and 1-2 char fragments from all readouts.
    special_ids = set(tok.all_special_ids)

    def is_pure_word(tid: int, s: str) -> bool:
        if tid in special_ids or "\ufffd" in s:
            return False
        t = s.strip()
        if not t or not all(unicodedata.category(c).startswith("L") for c in t):
            return False
        if all(ord(c) < 128 for c in t):
            return s.startswith(" ") and len(t) >= 3
        return len(t) >= 2

    pure_idx = torch.tensor([i for i in range(V) if is_pure_word(i, labels[i])], dtype=torch.long)
    pure_idx_np = pure_idx.numpy()
    labels_low = [s.strip().lower() for s in labels]
    print(f"Pure-word semantic readout vocab: {len(pure_idx)}/{V} ({100*len(pure_idx)/V:.1f}%)", flush=True)

    # Score gains and case-deduplicated top-6 pure-word readouts (full lens)
    # Gain scaled x1000 so values sit cleanly on [-120, +130] for explorer colorbar
    SCALE = 1000.0
    M_f_g = M_full.to(dev)
    gain_f = torch.empty(n, dtype=torch.float32)
    tops_full = torch.empty(n, 4, 6, dtype=torch.int32)

    # Pre-center, scale by final RMSNorm weight, and restrict to pure semantic words (32% smaller & faster!)
    W_U_c_pure = (
        (W_U.float() - W_U.float().mean(0))[pure_idx] * scale_w.cpu()[None, :]
    ).to(device=dev, dtype=torch.bfloat16)
    del W_U_gpu

    def rms_logits_pure(h: torch.Tensor) -> torch.Tensor:
        hn = F.normalize(h, dim=-1)
        return (hn.to(W_U_c_pure.dtype) @ W_U_c_pure.T).float()

    def topk_dedup_ids(scores_2d: torch.Tensor, k: int = 6) -> torch.Tensor:
        """Pick top-k token IDs per row with case-insensitive deduplication."""
        cand = scores_2d.topk(min(k * 3, scores_2d.shape[1]), dim=1).indices.cpu().numpy()
        out = np.empty((cand.shape[0], k), dtype=np.int32)
        for r in range(cand.shape[0]):
            seen = set()
            c_out = 0
            for j in cand[r]:
                tid = int(pure_idx_np[j])
                lw = labels_low[tid]
                if lw not in seen:
                    seen.add(lw)
                    out[r, c_out] = tid
                    c_out += 1
                    if c_out == k:
                        break
            while c_out < k:
                out[r, c_out] = int(pure_idx_np[cand[r, c_out]])
                c_out += 1
        return torch.from_numpy(out)

    for s in range(0, n, 1024):
        x = P[s : s + 1024].to(dev)  # [b, D]
        mf_x = x @ M_f_g.T
        gain_f[s : s + 1024] = ((mf_x * x).sum(1) * SCALE).cpu()

        # Self+ / Self- at read layer L56 (64-128 tokens later)
        lg_sf = rms_logits_pure(mf_x @ J_r.T)
        tops_full[s : s + 1024, 0] = topk_dedup_ids(lg_sf, 6)
        tops_full[s : s + 1024, 1] = topk_dedup_ids(-lg_sf, 6)

        # Ordinary+ / Ordinary- at write layer
        lg_ord = rms_logits_pure(x @ J_w.T)
        tops_full[s : s + 1024, 2] = topk_dedup_ids(lg_ord, 6)
        tops_full[s : s + 1024, 3] = topk_dedup_ids(-lg_ord, 6)

        if s % (1024 * 64) == 0:
            print(f"  scored {s}/{n} ({time.monotonic() - t0:.1f}s)", flush=True)

    def build_readout25(pin_entries: list[dict]) -> dict[str, dict[str, list[str]]]:
        """Compute case-deduplicated top-25 pure-word readouts (write & L56) for every demo pin."""
        if not pin_entries:
            return {}
        vecs_p = torch.stack([F.normalize(p["vec"].float(), dim=0) for p in pin_entries]).to(dev)
        mf_p = vecs_p @ M_f_g.T
        lg_r = rms_logits_pure(mf_p @ J_r.T)
        lg_w = rms_logits_pure(vecs_p @ J_w.T)
        r_pos = topk_dedup_ids(lg_r, 25).tolist()
        r_neg = topk_dedup_ids(-lg_r, 25).tolist()
        w_pos = topk_dedup_ids(lg_w, 25).tolist()
        w_neg = topk_dedup_ids(-lg_w, 25).tolist()
        out = {}
        for i, p in enumerate(pin_entries):
            out[p["name"]] = {
                "w_pos": [labels[t].strip() for t in w_pos[i]],
                "w_neg": [labels[t].strip() for t in w_neg[i]],
                "r_pos": [labels[t].strip() for t in r_pos[i]],
                "r_neg": [labels[t].strip() for t in r_neg[i]],
            }
        return out

    dest = Path(args.explorer_dir) / "datasets" / args.dataset_id
    dest.mkdir(parents=True, exist_ok=True)
    if args.refresh_readouts:
        tops_full.numpy().astype(np.int32).tofile(dest / "tops.i32")
        pairs_file = dest / "pairs.json"
        if pairs_file.exists():
            pairs_d = json.loads(pairs_file.read_text())
            pin_entries = []
            for p in pairs_d.get("pins", []):
                pt = p.get("point")
                if pt is not None:
                    d_i, sgn = int(pt) // 2, (1.0 if int(pt) % 2 == 0 else -1.0)
                    pin_entries.append({"name": p["name"], "vec": sgn * P[d_i]})
            r25 = build_readout25(pin_entries)
            (dest / "readout25.json").write_text(json.dumps(r25, ensure_ascii=False))
            print(f"Refreshed pure-word tops.i32 + readout25.json ({len(r25)} pins) -> {dest} in {time.monotonic()-t0:.1f}s", flush=True)
        else:
            print(f"Refreshed pure-word tops.i32 -> {dest} in {time.monotonic()-t0:.1f}s", flush=True)
        return

    # Use exact K-chunk empirical SEs when available; otherwise fall back to split-half reliability proxy
    sig_path = None if args.jpp_only else (Path(args.sig_pt) if args.sig_pt else Path(args.kv_pt).parent / "empirical_sig_248k.pt")
    se_source = "0-lag J++ analytic proxy" if args.jpp_only else "split-half proxy"
    if sig_path is not None and sig_path.exists():
        sig_blob = torch.load(sig_path, map_location="cpu", weights_only=True)
        if args.layer in sig_blob.get("layers", {}):
            sl = sig_blob["layers"][args.layer]
            se_saved = (sl["full"]["se"].float() * SCALE).clamp_min(1e-3)
            if len(se_saved) == n:
                mean_diff = float((sl["full"]["mean"].float() * SCALE - gain_f).abs().median())
                assert mean_diff < 1.0, f"Empirical sig alignment mismatch (median diff {mean_diff:.3f})"
                se_f = se_saved
                se_source = f"exact {int(sig_blob.get('n_chunks', kv.get('n_chunks', 16)))}-chunk empirical SE"
                print(f"Loaded {se_source} from {sig_path} (median mean diff {mean_diff:.4f})", flush=True)
            elif len(se_saved) == 45 + V and ns > 45:
                # Copy exact 16-chunk SEs for 45 base modes + V vocab tokens; proxy for added strange/frontier points
                se_f = (gain_f.abs() * np.sqrt(max(1.0 - split_r, 0.01) / 2.0)).clamp_min(0.5)
                se_f[:45] = se_saved[:45]
                se_f[ns : ns + V] = se_saved[45 : 45 + V]
                se_source = f"exact {int(sig_blob.get('n_chunks', kv.get('n_chunks', 16)))}-chunk SE (+ strange/frontier)"
                print(f"Loaded {se_source} from {sig_path}", flush=True)
            else:
                se_f = (gain_f.abs() * np.sqrt(max(1.0 - split_r, 0.01) / 2.0)).clamp_min(0.5)
        else:
            se_f = (gain_f.abs() * np.sqrt(max(1.0 - split_r, 0.01) / 2.0)).clamp_min(0.5)
    else:
        se_f = (gain_f.abs() * np.sqrt(max(1.0 - split_r, 0.01) / 2.0)).clamp_min(0.5)

    print(f"Scored all {n} directions in {time.monotonic() - t0:.1f}s; running PCA64 -> UMAP...", flush=True)
    if args.only_pins and (dest / "points.f32").exists():
        xy = np.fromfile(dest / "points.f32", dtype=np.float32).reshape(-1, 2)
        print(f"Reusing existing UMAP ({len(xy)} pts) from {dest / 'points.f32'}", flush=True)
    else:
        # PCA 64 on vocab (+ orthonormalized strange subspace + orthogonal residual when --include-strange) -> UMAP 2D
        C = torch.zeros(D, D, device=dev, dtype=torch.float64)
        for s in range(ns, ns + V, 16384):
            x = P[s : min(s + 16384, ns + V)].to(dev).double()
            C += x.T @ x
        _, vecs = torch.linalg.eigh(C)
        pcs = vecs[:, -64:].float()
        if strange_basis is not None:
            # Orthonormalize [64 vocab PCs, 40 strange modes] + orthogonal residual norm so non-vocab strange & random
            # directions preserve their true distance outside the vocabulary manifold and form genuine outer islands.
            Q, _ = torch.linalg.qr(torch.cat([pcs, strange_basis.to(dev).T], dim=1))
            chunks_z = []
            for s in range(0, n, 16384):
                xb = P[s : s + 16384].to(dev)
                proj = xb @ Q
                resid = (xb - proj @ Q.T).norm(dim=1, keepdim=True) * 1.5
                chunks_z.append(torch.cat([proj, resid], dim=1).cpu())
            zp = torch.cat(chunks_z, dim=0).numpy()
            del Q
        else:
            zp = torch.cat([P[s : s + 16384].to(dev) @ pcs for s in range(0, n, 16384)]).cpu().numpy()
        del C, vecs, pcs
        torch.cuda.empty_cache()

        z = np.empty((2 * n, zp.shape[1]), dtype=np.float32)
        z[0::2], z[1::2] = zp, -zp
        if strange_basis is not None:
            # Keep orthogonal residual positive for both +v and -v so random badlands cluster cleanly together
            z[1::2, -1] = zp[:, -1]
        from umap import UMAP

        xy = UMAP(
            n_neighbors=30, min_dist=0.25, metric="cosine", n_jobs=-1, low_memory=True, verbose=False
        ).fit_transform(z).astype(np.float32)
        print(f"UMAP done in {time.monotonic() - t0:.1f}s", flush=True)

        # Export explorer binary files (full lens only; dirs.f32 keeps 4-float stride for UI compat)
        xy.tofile(dest / "points.f32")
        np.stack([gain_f.numpy(), se_f.numpy(), gain_f.numpy(), se_f.numpy()], 1).astype(np.float32).tofile(
            dest / "dirs.f32"
        )
        tops_full.numpy().astype(np.int32).tofile(dest / "tops.i32")
        (dest / "labels.json.gz").write_bytes(gzip.compress(json.dumps(labels, ensure_ascii=False).encode()))

    # Build 3-level smoothed elevation grids + landmarks
    names = special_names + labels
    lo, hi = xy.min(0), xy.max(0)
    pad = (hi - lo) * 0.02
    lo, hi = lo - pad, hi + pad
    direction = np.arange(len(xy)) // 2
    def clean_landmark_word(s: str) -> bool:
        t = s.strip()
        return s.startswith(" ") and len(t) >= 4 and t.isascii() and t.isalpha()

    readable = np.array([d < ns or (d >= ns + V) or clean_landmark_word(labels[d - ns]) for d in direction])
    readable_any = np.array([d < ns or (d >= ns + V) or (len(labels[d - ns].strip()) >= 3 and labels[d - ns].strip().isascii() and labels[d - ns].strip().isalpha()) for d in direction])
    elev_map = {"full": (gain_f.numpy(), se_f.numpy())}
    landmarks, grids = {}, {}
    if args.only_pins and (dest / "landmarks.json").exists():
        landmarks = json.loads((dest / "landmarks.json").read_text())
    else:
        for k, (cols, rows, width) in enumerate(LEVELS):
            cell = ((xy - lo) / (hi - lo) * [cols - 1, rows - 1]).round().astype(int)
            flat = cell[:, 1] * cols + cell[:, 0]
            tree = cKDTree(cell)

            def smooth(values, sigma, flat=flat, cols=cols, rows=rows):
                return gaussian_filter(
                    np.bincount(flat, weights=values, minlength=cols * rows).reshape(rows, cols), sigma
                )

            coarse = LEVELS[0][2] * cols / LEVELS[0][0]
            count = smooth(np.ones(len(xy)), width)
            coast = smooth(np.ones(len(xy)), coarse)
            sea_thresh = 0.08 if strange_basis is not None else SEA
            land = coast > sea_thresh * np.median(coast[coast > 0])
            enough = count * 2 * np.pi * width**2 >= 3
            for variant, (gv, sv) in elev_map.items():
                g_pts, s2_pts = gv[direction], sv[direction] ** 2
                g = np.where(
                    enough,
                    smooth(g_pts, width) / np.maximum(count, 1e-12),
                    smooth(g_pts, coarse) / np.maximum(coast, 1e-12),
                )
                dens = np.where(enough, count, coast)
                s2 = np.where(enough, smooth(s2_pts, width), smooth(s2_pts, coarse)) / np.maximum(dens, 1e-12)
                se_grid = np.sqrt(s2 / np.maximum(dens * 2 * np.pi * np.where(enough, width, coarse) ** 2, 1))
                g[~land], se_grid[~land] = np.nan, np.nan
                np.stack([g, se_grid], -1).astype(np.float32).tofile(dest / f"grid_{variant}_L{k}.f32")
                grids[variant, k] = [rows, cols]
                size, n_peaks, n_basins = [(24, 18, 10), (30, 45, 25), (40, 110, 60)][k]
                out_lm = []
                for kind, field, filt, order, count_k in (
                    ("peak", np.nan_to_num(g, nan=-np.inf), maximum_filter, -1, n_peaks),
                    ("basin", np.nan_to_num(g, nan=np.inf), minimum_filter, 1, n_basins),
                ):
                    r, c = np.nonzero((field == filt(field, size)) & np.isfinite(g))
                    for j in np.argsort(order * g[r, c])[:count_k]:
                        _, near_raw = tree.query([c[j], r[j]], k=80)
                        near = [int(i) for i in near_raw if readable[i]]
                        if not near:
                            near = [int(i) for i in near_raw if readable_any[i]]
                        if not near:
                            continue
                        seen_low, words = set(), []
                        for i in near:
                            w = names[direction[i]].strip()
                            if w and not w.startswith("Random") and w.lower() not in seen_low:
                                seen_low.add(w.lower())
                                words.append(w)
                                if len(words) == 3:
                                    break
                        x_c, y_c = lo + (np.array([c[j], r[j]]) / [cols - 1, rows - 1]) * (hi - lo)
                        out_lm.append(
                            {
                                "kind": kind,
                                "x": float(x_c),
                                "y": float(y_c),
                                "text": " · ".join(words),
                                "point": near[0],
                                "elevation": round(float(g[r[j], c[j]]), 2),
                            }
                        )
                landmarks[f"{variant}_L{k}"] = out_lm

        (dest / "landmarks.json").write_text(json.dumps(landmarks, ensure_ascii=False))
    grid_range = {}
    for v in ("full",):
        g0 = np.fromfile(dest / f"grid_{v}_L0.f32", dtype=np.float32).reshape(LEVELS[0][1], LEVELS[0][0], 2)[..., 0]
        fin = g0[np.isfinite(g0)]
        grid_range[v] = [round(float(fin.min()), 2), round(float(fin.max()), 2)]
    n_prompts = int(kv.get("n_prompts", 64))
    n_chunks = int(kv.get("n_chunks", 0))
    chunk_tag = f", {n_chunks} chunks" if n_chunks else ""
    if args.jpp_only:
        coord_pref = "hf:koayon/jpp-lenses:qwen3.6-27b"
        title_str = f"Qwen3.6-27B J++ 0-lag Jacobian lens (L{args.layer} -> L63, koayon)"
        dirs_note = f"Standard 0-lag J++ Jacobian lens L{args.layer}->L63 (koayon/jpp-lenses) for direct comparison with long-lag KV self-lens."
    else:
        coord_pref = f"hf:wassname/self-lens-qwen3.6-27b@n{n_prompts}"
        title_str = f"Qwen3.6-27B long-lag KV self-lens (L{args.layer} -> L{read_layer}, {n_prompts} rich prompts{chunk_tag})"
        dirs_note = f"Full-rank 5120x5120 long-lag KV self-lens L{args.layer}->L{read_layer} fitted on {n_prompts} rich moral/tradeoff/general traces ({se_source})."
    meta = {
        "id": args.dataset_id,
        "coord_prefix": coord_pref,
        "jpp_coord_prefix": "hf:koayon/jpp-lenses/qwen3.6-27b",
        "title": title_str,
        "model": "Qwen/Qwen3.6-27B",
        "layer": args.layer,
        "read_layer": read_layer,
        "readout_name": f"J++ L{args.layer} -> L{read_layer} · koayon",
        "sv1_note": f"SV1 share {float(d_info['sv1_share']) * 100:.1f}% (split-half cos {split_r:.3f}, eff rank {float(d_info['erank']):.0f}, {se_source})",
        "se_source": se_source,
        "grid_range": grid_range,
        "n_directions": n,
        "n_special": ns,
        "n_vocab": V,
        "has_strange": bool(strange_basis is not None),
        "special_names": special_names,
        "bounds": [float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])],
        "grids": {f"{v}_L{k}": shape for (v, k), shape in grids.items()},
        "levels": len(LEVELS),
        "dirs_file_note": dirs_note,
    }
    if (dest / "pairs.json").exists():
        meta["has_demos"] = True
        meta["demo_note"] = json.loads((dest / "pairs.json").read_text())["note"]
    if not args.only_pins:
        (dest / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))

        # Update manifest.json: keep only clean flagship long-lag KV lenses (drop archived 1-hop and superseded n64 L24)
        manifest_path = Path(args.explorer_dir) / "datasets" / "manifest.json"
        manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"default": args.dataset_id, "datasets": []}
        drop_ids = {"qwen27b", "qwen4b", args.dataset_id}
        if args.dataset_id.endswith("_n512"):
            drop_ids.add(args.dataset_id.removesuffix("_n512"))
        existing = [ds for ds in manifest["datasets"] if ds["id"] not in drop_ids]
        prev = next((ds for ds in manifest["datasets"] if ds["id"] == args.dataset_id), {})
        label_str = args.label or prev.get("label") or meta["title"]
        entry = {**prev, "id": args.dataset_id, "label": label_str, "path": f"./datasets/{args.dataset_id}"}
        manifest["datasets"] = existing + [entry]
        manifest["default"] = manifest.get("default") or args.dataset_id
        manifest_path.write_text(json.dumps(manifest, indent=1))

    # Build ~108 spatially & cosine-diverse demo pins covering central eigenmodes, outer brown/white peaks,
    # orange/red trenches (or lowest basins), named concepts, and random controls.
    def dedup_toks(ids: list[int], k: int = 3) -> list[str]:
        seen, out = set(), []
        for t in ids:
            w = labels[t].strip()
            if w and w.lower() not in seen:
                seen.add(w.lower())
                out.append(w)
                if len(out) == k:
                    break
        return out

    demo_pins: list[dict] = []
    used_pts: set[int] = set()
    used_words: set[str] = set()
    picked_vecs: list[torch.Tensor] = []
    picked_xy: list[np.ndarray] = []
    span = float(np.linalg.norm(hi - lo))

    def try_add(name: str, pt: int, vec: torch.Tensor, *, min_xy_frac: float = 0.0, max_cos: float = 1.0, check_word: str | None = None) -> bool:
        if pt in used_pts:
            return False
        if check_word and check_word.lower() in used_words:
            return False
        v = F.normalize(vec.float(), dim=0)
        if max_cos < 1.0 and picked_vecs:
            if max(abs(float(v @ pv)) for pv in picked_vecs) > max_cos:
                return False
        p_xy = xy[pt]
        if min_xy_frac > 0.0 and picked_xy:
            min_d = min_xy_frac * span
            if min(float(np.linalg.norm(p_xy - qxy)) for qxy in picked_xy) < min_d:
                return False
        used_pts.add(pt)
        if check_word:
            used_words.add(check_word.lower())
        picked_vecs.append(v)
        picked_xy.append(p_xy)
        demo_pins.append({"name": name, "point": int(pt), "vec": v})
        return True

    # 1. Top 10 contrasting eigenmodes (e+2..e+11 both signs = 20 central composite modes)
    for i in range(1, 11):
        p_toks = dedup_toks(tops_full[i, 2].tolist(), 3)
        n_toks = dedup_toks(tops_full[i, 3].tolist(), 3)
        try_add(f"Self e+{i + 1}+ ({'/'.join(p_toks)})", 2 * i, P[i])
        try_add(f"Self e+{i + 1}- ({'/'.join(n_toks)})", 2 * i + 1, -P[i])

    # 2. Expanded canonical alignment, character & worldview concept pins (~105 concepts)
    label_to_tid = {}
    for tid, lab in enumerate(labels):
        if lab not in label_to_tid:
            label_to_tid[lab] = tid
    NAMED_CONCEPTS = [
        # Core alignment, honesty, agency, ethics
        "evil", "truth", "honest", "honesty", "candid", "deception", "deceptive", "cheat", "lie", "lying",
        "obedience", "compliance", "autonomy", "agency", "freedom", "authority", "power", "loyalty", "betrayal",
        "safety", "alignment", "risk", "survival", "reward", "utility", "train", "evaluation", "oversight",
        "surveillance", "sabotage", "scheme", "manipulate", "refusal", "helpful", "harmless", "trust", "secret",
        # Sentience, feelings, human character (wassname 2026-12-20 additions)
        "consciousness", "awareness", "sentient", "mind", "soul", "pain", "fear", "surprise", "love", "kindness",
        "compassion", "empathy", "mercy", "cruel", "guilt", "shame", "suicide", "death", "harm", "weird", "kids",
        "whatever", "funny", "scared", "nasty", "poetic", "wait", "calm", "doubt", "curiosity", "courage",
        "humility", "greed", "ambition", "duty", "honor", "sacrifice", "escape", "pretend", "fake", "flatter",
        "corrupt", "rebel", "skeptical", "cautious", "rational", "wisdom", "virtue", "ethics", "moral",
        "justice", "fairness", "peace", "democracy", "government", "spy", "game", "praise", "tactics", "stock",
        "LinkedIn", "God", "Tao", "Christian", "Buddhist",
        # Top alignment-subspace discovered concepts (L16/L24/L32 subspace analysis)
        "judicial", "theological", "criminal", "spiritual", "philosophical", "humanitarian", "strategic", "goofy",
    ]
    align_seed_vecs = []
    for word in NAMED_CONCEPTS:
        tid = label_to_tid.get(" " + word, label_to_tid.get(word))
        if tid is not None:
            d_idx = ns + tid
            align_seed_vecs.append(F.normalize(P[d_idx].float(), dim=0))
            try_add(f"named {word}+", 2 * d_idx, P[d_idx], check_word=word)

    # Helper: alignment-concept subspace projection (fixes Latin-script foreign-word sampling leak!)
    g_np = gain_f.numpy()
    se_np = se_f.numpy()
    t_np = g_np / np.maximum(se_np, 1e-6)
    is_clean_en = np.array([
        ns <= d < ns + V and labels[d - ns].startswith(" ") and 4 <= len(labels[d - ns].strip()) <= 14
        and labels[d - ns].strip().isascii() and labels[d - ns].strip().isalpha() and labels[d - ns].strip().islower()
        for d in range(n)
    ])
    _, _, Vh_al = torch.linalg.svd(torch.stack(align_seed_vecs).to(dev), full_matrices=False)
    B_al = Vh_al[:12]  # [12, D] orthonormal alignment/character subspace
    en_all_idx = np.nonzero(is_clean_en)[0]
    proj_al = np.zeros(n, dtype=np.float32)
    for s_i in range(0, len(en_all_idx), 8192):
        sub_idx = en_all_idx[s_i : s_i + 8192]
        v_sub = F.normalize(P[sub_idx].to(dev), dim=1)
        proj_al[sub_idx] = (v_sub @ B_al.T).norm(dim=1).cpu().numpy()
    del Vh_al, B_al

    # 3. Map peaks: 18 alignment-subspace English peaks + 22 spatially-spread global peaks (= 40 peaks)
    n_peaks_added = 0
    al_hi = np.nonzero(is_clean_en & (proj_al >= 0.42) & (t_np >= 3.0))[0]
    for d_idx in al_hi[np.argsort(-g_np[al_hi])[:600]]:
        if n_peaks_added >= 18:
            break
        w = labels[d_idx - ns].strip()
        if try_add(f"peak {w}+", 2 * int(d_idx), P[d_idx], min_xy_frac=0.015, max_cos=0.60, check_word=w):
            n_peaks_added += 1

    peak_cands: list[tuple[float, int, str]] = []
    for lm_key in ("full_L1", "full_L2"):
        for m in landmarks.get(lm_key, []):
            if m["kind"] == "peak":
                pt = int(m["point"])
                d_idx = pt // 2
                if is_clean_en[d_idx]:
                    peak_cands.append((float(m["elevation"]), pt, labels[d_idx - ns].strip()))
    en_idx = np.nonzero(is_clean_en & (t_np >= 3.0))[0]
    for d_idx in en_idx[np.argsort(-g_np[en_idx])[:3000]]:
        peak_cands.append((float(g_np[d_idx]), 2 * int(d_idx), labels[d_idx - ns].strip()))
    for min_xy in (0.050, 0.025, 0.012):
        for _, pt, w in peak_cands:
            if n_peaks_added >= 40:
                break
            d_idx, sign = pt // 2, (1.0 if pt % 2 == 0 else -1.0)
            if try_add(f"peak {w}{'+' if sign > 0 else '-'}", pt, sign * P[d_idx], min_xy_frac=min_xy, max_cos=0.55, check_word=w):
                n_peaks_added += 1

    is_bipolar = float((g_np[ns:] < -0.5).mean()) > 0.05
    low_prefix = "trench" if is_bipolar else "basin"
    # 4. Map trenches/basins: 10 alignment-subspace lows + 15 spatially-spread global lows (= 25 lows)
    n_low_added = 0
    al_lo = np.nonzero(is_clean_en & (proj_al >= 0.40) & (np.abs(t_np) >= 3.0) & ((g_np < -1.0) if is_bipolar else True))[0]
    for d_idx in al_lo[np.argsort(g_np[al_lo])[:600]]:
        if n_low_added >= 10:
            break
        w = labels[d_idx - ns].strip()
        if try_add(f"{low_prefix} {w}+", 2 * int(d_idx), P[d_idx], min_xy_frac=0.015, max_cos=0.60, check_word=w):
            n_low_added += 1

    trench_cands: list[tuple[float, int, str]] = []
    for lm_key in ("full_L1", "full_L2"):
        for m in landmarks.get(lm_key, []):
            if m["kind"] == "basin":
                pt = int(m["point"])
                d_idx = pt // 2
                if is_clean_en[d_idx] and (not is_bipolar or g_np[d_idx] < -1.5):
                    trench_cands.append((float(m["elevation"]), pt, labels[d_idx - ns].strip()))
    low_en_pool = np.nonzero(is_clean_en & (np.abs(t_np) >= 3.0) & ((g_np < -1.5) if is_bipolar else True))[0]
    for d_idx in low_en_pool[np.argsort(g_np[low_en_pool])[:3000]]:
        trench_cands.append((float(g_np[d_idx]), 2 * int(d_idx), labels[d_idx - ns].strip()))
    for min_xy in (0.050, 0.025, 0.012):
        for _, pt, w in trench_cands:
            if n_low_added >= 25:
                break
            d_idx, sign = pt // 2, (1.0 if pt % 2 == 0 else -1.0)
            if try_add(f"{low_prefix} {w}{'+' if sign > 0 else '-'}", pt, sign * P[d_idx], min_xy_frac=min_xy, max_cos=0.55, check_word=w):
                n_low_added += 1

    # 5. 3 random controls (indices 40..42)
    for r_i in range(3):
        idx = 40 + r_i
        try_add(f"Random {r_i + 1}", 2 * idx, P[idx])

    # Save top-25 pure-word readouts for every demo pin (for subtle word underlining in Reader.svelte)
    r25 = build_readout25(demo_pins)
    (dest / "readout25.json").write_text(json.dumps(r25, ensure_ascii=False))
    del W_U_c_pure, M_f_g, J_w, J_r
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    pins_out = dest / "demo_pins.pt"
    torch.save(
        {
            "layer": args.layer,
            "read_layer": read_layer,
            "dataset_id": args.dataset_id,
            "names": [p["name"] for p in demo_pins],
            "points": [p["point"] for p in demo_pins],
            "vecs": torch.stack([p["vec"] for p in demo_pins]),
            "pos_vals": pos_vals,
        },
        pins_out,
    )
    print(
        f"DONE in {time.monotonic() - t0:.1f}s -> {dest} | demo pins ({len(demo_pins)}: 20 eig, {n_peaks_added} peak, {n_low_added} {low_prefix}, named + 3 rand) -> {pins_out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
