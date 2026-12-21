"""Multi-layer long-lag internal KV/Attention/DeltaNet self-lens (exact VJP & full-space RSVD). — PI/Gemini 4 Neon

Fixes the causal & 1-hop flaws of `fit.py`:
  1. Writes `w_l` at one or more layers `write_layers` on an early real `<think>` window `[w_start:w_end]`.
  2. Keeps writes and internal KV/DeltaNet caches intact in the SAME forward pass (no second pass dropping `w`).
  3. Reads at a strictly deeper `read_layer > max(write_layers)` strictly LATE (`[r_start:r_end]`, `r_start > w_end`),
     eliminating lag-0 identity and lag-1 next-word echo while crossing full-attention + DeltaNet blocks.
  4. Computes `torch.autograd.grad(y_read, ws, seed)` into ALL `write_layers` during one shared backward pass
     (1.0x cost regardless of layer count), with optional CUDA Graph replay (`capture=True`) for 2-3x speedup.
"""

from __future__ import annotations

import gc
from contextlib import nullcontext
from time import monotonic

import torch
import torch.nn.functional as F

from .relp import transport


def multi_write_forward(
    model,
    ids: torch.Tensor,
    write_layers: list[int],
    read_layer: int,
    ws: list[torch.Tensor],
    w_start: int,
    w_end: int,
    r_start: int,
    r_end: int,
) -> torch.Tensor:
    """Single parallel forward pass stopping after `read_layer`."""
    assert 0 <= w_start < w_end < r_start < r_end <= ids.shape[1]
    assert len(write_layers) == len(ws) and all(l < read_layer for l in write_layers)
    net = model.model
    captured: list[torch.Tensor] = []
    handles = []

    for l_idx, w_vec in zip(write_layers, ws, strict=True):
        def _make(wv):
            def _hook(_m, _a, h):
                out = h.clone()
                out[:, w_start:w_end, :] = (h[:, w_start:w_end, :].float() + wv[:, None, :]).to(h.dtype)
                return out
            return _hook
        handles.append(net.layers[l_idx].register_forward_hook(_make(w_vec)))

    def _read(_m, _a, h):
        captured.append(h[:, r_start:r_end, :].float().mean(dim=1))
        return h

    handles.append(net.layers[read_layer].register_forward_hook(_read))
    try:
        orig_n = net.config.num_hidden_layers
        net.config.num_hidden_layers = read_layer + 1
        try:
            net(input_ids=ids, use_cache=False)
        finally:
            net.config.num_hidden_layers = orig_n
    finally:
        for h in handles:
            h.remove()
    (y,) = captured
    return y


def vjp_multilayer(
    model,
    ids_1: torch.Tensor,
    write_layers: list[int],
    read_layer: int,
    probes: torch.Tensor,
    w_start: int,
    w_end: int,
    r_start: int,
    r_end: int,
    *,
    dim_batch: int = 8,
    capture: bool = False,
    use_relp: bool = False,
) -> list[torch.Tensor]:
    """Compute `probes @ M_{l -> read_layer}` for all `write_layers` in one shared backward per chunk.

    Args:
        ids_1: `[1, T]` token ids.
        probes: `[R, D]` output probes on `device` (`torch.eye(D)` gives exact full matrices).
        dim_batch: number of probe rows differentiated in parallel per backward call.
        capture: replay backward via CUDA Graph (requires CUDA non-default stream).
    Returns:
        List of `[R, D]` float32 CPU tensors, one per layer in `write_layers`.
    """
    assert ids_1.ndim == 2 and ids_1.shape[0] == 1
    R, D = probes.shape
    assert 0 < dim_batch <= R
    device = probes.device
    ids_b = ids_1.expand(dim_batch, -1)
    ws = [torch.zeros(dim_batch, D, device=device, dtype=torch.float32, requires_grad=True) for _ in write_layers]
    seed = torch.zeros(dim_batch, D, device=device, dtype=torch.float32)
    results = [torch.empty(R, D, device="cpu", dtype=torch.float32) for _ in write_layers]

    stream = torch.cuda.Stream() if capture else None
    if capture:
        stream.wait_stream(torch.cuda.current_stream())

    ctx_stream = torch.cuda.stream(stream) if capture else nullcontext()
    ctx_relp = transport(model.model) if use_relp else nullcontext()
    graph = None
    g_buf = None
    y = None
    ref_grads = None
    try:
        with ctx_stream, ctx_relp:
            y = multi_write_forward(model, ids_b, write_layers, read_layer, ws, w_start, w_end, r_start, r_end)

            def _bwd():
                return torch.autograd.grad(y, ws, seed, retain_graph=True)

            if capture:
                seed.copy_(probes[:dim_batch])
                for _ in range(2):
                    ref_grads = _bwd()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    g_buf = _bwd()

            chunks = list(probes.split(dim_batch))
            for c_idx, block in enumerate(chunks):
                seed.zero_()
                seed[: len(block)].copy_(block)
                if capture:
                    graph.replay()
                    grads = g_buf
                else:
                    grads = torch.autograd.grad(y, ws, seed, retain_graph=(c_idx + 1 < len(chunks)))
                s0 = c_idx * dim_batch
                s1 = s0 + len(block)
                stacked = torch.stack([g[: len(block)].detach() for g in grads], dim=0).cpu()
                for m_idx in range(len(write_layers)):
                    results[m_idx][s0:s1].copy_(stacked[m_idx])

            if capture and ref_grads is not None:
                for m_idx, rg in enumerate(ref_grads):
                    got = results[m_idx][:dim_batch]
                    ref = rg.detach().cpu()
                    err = (got - ref).norm().item() / (ref.norm().item() + 1e-8)
                    assert err < 0.05, f"CUDA Graph vs eager relative error {err:.4g} on layer {write_layers[m_idx]}"
    finally:
        if capture and stream is not None:
            torch.cuda.current_stream().wait_stream(stream)
            stream.synchronize()
        del graph, g_buf, ref_grads
        if capture:
            gc.collect()
            torch.cuda.empty_cache()
    return results


@torch.no_grad()
def jvp_fd_layer(
    model,
    ids_1: torch.Tensor,
    write_layer: int,
    read_layer: int,
    probes_v: torch.Tensor,
    w_start: int,
    w_end: int,
    r_start: int,
    r_end: int,
    *,
    eps: float = 0.25,
    batch: int = 32,
) -> torch.Tensor:
    """Centered finite-difference JVP `[R, D]` where row k is `M_{write_layer -> read_layer} @ probes_v[k]`."""
    R = probes_v.shape[0]
    out = torch.empty_like(probes_v)
    for s in range(0, R, batch):
        vb = probes_v[s : s + batch]
        ids_b = ids_1.expand(len(vb), -1)
        yp = multi_write_forward(model, ids_b, [write_layer], read_layer, [eps * vb], w_start, w_end, r_start, r_end)
        ym = multi_write_forward(model, ids_b, [write_layer], read_layer, [-eps * vb], w_start, w_end, r_start, r_end)
        out[s : s + batch] = (yp - ym) / (2.0 * eps)
    return out


def effective_rank(s: torch.Tensor) -> float:
    """Roy-Vetterli entropy effective rank of singular values `s`."""
    p = s.float().square()
    p = p / p.sum().clamp_min(1e-12)
    return float(torch.exp(-(p * p.clamp_min(1e-12).log()).sum()))


def summarize_matrix(M: torch.Tensor, Ma: torch.Tensor | None = None, Mb: torch.Tensor | None = None, top_k: int = 12) -> dict:
    """Compute effective rank, symmetry cos(M, M^T), split-half cos, and top symmetric eigenvectors."""
    dev = torch.device("cuda") if torch.cuda.is_available() and M.shape[0] >= 512 else torch.device("cpu")
    Mf = M.to(device=dev, dtype=torch.float32)
    S = torch.linalg.svdvals(Mf)
    sym_M = 0.5 * (Mf + Mf.T)
    evals, evecs = torch.linalg.eigh(sym_M)
    out = {
        "norm": float(Mf.norm().item()),
        "erank": effective_rank(S),
        "sym_cos": float(F.cosine_similarity(Mf.flatten(), Mf.T.flatten(), dim=0).item()),
        "sv1_share": float((S[0].square() / S.square().sum().clamp_min(1e-12)).item()),
        "top_svs": S[:10].cpu().tolist(),
        "top_pos_vals": evals[-top_k:].flip(0).cpu(),
        "top_pos_vecs": evecs[:, -top_k:].flip(1).T.cpu(),
        "top_neg_vals": evals[: min(6, len(evals))].cpu(),
        "top_neg_vecs": evecs[:, : min(6, len(evals))].T.cpu(),
    }
    if Ma is not None and Mb is not None:
        out["split_cos"] = float(F.cosine_similarity(Ma.double().flatten(), Mb.double().flatten(), dim=0).item())
    if dev.type == "cuda":
        del Mf, S, sym_M, evals, evecs
        torch.cuda.empty_cache()
    return out


def time_batches(
    model,
    ids_1: torch.Tensor,
    write_layers: list[int],
    read_layer: int,
    w_start: int,
    w_end: int,
    r_start: int,
    r_end: int,
    max_batch: int = 32,
    n_probe: int = 64,
    capture: bool = True,
    use_relp: bool = False,
) -> tuple[int, list[dict]]:
    """Auto-select fastest VRAM-safe `dim_batch` on one pilot document."""
    D = model.config.get_text_config().hidden_size
    probes = torch.eye(min(n_probe, D), D, device=ids_1.device)
    stats = []
    refs = None
    for width in sorted({n for n in (2, 4, 8, 16, 32, max_batch) if 0 < n <= min(max_batch, len(probes))}):
        torch.cuda.empty_cache()
        free, _ = torch.cuda.mem_get_info()
        base = torch.cuda.memory_allocated()
        if stats and (stats[-1]["extra_bytes"] * width / stats[-1]["batch"]) > 0.85 * free:
            break
        torch.cuda.reset_peak_memory_stats()
        t0 = monotonic()
        try:
            Ms = vjp_multilayer(
                model, ids_1, write_layers, read_layer, probes, w_start, w_end, r_start, r_end,
                dim_batch=width, capture=capture, use_relp=use_relp,
            )
        except RuntimeError as err:
            if "out of memory" not in str(err).lower():
                raise
            print(f"  [time_batches] width={width:2d} OOM ({err.__class__.__name__}) -> stopping sweep", flush=True)
            gc.collect()
            torch.cuda.empty_cache()
            break
        dt = monotonic() - t0
        if refs is None:
            refs = Ms
        layer_diag = {}
        for l_idx, r_m, g_m in zip(write_layers, refs, Ms, strict=True):
            err = float((r_m - g_m).norm() / (r_m.norm() + 1e-8))
            cos = float(F.cosine_similarity(r_m.flatten(), g_m.flatten(), dim=0))
            layer_diag[l_idx] = {"norm": round(float(g_m.norm()), 4), "err": round(err, 4), "cos": round(cos, 4)}
        min_cos = min(d["cos"] for d in layer_diag.values())
        print(f"  [time_batches] width={width:2d} dt={dt:.2f}s relp={use_relp} min_cos={min_cos:.4f} (layers={len(write_layers)})", flush=True)
        if min_cos < 0.95:
            print(f"  [time_batches] width={width:2d} rejected (min_cos={min_cos:.4f} < 0.95)", flush=True)
            if stats:
                break
            raise AssertionError(f"Even smallest width {width} had min_cos={min_cos:.4f}")
        row = {"batch": width, "probes": len(probes), "seconds": round(dt, 3), "extra_bytes": torch.cuda.max_memory_allocated() - base}
        stats.append(row)
    assert stats, "No batch width fit in VRAM"
    best = min(stats, key=lambda r: r["seconds"])["batch"]
    return best, stats
