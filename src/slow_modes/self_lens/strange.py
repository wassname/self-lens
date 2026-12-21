"""Discover non-vocabulary 'strange modes' from a converged full-rank long-lag KV matrix M.

Three families of non-vocabulary directions in R^D:
1. Dark self-reinforcing modes (Dark+): top generalized eigenvectors of sym(M) relative to
   (J_L^T J_L + lam I). Maximum 64-128-token self-reinforcement per unit 0-lag J_L norm —
   invisible at token 0 yet dominating long-trajectory self-steering.
2. Dark self-opposing modes (Dark-): bottom generalized eigenvectors of the same pencil —
   invisible at token 0 yet strongly self-canceling 64-128 tokens later.
3. Oscillatory / rotational planes (Osc): top singular planes (A, B) of skew(M) = 0.5(M - M^T),
   where writing A drives +B 64-128 tokens later and writing B drives -A (limit-cycle axes).

Also builds a non-vocabulary outer-island point cloud (dark/oscillatory modes + random mixtures
+ isotropic sphere samples) so 2D UMAP maps grow genuine strange-mode islands beyond the
single-token vocabulary continent.
— PI/Gemini 4 Neon
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def load_layer_M(chunks_pt_path: str, layer: int) -> torch.Tensor:
    """Load the mean full-rank [D, D] matrix M for `layer` from chunks_key_layers.pt."""
    ck = torch.load(chunks_pt_path, map_location="cpu", weights_only=True)
    chunks = ck["chunks"]
    if isinstance(chunks, dict):
        raw = chunks[layer] if layer in chunks else chunks[str(layer)]
        return raw.float().mean(0) if raw.ndim == 3 else raw.float()
    return torch.stack([c[layer].float() if layer in c else c[str(layer)].float() for c in chunks]).mean(0)


def extract_strange_modes(
    M: torch.Tensor,
    J_L: torch.Tensor,
    n_dark_pos: int = 12,
    n_dark_neg: int = 8,
    n_osc_planes: int = 10,
    lam_frac: float = 0.25,
) -> dict[str, torch.Tensor]:
    """Extract Dark+, Dark-, and Oscillatory (A, B) unit directions from full-rank M and J_L."""
    M = M.float()
    J_L = J_L.float()
    D = M.shape[0]
    Msym = 0.5 * (M + M.T)
    Mskew = 0.5 * (M - M.T)

    # Generalized eigenproblem: sym(M) v = mu (J_L^T J_L + lam I) v
    G = J_L.T @ J_L
    lam = float(torch.trace(G) / D) * lam_frac
    ge, gv = torch.linalg.eigh(G + lam * torch.eye(D, dtype=M.dtype, device=M.device))
    inv_sqrt = gv @ torch.diag(ge.rsqrt()) @ gv.T
    A = inv_sqrt @ Msym @ inv_sqrt
    A = 0.5 * (A + A.T)
    de, dv = torch.linalg.eigh(A)

    dark_pos = F.normalize((inv_sqrt @ dv[:, -n_dark_pos:].flip(1)).T, dim=1)
    dark_neg = F.normalize((inv_sqrt @ dv[:, :n_dark_neg]).T, dim=1)

    # Top skew-symmetric rotational planes: Mskew v_a = +sigma u_b, Mskew u_b = -sigma v_a
    U_sk, S_sk, Vh_sk = torch.linalg.svd(Mskew)
    idx = [2 * k for k in range(n_osc_planes)]
    osc_a = F.normalize(Vh_sk[idx], dim=1)
    osc_b = F.normalize(U_sk[:, idx].T, dim=1)
    osc_omega = S_sk[idx]

    return {
        "dark_pos": dark_pos.cpu(),
        "dark_neg": dark_neg.cpu(),
        "osc_a": osc_a.cpu(),
        "osc_b": osc_b.cpu(),
        "osc_omega": osc_omega.cpu(),
        "dark_pos_gain": torch.einsum("ij,jk,ik->i", dark_pos, Msym, dark_pos).cpu(),
        "dark_neg_gain": torch.einsum("ij,jk,ik->i", dark_neg, Msym, dark_neg).cpu(),
        "dark_pos_jnorm": (dark_pos @ J_L.T).norm(dim=1).cpu(),
        "dark_neg_jnorm": (dark_neg @ J_L.T).norm(dim=1).cpu(),
        "sym_norm": torch.tensor(float(Msym.norm().item())),
        "skew_norm": torch.tensor(float(Mskew.norm().item())),
    }


def build_strange_frontier_cloud(
    M: torch.Tensor,
    J_L: torch.Tensor,
    n_dark_cloud: int = 64,
    n_osc_cloud: int = 64,
    n_mix_cloud: int = 1200,
    n_rand_cloud: int = 1200,
    seed: int = 42,
) -> tuple[torch.Tensor, list[str]]:
    """Build non-vocabulary directions (dark, oscillatory, mixtures, isotropic randoms) for outer UMAP islands."""
    D = M.shape[0]
    res = extract_strange_modes(M, J_L, n_dark_pos=n_dark_cloud, n_dark_neg=n_dark_cloud, n_osc_planes=n_osc_cloud)
    gen = torch.Generator().manual_seed(seed)

    # Sparse random combinations of dark+ / dark- / osc modes to give UMAP smooth outer-island density
    dp, dn, oa, ob = res["dark_pos"], res["dark_neg"], res["osc_a"], res["osc_b"]
    basis = torch.cat([dp, dn, oa, ob], dim=0)  # [4 * K, D]
    B = basis.shape[0]
    mix_vecs = []
    mix_names = []
    # 3 families of mixtures: dark+ island, dark- island, oscillatory island
    for fam_name, pool in [("Dark+ cloud", dp), ("Dark- cloud", dn), ("Osc cloud", torch.cat([oa, ob], dim=0))]:
        m = n_mix_cloud // 3
        k = pool.shape[0]
        w = torch.randn(m, k, generator=gen)
        # Keep top-3 weights per sample so mixtures stay local inside their strange-mode island
        topk_idx = w.abs().topk(min(3, k), dim=1).indices
        mask = torch.zeros_like(w).scatter_(1, topk_idx, 1.0)
        v = F.normalize((w * mask) @ pool, dim=1)
        mix_vecs.append(v)
        mix_names.extend([f"{fam_name} #{i+1}" for i in range(m)])

    # Isotropic random 5120-D sphere badlands (orthogonal to vocab & strange modes)
    rand_v = F.normalize(torch.randn(n_rand_cloud, D, generator=gen), dim=1)
    rand_names = [f"Random frontier #{i+1}" for i in range(n_rand_cloud)]

    vecs = torch.cat(mix_vecs + [rand_v], dim=0)
    names = mix_names + rand_names
    return vecs, names
