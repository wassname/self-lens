"""Unit tests for multi-layer long-lag KV self-lens (`slow_modes.self_lens.long_kv`). — PI/Gemini 4 Neon"""

import torch
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

from slow_modes.self_lens.long_kv import effective_rank, jvp_fd_layer, summarize_matrix, vjp_multilayer


def _tiny_model():
    torch.manual_seed(0)
    cfg = Qwen3_5TextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        layer_types=["linear_attention", "full_attention"] * 2,
        rope_parameters={"rope_theta": 10000.0, "partial_rotary_factor": 0.5},
    )
    return Qwen3_5ForCausalLM(cfg).eval().requires_grad_(False)


def test_multilayer_vjp_matches_single_layer_and_fd():
    m = _tiny_model()
    ids = torch.randint(0, 64, (1, 24))
    eye = torch.eye(32)
    Ms = vjp_multilayer(m, ids, [0, 1, 2], 3, eye, 4, 10, 14, 24, dim_batch=8)
    assert len(Ms) == 3
    for idx, layer in enumerate([0, 1, 2]):
        (M_single,) = vjp_multilayer(m, ids, [layer], 3, eye, 4, 10, 14, 24, dim_batch=4)
        assert torch.allclose(Ms[idx], M_single, atol=1e-5, rtol=1e-4)
        M_fd = jvp_fd_layer(m, ids, layer, 3, eye, 4, 10, 14, 24, eps=1e-3, batch=8).T
        rel = (Ms[idx] - M_fd).norm().item() / (Ms[idx].norm().item() + 1e-8)
        assert rel < 1e-3, f"L{layer} VJP vs FD mismatch: {rel}"


def test_rsvd_and_summary_metrics():
    m = _tiny_model()
    ids = torch.randint(0, 64, (1, 24))
    eye = torch.eye(32)
    (M_true,) = vjp_multilayer(m, ids, [1], 3, eye, 4, 10, 14, 24, dim_batch=8)
    # 2-pass RSVD (r=16 on D=32)
    torch.manual_seed(7)
    Omega = torch.randn(16, 32) / (32**0.5)
    (W,) = vjp_multilayer(m, ids, [1], 3, Omega, 4, 10, 14, 24, dim_batch=8)
    Q_in, _ = torch.linalg.qr(W.T)
    Z = jvp_fd_layer(m, ids, 1, 3, Q_in.T, 4, 10, 14, 24, eps=1e-3, batch=8)
    M_hat = Z.T @ Q_in.T
    s_true = torch.linalg.svdvals(M_true)[:8]
    s_hat = torch.linalg.svdvals(M_hat)[:8]
    assert (s_true - s_hat).norm() / s_true.norm() < 0.05
    info = summarize_matrix(M_hat, M_hat, M_hat, top_k=4)
    assert info["split_cos"] > 0.999
    assert 1.0 <= info["erank"] <= 32.0
    assert abs(effective_rank(torch.ones(8)) - 8.0) < 1e-4
