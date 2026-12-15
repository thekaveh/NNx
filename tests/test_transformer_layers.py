"""Tests for the decoder-only Transformer building blocks.

Covers each layer individually so a regression in one (RMSNorm, RoPE,
SwiGLU, multi-head causal attention, TransformerBlock) is bisectable
without having to debug the full TransformerNN at once.
"""

from __future__ import annotations

import math

import pytest
import torch

from nnx.nn.net.transformer_layers import (
    MultiHeadCausalAttention,
    RMSNorm,
    RoPE,
    SwiGLU,
    TransformerBlock,
    apply_rotary,
    build_causal_mask,
    multi_head_causal_attention,
)

# ---------------- RMSNorm ----------------


def test_rmsnorm_preserves_shape():
    norm = RMSNorm(dim=16)
    x = torch.randn(2, 7, 16)
    y = norm(x)
    assert y.shape == x.shape


def test_rmsnorm_normalizes_to_unit_rms_with_weight_one():
    # By default weight=ones, so RMSNorm scales the last-dim vector to have
    # RMS ~ 1 (within eps). Pick a non-unit-RMS input and verify.
    norm = RMSNorm(dim=8, eps=1e-12)
    x = torch.randn(3, 5, 8) * 4.0  # large scale
    y = norm(x)
    rms = y.float().pow(2).mean(-1).sqrt()
    assert torch.allclose(rms, torch.ones_like(rms), atol=1e-3), rms


def test_rmsnorm_weight_is_learnable_param():
    norm = RMSNorm(dim=4)
    assert norm.weight.requires_grad
    assert norm.weight.shape == (4,)


def _rmsnorm_reference(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return x * (x.square().mean(-1, keepdim=True) + eps).rsqrt() * weight


def test_rmsnorm_preserves_float64_range():
    """FIX-026: 1e30 squares to 1e60, past float32's range. An FP64 layer
    must reduce in FP64 and normalise to ones, not collapse to zeros."""
    norm = RMSNorm(dim=4).double()
    x = torch.full((1, 4), 1e30, dtype=torch.float64)
    y = norm(x)
    assert y.dtype == torch.float64
    torch.testing.assert_close(y, torch.ones_like(y), rtol=1e-12, atol=1e-12)


def test_rmsnorm_double_forward_and_gradients():
    """FIX-026: ordinary FP64 inputs match an FP64 reference in the output
    and in both input and weight gradients (no FP32 rounding)."""
    values = [[0.123456789123, -2.234567891234, 3.345678912345, -4.456789123456]]
    weight = [0.5, 1.0, 1.5, 2.0]
    upstream = torch.tensor([[1.0, -2.0, 3.0, -4.0]], dtype=torch.float64)

    norm = RMSNorm(dim=4, eps=1e-6).double()
    with torch.no_grad():
        norm.weight.copy_(torch.tensor(weight, dtype=torch.float64))
    x = torch.tensor(values, dtype=torch.float64, requires_grad=True)
    y = norm(x)
    y.backward(upstream)

    x_ref = torch.tensor(values, dtype=torch.float64, requires_grad=True)
    w_ref = torch.tensor(weight, dtype=torch.float64, requires_grad=True)
    y_ref = _rmsnorm_reference(x_ref, w_ref, 1e-6)
    y_ref.backward(upstream)

    assert x.grad is not None and norm.weight.grad is not None
    assert y.dtype == x.grad.dtype == norm.weight.grad.dtype == torch.float64
    torch.testing.assert_close(y, y_ref, rtol=1e-11, atol=1e-12)
    torch.testing.assert_close(x.grad, x_ref.grad, rtol=1e-11, atol=1e-12)
    torch.testing.assert_close(norm.weight.grad, w_ref.grad, rtol=1e-11, atol=1e-12)


_NORM_DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]


def _require_dtype_support(device: str, dtype: torch.dtype) -> None:
    """Skip, with the reason recorded, when this device lacks the dtype."""
    try:
        probe = torch.ones(2, 2, device=device, dtype=dtype, requires_grad=True)
        (probe.float().rsqrt().to(dtype) * probe).sum().backward()
    except (RuntimeError, NotImplementedError) as exc:
        pytest.skip(f"{dtype} is not supported on {device}: {exc}")


@pytest.mark.parametrize("device", _NORM_DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=str)
@pytest.mark.parametrize("cast_weight", [False, True], ids=["fp32-weight", "cast-weight"])
def test_rmsnorm_low_precision_accumulation(device, dtype, cast_weight):
    """FIX-026: FP16/BF16 inputs still reduce in (at least) FP32. Inputs
    of scale 300 square past float16's 65504 limit, so an FP16 reduction
    would overflow to inf and return zeros. The output dtype still
    follows the input/weight promotion (a float32 weight promotes a
    half input's output to float32), and gradients match an FP32-built
    reference."""
    _require_dtype_support(device, dtype)
    torch.manual_seed(0)
    norm = RMSNorm(dim=64, eps=1e-6).to(device)
    with torch.no_grad():
        norm.weight.uniform_(0.5, 1.5)
    if cast_weight:
        norm = norm.to(dtype)
    x = (torch.randn(3, 5, 64, device=device) * 300).to(dtype).requires_grad_()
    upstream = torch.randn(3, 5, 64, device=device)

    y = norm(x)
    assert y.dtype == torch.promote_types(dtype, norm.weight.dtype)
    y.backward(upstream.to(y.dtype))

    x_ref = x.detach().float().requires_grad_()
    w_ref = norm.weight.detach().clone().requires_grad_()
    normed = x_ref * (x_ref.square().mean(-1, keepdim=True) + 1e-6).rsqrt()
    y_ref = normed.to(dtype) * w_ref
    y_ref.backward(upstream.to(y_ref.dtype))

    assert x.grad is not None and norm.weight.grad is not None and x_ref.grad is not None
    assert torch.isfinite(y).all() and torch.isfinite(x.grad).all() and torch.isfinite(norm.weight.grad).all()
    assert x.grad.dtype == dtype and norm.weight.grad.dtype == norm.weight.dtype
    torch.testing.assert_close(y, y_ref)
    torch.testing.assert_close(x.grad, x_ref.grad.to(dtype))
    torch.testing.assert_close(norm.weight.grad, w_ref.grad)


# ---------------- RoPE ----------------


def test_rope_returns_cos_sin_of_expected_shape():
    rope = RoPE(dim=8, max_seq_len=32, base=10000.0)
    cos, sin = rope.forward(seq_len=5)
    # cos/sin are (seq_len, dim/2) — applied per pair of dimensions.
    assert cos.shape == (5, 4)
    assert sin.shape == (5, 4)


def test_apply_rotary_is_norm_preserving():
    # Rotation matrices preserve L2 norm; pass random Q through rotary and
    # check norms are within float tolerance of original.
    torch.manual_seed(0)
    rope = RoPE(dim=16, max_seq_len=64)
    cos, sin = rope.forward(seq_len=10)
    q = torch.randn(2, 3, 10, 16)  # (batch, n_heads, seq, head_dim)
    q_rot = apply_rotary(q, cos, sin)
    pre = q.norm(dim=-1)
    post = q_rot.norm(dim=-1)
    assert torch.allclose(pre, post, atol=1e-5), (pre, post)


def test_apply_rotary_at_position_zero_is_identity():
    # At position 0, cos=1 and sin=0, so the rotation is identity.
    rope = RoPE(dim=8, max_seq_len=4)
    cos, sin = rope.forward(seq_len=1)
    q = torch.randn(1, 2, 1, 8)
    q_rot = apply_rotary(q, cos, sin)
    assert torch.allclose(q, q_rot, atol=1e-6)


def test_rope_rotates_correctly_for_known_inputs():
    """Hand-computed: d=4, base=10000, position=1.

    theta_0 = 10000^(0/4) = 1, freq_0 = 1/1 = 1 → angle = 1.0 rad at t=1
    theta_1 = 10000^(2/4) = 100, freq_1 = 1/100 → angle = 0.01 rad at t=1

    For input x = [1, 0, 1, 0], paired as [(1,0), (1,0)]:
      pair0 rotated by 1.0 rad: (cos(1), sin(1)) = (0.5403, 0.8415)
      pair1 rotated by 0.01 rad: (cos(0.01), sin(0.01)) ≈ (0.99995, 0.01)
    """
    rope = RoPE(dim=4, max_seq_len=4, base=10000.0)
    cos, sin = rope.forward(seq_len=2)
    # We only check t=1 (the second row).
    q = torch.tensor([[[[1.0, 0.0, 1.0, 0.0], [1.0, 0.0, 1.0, 0.0]]]])
    # q shape: (batch=1, n_heads=1, seq=2, head_dim=4)
    q_rot = apply_rotary(q, cos, sin)
    out_t1 = q_rot[0, 0, 1].tolist()  # row for t=1
    expected = [math.cos(1.0), math.sin(1.0), math.cos(0.01), math.sin(0.01)]
    assert all(abs(a - b) < 1e-5 for a, b in zip(out_t1, expected, strict=False)), (
        out_t1,
        expected,
    )


# ---------------- SwiGLU ----------------


def test_swiglu_preserves_shape():
    ff = SwiGLU(d_model=16, ffn_mult=4)
    x = torch.randn(2, 7, 16)
    y = ff(x)
    assert y.shape == x.shape


def test_swiglu_hidden_dim_follows_2_3_convention():
    # SwiGLU convention: hidden = int(2 * ffn_mult * d / 3)
    ff = SwiGLU(d_model=12, ffn_mult=4)
    expected_hidden = int(2 * 4 * 12 / 3)
    assert ff.w1.out_features == expected_hidden
    assert ff.w3.out_features == expected_hidden
    assert ff.w2.in_features == expected_hidden
    assert ff.w2.out_features == 12


def test_swiglu_has_no_bias():
    # LLaMA/SwiGLU conventionally have bias=False everywhere.
    ff = SwiGLU(d_model=8, ffn_mult=2)
    assert ff.w1.bias is None
    assert ff.w2.bias is None
    assert ff.w3.bias is None


# ---------------- Causal mask ----------------


def test_build_causal_mask_blocks_future_positions():
    mask = build_causal_mask(seq_len=4)
    # Upper triangle (j > i) should be -inf; lower-and-diag should be 0.
    assert mask.shape == (4, 4)
    assert mask[0, 0].item() == 0.0
    assert mask[3, 3].item() == 0.0
    assert mask[0, 1].item() == float("-inf")
    assert mask[1, 0].item() == 0.0
    assert mask[2, 3].item() == float("-inf")


# ---------------- multi_head_causal_attention ----------------


def test_attention_output_shape():
    torch.manual_seed(0)
    batch, seq, n_heads, head_dim = 2, 5, 4, 8
    q = torch.randn(batch, n_heads, seq, head_dim)
    k = torch.randn(batch, n_heads, seq, head_dim)
    v = torch.randn(batch, n_heads, seq, head_dim)
    mask = build_causal_mask(seq_len=seq)
    out = multi_head_causal_attention(q, k, v, mask)
    assert out.shape == (batch, n_heads, seq, head_dim)


def test_attention_is_causal_first_token_only_sees_itself():
    """When seq is masked causally, the output for position 0 only
    depends on input at position 0 — perturbing later positions of V
    must NOT change the output at position 0."""
    torch.manual_seed(0)
    batch, seq, n_heads, head_dim = 1, 4, 2, 4
    q = torch.randn(batch, n_heads, seq, head_dim)
    k = torch.randn(batch, n_heads, seq, head_dim)
    v = torch.randn(batch, n_heads, seq, head_dim)
    mask = build_causal_mask(seq_len=seq)

    out1 = multi_head_causal_attention(q, k, v, mask)
    v_perturbed = v.clone()
    v_perturbed[:, :, 1:, :] += 100.0  # perturb only positions >= 1
    out2 = multi_head_causal_attention(q, k, v_perturbed, mask)

    # Position 0 outputs must be identical.
    assert torch.allclose(out1[:, :, 0, :], out2[:, :, 0, :], atol=1e-5)
    # And later positions should change (sanity).
    assert not torch.allclose(out1[:, :, -1, :], out2[:, :, -1, :], atol=1e-3)


# ---------------- TransformerBlock ----------------


def test_transformer_block_preserves_shape():
    block = TransformerBlock(d_model=16, n_heads=4, ffn_mult=4, max_seq_len=32)
    x = torch.randn(2, 8, 16)
    y, _ = block(x)
    assert y.shape == x.shape


def test_transformer_block_residual_when_zero_init():
    """If we zero-init the output projections of attention and FFN, the
    block reduces to identity (the residual passes through). This is a
    nice integration check that the residual connections actually wire
    through both sub-layers."""
    block = TransformerBlock(d_model=8, n_heads=2, ffn_mult=2, max_seq_len=16)
    # Zero the output projection of attention and the down-projection of FFN.
    torch.nn.init.zeros_(block.attn.w_o.weight)
    torch.nn.init.zeros_(block.ffn.w2.weight)
    x = torch.randn(1, 5, 8)
    y, _ = block(x)
    assert torch.allclose(y, x, atol=1e-5)


def test_transformer_block_kv_cache_seam_returns_none_when_disabled():
    """The low-level default is `use_cache=False`; the returned kv must
    be None so callers aren't tempted to use the cache prematurely.
    `GenerativeNNModel.generate` flips it on via `forward_with_cache`
    for the high-level decode path."""
    block = TransformerBlock(d_model=8, n_heads=2, ffn_mult=2, max_seq_len=16)
    x = torch.randn(1, 4, 8)
    y, kv = block(x, use_cache=False)
    assert kv is None
    assert y.shape == x.shape


def test_transformer_block_requires_d_model_divisible_by_n_heads():
    with pytest.raises(ValueError, match="divisible"):
        TransformerBlock(d_model=15, n_heads=4, ffn_mult=4, max_seq_len=32)


# ---------------- FIX-004: manual attention dropout in reduced precision ----------------

_ATTN_DTYPES = [torch.float16, torch.bfloat16, torch.float32, torch.float64]


@pytest.mark.parametrize("dtype", _ATTN_DTYPES, ids=str)
def test_manual_attention_dropout_dtype_and_backward(dtype):
    """Nonzero attention dropout takes the manual (non-SDPA) path. Its
    FP32 additive mask used to promote scores/softmax to FP32 and the
    final matmul then mixed FP32 attention with half values. The output
    must keep the input dtype and backward must be finite in every
    supported dtype — FP64 included, without truncation to FP32."""
    torch.manual_seed(7)
    layer = MultiHeadCausalAttention(8, 2, 16, attn_dropout=0.1).to(dtype)
    x = torch.randn(2, 4, 8, dtype=dtype, requires_grad=True)
    out, cache = layer(x)
    assert cache is None and out.dtype == dtype
    assert torch.isfinite(out).all()
    out.float().square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in layer.parameters())


def _reference_manual_attention(q, k, v, mask, dropout_p, seed, compute_dtype):
    """Oracle: the same math in an explicit compute dtype with the same
    dropout mask (seed reset before the dropout draw)."""
    qc, kc, vc, mc = (t.to(compute_dtype) for t in (q, k, v, mask))
    scores = torch.matmul(qc, kc.transpose(-1, -2)) / (q.size(-1) ** 0.5) + mc
    attn = torch.softmax(scores, dim=-1)
    torch.manual_seed(seed)
    attn = torch.nn.functional.dropout(attn, p=dropout_p, training=True)
    return torch.matmul(attn, vc).to(v.dtype)


@pytest.mark.parametrize("dtype", _ATTN_DTYPES, ids=str)
def test_manual_attention_matches_promoted_reference(dtype):
    """Half/BF16 inputs are accumulated in FP32 (FP64 stays FP64) and cast
    back to the value dtype; with the dropout draw seeded identically the
    primitive matches the explicit-dtype oracle at a declared tolerance,
    for a square training mask AND a rectangular prefix/cache mask."""
    torch.manual_seed(0)
    b, h, t, d = 2, 2, 4, 8
    q, k, v = (torch.randn(b, h, t, d).to(dtype) for _ in range(3))
    compute = torch.float64 if dtype == torch.float64 else torch.float32
    tol = {torch.float16: 2e-3, torch.bfloat16: 2e-2, torch.float32: 1e-6, torch.float64: 1e-12}[dtype]

    square = build_causal_mask(seq_len=t)
    torch.manual_seed(11)
    out = multi_head_causal_attention(q, k, v, square, dropout_p=0.25)
    assert out.dtype == dtype and torch.isfinite(out).all()
    torch.testing.assert_close(out, _reference_manual_attention(q, k, v, square, 0.25, 11, compute), atol=tol, rtol=tol)

    n_prefix = 3
    k_ext = torch.cat([torch.randn(b, h, n_prefix, d).to(dtype), k], dim=-2)
    v_ext = torch.cat([torch.randn(b, h, n_prefix, d).to(dtype), v], dim=-2)
    rect = torch.cat([torch.zeros(t, n_prefix), square], dim=-1)  # (t, n_prefix + t), FP32 like the callers build
    torch.manual_seed(12)
    out_rect = multi_head_causal_attention(q, k_ext, v_ext, rect, dropout_p=0.25)
    assert out_rect.dtype == dtype and out_rect.shape == (b, h, t, d) and torch.isfinite(out_rect).all()
    torch.testing.assert_close(
        out_rect, _reference_manual_attention(q, k_ext, v_ext, rect, 0.25, 12, compute), atol=tol, rtol=tol
    )


@pytest.mark.parametrize("dtype", _ATTN_DTYPES, ids=str)
def test_sdpa_attention_with_fp32_mask_matches_reference(dtype):
    """FIX-026: the SDPA path (no dropout) receives the FP32 additive masks
    every caller builds. CPU SDPA mis-applied such a mask to FP64 queries
    once the sequence reached the kernel's vector width (T >= 8 on AVX2,
    T >= 16 on AVX512), off by order 1. At T=32, for a square causal mask
    and a rectangular prefix/cache mask, the output must match an FP64
    reference computed from the same dtype-rounded inputs."""
    torch.manual_seed(0)
    b, h, t, d, n_prefix = 1, 2, 32, 8, 3
    q, k, v = (torch.randn(b, h, t, d).to(dtype) for _ in range(3))
    k_ext = torch.cat([torch.randn(b, h, n_prefix, d).to(dtype), k], dim=-2)
    v_ext = torch.cat([torch.randn(b, h, n_prefix, d).to(dtype), v], dim=-2)
    square = build_causal_mask(seq_len=t)
    rect = torch.cat([torch.zeros(t, n_prefix), square], dim=-1)
    tol = {torch.float16: 2e-3, torch.bfloat16: 2e-2, torch.float32: 1e-6, torch.float64: 1e-12}[dtype]

    for keys, values, mask in ((k, v, square), (k_ext, v_ext, rect)):
        assert mask.dtype == torch.float32
        out = multi_head_causal_attention(q, keys, values, mask, dropout_p=0.0)
        assert out.dtype == dtype and torch.isfinite(out).all()
        q64, k64, v64 = q.double(), keys.double(), values.double()
        scores = q64 @ k64.transpose(-1, -2) / math.sqrt(d) + mask.double()
        expected = torch.softmax(scores, dim=-1) @ v64
        torch.testing.assert_close(out.double(), expected, atol=tol, rtol=tol)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=str)
def test_sdpa_attention_keeps_finite_fp32_mask_values_for_half_queries(dtype):
    """FIX-026: the FP64 mask upcast never narrows a half/bf16 caller's FP32
    mask. A fully masked row with the finite -1e9 convention must still
    average the values (casting -1e9 to FP16 would make it -inf and zero
    the row), while the other rows keep causal attention."""
    torch.manual_seed(0)
    b, h, t, d = 1, 2, 16, 8
    q, k, v = (torch.randn(b, h, t, d).to(dtype) for _ in range(3))
    mask = torch.triu(torch.full((t, t), -1e9), diagonal=1)
    mask[0] = -1e9  # row 0 attends to nothing
    out = multi_head_causal_attention(q, k, v, mask, dropout_p=0.0)
    assert out.dtype == dtype and torch.isfinite(out).all()
    tol = {torch.float16: 2e-3, torch.bfloat16: 2e-2}[dtype]
    torch.testing.assert_close(out[:, :, 0].float(), v.float().mean(dim=-2), atol=tol, rtol=tol)


def test_manual_attention_dropout_is_seeded_and_causal():
    """Seed-reset repeats are bit-identical, eval mode (dropout off)
    repeats without seeding, and perturbing future values never changes
    earlier outputs even with dropout active — in FP16 on the manual path."""
    layer = MultiHeadCausalAttention(8, 2, 16, attn_dropout=0.3).half()
    x = torch.randn(1, 4, 8, dtype=torch.float16)

    torch.manual_seed(3)
    out_a, _ = layer(x)
    torch.manual_seed(3)
    out_b, _ = layer(x)
    assert torch.equal(out_a, out_b)
    torch.manual_seed(4)
    out_c, _ = layer(x)
    assert not torch.equal(out_a, out_c)  # dropout really is active in train mode

    layer.eval()
    e1, _ = layer(x)
    e2, _ = layer(x)
    assert torch.equal(e1, e2)
    layer.train()

    torch.manual_seed(5)
    q, k, v = (torch.randn(1, 2, 4, 4, dtype=torch.float16) for _ in range(3))
    mask = build_causal_mask(seq_len=4)
    torch.manual_seed(6)
    base = multi_head_causal_attention(q, k, v, mask, dropout_p=0.3)
    v_future = v.clone()
    v_future[:, :, 1:, :] += 8.0
    torch.manual_seed(6)
    perturbed = multi_head_causal_attention(q, k, v_future, mask, dropout_p=0.3)
    assert torch.equal(base[:, :, 0, :], perturbed[:, :, 0, :])
    assert not torch.equal(base[:, :, -1, :], perturbed[:, :, -1, :])


def test_manual_attention_under_cpu_autocast_keeps_contract():
    """FP32 parameters under CPU bf16 autocast with dropout active stay
    finite; the promoted path must not fight autocast."""
    torch.manual_seed(0)
    layer = MultiHeadCausalAttention(8, 2, 16, attn_dropout=0.1)
    x = torch.randn(2, 4, 8, requires_grad=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out, _ = layer(x)
    assert out.dtype == torch.bfloat16 and torch.isfinite(out).all()
    out.float().sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


# ---------------- FEAT-145: SDPA is_causal and the unmasked decode ----------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=str)
@pytest.mark.parametrize("t", [1, 7, 32])
@pytest.mark.parametrize("dropout_p", [0.0, 0.25])
def test_is_causal_matches_the_explicit_causal_mask(dtype, t, dropout_p):
    """is_causal=True gives the output of the square build_causal_mask, on
    the SDPA path and on the manual dropout path (same dropout seed)."""
    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 2, t, 8, dtype=dtype) for _ in range(3))
    torch.manual_seed(1)
    causal = multi_head_causal_attention(q, k, v, None, dropout_p=dropout_p, is_causal=True)
    torch.manual_seed(1)
    masked = multi_head_causal_attention(q, k, v, build_causal_mask(seq_len=t), dropout_p=dropout_p)
    tol = {torch.float32: 1e-6, torch.float64: 1e-12}[dtype]
    torch.testing.assert_close(causal, masked, atol=tol, rtol=tol)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=str)
def test_no_mask_lets_one_query_attend_to_every_key(dtype):
    """One decoded token over a cache: mask=None equals the last row of the
    causal mask, which allows every key."""
    torch.manual_seed(0)
    q = torch.randn(1, 2, 1, 8, dtype=dtype)
    k, v = (torch.randn(1, 2, 9, 8, dtype=dtype) for _ in range(2))
    unmasked = multi_head_causal_attention(q, k, v, None)
    masked = multi_head_causal_attention(q, k, v, build_causal_mask(seq_len=9)[-1:, :])
    tol = {torch.float32: 1e-6, torch.float64: 1e-12}[dtype]
    torch.testing.assert_close(unmasked, masked, atol=tol, rtol=tol)


def test_is_causal_refuses_a_mask_and_unequal_lengths():
    q = torch.randn(1, 2, 3, 8)
    k = torch.randn(1, 2, 5, 8)
    with pytest.raises(ValueError, match="takes a mask or is_causal=True, not both"):
        multi_head_causal_attention(q, q, q, build_causal_mask(seq_len=3), is_causal=True)
    with pytest.raises(ValueError, match="is_causal=True needs as many queries as keys, got 3 and 5"):
        multi_head_causal_attention(q, k, k, None, is_causal=True)


def test_attention_layer_passes_is_causal_and_no_mask_to_sdpa(monkeypatch):
    """A full forward and a prefill call SDPA with is_causal=True and no
    mask, one decoded token with neither, and several tokens over a cache
    with the trailing rows of the explicit mask."""
    import nnx.nn.net.transformer_layers as layers

    calls = []
    real_sdpa = layers.F.scaled_dot_product_attention

    def spy(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, **kwargs):
        calls.append((q.size(-2), k.size(-2), None if attn_mask is None else tuple(attn_mask.shape), is_causal))
        return real_sdpa(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, **kwargs)

    monkeypatch.setattr(layers.F, "scaled_dot_product_attention", spy)
    torch.manual_seed(0)
    layer = MultiHeadCausalAttention(8, 2, 16).eval()
    x = torch.randn(1, 6, 8)
    with torch.no_grad():
        layer(x)  # full forward
        _, kv = layer(x[:, :4], use_cache=True)  # prefill
        _, kv = layer(x[:, 4:5], past_kv=kv, use_cache=True)  # one decoded token
        layer(x[:, 5:6].repeat(1, 2, 1), past_kv=kv, use_cache=True)  # two tokens over a cache
    assert calls == [(6, 6, None, True), (4, 4, None, True), (1, 5, None, False), (2, 7, (2, 7), False)]
