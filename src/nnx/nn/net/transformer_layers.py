"""Decoder-only Transformer building blocks (RMSNorm, DyT, RoPE, SwiGLU,
multi-head causal attention, TransformerBlock).

These match the LLaMA/Mistral family of architectural choices:
  * Pre-norm with RMSNorm (no LayerNorm bias term), or Dynamic Tanh with
    ``NNTransformerParams(norm="dyt")``.
  * Rotary positional embedding (RoPE) applied to Q and K only.
  * SwiGLU feed-forward block (gated SiLU; bias=False everywhere).
  * Multi-head causal attention with a KV-cache seam — the low-level
    attention call defaults to ``use_cache=False`` (used by the
    training-forward path); ``GenerativeNNModel.generate`` flips it on
    via ``TransformerNN.forward_with_cache`` for incremental decoding.

Scope explicit: TinyStories-class single-GPU LM, not a production
inference path. FlashAttention v3 / tensor parallelism / multi-node
training are out of scope.
"""

from __future__ import annotations

from typing import Optional, Union

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from ..._validation import require_count, require_finite_real


def _accumulation_dtype(dtype: torch.dtype) -> torch.dtype:
    """Return the at-least-FP32 compute dtype for ``dtype``.

    FP16/BF16 are promoted to FP32; FP32 and FP64 keep their own dtype,
    so explicit double precision is never truncated. Shared by
    ``RMSNorm`` and the manual attention path so both follow one rule.
    """
    return torch.promote_types(dtype, torch.float32)


class RMSNorm(nn.Module):
    """Root-mean-square layer normalization (Zhang & Sennrich, 2019).

    Cheaper than LayerNorm — no mean subtraction, no learnable bias.
    Used by LLaMA / Mistral / most modern decoder-only LLMs.

    The mean of squares is computed in at least FP32: FP16/BF16 inputs
    are promoted to FP32, while FP32 and FP64 keep their own dtype, so a
    ``.double()`` model's norms keep FP64 range and precision. The normalised
    value is cast back to the input dtype before the weight multiply, so
    the output dtype follows the usual input/weight promotion.
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        # eps is added inside rsqrt: a NaN/inf or negative eps poisons every
        # normalized activation (FIX-020).
        require_finite_real(eps, "eps", owner="RMSNorm", minimum=0.0)
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Accumulate in at least FP32: FP16/BF16 inputs are promoted so the
        # mean of squares neither overflows nor underflows, while FP64 stays
        # FP64 so double models keep their range and precision (FIX-026).
        # Cast back before the weight multiply so the output dtype still
        # follows the usual input/weight promotion.
        acc = x.to(_accumulation_dtype(x.dtype))
        norm = acc.pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (acc * norm).type_as(x) * self.weight


# DyT's initial alpha: the default of the reference implementation
# (jiachenzhu/DyT, dynamic_tanh.py, alpha_init_value=0.5).
DYT_ALPHA_INIT = 0.5


class DyT(nn.Module):
    """Dynamic Tanh: ``weight * tanh(alpha * x) + bias`` over the last axis.

    A normalization-free stand-in for a norm layer (Zhu et al., "Transformers
    without Normalization", CVPR 2025, arXiv 2503.10622): ``alpha`` is one
    learnable scalar that starts at ``alpha_init``; ``weight`` (ones) and
    ``bias`` (zeros) are per-channel. No statistic is computed, so the output
    dtype follows the input and parameter dtypes.
    """

    def __init__(self, dim: int, alpha_init: float = DYT_ALPHA_INIT):
        super().__init__()
        require_finite_real(alpha_init, "alpha_init", owner="DyT")
        self.alpha = nn.Parameter(torch.full((1,), float(alpha_init)))
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.alpha * x) * self.weight + self.bias


def make_norm(kind: str, dim: int) -> nn.Module:
    """The norm layer ``NNTransformerParams.norm`` names: ``RMSNorm`` for
    ``"rms"``, ``DyT`` for ``"dyt"``."""
    if kind == "rms":
        return RMSNorm(dim)
    if kind == "dyt":
        return DyT(dim)
    raise ValueError(f"norm must be 'rms' or 'dyt', got {kind!r}")


class RoPE(nn.Module):
    """Rotary positional embedding (Su et al., 2021).

    Precomputes cos/sin tables once at construction; ``forward(seq_len)``
    slices them so a 4-token decoding step doesn't pay the full
    `max_seq_len` precompute on every call.
    """

    cos_cached: torch.Tensor
    sin_cached: torch.Tensor

    def __init__(self, dim: int, max_seq_len: int = 2048, base: float = 10000.0):
        super().__init__()
        # Both counts are validated as positive integers before the table
        # arithmetic (`torch.arange` silently accepts a float end) and the
        # evenness guard below keeps its established wording (FIX-021).
        dim = require_count(dim, "dim", owner="RoPE", minimum=0, exclusive_min=True)
        max_seq_len = require_count(max_seq_len, "max_seq_len", owner="RoPE", minimum=0, exclusive_min=True)
        if dim % 2 != 0:
            raise ValueError(f"RoPE dim must be even, got {dim}")
        # inv_freq = 1 / base ** (2k/dim): zero, negative or non-finite bases
        # yield non-finite tables silently (FIX-020). The params boundary
        # enforces the same rule; direct construction must too.
        require_finite_real(base, "base", owner="RoPE", minimum=0.0, exclusive_min=True)
        # inv_freq[k] = 1 / (base ** (2k/dim))  for k in [0, dim/2)
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        t = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)  # (max_seq_len, dim/2)
        self.register_buffer("cos_cached", freqs.cos(), persistent=False)
        self.register_buffer("sin_cached", freqs.sin(), persistent=False)
        self.max_seq_len = max_seq_len
        self.dim = dim

    def forward(self, seq_len: int, offset: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (cos, sin) slices of shape (seq_len, dim/2).

        ``offset`` lets the KV-cache path request positions
        [offset, offset + seq_len) without rebuilding the table.
        """
        end = offset + seq_len
        if end > self.max_seq_len:
            raise ValueError(f"RoPE requested positions up to {end} but max_seq_len={self.max_seq_len}")
        return self.cos_cached[offset:end], self.sin_cached[offset:end]

    def at_positions(self, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (cos, sin) rows for per-row positions, each of shape
        ``(batch, seq, dim/2)``.

        ``position_ids`` is a ``(batch, seq)`` integer tensor of positions in
        ``[0, max_seq_len)``; ``TransformerNN.forward_with_cache`` checks the
        range before calling this.
        """
        return self.cos_cached[position_ids], self.sin_cached[position_ids]


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary embedding to a (batch, n_heads, seq, head_dim) tensor.

    Layout convention: pairs ``(x[..., 2k], x[..., 2k+1])`` are rotated
    by angle ``theta_{t,k}`` for token at position ``t``. This matches
    the original RoPE paper (and is the layout the hand-computed
    `test_rope_rotates_correctly_for_known_inputs` test expects).

    ``cos`` / ``sin`` are ``(seq, head_dim/2)`` (one position per step, shared by every row:
    :meth:`RoPE.forward`) or ``(batch, seq, head_dim/2)`` (a position per row and step:
    :meth:`RoPE.at_positions`).
    """
    # x: (B, H, T, D); cos/sin: (T, D/2) or (B, T, D/2)
    # Split into even/odd indexed halves.
    x_even = x[..., 0::2]  # (B, H, T, D/2)
    x_odd = x[..., 1::2]  # (B, H, T, D/2)
    # Broadcast cos/sin over the head dim (and the batch dim when shared).
    if cos.dim() == 2:
        cos = cos.unsqueeze(0).unsqueeze(0)  # (1, 1, T, D/2)
        sin = sin.unsqueeze(0).unsqueeze(0)
    else:
        cos = cos.unsqueeze(1)  # (B, 1, T, D/2)
        sin = sin.unsqueeze(1)
    rot_even = x_even * cos - x_odd * sin
    rot_odd = x_even * sin + x_odd * cos
    # Re-interleave.
    out = torch.empty_like(x)
    out[..., 0::2] = rot_even
    out[..., 1::2] = rot_odd
    return out


class SwiGLU(nn.Module):
    """Gated feed-forward block: ``w2(silu(w1(x)) * w3(x))``.

    The hidden dimension follows the LLaMA convention
    ``hidden = int(2 * ffn_mult * d_model / 3)`` so that the parameter
    count of the gated variant matches a plain ``4*d_model`` MLP.
    """

    def __init__(self, d_model: int, ffn_mult: int = 4):
        super().__init__()
        hidden = int(2 * ffn_mult * d_model / 3)
        self.w1 = nn.Linear(d_model, hidden, bias=False)
        self.w2 = nn.Linear(hidden, d_model, bias=False)
        self.w3 = nn.Linear(d_model, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


def build_causal_mask(seq_len: int, device: Optional[torch.device] = None) -> torch.Tensor:
    """Additive attention mask: 0 where allowed, -inf where future.

    Shape (seq_len, seq_len); broadcast across batch + head dims by the
    caller. We use additive masking (added to the pre-softmax logits)
    so the same path works under fp16 (where multiplicative masks can
    underflow).
    """
    mask = torch.zeros(seq_len, seq_len, device=device)
    mask = mask.masked_fill(torch.triu(torch.ones_like(mask), diagonal=1).bool(), float("-inf"))
    return mask


def padded_causal_mask(attention_mask: torch.Tensor, q_len: int) -> torch.Tensor:
    """Additive attention mask for left-padded rows: 0 where allowed, -inf
    where blocked.

    ``attention_mask`` is ``(batch, kv_len)``: True at real tokens, False at
    padding, over every cached and new position. The ``q_len`` queries are
    the last ``q_len`` positions. Query ``i`` attends to key ``j`` when
    ``j <= i`` (causal) and key ``j`` is a real token; every query also
    attends to itself, so a padding query (which sees no real key) gets a
    finite output instead of NaN. Real queries never see a padding key.

    Returns:
        ``(batch, 1, q_len, kv_len)`` float32 (like :func:`build_causal_mask`),
        broadcast over heads.
    """
    kv_len = attention_mask.size(-1)
    key_pos = torch.arange(kv_len, device=attention_mask.device)
    query_pos = key_pos[kv_len - q_len :]
    causal = key_pos.unsqueeze(0) <= query_pos.unsqueeze(1)  # (q_len, kv_len)
    itself = key_pos.unsqueeze(0) == query_pos.unsqueeze(1)
    allowed = (causal & attention_mask.unsqueeze(1)) | itself  # (batch, q_len, kv_len)
    mask = torch.zeros(allowed.shape, device=attention_mask.device)
    return mask.masked_fill(~allowed, float("-inf")).unsqueeze(1)


class StaticKVCache:
    """Key/value buffers preallocated for ``capacity`` positions in every layer.

    Pass one as ``past_kvs`` to :meth:`TransformerNN.forward_with_cache`.
    Each call writes the new tokens' keys and values in place, at positions
    ``[length, length + new tokens)``, and advances ``length``; the buffers
    are allocated on the first call (from the first keys' batch size, head
    count, head size, dtype and device) and never grow. ``reset()`` empties
    the cache and keeps the buffers. The tuple cache, by contrast, builds a
    new ``(k, v)`` with ``torch.cat`` in every layer at every step.

    A later call must match the buffers' layer count, batch size, key/value
    head count, head size, dtype and device; a mismatch is refused before
    any write. A call overwrites buffers that an earlier call's backward
    pass reads, so the cache is for inference only: ``forward_with_cache``
    refuses it while grad is enabled and the net has a parameter that
    requires grad. Call it under ``torch.no_grad()``, or use the tuple cache
    to backpropagate through cached calls.
    """

    def __init__(self, capacity: int) -> None:
        self.capacity = require_count(capacity, "capacity", owner="StaticKVCache", minimum=1)
        self.length = 0
        self.keys: list[torch.Tensor] = []
        self.values: list[torch.Tensor] = []

    def reset(self) -> None:
        """Empty the cache (``length = 0``); the buffers are kept and overwritten."""
        self.length = 0

    def _write(self, layer: int, key: torch.Tensor, value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Store one layer's new ``(B, H, t, D)`` keys and values at
        ``[length, length + t)`` and return views of positions ``[0, length + t)``."""
        if layer == len(self.keys):
            shape = (*key.shape[:-2], self.capacity, key.size(-1))
            self.keys.append(key.new_zeros(shape))
            self.values.append(value.new_zeros(shape))
        end = self.length + key.size(-2)
        keys, values = self.keys[layer], self.values[layer]
        keys[:, :, self.length : end] = key
        values[:, :, self.length : end] = value
        return keys[:, :, :end], values[:, :, :end]


class _StaticKVLayer:
    """One layer's handle on a :class:`StaticKVCache`, passed to the
    attention as ``past_kv`` by ``TransformerNN.forward_with_cache``."""

    def __init__(self, cache: StaticKVCache, layer: int) -> None:
        self.cache = cache
        self.layer = layer

    def write(self, key: torch.Tensor, value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.cache._write(self.layer, key, value)


def multi_head_causal_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: Optional[torch.Tensor],
    dropout_p: float = 0.0,
    *,
    is_causal: bool = False,
) -> torch.Tensor:
    """Vanilla scaled-dot-product attention with an additive causal mask.

    Shapes:
      q:       (B, H, T_q, D_head); k, v: (B, H, T_kv, D_head)
      mask:    (T_q, T_kv) additive float mask, broadcast over batch +
               head; a (B, 1, T_q, T_kv) one from :func:`padded_causal_mask`
               (left-padded rows); or ``None``.
    Returns: (B, H, T_q, D_head).

    ``is_causal=True`` (with ``mask=None`` and ``T_q == T_kv``) applies
    the square causal mask inside SDPA, so PyTorch may pick a fused
    kernel (FlashAttention on CUDA refuses any explicit mask) (FEAT-145).
    ``mask=None`` with ``is_causal=False`` masks nothing: every query
    attends to every key, as one decoded token does over its cache.

    Implementation note: we deliberately use ``F.scaled_dot_product_attention``
    when no dropout is configured (PyTorch picks the fastest available
    kernel — Flash, mem-efficient, or math), falling back to the explicit
    math path when dropout is requested so training-mode dropout is
    deterministic with the rest of the run's seed. The math path
    accumulates in FP32 for FP16/BF16 inputs (FP32/FP64 keep their dtype)
    and returns ``v``'s dtype, so reduced-precision training with
    attention dropout composes with the following projection. For FP64
    queries the SDPA path upcasts a lower-precision float ``mask`` to FP64,
    because CPU SDPA mis-applies an FP32 mask to FP64 queries at longer
    sequence lengths.
    """
    if is_causal and mask is not None:
        raise ValueError("multi_head_causal_attention takes a mask or is_causal=True, not both")
    if is_causal and q.size(-2) != k.size(-2):
        raise ValueError(
            f"is_causal=True needs as many queries as keys, got {q.size(-2)} and {k.size(-2)}; "
            "pass the trailing rows of build_causal_mask(seq_len=keys) as mask instead"
        )
    if dropout_p == 0.0:
        if mask is None:
            return F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=is_causal)
        # PyTorch's SDPA accepts an additive (float) mask. CPU SDPA silently
        # mis-applies a lower-precision float mask to FP64 queries once the
        # sequence reaches the kernel's vector width (T >= 8 on AVX2, T >= 16
        # on AVX512), so a double model's attention was wrong at ordinary
        # lengths (FIX-026). Upcast the mask for FP64 queries only: other
        # dtypes are unaffected, and never narrowing keeps a caller's finite
        # mask values (e.g. -1e9 or a bias) exact.
        if q.dtype == torch.float64 and mask.is_floating_point() and mask.dtype != torch.float64:
            mask = mask.to(torch.float64)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0)

    # Manual path (FIX-004): run the scaled scores, additive mask, softmax
    # and dropout in one coherent compute dtype. The additive mask is
    # built in FP32 by the callers; adding it to half/bf16 scores used to
    # promote scores/softmax to FP32 and the final matmul then mixed an
    # FP32 attention matrix with half values ("expected scalar type
    # Float but found Half"). FP16/BF16 accumulate in FP32 (also the
    # numerically safer choice for softmax); FP32 and FP64 keep their
    # own dtype so explicit double precision is never truncated. The
    # attention result is cast back to V's dtype before the final
    # matmul so the caller-facing output dtype (and the following
    # projection) is unchanged. Nothing is detached and the mask's
    # -inf semantics are untouched.
    if is_causal:
        mask = build_causal_mask(seq_len=q.size(-2), device=q.device)
    compute_dtype = _accumulation_dtype(q.dtype)
    head_dim = q.size(-1)
    scores = torch.matmul(q.to(compute_dtype), k.to(compute_dtype).transpose(-1, -2)) / (head_dim**0.5)
    if mask is not None:
        scores = scores + mask.to(compute_dtype)  # additive causal mask
    attn = F.softmax(scores, dim=-1)
    attn = F.dropout(attn, p=dropout_p, training=True)
    return torch.matmul(attn.to(v.dtype), v)


class MultiHeadCausalAttention(nn.Module):
    """Multi-head causal self-attention with a KV-cache seam.

    The low-level default is ``use_cache=False`` (training-forward
    path) — the seam is exercised by ``TransformerNN.forward_with_cache``
    which threads cached ``(k, v)`` tuples through every block on
    behalf of ``GenerativeNNModel.generate``.

    ``causal=False`` drops the causal mask: every query attends to every key (a bidirectional encoder).
    Use it without a cache.
    ``attn_gate`` multiplies the merged attention output by ``sigmoid(w_gate(x))`` before ``w_o``:
    ``"elementwise"`` gives ``w_gate`` ``d_model`` outputs (one gate per channel), ``"headwise"`` gives it
    ``n_heads`` outputs (one gate per head). ``x`` is this module's input.

    ``n_kv_heads`` (grouped-query attention) projects ``n_kv_heads`` key and value heads; each serves
    ``n_heads // n_kv_heads`` consecutive query heads. The KV cache holds the ``n_kv_heads`` heads.
    """

    # Class-level defaults: a module pickled whole before an option existed has no instance attribute and
    # keeps the earlier behaviour.
    causal: bool = True
    qk_norm: bool = False
    attn_gate: str = "none"
    n_kv_heads: Optional[int] = None  # None: as many key/value heads as query heads

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        max_seq_len: int,
        rope_base: float = 10000.0,
        attn_dropout: float = 0.0,
        *,
        causal: bool = True,
        qk_norm: bool = False,
        attn_gate: str = "none",
        n_kv_heads: Optional[int] = None,
    ):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.attn_dropout = attn_dropout
        self.causal = causal
        self.qk_norm = qk_norm
        if attn_gate not in ("none", "elementwise", "headwise"):
            raise ValueError(f"attn_gate must be 'none', 'elementwise' or 'headwise', got {attn_gate!r}")
        self.attn_gate = attn_gate

        kv_heads = n_heads if n_kv_heads is None else n_kv_heads
        if kv_heads <= 0 or n_heads % kv_heads != 0:
            raise ValueError(f"n_kv_heads={n_kv_heads} must be a positive divisor of n_heads={n_heads}")
        self.n_kv_heads = kv_heads
        # Fused QKV projection: 3x faster on small models than three separate
        # Linear layers. bias=False matches LLaMA conventions. Rows are
        # [Q (d_model) | K (kv_heads * head_dim) | V (kv_heads * head_dim)].
        self.w_qkv = nn.Linear(d_model, d_model + 2 * kv_heads * self.head_dim, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)
        self.rope = RoPE(dim=self.head_dim, max_seq_len=max_seq_len, base=rope_base)
        if qk_norm:
            self.q_norm = RMSNorm(self.head_dim)
            self.k_norm = RMSNorm(self.head_dim)
        if attn_gate != "none":
            self.w_gate = nn.Linear(d_model, d_model if attn_gate == "elementwise" else n_heads, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        past_kv: Union[tuple[torch.Tensor, torch.Tensor], _StaticKVLayer, None] = None,
        use_cache: bool = False,
        attn_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[tuple[torch.Tensor, torch.Tensor]]]:
        """Run attention.

        Args:
            x: (B, T, d_model) input.
            past_kv: ignored when ``use_cache=False`` (training path); otherwise the cached ``(k, v)`` tuple, ``None``
                for no history, or a :class:`StaticKVCache` layer handle, whose buffers receive the new keys and values in
                place.
            use_cache: when True, returns the updated (k, v) tuple for
                the caller to thread into the next call —
                ``GenerativeNNModel.generate`` does this via
                ``TransformerNN.forward_with_cache``.
            attn_mask: optional ``(B, 1, T, T_kv)`` additive mask from :func:`padded_causal_mask` (causal and
                padding in one); it replaces the causal masking chosen from the lengths.
            position_ids: optional ``(B, T)`` RoPE positions, one per row and token; ``None`` numbers the
                tokens from the cached length on, the same for every row.
        Returns:
            (output, new_kv) where ``new_kv`` is None when
            ``use_cache=False``.
        """
        b, t, _ = x.shape
        kv_heads = self.n_heads if self.n_kv_heads is None else self.n_kv_heads
        kv_dim = kv_heads * self.head_dim
        qkv = self.w_qkv(x)  # (B, T, d_model + 2 * kv_dim)
        q, k, v = qkv.split([self.d_model, kv_dim, kv_dim], dim=-1)
        # Reshape to (B, H, T, D_head); K and V keep their kv_heads heads.
        q = q.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, kv_heads, self.head_dim).transpose(1, 2)
        if self.qk_norm:  # per-head RMSNorm before RoPE (Qwen3 order)
            q = self.q_norm(q)
            k = self.k_norm(k)

        # Apply RoPE to Q and K. The position offset is 0 in the
        # train/full-forward path; the KV-cache path passes a non-zero
        # offset equal to the cached prefix length.
        if position_ids is not None:
            cos, sin = self.rope.at_positions(position_ids)
        else:
            offset = 0
            if isinstance(past_kv, _StaticKVLayer):
                offset = past_kv.cache.length
            elif use_cache and past_kv is not None:
                offset = past_kv[0].size(-2)
            cos, sin = self.rope(seq_len=t, offset=offset)
        q = apply_rotary(q, cos, sin)
        k = apply_rotary(k, cos, sin)
        if self.qk_norm:
            # Under autocast the norms' FP32 weights promote q and k. Cast them back as attention itself would,
            # so the cache holds keys and values in one dtype.
            q, k = q.to(v.dtype), k.to(v.dtype)

        if isinstance(past_kv, _StaticKVLayer):
            k, v = past_kv.write(k, v)
        elif use_cache and past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat([past_k, k], dim=-2)
            v = torch.cat([past_v, v], dim=-2)

        # The cache holds the kv_heads heads; attention sees one key/value head per query head
        # (query head h reads key/value head h // n_rep).
        new_kv = (k, v) if use_cache else None
        if kv_heads != self.n_heads:
            n_rep = self.n_heads // kv_heads
            k = k.repeat_interleave(n_rep, dim=1)
            v = v.repeat_interleave(n_rep, dim=1)

        # The causal mask (FEAT-145). As many queries as keys (a full forward
        # or a prefill) is SDPA's own causal case, which keeps a fused kernel
        # eligible; one decoded token attends to every cached key, so it needs
        # no mask. Only several new tokens over a cache (T_q < T_kv) need the
        # trailing T_q rows of the explicit mask.
        # Left-padded rows (FEAT-165) bring their own causal-and-padding mask.
        kv_len = k.size(-2)
        mask: Optional[torch.Tensor] = None
        is_causal = False
        if self.causal:  # causal=False: no mask, every query attends to every key
            if attn_mask is not None:
                mask = attn_mask
            elif t == kv_len:
                is_causal = True
            elif t > 1:
                mask = build_causal_mask(seq_len=kv_len, device=x.device)[-t:, :]

        attn_out = multi_head_causal_attention(
            q, k, v, mask, dropout_p=self.attn_dropout if self.training else 0.0, is_causal=is_causal
        )
        # (B, H, T, D_head) -> (B, T, d_model)
        attn_out = attn_out.transpose(1, 2).contiguous().view(b, t, self.d_model)
        if self.attn_gate == "elementwise":  # one sigmoid gate per channel, from this module's input
            attn_out = attn_out * torch.sigmoid(self.w_gate(x))
        elif self.attn_gate == "headwise":  # one sigmoid gate per head
            gate = torch.sigmoid(self.w_gate(x)).unsqueeze(-1)  # (B, T, H, 1)
            attn_out = (attn_out.view(b, t, self.n_heads, self.head_dim) * gate).view(b, t, self.d_model)
        out = self.w_o(attn_out)

        return out, new_kv


class TransformerBlock(nn.Module):
    """Pre-norm decoder block: x = x + attn(norm1(x)); x = x + ffn(norm2(x)).

    ``norm1`` and ``norm2`` are ``RMSNorm``, or ``DyT`` with ``norm="dyt"``.

    Pre-norm (norm before each sub-layer) is the modern default — it
    stabilizes deep stacks without warmup tricks.

    ``activation_checkpointing=True`` runs the block under
    ``torch.utils.checkpoint`` (non-reentrant) when it trains with autograd
    on and no cache: its activations are recomputed during backward instead
    of kept. Gradients are unchanged; dropout masks are replayed. torch's
    debug backends (``CompileSpec(backend="eager")``) redraw the masks, so
    ``train(compile=...)`` refuses them for a block with dropout.
    """

    # Class-level default: a module pickled whole before the option existed
    # has no instance attribute and keeps every activation.
    activation_checkpointing: bool = False

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        ffn_mult: int,
        max_seq_len: int,
        rope_base: float = 10000.0,
        attn_dropout: float = 0.0,
        resid_dropout: float = 0.0,
        *,
        causal: bool = True,
        qk_norm: bool = False,
        attn_gate: str = "none",
        n_kv_heads: Optional[int] = None,
        norm: str = "rms",
        activation_checkpointing: bool = False,
    ):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.norm1 = make_norm(norm, d_model)
        self.attn = MultiHeadCausalAttention(
            d_model=d_model,
            n_heads=n_heads,
            max_seq_len=max_seq_len,
            rope_base=rope_base,
            attn_dropout=attn_dropout,
            causal=causal,
            qk_norm=qk_norm,
            attn_gate=attn_gate,
            n_kv_heads=n_kv_heads,
        )
        self.norm2 = make_norm(norm, d_model)
        self.ffn = SwiGLU(d_model=d_model, ffn_mult=ffn_mult)
        self.resid_dropout = resid_dropout
        self.activation_checkpointing = activation_checkpointing

    def forward(
        self,
        x: torch.Tensor,
        past_kv: Union[tuple[torch.Tensor, torch.Tensor], _StaticKVLayer, None] = None,
        use_cache: bool = False,
        attn_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[tuple[torch.Tensor, torch.Tensor]]]:
        if self.activation_checkpointing and self.training and torch.is_grad_enabled() and not use_cache:
            # Keep only the block input; backward reruns _forward (FEAT-173).
            return checkpoint(self._forward, x, None, False, attn_mask, position_ids, use_reentrant=False)
        return self._forward(x, past_kv, use_cache, attn_mask, position_ids)

    def _forward(
        self,
        x: torch.Tensor,
        past_kv: Union[tuple[torch.Tensor, torch.Tensor], _StaticKVLayer, None],
        use_cache: bool,
        attn_mask: Optional[torch.Tensor],
        position_ids: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, Optional[tuple[torch.Tensor, torch.Tensor]]]:
        # The padding arguments reach the attention only when set, so an attention whose forward
        # predates them keeps working without them.
        padding: dict[str, torch.Tensor] = {}
        if attn_mask is not None:
            padding["attn_mask"] = attn_mask
        if position_ids is not None:
            padding["position_ids"] = position_ids
        attn_out, new_kv = self.attn(self.norm1(x), past_kv=past_kv, use_cache=use_cache, **padding)
        x = x + F.dropout(attn_out, p=self.resid_dropout, training=self.training)
        x = x + F.dropout(self.ffn(self.norm2(x)), p=self.resid_dropout, training=self.training)
        return x, new_kv
