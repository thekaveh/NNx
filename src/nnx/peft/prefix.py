"""Prefix tuning — learnable K/V prefixes per transformer layer.

Prefix tuning (`li:prefix-tuning`) freezes the entire pretrained model
and learns a small set of per-layer "virtual" key/value vectors that are
prepended to each attention layer's K and V tensors. Queries (real
tokens) attend back to the prefix slots, but the prefix slots are not
themselves part of the input sequence — they only exist on the K/V side.

The effect: gradient flows only through the prefix tensors during
fine-tuning. The pretrained transformer is fully preserved, and the
adapter is tiny (``n_layers * n_prefix * n_heads * head_dim * 2``
parameters total — typically <1% of the base model).

Mechanism in this file:

  - :class:`PrefixTuner` wraps a :class:`TransformerNN`, freezes every
    base parameter, and allocates one ``(n_prefix, n_heads, head_dim)``
    K-tensor and one V-tensor per :class:`TransformerBlock` it
    targets (all blocks by default, or a prefix of them via
    ``n_layers``).
  - At construction time we MONKEY-PATCH each target block's
    ``MultiHeadCausalAttention.forward`` with a bound module-level
    function (deepcopy/pickle-safe — see ``_prefix_patched_forward``)
    that runs the original attention but injects the learned K/V
    prefix after RoPE is applied to the real K. The prefix tensors are RoPE-free (they're
    learned content, not positional offsets — same convention as the
    original prefix-tuning paper).
  - The attention mask is extended so the ``n_prefix`` prefix columns
    are unmasked for every query row — queries always see the full
    prefix; the causal mask only applies between real tokens.

We monkey-patch (rather than registering a forward hook) because a
hook fires on outputs, not on intermediate K/V — and the K/V live
strictly inside the MHA forward. Subclassing :class:`MultiHeadCausalAttention`
would require swapping module instances inside the block, which is more
intrusive than per-instance forward replacement.
"""

from __future__ import annotations

import types
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Optional, Union, cast

import torch
from torch import nn

from .._validation import require_count
from ..nn.net.transformer_layers import (
    MultiHeadCausalAttention,
    apply_rotary,
    build_causal_mask,
    multi_head_causal_attention,
)
from ..nn.net.transformer_nn import TransformerNN
from ..nn.params.nn_transformer_params import UnsupportedOptionError, _unsupported_options
from ._mode import inherit_training_mode
from ._source import _load_owned, _resolve_source_to_state_dict, _save_owned
from .ia3 import IA3Linear
from .lora import LoRALinear


class PrefixTuner(nn.Module):
    """Wrap a :class:`TransformerNN` with learnable per-layer K/V prefixes.

    Freezes every parameter of the wrapped model on construction and
    registers ``n_layers`` pairs of ``(n_prefix, n_heads, head_dim)``
    K / V tensors as the only trainable parameters.

    Args:
        model: a :class:`TransformerNN` instance. Its parameters are
            mutated in place (set to ``requires_grad=False``); the
            attention forward of each targeted block is monkey-patched.
        n_prefix: number of virtual prefix tokens per layer. Must be > 0.
        n_layers: number of leading transformer blocks to attach a prefix
            to. ``None`` (default) targets every block in
            ``model.blocks``. When set, the first ``n_layers`` blocks
            are targeted; later blocks run un-prefixed.

    Note on shape: the prefix uses ``n_heads`` and ``head_dim`` taken
    from the model's ``params`` — there's no per-block override, since
    every block in a TransformerNN shares the same attention shape.

    Each layer's prefix takes the dtype and device of that block's
    ``attn.w_qkv`` weight. A quantized projection has no floating weight and
    returns its input's dtype, so its prefix takes the token embedding's
    dtype. A projection already adapted by
    :class:`~nnx.peft.LoRALinear` / :class:`~nnx.peft.DoRALinear` /
    :class:`~nnx.peft.IA3Linear` (``apply_*_to`` before wrapping) is
    resolved to the :class:`nn.Linear` it wraps; the adapter stays in the
    attention path, so its delta or scaling still shapes K/V, and its
    parameters are frozen with the rest of the model.

    Raises:
        TypeError: if ``model`` is not a :class:`TransformerNN`.
        ValueError: if ``n_prefix`` or ``n_layers`` is out of range, or
            if ``model`` is already prefix-tuned — a second tuner would
            silently hijack the patched forwards (they read the MHA's
            ``_nnx_prefix_tuner`` ref, which the second tuner overwrites,
            so the first tuner's parameters stop receiving gradients).
        ValueError: if ``model`` was built with an NNTransformerParams
            attention option the prefix-injecting forward does not
            implement: ``causal=False``, ``qk_norm=True``,
            ``attn_gate="elementwise"`` or ``"headwise"``, or ``n_kv_heads``
            below ``n_heads`` (grouped-query attention). Use
            :class:`~nnx.peft.PromptTuner` or :func:`~nnx.peft.apply_lora_to`
            for such a net. This error is also a ``TypeError``, the type
            GGUF export documented for the same condition.
    """

    model: TransformerNN
    n_prefix: int
    prefix_keys: nn.ParameterList
    prefix_values: nn.ParameterList

    def __init__(
        self,
        model: TransformerNN,
        *,
        n_prefix: int = 10,
        n_layers: Optional[int] = None,
    ):
        super().__init__()
        if not isinstance(model, TransformerNN):
            raise TypeError(f"PrefixTuner requires a TransformerNN, got {type(model).__name__}")
        n_prefix = require_count(
            n_prefix,
            "n_prefix",
            owner="PrefixTuner",
            minimum=1,
            domain_message=f"n_prefix must be positive, got {n_prefix}",
        )

        total_blocks = len(model.blocks)
        if n_layers is None:
            n_layers = total_blocks
        n_layers = require_count(
            n_layers,
            "n_layers",
            owner="PrefixTuner",
            minimum=1,
            domain_message=f"n_layers must be positive, got {n_layers}",
        )
        if n_layers > total_blocks:
            raise ValueError(f"n_layers={n_layers} exceeds model depth ({total_blocks} blocks)")
        if any(hasattr(block.attn, "_nnx_prefix_tuner") for block in model.blocks):
            raise ValueError(
                "PrefixTuner: this TransformerNN is already prefix-tuned. A second "
                "tuner would silently hijack the patched attention forwards (the "
                "first tuner's parameters would stop receiving gradients while its "
                "forward injects the new tuner's prefixes). Wrap a fresh, untuned "
                "TransformerNN (deep-copy the model before tuning it to keep both)."
            )

        # The options the prefix-injecting forward implements are listed in
        # _OPTION_SUPPORT; any other is refused (FIX-204).
        off = [f"{name}={value!r}" for name, value in _unsupported_options(model.params, "prefix_tuning").items()]
        if off:
            raise UnsupportedOptionError(
                f"PrefixTuner: this TransformerNN was built with NNTransformerParams({', '.join(off)}), but the "
                "prefix-injecting attention forward implements only the default attention. Use PromptTuner or "
                "apply_lora_to for this net."
            )
        self.model = model
        self.n_prefix = n_prefix

        # Allocate (n_prefix, n_heads, head_dim) K and V per targeted
        # block. We store them as a ParameterList so they live in
        # state_dict and are visible to `self.parameters()`.
        n_heads = model.params.n_heads
        assert n_heads is not None
        head_dim = model.params.d_model // n_heads

        # Each layer's K/V prefix is allocated from THAT block's attention
        # projection weight, so it inherits the block's dtype and device
        # (FIX-003) — not a single model-wide parameter: the prefix is
        # concatenated with that block's own K/V inside the patched
        # attention forward. A projection already adapted by LoRA / DoRA /
        # IA3 is a wrapper with no `.weight` of its own, so read the Linear
        # it wraps (`.base`, through nested wrappers). Only the weight's
        # placement is used — the adapter's delta or scaling is irrelevant
        # here and stays in effect, since the patched forward calls the
        # wrapper itself. Allocated by torch, not by the weight
        # (`new_empty`), so a quantized weight subclass (torchao int8)
        # needs no allocator.
        def _prefix(i: int) -> nn.Parameter:
            proj = cast(Any, model.blocks[i]).attn.w_qkv
            while isinstance(proj, (LoRALinear, IA3Linear)):
                proj = proj.base
            # The first floating tensor gives the placement: a factorized
            # projection (low_rank: a Sequential) has no `.weight` of its own,
            # and a quantized layer's weight is an integer buffer.
            floating = [t for t in (*proj.parameters(), *proj.buffers()) if t.is_floating_point()]
            if not floating:
                raise TypeError(f"PrefixTuner: block {i}'s w_qkv has no floating weight to place a prefix by")
            placement = floating[0]
            # Without a floating parameter those are a quantized layer's
            # float32 scales, whatever the net's dtype: its forward returns
            # the input's dtype, which the embedding sets.
            has_weight = any(p.is_floating_point() for p in proj.parameters())
            dtype = placement.dtype if has_weight else model.tok_embed.weight.dtype
            return nn.Parameter(torch.empty(n_prefix, n_heads, head_dim, dtype=dtype, device=placement.device))

        self.prefix_keys = nn.ParameterList([_prefix(i) for i in range(n_layers)])
        self.prefix_values = nn.ParameterList([_prefix(i) for i in range(n_layers)])
        # Freeze every parameter of the wrapped TransformerNN — the prefix
        # tensors are the only trainable bit going forward. After the
        # allocation, so a refused construction leaves the model trainable.
        for p in self.model.parameters():
            p.requires_grad = False
        # Init with small Gaussian noise — matches the original
        # prefix-tuning paper's "random init" baseline.
        for p in self.prefix_keys:
            nn.init.normal_(p, std=0.02)
        for p in self.prefix_values:
            nn.init.normal_(p, std=0.02)

        # Monkey-patch each targeted block's MHA forward to inject the learned prefix.
        for i in range(n_layers):
            block = cast(Any, model.blocks[i])
            mha = block.attn
            # Deepcopy-safety: the patch is a MODULE-LEVEL function bound
            # via MethodType, with the tuner/layer refs stored on the MHA
            # itself (raw __dict__ entries — object.__setattr__ bypasses
            # Module registration, avoiding a tuner<->model submodule
            # cycle). copy.deepcopy rebinds the method to the COPIED mha
            # and deep-copies the refs through the memo, so a deepcopy of
            # a prefix-tuned net is fully independent. A closure here
            # would be copied atomically, leaving the copy's attention
            # silently reading the ORIGINAL weights/prefix (bit ptq,
            # born_again teachers, and surgery copies).
            object.__setattr__(mha, "_nnx_prefix_tuner", self)
            dynamic_mha = cast(Any, mha)
            dynamic_mha._nnx_prefix_layer_idx = i
            dynamic_mha.forward = types.MethodType(_prefix_patched_forward, mha)

        # Report the wrapped model's train/eval mode (FIX-013) on the tuner
        # and its prefix ParameterLists; the model's own submodule modes are
        # left untouched.
        inherit_training_mode(self, model)

    # ------------------------------------------------------------------
    # Forward + trainable params
    # ------------------------------------------------------------------

    def forward(self, *args, **kwargs):
        """Delegate to the wrapped model. The prefix injection happens
        inside each block's monkey-patched MHA forward."""
        return self.model(*args, **kwargs)

    def trainable_parameters(self) -> Iterator[nn.Parameter]:
        """Yield only the learned prefix tensors.

        The wrapped model's parameters are frozen on construction; this
        is the iterator you hand to an optimizer.
        """
        yield from self.prefix_keys
        yield from self.prefix_values

    # ------------------------------------------------------------------
    # Save / load
    # ------------------------------------------------------------------

    def prefix_state_dict(self) -> dict:
        """Return a state-dict containing only the prefix tensors,
        keyed for round-trip via :meth:`load_prefix_weights`.

        The keys are the same as ``self.state_dict()`` filtered to the
        prefix entries — i.e., ``prefix_keys.0``, ``prefix_values.0``,
        ``prefix_keys.1``, …
        """
        owned = self._owned_keys()
        return {k: v for k, v in self.state_dict().items() if k in owned}

    def _owned_keys(self) -> set[str]:
        """Qualified keys of the tuner-owned ``prefix_keys`` /
        ``prefix_values`` list entries — derived from the registered
        ParameterLists, never from a key substring, so nothing under
        ``model.*`` qualifies even if a nested base module's name
        contains ``prefix_`` (FIX-002)."""
        return {f"prefix_keys.{i}" for i in range(len(self.prefix_keys))} | {
            f"prefix_values.{i}" for i in range(len(self.prefix_values))
        }


def save_prefix_weights(tuner: PrefixTuner, path: Union[str, Path]) -> str:
    """Save ONLY the prefix tensors of ``tuner`` to ``path``.

    Args:
        tuner: a :class:`PrefixTuner` instance.
        path: destination file path.

    Returns:
        The path written, so calls can be chained.
    """
    sd = tuner.prefix_state_dict()
    return _save_owned(sd, path)


def load_prefix_weights(tuner: PrefixTuner, source: Union[str, Path, dict]) -> int:
    """Load prefix tensors into ``tuner`` from ``source``.

    Args:
        tuner: must already have the same prefix shape as the source
            (same n_prefix, n_heads, head_dim, n_layers). A wrong-shaped
            prefix tensor raises a size-mismatch ``RuntimeError`` before
            anything is copied.
        source: a path to a file produced by :func:`save_prefix_weights`,
            or a state-dict dict directly.

    Returns:
        The number of parameter tensors loaded.
    """
    sd = _resolve_source_to_state_dict(source, "load_prefix_weights")
    # Allowlist from the DESTINATION tuner's registered lists so a
    # full-model state-dict (or colliding ``model.*`` keys) can never
    # overwrite the frozen base.
    owned = tuner._owned_keys()
    sd = {k: v for k, v in sd.items() if k in owned}
    return _load_owned(tuner, sd, "load_prefix_weights")


def _prefix_patched_forward(
    mha: MultiHeadCausalAttention,
    x: torch.Tensor,
    past_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    use_cache: bool = False,
) -> tuple[torch.Tensor, Optional[tuple[torch.Tensor, torch.Tensor]]]:
    """Prefix-injecting replacement for ``MultiHeadCausalAttention.forward``.

    Bound to each targeted MHA via ``types.MethodType`` (see
    ``PrefixTuner.__init__`` for the deepcopy-safety rationale). The
    body mirrors the stock forward exactly — same QKV projection, same
    RoPE application — except after RoPE on K it prepends the layer's
    learned prefix K/V slots and extends the causal mask so queries can
    attend back to the prefix unmasked.
    """
    dynamic_mha = cast(Any, mha)
    tuner = cast(PrefixTuner, dynamic_mha._nnx_prefix_tuner)
    layer_idx = int(dynamic_mha._nnx_prefix_layer_idx)

    b, t, _ = x.shape
    qkv = mha.w_qkv(x)
    q, k, v = qkv.chunk(3, dim=-1)
    q = q.view(b, t, mha.n_heads, mha.head_dim).transpose(1, 2)
    k = k.view(b, t, mha.n_heads, mha.head_dim).transpose(1, 2)
    v = v.view(b, t, mha.n_heads, mha.head_dim).transpose(1, 2)

    # RoPE on q / k. Prefix-tuning does NOT apply RoPE to the
    # prefix slots — they're learned content, not positional.
    offset = 0
    if use_cache and past_kv is not None:
        offset = past_kv[0].size(-2)
    cos, sin = mha.rope(seq_len=t, offset=offset)
    q = apply_rotary(q, cos, sin)
    k = apply_rotary(k, cos, sin)

    if use_cache and past_kv is not None:
        past_k, past_v = past_kv
        k = torch.cat([past_k, k], dim=-2)
        v = torch.cat([past_v, v], dim=-2)

    # Snapshot the cache BEFORE prefix injection: the cache must
    # hold real-token K/V only. Caching the prefix-injected
    # tensors would re-prepend the prefix on top of the cached
    # copy every decode step (n_prefix duplicate slots per step)
    # and inflate the RoPE offset above by n_prefix per step —
    # cached logits drifted ~2.0 from the full forward.
    new_kv = (k, v) if use_cache else None

    # Inject the learned K/V prefix for this layer. Shape:
    # (n_prefix, n_heads, head_dim) -> (1, n_heads, n_prefix, head_dim)
    # broadcast over the batch dim by .expand.
    pk = tuner.prefix_keys[layer_idx].permute(1, 0, 2).unsqueeze(0)
    pv = tuner.prefix_values[layer_idx].permute(1, 0, 2).unsqueeze(0)
    pk = pk.expand(b, -1, -1, -1)
    pv = pv.expand(b, -1, -1, -1)
    k = torch.cat([pk, k], dim=-2)  # (B, H, n_prefix + T_kv, D_head)
    v = torch.cat([pv, v], dim=-2)

    # Build the attention mask. The query dim is t (the real
    # tokens). The key dim is n_prefix + kv_len. The prefix
    # columns are always unmasked; the real-token columns get a
    # standard causal mask.
    kv_len = k.size(-2) - tuner.n_prefix  # length of real K/V
    real_mask = build_causal_mask(seq_len=max(kv_len, t), device=x.device)
    if t < kv_len:
        # Cache path: only the trailing t rows of the full mask
        # apply, like the unpatched MHA forward does.
        real_mask = real_mask[-t:, :kv_len]
    else:
        # Train / no-cache path: kv_len == t.
        real_mask = real_mask[:t, :kv_len]
    prefix_mask = torch.zeros(t, tuner.n_prefix, device=x.device)
    mask = torch.cat([prefix_mask, real_mask], dim=-1)  # (t, n_prefix + kv_len)

    attn_out = multi_head_causal_attention(q, k, v, mask, dropout_p=mha.attn_dropout if mha.training else 0.0)
    attn_out = attn_out.transpose(1, 2).contiguous().view(b, t, mha.d_model)
    out = mha.w_o(attn_out)

    return out, new_kv


# Pickle resolution for the MethodType binding: torch.save of a WHOLE
# prefix-tuned net pickles each bound method by name-lookup on its
# instance (MethodType.__reduce__ → getattr(mha, func.__name__)).
# Exposing the function on the class makes that lookup succeed, so
# save/load of a prefix-tuned net round-trips with a self-consistent
# (non-aliasing) reconstruction. Without it, the save succeeds but the
# load dies with an AttributeError.
cast(Any, MultiHeadCausalAttention)._prefix_patched_forward = _prefix_patched_forward
