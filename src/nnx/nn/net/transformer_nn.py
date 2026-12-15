"""TransformerNN — decoder-only language model.

Composes ``TransformerBlock``s with a token embedding at the front and
a tied LM head at the back. An output normalization (RMSNorm, or DyT with ``norm="dyt"``) sits between
the last block and the LM head, matching the LLaMA family.

Scope explicit: TinyStories-class single-GPU LM. The forward pass takes
``(B, T)`` token ids and returns ``(B, T, vocab)`` logits — autoregressive
sampling lives in ``GenerativeNNModel.generate()`` (PR 4).
"""

from __future__ import annotations

from typing import Any, Optional, Union, overload

import torch
from torch import nn

from ..._artifacts import atomic_torch_save
from ..params.nn_transformer_params import NNTransformerParams
from .transformer_layers import (
    MultiHeadCausalAttention,
    StaticKVCache,
    TransformerBlock,
    _StaticKVLayer,
    make_norm,
    padded_causal_mask,
)

# Type alias: per-layer KV cache entry; None means "no cache yet for
# this layer". The full cache is a list with one entry per transformer
# block, threaded through ``forward_with_cache`` between decode steps.
LayerKV = Optional[tuple[torch.Tensor, torch.Tensor]]


class TransformerNN(nn.Module):
    """Decoder-only language model built from :class:`NNTransformerParams`.
    ``forward(tokens)`` maps ``(B, T)`` token ids to ``(B, T, vocab)``
    logits; ``forward_with_cache`` decodes with a per-layer KV cache."""

    tok_embed: nn.Embedding
    blocks: nn.ModuleList
    norm_out: nn.Module  # RMSNorm, or DyT with NNTransformerParams(norm="dyt")
    lm_head: nn.Linear

    def __init__(self, params: NNTransformerParams):
        super().__init__()
        self.params = params
        # Read once: the forward never touches the params object (FEAT-029).
        self._max_seq_len = params.max_seq_len

        self.tok_embed = nn.Embedding(num_embeddings=params.vocab_size, embedding_dim=params.d_model)
        # GPT-2/LLaMA-style small-std init. nn.Embedding's default is
        # N(0, 1) — with tied embeddings, the input token's own logit
        # then includes e·e ≈ d_model, so an untrained model starts at
        # CE ≈ d_model instead of ln(vocab) and greedy/sampled decoding
        # degenerates into repeating the last prompt token. The shared
        # tensor also covers lm_head when tie_embeddings=True.
        nn.init.normal_(self.tok_embed.weight, mean=0.0, std=0.02)
        assert params.n_heads is not None
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=params.d_model,
                    n_heads=params.n_heads,
                    ffn_mult=params.ffn_mult,
                    max_seq_len=params.max_seq_len,
                    rope_base=params.rope_base,
                    attn_dropout=params.attn_dropout,
                    resid_dropout=params.resid_dropout,
                    causal=params.causal,
                    qk_norm=params.qk_norm,
                    attn_gate=params.attn_gate,
                    n_kv_heads=params.n_kv_heads,
                    norm=params.norm,
                    activation_checkpointing=params.activation_checkpointing,
                )
                for _ in range(params.n_layers)
            ]
        )
        self.norm_out = make_norm(params.norm, params.d_model)
        # LM head: a no-bias Linear from d_model → vocab_size. When
        # tie_embeddings=True, we share the weight tensor with the
        # token embedding (parameter-shared, not just initialized to
        # the same values) — the standard LLaMA trick that cuts
        # ~vocab*d_model params for free.
        self.lm_head = nn.Linear(params.d_model, params.vocab_size, bias=False)
        if params.tie_embeddings:
            # Identity-assign the parameter — not just copy the data —
            # so .parameters() doesn't double-count and gradients flow
            # through a single shared tensor.
            self.lm_head.weight = self.tok_embed.weight

    def __setstate__(self, state: dict[str, Any]) -> None:
        super().__setstate__(state)
        if "_max_seq_len" not in self.__dict__:  # a whole-module pickle from 0.3.x (FIX-065)
            self._max_seq_len = self.params.max_seq_len

    @property
    def max_seq_len(self) -> int:
        """The context window: the most tokens ``forward`` and the KV cache hold."""
        return self._max_seq_len

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Args:
            tokens: (batch, seq) long tensor of token ids.

        Returns:
            (batch, seq, vocab_size) logits — pre-softmax.
        """
        b, t = tokens.shape
        if t > self._max_seq_len:
            raise ValueError(f"input sequence length ({t}) exceeds max_seq_len={self._max_seq_len}")
        x = self.tok_embed(tokens)  # (B, T, d_model)
        for block in self.blocks:
            x, _ = block(x, use_cache=False)
        x = self.norm_out(x)
        logits = self.lm_head(x)  # (B, T, vocab)
        return logits

    @overload
    def forward_with_cache(
        self,
        tokens: torch.Tensor,
        past_kvs: StaticKVCache,
        *,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, StaticKVCache]: ...

    @overload
    def forward_with_cache(
        self,
        tokens: torch.Tensor,
        past_kvs: Optional[list[LayerKV]] = None,
        *,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, list[LayerKV]]: ...

    def forward_with_cache(
        self,
        tokens: torch.Tensor,
        past_kvs: Union[list[LayerKV], StaticKVCache, None] = None,
        *,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Union[list[LayerKV], StaticKVCache]]:
        """Cache-threading forward used by ``GenerativeNNModel.generate``.

        Behaves like ``forward`` but additionally accepts a per-layer
        list of (k, v) caches (or ``None`` entries on the first call)
        and returns the updated per-layer caches alongside the logits.

        The total attended-to length per layer is
        ``past_kv_len + tokens.shape[1]`` — the caller is responsible
        for ensuring that this stays within ``max_seq_len`` (the
        generate loop slides a window when it would otherwise overflow).

        Args:
            tokens: (batch, seq) long tensor of token ids. During
                incremental decode, ``seq == 1``; on the prefill step
                the prompt's full length is fed in one shot.
            past_kvs: list of length ``n_layers`` with each entry a
                ``(k, v)`` tuple or ``None``. ``None`` means "no
                history for this layer" (i.e., first call). A :class:`StaticKVCache`
                instead is written in place and returned as ``new_kvs``; it needs the
                stock attention (no PrefixTuner), room for ``length + seq`` positions,
                and ``torch.no_grad()`` whenever a parameter of the net requires grad.
            attention_mask: optional ``(batch, cached_len + seq)`` bool
                tensor over every cached and new position: True at real
                tokens, False at padding. Rows are left-padded (no False
                after a True). Padding keys are never attended to.
                ``None`` (default) means no padding.
            position_ids: optional ``(batch, seq)`` integer RoPE
                positions of the new tokens, in ``[0, max_seq_len)``.
                ``None`` with an ``attention_mask`` numbers each row's real
                tokens from 0 (``cumsum(attention_mask) - 1``, padding at
                0), so a left-padded row gets the positions it would have
                unpadded; ``None`` without one numbers the new tokens from
                ``cached_len`` on, as before.

        Returns:
            A tuple ``(logits, new_kvs)`` where ``logits`` is
                ``(batch, seq, vocab)`` — the *new* tokens' logits (with
                ``past_kvs != None`` and ``seq=1`` the returned
                ``logits[:, -1, :]`` is the next-token distribution
                conditioned on the full cached prefix) — and ``new_kvs``
                is a list of length ``n_layers`` of updated ``(k, v)``
                tuples; pass this back in for the next step (or the
                :class:`StaticKVCache` passed in, with ``length`` advanced by ``seq``).
        """
        if (attention_mask is not None or position_ids is not None) and any(
            "forward" in vars(block.attn) for block in self.blocks
        ):
            raise ValueError(
                "attention_mask and position_ids need TransformerNN's own attention forward; a block's attention "
                "forward is replaced on the instance (PrefixTuner)"
            )
        if not self.params.causal:
            raise ValueError(
                "TransformerNN.forward_with_cache needs a causal net: with NNTransformerParams(causal=False) "
                "earlier positions attend to later ones, so the cached keys and values of a prefix go stale "
                "as tokens arrive. Call forward() on the whole sequence instead."
            )
        b, t = tokens.shape
        if isinstance(past_kvs, StaticKVCache):
            return self._forward_with_static_cache(
                tokens, past_kvs, attention_mask=attention_mask, position_ids=position_ids
            )
        layer_kvs: list[LayerKV] = [None for _ in self.blocks] if past_kvs is None else past_kvs
        if len(layer_kvs) != len(self.blocks):
            raise ValueError(f"past_kvs has {len(layer_kvs)} entries but model has {len(self.blocks)} layers")

        cached_lengths: list[int] = []
        if self.params.n_heads is None:  # Constructor validation makes this unreachable.
            raise RuntimeError("Transformer cache validation requires n_heads")
        expected_heads = self.params.kv_heads  # the cache holds the key/value heads (FEAT-171)
        expected_head_dim = self.params.d_model // self.params.n_heads
        expected_dtype = (
            torch.get_autocast_dtype(tokens.device.type)
            if torch.is_autocast_enabled(tokens.device.type)
            else self.tok_embed.weight.dtype
        )
        for index, layer_past in enumerate(layer_kvs):
            if layer_past is None:
                cached_lengths.append(0)
                continue
            if not isinstance(layer_past, (tuple, list)) or len(layer_past) != 2:
                raise ValueError(f"past_kvs layer {index} must be a key/value pair")
            key, value = layer_past
            if key.ndim != 4 or value.ndim != 4:
                raise ValueError(f"past_kvs layer {index} key/value tensors must be rank 4")
            if key.shape != value.shape:
                raise ValueError(f"past_kvs layer {index} key/value tensors must have identical shapes")
            if key.dtype != value.dtype:
                raise ValueError(f"past_kvs layer {index} key/value tensors must have identical dtypes")
            if key.device != value.device:
                raise ValueError(f"past_kvs layer {index} key/value tensors must be on the same device")
            if key.size(0) != b:
                raise ValueError(f"past_kvs layer {index} batch size must be {b}, got {key.size(0)}")
            if key.size(1) != expected_heads:
                raise ValueError(f"past_kvs layer {index} head count must be {expected_heads}, got {key.size(1)}")
            if key.size(3) != expected_head_dim:
                raise ValueError(
                    f"past_kvs layer {index} head dimension must be {expected_head_dim}, got {key.size(3)}"
                )
            if key.dtype != expected_dtype:
                raise ValueError(f"past_kvs layer {index} dtype must be {expected_dtype}, got {key.dtype}")
            if key.device != tokens.device:
                raise ValueError(f"past_kvs layer {index} device must be {tokens.device}, got {key.device}")
            if key.size(-2) != value.size(-2):
                raise ValueError(f"past_kvs layer {index} has different key/value sequence lengths")
            cached_lengths.append(key.size(-2))
        if len(set(cached_lengths)) > 1:
            raise ValueError("all past_kvs layers must have the same cached sequence length")

        # Length already cached, taken from layer 0 (all layers share length).
        cached_len = cached_lengths[0] if cached_lengths else 0
        total_len = cached_len + t
        if total_len > self.params.max_seq_len:
            raise ValueError(
                f"cached_len ({cached_len}) + new tokens ({t}) = {total_len} "
                f"exceeds max_seq_len={self.params.max_seq_len}"
            )

        padding = self._padding_arguments(tokens, total_len, attention_mask, position_ids)

        x = self.tok_embed(tokens)  # (B, T, d_model)
        new_kvs: list[LayerKV] = []
        for block, layer_past in zip(self.blocks, layer_kvs, strict=True):
            x, new_kv = block(x, past_kv=layer_past, use_cache=True, **padding)
            new_kvs.append(new_kv)
        x = self.norm_out(x)
        logits = self.lm_head(x)  # (B, T, vocab)
        return logits, new_kvs

    def _padding_arguments(
        self,
        tokens: torch.Tensor,
        total_len: int,
        attention_mask: Optional[torch.Tensor],
        position_ids: Optional[torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Check ``attention_mask`` / ``position_ids`` and turn them into the
        blocks' ``attn_mask`` / ``position_ids`` keyword arguments."""
        b, t = tokens.shape
        padding: dict[str, torch.Tensor] = {}
        if position_ids is not None:
            _check_position_ids(position_ids, b, t, self.params.max_seq_len, tokens.device)
        if attention_mask is not None:
            _check_attention_mask(attention_mask, b, total_len, tokens.device)
            padding["attn_mask"] = padded_causal_mask(attention_mask, t)  # built once, shared by every layer
            if position_ids is None:
                # Each row's real tokens numbered from 0; padding sits at 0.
                # Within [0, total_len), so inside the window checked above.
                position_ids = (attention_mask.long().cumsum(-1) - 1).clamp(min=0)[:, -t:]
        if position_ids is not None:
            padding["position_ids"] = position_ids
        return padding

    def _forward_with_static_cache(
        self,
        tokens: torch.Tensor,
        cache: StaticKVCache,
        *,
        attention_mask: Optional[torch.Tensor],
        position_ids: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, StaticKVCache]:
        """``forward_with_cache`` with a :class:`StaticKVCache`: every layer
        writes its new keys and values into the cache's buffers in place."""
        b, t = tokens.shape
        if not _uses_stock_attention(self):
            raise ValueError(
                "a StaticKVCache needs TransformerNN's own attention forward; a block's attention forward is "
                "replaced on the instance (PrefixTuner) or overridden by a subclass"
            )
        if torch.is_grad_enabled() and any(parameter.requires_grad for parameter in self.parameters()):
            raise ValueError(
                "a StaticKVCache is written in place and does not support autograd: a later call overwrites the "
                "keys and values an earlier call's backward pass needs. Call forward_with_cache under "
                "torch.no_grad() (generate, generate_ids and sample do), or use the tuple cache (past_kvs=None, "
                "then the returned list) to backpropagate through cached calls"
            )
        if cache.keys:
            if len(cache.keys) != len(self.blocks):
                raise ValueError(
                    f"the StaticKVCache holds {len(cache.keys)} layers but the model has {len(self.blocks)}"
                )
            if self.params.n_heads is None:  # Constructor validation makes this unreachable.
                raise RuntimeError("Transformer cache validation requires n_heads")
            held = cache.keys[0]
            expected_heads = self.params.kv_heads
            expected_head_dim = self.params.d_model // self.params.n_heads
            expected_dtype = (
                torch.get_autocast_dtype(tokens.device.type)
                if torch.is_autocast_enabled(tokens.device.type)
                else self.tok_embed.weight.dtype
            )
            if held.size(0) != b:
                raise ValueError(f"the StaticKVCache holds batch size {held.size(0)}, got {b}")
            if held.size(1) != expected_heads:
                raise ValueError(
                    f"the StaticKVCache holds {held.size(1)} key/value heads, but the model has {expected_heads}"
                )
            if held.size(3) != expected_head_dim:
                raise ValueError(
                    f"the StaticKVCache holds head size {held.size(3)}, but the model's is {expected_head_dim}"
                )
            if held.dtype != expected_dtype:
                raise ValueError(f"the StaticKVCache holds dtype {held.dtype}, but this call computes {expected_dtype}")
            if held.device != tokens.device:
                raise ValueError(f"the StaticKVCache is on {held.device}, but tokens are on {tokens.device}")
        total_len = cache.length + t
        if total_len > self.params.max_seq_len:
            raise ValueError(
                f"cached_len ({cache.length}) + new tokens ({t}) = {total_len} "
                f"exceeds max_seq_len={self.params.max_seq_len}"
            )
        if total_len > cache.capacity:
            raise ValueError(
                f"cached_len ({cache.length}) + new tokens ({t}) = {total_len} "
                f"exceeds the StaticKVCache capacity of {cache.capacity}"
            )
        padding = self._padding_arguments(tokens, total_len, attention_mask, position_ids)
        x = self.tok_embed(tokens)
        for index, block in enumerate(self.blocks):
            x, _ = block(x, past_kv=_StaticKVLayer(cache, index), use_cache=True, **padding)
        cache.length = total_len
        x = self.norm_out(x)
        return self.lm_head(x), cache

    def unpack_batch(self, batch):
        """Make TransformerNN compatible with the standard supervised
        NNModel training loop.

        For an LM the canonical batch is ``(tokens, targets)`` where
        ``targets = tokens[:, 1:]`` shifted by one. We don't shift here —
        the caller assembles the tuple — but we accept either a 2-tuple
        ``(X, Y)`` or a plain tensor of tokens (next-token loss is then
        computed in the train step).
        """
        if isinstance(batch, (list, tuple)) and len(batch) == 2:
            X, Y = batch
            return (X,), Y
        if isinstance(batch, torch.Tensor):
            # Self-supervised next-token: targets are inputs shifted by 1.
            return (batch[:, :-1],), batch[:, 1:]
        raise TypeError(
            f"TransformerNN.unpack_batch expects a (tokens, targets) tuple "
            f"or a tensor of token ids; got {type(batch).__name__}"
        )

    def __str__(self) -> str:
        return f"TransformerNN={self.params}"

    def to_file(self, path: str) -> None:
        atomic_torch_save(self.state_dict(), path)

    @staticmethod
    def from_file(path: str, params: NNTransformerParams, map_location="cpu") -> TransformerNN:
        net = TransformerNN(params)
        net.load_state_dict(torch.load(path, weights_only=True, map_location=map_location))
        return net

    @staticmethod
    def from_state(state_dict: dict, params: NNTransformerParams) -> TransformerNN:
        net = TransformerNN(params)
        net.load_state_dict(state_dict)
        return net


def _uses_stock_attention(net: TransformerNN) -> bool:
    """True when every block runs ``MultiHeadCausalAttention.forward`` itself:
    no PrefixTuner forward bound on the instance, no subclass override."""
    return all(
        isinstance(block.attn, MultiHeadCausalAttention)
        and "forward" not in vars(block.attn)
        and type(block.attn).forward is MultiHeadCausalAttention.forward
        for block in net.blocks
    )


def _check_attention_mask(mask: object, batch: int, total_len: int, device: torch.device) -> None:
    """Refuse an ``attention_mask`` that is not a left-padded ``(batch, total_len)`` bool tensor on ``device``."""
    if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool:
        raise ValueError(
            f"attention_mask must be a bool tensor, got {type(mask).__name__} {getattr(mask, 'dtype', '')}".rstrip()
        )
    if tuple(mask.shape) != (batch, total_len):
        raise ValueError(
            f"attention_mask must have shape (batch, cached_len + new tokens) = {(batch, total_len)}, "
            f"got {tuple(mask.shape)}"
        )
    if mask.device != device:
        raise ValueError(f"attention_mask must be on {device}, got {mask.device}")
    right_padded = (mask[:, :-1] & ~mask[:, 1:]).any(dim=-1)
    if bool(right_padded.any()):
        raise ValueError(
            f"attention_mask must be left-padded: row {int(right_padded.nonzero()[0])} has padding after a real token"
        )


def _check_position_ids(positions: object, batch: int, seq: int, max_seq_len: int, device: torch.device) -> None:
    """Refuse ``position_ids`` that are not a ``(batch, seq)`` integer tensor of positions in ``[0, max_seq_len)``."""
    if (
        not isinstance(positions, torch.Tensor)
        or positions.dtype == torch.bool
        or positions.is_floating_point()
        or positions.is_complex()
    ):
        raise ValueError(f"position_ids must be an integer tensor, got {type(positions).__name__}")
    if tuple(positions.shape) != (batch, seq):
        raise ValueError(
            f"position_ids must have shape (batch, new tokens) = {(batch, seq)}, got {tuple(positions.shape)}"
        )
    if positions.device != device:
        raise ValueError(f"position_ids must be on {device}, got {positions.device}")
    low, high = int(positions.min()), int(positions.max())
    if low < 0 or high >= max_seq_len:
        raise ValueError(f"position_ids must be in [0, {max_seq_len}), got values from {low} to {high}")
