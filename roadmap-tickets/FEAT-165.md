---
id: FEAT-165
title: "[FEAT-165] Run TransformerNN.forward_with_cache on left-padded batches"
labels: ["enhancement", "area: inference", "area: numerics", "priority: P2", "roadmap: 2026-12-03"]
sources: ["PA Q12 P-GEN G3", "PB Q14 P-GEN"]
depends_on: ["FEAT-145"]
related_issues: [203, 1000]
status: READY
---

**Category:** Inference · **Priority:** P2 · **Size:** M · **Evidence:** read at `747ac31` (develop); measured in the roadmap study at `5235014`

## Summary

FEAT-165: `TransformerNN.forward_with_cache` has no padding mask and numbers every row's positions alike, so prompts of different lengths cannot share one batch. This ticket adds two keyword arguments: `attention_mask` (a `(batch, cached_len + new)` bool tensor, True at real tokens, rows left-padded) keeps padding keys out of attention and numbers each row's RoPE positions from its first real token; `position_ids` (a `(batch, new)` integer tensor) sets the positions explicitly. Each row of a padded batch then matches its own unpadded run within 1e-5.

## Context

**What happens today.** `forward_with_cache` takes tokens and a cache only (`src/nnx/nn/net/transformer_nn.py` L103–L107):

```python
    def forward_with_cache(
        self,
        tokens: torch.Tensor,
        past_kvs: Optional[list[LayerKV]] = None,
    ) -> tuple[torch.Tensor, list[LayerKV]]:
```

and passes nothing else to the blocks (L193–L200):

```python
        x = self.tok_embed(tokens)  # (B, T, d_model)
        new_kvs: list[LayerKV] = []
        for block, layer_past in zip(self.blocks, layer_kvs, strict=True):
            x, new_kv = block(x, past_kv=layer_past, use_cache=True)
            new_kvs.append(new_kv)
        x = self.norm_out(x)
        logits = self.lm_head(x)  # (B, T, vocab)
        return logits, new_kvs
```

`MultiHeadCausalAttention.forward` gives every row the same RoPE offset, the cached length (`src/nnx/nn/net/transformer_layers.py` L292–L297):

```python
        offset = 0
        if use_cache and past_kv is not None:
            offset = past_kv[0].size(-2)
        cos, sin = self.rope(seq_len=t, offset=offset)
        q = apply_rotary(q, cos, sin)
        k = apply_rotary(k, cos, sin)
```

and its causal mask is the same for every row (L304–L311, which FEAT-145 replaces with `is_causal`, no mask for one decoded token, and an explicit mask for several tokens over a cache). A left-padded row therefore attends to its padding and puts its first real token at position `n_pad` instead of 0.

**Why it matters.** Batched sampling (FEAT-166) and GRPO rollouts (FEAT-186) decode several prompts of different lengths together. The post-training notes of the roadmap study (reports/NNx research and ecosystem roadmap.md, [permalink](https://github.com/thekaveh/NNx/blob/173f95b/reports/NNx%20research%20and%20ecosystem%20roadmap.md)) list this as P-GEN G3 in [`nnx_mapping_posttraining_a.md`](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_posttraining_a.md): "left-padded ragged prompts", with the test "padded-batch logits equal per-row unpadded logits (atol 1e-5)". [`nnx_mapping_posttraining_b.md`](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_posttraining_b.md) P-GEN had to refuse ragged prompts for the same reason: "`TransformerNN` attention has no padding mask". Without padding, a batch of rollouts must use prompts of one length.

**History.**
- No open or closed board issue covers padding in `forward_with_cache`.
- #203 (FIX-004) made the manual (dropout) attention path dtype-safe: it adds the float mask in the compute dtype. The padded mask of this ticket goes through that same addition.
- FEAT-145 (this batch) replaces the float causal mask with SDPA's `is_causal` for a full forward or a prefill, no mask for one decoded token, and an explicit mask only for several tokens over a cache. This ticket adds one more case in front of those: a caller-supplied padded mask.
- #1000 (DEC-024, decided: option A) is about logits processors; this ticket does not touch them.

**Background for the worker.**
- KV cache: keys and values of the tokens already processed, kept per layer as a `(k, v)` pair of `(batch, heads, cached_len, head_dim)` tensors, so each new token runs attention against them instead of recomputing the prefix. `forward_with_cache(tokens, past_kvs)` takes the cache and returns the extended one.
- Left padding: prompts of different lengths are right-aligned in one `(batch, width)` tensor and filled on the left with a pad id. Decoder-only models are padded on the left so every row's next token lands in the same last column (the Hugging Face transformers convention for generation). The pad id's value does not matter; the mask does.
- `attention_mask`: True at real tokens, False at padding, covering every cached and new position, so it grows by one column per decoded token.
- RoPE, rotary position embedding (Su et al. 2021, "RoFormer: Enhanced Transformer with Rotary Position Embedding", arXiv 2104.09864): each query and key vector is rotated by an angle proportional to its position, so attention scores depend on relative positions. `RoPE` in `transformer_layers.py` caches `cos` and `sin` tables of shape `(max_seq_len, head_dim / 2)`; `apply_rotary` rotates consecutive pairs `(x[2k], x[2k+1])`. A left-padded row must number its first real token 0, as it would unpadded.
- `position_ids`: the RoPE positions of the new tokens, one per row and token. With a mask and no explicit ids, they are `cumsum(attention_mask) - 1` (clamped at 0) over the last `t` columns: each real token's index among its row's real tokens; padding gets 0 and is masked anyway.
- Additive mask: a float tensor added to the attention scores before softmax, 0 where attention is allowed and `-inf` where it is blocked (`build_causal_mask`, `transformer_layers.py` L159–L169). `F.scaled_dot_product_attention(..., attn_mask=mask)` takes the same form. A `(batch, 1, T_q, T_kv)` mask broadcasts over heads.
- A padding query: a padding position is also a query. It may see no real key, and a softmax row that is all `-inf` gives NaN. The mask below always lets a query attend to its own key, so its output is finite. Its output is never used: real queries never attend to padding keys.
- `PrefixTuner` (`src/nnx/peft/prefix.py`): replaces each block's attention `forward` on the instance (`types.MethodType`, L214) with `_prefix_patched_forward(mha, x, past_kv=None, use_cache=False)`, which takes no mask or positions.

**Proposal.** The code below is written on top of FEAT-145.

1. `src/nnx/nn/net/transformer_layers.py`, class `RoPE`: add after `forward` (after L113):

   ```python
       def at_positions(self, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
           """Return (cos, sin) rows for per-row positions, each of shape
           ``(batch, seq, dim/2)``.

           ``position_ids`` is a ``(batch, seq)`` integer tensor of positions in
           ``[0, max_seq_len)``; ``TransformerNN.forward_with_cache`` checks the
           range before calling this.
           """
           return self.cos_cached[position_ids], self.sin_cached[position_ids]
   ```

2. Same file, `apply_rotary` (L116–L137): append to the docstring "``cos`` / ``sin`` are ``(seq, head_dim/2)`` (one position per step, shared by every row: :meth:`RoPE.forward`) or ``(batch, seq, head_dim/2)`` (a position per row and step: :meth:`RoPE.at_positions`)."; change the shape comment to `# x: (B, H, T, D); cos/sin: (T, D/2) or (B, T, D/2)`; and replace the two broadcast lines and their comment (L128–L130) with:

   ```python
       # Broadcast cos/sin over the head dim (and the batch dim when shared).
       if cos.dim() == 2:
           cos = cos.unsqueeze(0).unsqueeze(0)  # (1, 1, T, D/2)
           sin = sin.unsqueeze(0).unsqueeze(0)
       else:
           cos = cos.unsqueeze(1)  # (B, 1, T, D/2)
           sin = sin.unsqueeze(1)
   ```

   The 2-D path is unchanged, so `PrefixTuner`'s call (`prefix.py` L337–L339) is unaffected.

3. Same file, after `build_causal_mask` (after L169), add:

   ```python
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
   ```

   It is a float additive mask, like FEAT-145's explicit mask, so `multi_head_causal_attention` handles it unchanged on both paths: SDPA receives it as `attn_mask` (upcast to FP64 for FP64 queries, FIX-026), and the manual dropout path adds it to the scores. In `multi_head_causal_attention`'s docstring, extend FEAT-145's `mask:` line to: "mask: (T_q, T_kv) additive float mask, broadcast over batch + head; a (B, 1, T_q, T_kv) one from :func:`padded_causal_mask` (left-padded rows); or ``None``."

4. Same file, `MultiHeadCausalAttention.forward`:
   - Signature: add `attn_mask: Optional[torch.Tensor] = None` and `position_ids: Optional[torch.Tensor] = None` after `use_cache: bool = False` (positional-or-keyword, defaults `None`, so existing callers are unaffected).
   - Docstring `Args:`, after `use_cache`, add: "attn_mask: optional ``(B, 1, T, T_kv)`` additive mask from :func:`padded_causal_mask` (causal and padding in one); it replaces the causal masking chosen from the lengths." and "position_ids: optional ``(B, T)`` RoPE positions, one per row and token; ``None`` numbers the tokens from the cached length on, the same for every row."
   - Replace the RoPE lines L292–L295 with:

     ```python
             if position_ids is not None:
                 cos, sin = self.rope.at_positions(position_ids)
             else:
                 offset = 0
                 if use_cache and past_kv is not None:
                     offset = past_kv[0].size(-2)
                 cos, sin = self.rope(seq_len=t, offset=offset)
     ```

   - In FEAT-145's mask selection (the statement `if t == kv_len: is_causal = True` / `elif t > 1: mask = build_causal_mask(...)[-t:, :]`), add a first branch, so the statement reads:

     ```python
             if attn_mask is not None:
                 mask = attn_mask
             elif t == kv_len:
                 is_causal = True
             elif t > 1:
                 mask = build_causal_mask(seq_len=kv_len, device=x.device)[-t:, :]
     ```

     and add one line to FEAT-145's comment above it: "# Left-padded rows (FEAT-165) bring their own causal-and-padding mask." Keep the block contiguous; FEAT-168 indents it under `if self.causal:`.

5. Same file, `TransformerBlock.forward` (L352–L361): add the same two parameters with the same defaults, and pass them to the attention only when set, so an attention forward that predates them (`PrefixTuner`'s) keeps working:

   ```python
           # The padding arguments reach the attention only when set, so an
           # attention whose forward predates them keeps working without them.
           padding: dict[str, torch.Tensor] = {}
           if attn_mask is not None:
               padding["attn_mask"] = attn_mask
           if position_ids is not None:
               padding["position_ids"] = position_ids
           attn_out, new_kv = self.attn(self.norm1(x), past_kv=past_kv, use_cache=use_cache, **padding)
   ```

6. `src/nnx/nn/net/transformer_nn.py`:
   - Import `padded_causal_mask` from `.transformer_layers`.
   - Signature of `forward_with_cache`: after `past_kvs`, add `*, attention_mask: Optional[torch.Tensor] = None, position_ids: Optional[torch.Tensor] = None`.
   - Docstring `Args:`, after `past_kvs`, add:

     ```text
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
     ```

   - Right after `b, t = tokens.shape` (L136), refuse the padding arguments on a `PrefixTuner`-patched net:

     ```python
             if (attention_mask is not None or position_ids is not None) and any(
                 "forward" in vars(block.attn) for block in self.blocks
             ):
                 raise ValueError(
                     "attention_mask and position_ids need TransformerNN's own attention forward; a block's attention "
                     "forward is replaced on the instance (PrefixTuner)"
                 )
     ```

   - After the `total_len > max_seq_len` check (after L191), build the block arguments once:

     ```python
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
     ```

     and change the block call (L196) to `x, new_kv = block(x, past_kv=layer_past, use_cache=True, **padding)`.
   - The cache stays a list of `(k, v)` tuples, and the existing cache validation (`expected_heads`, `expected_head_dim`, the dtype and device checks) is unchanged.
   - Add the two private checks at the end of the module:

     ```python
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
     ```

     A row made only of padding is accepted: the first chunk of a chunked prefill of a heavily padded row is all padding, and the self-attention entry keeps it finite.

7. `docs/lm.md` §6, after the "KV cache" bullet (after L473), add:

   ```markdown
   - **Left-padded batches** — `TransformerNN.forward_with_cache(tokens, past_kvs,
     attention_mask=mask)` runs prompts of different lengths in one batch. Pad
     each prompt on the left; `mask` is a `(batch, cached + new)` bool tensor,
     True at real tokens, that grows by one `True` column per decoded token.
     Padding keys are never attended to, and each row's RoPE positions count
     from its first real token, so a padded row gives its unpadded logits
     (within 1e-5 in the tests). `position_ids=` sets the positions explicitly.
     A `PrefixTuner`-patched net refuses both arguments.
   ```

8. `CHANGELOG.md`, `[Unreleased]` → `### Added`:

   ```markdown
   - **`TransformerNN.forward_with_cache` runs left-padded batches.** `attention_mask=` (a `(batch, cached + new)` bool tensor, True at real tokens) keeps padding keys out of attention and numbers each row's RoPE positions from its first real token; `position_ids=` sets the positions explicitly. Each row of a padded batch matches its unpadded run within 1e-5. A `PrefixTuner`-patched net refuses both arguments.
   ```

9. Regenerate the API reference (the `forward_with_cache` docstring is in `docs/api.md` through `@api nnx.nn.net.transformer_nn.TransformerNN`): `uv run python -m scripts.docs.build_api_reference`. `padded_causal_mask` and `RoPE.at_positions` stay internal to `transformer_layers` like `build_causal_mask`; nothing is added to `nnx.__all__`.

10. Add `tests/test_transformer_padded_cache.py` with the tests below. Fixture: `_net(seed=0, max_seq_len=24)` builds an eval `TransformerNN` with vocab 50, 2 layers, 4 heads, `d_model=32`, `ffn_mult=2`, `dropout_prob=0.0` after `torch.manual_seed(seed)`. `PROMPTS = [[5, 9, 2], [7, 1, 3, 3, 8, 4, 6], [11, 12, 13, 14, 15]]`; `STEPS = [[20, 21, 22], [30, 31, 32], [40, 41, 42], [1, 2, 3]]` (one decode token per row per step).

**Worker setup.** Branch from `develop` after FEAT-145 has merged. `uv sync --frozen --all-extras` installs torch and every extra the tests need.

## Acceptance criteria

- [ ] `tests/test_transformer_padded_cache.py::test_each_padded_row_equals_its_unpadded_run`, parametrized over pad ids 0 and 49: the three prompts left-padded to width 7, prefilled with their mask, then decoded for the four `STEPS` (the mask grows by one `True` column per step), give for every row the prefill logits at its real positions and the step logits of that prompt run alone, within `atol=1e-5, rtol=0`. Check: `uv run pytest tests/test_transformer_padded_cache.py::test_each_padded_row_equals_its_unpadded_run`
- [ ] `test_a_chunked_prefill_with_padding_matches_one_prefill`: prefilling the padded batch as columns `[:4]` then `[4:]` (with the cache) gives the one-shot prefill's logits at every real position, `atol=1e-5`. The first chunk of row 0 is all padding. Check: `uv run pytest tests/test_transformer_padded_cache.py::test_a_chunked_prefill_with_padding_matches_one_prefill`
- [ ] `test_an_all_true_mask_matches_no_mask`: for a `(3, 6)` batch, an all-True mask gives the unmasked prefill and decode-step logits within `atol=1e-6`. Check: `uv run pytest tests/test_transformer_padded_cache.py::test_an_all_true_mask_matches_no_mask`
- [ ] `test_explicit_position_ids_shift_rope`: after a 2-token prefill, `position_ids=[[2, 3, 4]]` gives the same logits as the default offset, `atol=1e-6`. Check: `uv run pytest tests/test_transformer_padded_cache.py::test_explicit_position_ids_shift_rope`
- [ ] `test_padded_causal_mask_blocks_padding_keys_and_the_future`: for `[[False, True, True], [True, True, True]]` and `q_len=2` the mask is float32 of shape `(2, 1, 2, 3)` with rows `[[-inf, 0, -inf], [-inf, 0, 0]]` and `[[0, 0, -inf], [0, 0, 0]]`; for `[[False, False, True]]` and `q_len=3` the first query row is `[0, -inf, -inf]`. Check: `uv run pytest tests/test_transformer_padded_cache.py::test_padded_causal_mask_blocks_padding_keys_and_the_future`
- [ ] `test_the_manual_attention_path_applies_the_padded_mask`, for float32 and float64: `multi_head_causal_attention(q, k, v, mask)` (SDPA) and `multi_head_causal_attention(q, k, v, mask, dropout_p=1e-12)` (the manual path) agree within `atol=1e-5` for a `(2, 2, 3, 8)` query over 5 keys with one padded row. Check: `uv run pytest tests/test_transformer_padded_cache.py::test_the_manual_attention_path_applies_the_padded_mask`
- [ ] `test_bad_padding_arguments_are_refused`, parametrized on `forward_with_cache(torch.zeros(2, 3, dtype=torch.long), ...)`, all `ValueError`: a float mask → "attention_mask must be a bool tensor"; a `(2, 4)` mask → `must have shape \(batch, cached_len \+ new tokens\) = \(2, 3\), got \(2, 4\)`; `[[T, T, T], [T, F, T]]` → "must be left-padded: row 1 has padding after a real token"; `position_ids` of shape `(1, 3)` → `position_ids must have shape \(batch, new tokens\) = \(2, 3\), got \(1, 3\)`; float positions → "position_ids must be an integer tensor"; a position 24 → `position_ids must be in \[0, 24\), got values from 0 to 24`. Check: `uv run pytest tests/test_transformer_padded_cache.py::test_bad_padding_arguments_are_refused`
- [ ] `test_a_prefix_tuned_net_refuses_padding_arguments`: after `PrefixTuner(net, n_prefix=2)`, passing `attention_mask` raises `ValueError` matching "forward is replaced on the instance", and an unpadded call still works. Check: `uv run pytest tests/test_transformer_padded_cache.py::test_a_prefix_tuned_net_refuses_padding_arguments`
- [ ] Written first: the new tests fail on `develop` plus FEAT-145 (`TypeError: forward_with_cache() got an unexpected keyword argument 'attention_mask'`). Check: `uv run pytest tests/test_transformer_padded_cache.py -q` on that base with only the test added
- [ ] The unpadded paths are unchanged: the transformer, prefix-tuning and generation suites pass. Check: `uv run pytest tests/test_transformer_nn.py tests/test_transformer_layers.py tests/test_peft_prefix.py tests/test_generative_nn_model.py`
- [ ] `docs/lm.md` has the "Left-padded batches" bullet and `docs/api.md` is regenerated; the docs build passes. Check: `uv run python -m scripts.docs.build_docs --check`
- [ ] `uv run ruff check src/ tests/ examples/ scripts/` and `uv run ruff format --check src/ tests/ examples/ scripts/` pass. Check: `uv run ruff check src/ tests/ examples/ scripts/ && uv run ruff format --check src/ tests/ examples/ scripts/`
- [ ] `uv run pyright --warnings` passes. Check: `uv run pyright --warnings`
- [ ] The CHANGELOG bullet of step 8 is under `[Unreleased]` → `### Added`. Check: `grep -c "forward_with_cache. runs left-padded batches" CHANGELOG.md` prints 1.

## Evidence

| Location | What it shows |
|---|---|
| [transformer_nn.py L103-L200](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/net/transformer_nn.py#L103-L200) | `forward_with_cache`: no mask or position argument; the cache validation and the block loop. |
| [transformer_layers.py L71-L113](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/net/transformer_layers.py#L71-L113) | `RoPE`: `cos` / `sin` tables and the offset slice. |
| [transformer_layers.py L116-L137](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/net/transformer_layers.py#L116-L137) | `apply_rotary` broadcasts one `(T, D/2)` table over the batch. |
| [transformer_layers.py L159-L228](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/net/transformer_layers.py#L159-L228) | `build_causal_mask` and `multi_head_causal_attention` (SDPA and manual paths, additive float mask). |
| [transformer_layers.py L262-L317](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/net/transformer_layers.py#L262-L317) | `MultiHeadCausalAttention.forward`: one RoPE offset and one mask for every row. |
| [transformer_layers.py L352-L361](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/net/transformer_layers.py#L352-L361) | `TransformerBlock.forward`. |
| [prefix.py L210-L214](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/peft/prefix.py#L210-L214) and [L306-L380](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/peft/prefix.py#L306-L380) | `PrefixTuner` binds its own attention forward per instance, without mask or position arguments. |
| [lm.md L464-L473](https://github.com/thekaveh/NNx/blob/747ac31/docs/lm.md#L464-L473) | §6 "KV cache" bullet, after which the new bullet goes. |
| [nnx_mapping_posttraining_a.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_posttraining_a.md) | P-GEN G3: padded batched cache, test "padded-batch logits equal per-row unpadded logits (atol 1e-5)". |
| [nnx_mapping_posttraining_b.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_posttraining_b.md) | P-GEN: ragged prompts refused because the attention has no padding mask. |
| [Roadmap report](https://github.com/thekaveh/NNx/blob/173f95b/reports/NNx%20research%20and%20ecosystem%20roadmap.md) | The generation gaps the study ranked. |
| #203 | The manual attention path's float-mask handling, reused here. |

## Scope

**In:** `attention_mask` and `position_ids` on `forward_with_cache`, `TransformerBlock.forward` and `MultiHeadCausalAttention.forward`; `padded_causal_mask`; `RoPE.at_positions`; per-row `apply_rotary`; refusals; the `PrefixTuner` refusal; docs and CHANGELOG.

**Out:**
- Padding in the training `forward` (no cache): no ticket.
- Padding for `PrefixTuner`-patched nets: no ticket; they are refused.
- Right padding: refused by the left-padding check.
- Batched sampling on top of this: FEAT-166.
- A preallocated cache: FEAT-167.
- Grouped-query attention: FEAT-171, which lands after this ticket and keeps its validation.

## Dependencies

**Blocked by:** FEAT-145.
- Assumes FEAT-145 provides `multi_head_causal_attention(q, k, v, mask: Optional[torch.Tensor], dropout_p: float = 0.0, *, is_causal: bool = False)`, where a float additive `mask` broadcastable to `(B, H, T_q, T_kv)` goes to SDPA as `attn_mask` (upcast to FP64 for FP64 queries) and is added to the scores on the manual dropout path.
- Assumes FEAT-145's `MultiHeadCausalAttention.forward` chooses `mask` and `is_causal` in one `if t == kv_len: … elif t > 1: …` statement followed by one `multi_head_causal_attention` call; this ticket adds an `attn_mask` branch in front of it.

**Blocks:** FEAT-166, FEAT-167, FEAT-171.

**Related:** #203, #1000 (open; no overlap: this ticket does not touch the logits processors).
