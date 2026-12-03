---
id: FEAT-145
title: "[FEAT-145] Use SDPA's is_causal instead of a float mask, and drop the mask for one-token decode"
labels: ["enhancement", "area: inference", "area: numerics", "priority: P1", "roadmap: 2026-12-03"]
sources: ["PERF §2(h) and §3 rank 3", "AA (Flash eligibility)", "R: Measured hot spots"]
depends_on: []
related_issues: [203, 261]
status: READY
---

**Category:** Inference · **Priority:** P1 · **Size:** S · **Evidence:** read at `747ac31` (develop); measured in the roadmap study at `5235014`

## Summary

FEAT-145: `MultiHeadCausalAttention` builds a full `(T_kv, T_kv)` float mask on every call and passes it to `F.scaled_dot_product_attention` (SDPA), even when the mask is SDPA's own causal mask or masks nothing. On CUDA an explicit mask rules out the FlashAttention kernel, and in cached decoding every layer rebuilds a mask the size of the whole cache for each new token. Pass `is_causal=True` and no mask when queries and keys have the same length, pass no mask for a one-token decode step, and keep the explicit mask only for several new tokens over a cache. Outputs stay the same: bit-identical on CPU in every check run for this ticket.

## Context

**What happens today.** `src/nnx/nn/net/transformer_layers.py`, `MultiHeadCausalAttention.forward` (L304-L311):

```python
        # Build the additive causal mask. Under the cache path (T_q < T_kv),
        # only the trailing T_q rows of the full T_kv x T_kv mask apply.
        kv_len = k.size(-2)
        mask = build_causal_mask(seq_len=kv_len, device=x.device)
        if t < kv_len:
            mask = mask[-t:, :]

        attn_out = multi_head_causal_attention(q, k, v, mask, dropout_p=self.attn_dropout if self.training else 0.0)
```

and `multi_head_causal_attention` always hands the mask to SDPA when there is no dropout. Its branch opens at L198:

```python
    if dropout_p == 0.0:
```

and ends at L206-L208, after the FIX-026 comment:

```python
        if q.dtype == torch.float64 and mask.is_floating_point() and mask.dtype != torch.float64:
            mask = mask.to(torch.float64)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0)
```

`build_causal_mask` (L159-L169) allocates `zeros(seq_len, seq_len)`, a `triu` of ones and a `masked_fill` each time. `grep -rn is_causal src/nnx` finds nothing.

**Why it matters.**
- PyTorch's CUDA FlashAttention backend refuses any explicit mask: torch 2.15's `libtorch_cuda.so` carries the message "Flash Attention does not support non-null attn_mask." So no `TransformerNN` training or prefill step can use Flash today. The roadmap study ([reports/NNx research and ecosystem roadmap.md](https://github.com/thekaveh/NNx/blob/173f95b/reports/NNx%20research%20and%20ecosystem%20roadmap.md), "Measured hot spots"; [performance_avenues.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/performance_avenues.md) §1 and §3 rank 3) ranks this third among all performance avenues.
- On CPU the study measured raw SDPA fwd+bwd (B=8, H=4, D=32) with the float mask against `is_causal=True`: 1.30 vs 1.13 ms at T=64, 168.8 vs 111.1 ms at T=1024 (1.52×), identical outputs (§2(h)). At T=256 it measured 11.63 vs 13.96 ms and called that point noisy.
- Measured for this ticket on the patched layer at `747ac31` (CPU, torch 2.15, 1 thread, `MultiHeadCausalAttention(128, 4, 1024)`, best of 5, two runs each):

  | Case | Today | With this ticket |
  |---|---|---|
  | fwd+bwd, B=4, T=1024 | 135.6 / 119.4 ms | 90.3 / 97.2 ms |
  | fwd+bwd, B=4, T=256 | 12.8 / 11.9 ms | 11.1 / 11.4 ms |
  | one decoded token over a 1,023-token cache, per call | 3,312 / 3,078 µs | 290 / 298 µs |

  The decode gain comes from no longer building a 1,024 × 1,024 mask per layer per token.

**History.**
- #203 (FIX-004) added the manual attention path for nonzero dropout, which runs scores, additive mask, softmax and dropout in one compute dtype. This ticket keeps that path and builds the square mask there when `is_causal=True`.
- #261 (FIX-026) added the FP64 mask upcast on the SDPA path, because CPU SDPA mis-applied an FP32 mask to FP64 queries at T ≥ 8 (AVX2) or T ≥ 16 (AVX512). With `is_causal=True` there is no mask to mis-apply; the upcast stays for the explicit masks that remain (several tokens over a cache, and `PrefixTuner`'s prefix mask).
- The plan orders this ticket before FEAT-165 (padded batched cache), FEAT-168 (bidirectional option) and FEAT-171 (grouped-query attention), which all edit the same mask block.

**Background for the worker.**
- *SDPA* (`torch.nn.functional.scaled_dot_product_attention`, PyTorch 2.0+) computes `softmax(q kᵀ / √d + mask) v`. It chooses a kernel per call: FlashAttention (Dao et al., "FlashAttention-2", 2023, arXiv 2307.08691) on CUDA when there is no `attn_mask`, a memory-efficient kernel, or a plain math kernel. `is_causal=True` tells it to apply the lower-triangular causal mask itself, without a mask tensor. Both `attn_mask=None` and `is_causal` exist at NNx's torch floor (2.4), so no feature detection is needed.
- *Top-left alignment.* With `is_causal=True` and fewer queries than keys, SDPA aligns the mask to the top-left corner, which is wrong for a cache (the new queries are the last positions). The torch 2.15 CUDA library says so: "Flash attention does not support the is_causal flag when seqlen_q != seqlen_k." So `is_causal=True` is only correct when the query and key lengths are equal; the code refuses any other use.
- *KV cache in NNx.* `GenerativeNNModel.generate` calls `TransformerNN.forward_with_cache(ctx, past_kvs=None)` on the prompt (prefill: T_q = T_kv), then once per new token with `[[generated[-1]]]` (decode: T_q = 1, T_kv = cache + 1). A query that is the last position may attend to every key, so a one-token step needs no mask. Several new tokens over a cache (T_q > 1, T_q < T_kv) happen only in direct calls to the layer and need the trailing T_q rows of the square mask, as today.
- *TorchScript ONNX tracing.* The tracer records tensor sizes as tensors, so `t == kv_len` evaluated in `forward` is a tensor during `to_onnx`. `is_causal` must be a Python `bool` when it reaches SDPA, which the `if`/`elif` block below guarantees.

**Proposal.**

1. `src/nnx/nn/net/transformer_layers.py`, `multi_head_causal_attention`: change the signature and docstring header to:

   ```python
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
                  head; or ``None``.
       Returns: (B, H, T_q, D_head).

       ``is_causal=True`` (with ``mask=None`` and ``T_q == T_kv``) applies
       the square causal mask inside SDPA, so PyTorch may pick a fused
       kernel (FlashAttention on CUDA refuses any explicit mask) (FEAT-145).
       ``mask=None`` with ``is_causal=False`` masks nothing: every query
       attends to every key, as one decoded token does over its cache.
   ```

   Keep the existing "Implementation note" paragraphs of the docstring after this text unchanged. `mask` stays positional, so `PrefixTuner`'s call (`src/nnx/peft/prefix.py` L380) keeps working without edits.

2. Same function, first lines of the body, before `if dropout_p == 0.0:`:

   ```python
       if is_causal and mask is not None:
           raise ValueError("multi_head_causal_attention takes a mask or is_causal=True, not both")
       if is_causal and q.size(-2) != k.size(-2):
           raise ValueError(
               f"is_causal=True needs as many queries as keys, got {q.size(-2)} and {k.size(-2)}; "
               "pass the trailing rows of build_causal_mask(seq_len=keys) as mask instead"
           )
   ```

3. Same function, SDPA branch: insert as the first statement inside `if dropout_p == 0.0:`, before the FIX-026 comment:

   ```python
           if mask is None:
               return F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=is_causal)
   ```

   The FP64 upcast and the `attn_mask=mask` call below it stay as they are.

4. Same function, manual path (L222-L228). Directly above `compute_dtype = _accumulation_dtype(q.dtype)` add:

   ```python
       if is_causal:
           mask = build_causal_mask(seq_len=q.size(-2), device=q.device)
   ```

   and replace `scores = scores + mask.to(compute_dtype)  # additive causal mask` with:

   ```python
       if mask is not None:
           scores = scores + mask.to(compute_dtype)  # additive causal mask
   ```

   The manual path then adds exactly the mask it added before, so a seeded dropout run is unchanged.

5. `MultiHeadCausalAttention.forward`: replace L304-L311 (the comment, the mask build and the call) with this block. FEAT-168 wraps these lines in `if self.causal:` later, so keep them as one contiguous block that sets `mask` and `is_causal`:

   ```python
           # The causal mask (FEAT-145). As many queries as keys (a full
           # forward or a prefill) is SDPA's own causal case, which keeps a
           # fused kernel eligible; one decoded token attends to every cached
           # key, so it needs no mask. Only several new tokens over a cache
           # (T_q < T_kv) need the trailing T_q rows of the explicit mask.
           kv_len = k.size(-2)
           mask: Optional[torch.Tensor] = None
           is_causal = False
           if t == kv_len:
               is_causal = True
           elif t > 1:
               mask = build_causal_mask(seq_len=kv_len, device=x.device)[-t:, :]

           attn_out = multi_head_causal_attention(
               q, k, v, mask, dropout_p=self.attn_dropout if self.training else 0.0, is_causal=is_causal
           )
   ```

   The explicit mask stays a float additive mask, not a boolean one: the manual dropout path adds it to the scores, and FIX-026's FP64 upcast expects a float mask.

6. `build_causal_mask`, `src/nnx/peft/prefix.py` and `vit_nn.py` do not change.

7. `docs/lm.md`, the "Attention dropout and reduced precision" bullet (L423-L426): replace its first paragraph with:

   ```markdown
   - **Attention dropout and reduced precision** — with `attn_dropout=0` (or in
     eval mode), attention runs through `torch.nn.functional.scaled_dot_product_attention`.
     A full forward and a prefill pass `is_causal=True` and no mask tensor, so
     PyTorch may choose FlashAttention on CUDA; a one-token decode step passes no
     mask, and only several new tokens over a cache pass an explicit mask. A
     nonzero `attn_dropout` in train mode takes the manual, seed-deterministic
     path.
   ```

   In the "Double attention is covered too" paragraph (L451-L456), replace "the dropout-free SDPA path upcasts the FP32 additive causal mask (and `PrefixTuner`'s prefix/cache mask) to FP64." with "the dropout-free SDPA path upcasts every explicit FP32 mask (several tokens over a cache, and `PrefixTuner`'s prefix/cache mask) to FP64; the plain causal case passes no mask."

8. `docs/external-contracts.md` L21: replace "SDPA with float masks" with "SDPA with `is_causal` and float masks".

9. `CHANGELOG.md`, under `## [Unreleased]` → `### Changed` (L9), add as the last bullet of that list:

   ```markdown
   - **Transformer attention lets SDPA apply the causal mask.** A full forward and a prefill call `scaled_dot_product_attention` with `is_causal=True` instead of a float mask, so CUDA can choose FlashAttention, and a one-token decode step builds no mask. Only several new tokens over a cache still build the explicit mask. Outputs are unchanged.
   ```

10. `multi_head_causal_attention` is not in `docs/api.md` (it is not exported from `nnx`), so `docs/api.md` is not regenerated. No `state()`, run id or checkpoint key changes.

11. Tests: append to `tests/test_transformer_layers.py`:

    ```python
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
    ```

    The spy patches `torch.nn.functional` itself (`layers.F` is that module); `monkeypatch` restores it after the test.

**Worker setup.** Branch from `develop`. `uv sync --frozen --all-extras` installs torch and every extra the tests need. Run the transformer tests in small groups: `tests/test_causal_lm_task.py::test_confident_tokens_keep_e69fd74s_nll_at_a_realistic_vocabulary` needs several GB of memory and does not touch attention.

## Acceptance criteria

- [ ] `multi_head_causal_attention` has the signature `(q, k, v, mask: Optional[torch.Tensor], dropout_p: float = 0.0, *, is_causal: bool = False)` and refuses a mask together with `is_causal=True`, and `is_causal=True` with unequal query and key lengths, with the two exact messages of Proposal step 2. Check: `uv run pytest tests/test_transformer_layers.py -q -k "is_causal_refuses"`
- [ ] `is_causal=True` equals the explicit square mask within 1e-6 (FP32) and 1e-12 (FP64) at T = 1, 7, 32, with and without dropout, and `mask=None` for one query equals the last mask row. Check: `uv run pytest tests/test_transformer_layers.py -q -k "is_causal_matches or every_key"`
- [ ] The layer calls SDPA with `is_causal=True` and no mask for a full forward and a prefill, with no mask and `is_causal=False` for one decoded token, and with a `(2, 7)` mask for two tokens over a 5-token cache. Check: `uv run pytest tests/test_transformer_layers.py -q -k passes_is_causal`
- [ ] The existing LM and generation tests pass unchanged, including the cached-vs-full equality tests (`test_transformer_nn_forward_with_cache_matches_full_forward`, `..._incremental_matches_full`, atol 1e-5) and the FP64 test (rtol 1e-10). Check: `uv run pytest tests/test_transformer_layers.py tests/test_transformer_nn.py tests/test_generative_nn_model.py tests/test_generation_sampling.py tests/test_peft_prefix.py -q`
- [ ] The causal-LM task tests pass. Check: `uv run pytest tests/test_causal_lm_task.py -q -k "not realistic_vocabulary"`
- [ ] The TorchScript ONNX export of a transformer still traces without a `TracerWarning` (`is_causal` reaches SDPA as a Python bool). Check: `uv run pytest tests/test_to_onnx_dropped_state.py -q -W error::torch.jit.TracerWarning`
- [ ] Written first: the four new tests fail on `develop`: 15 of their 16 cases fail (`is_causal` is not a parameter; the FP64 `mask=None` case raises `AttributeError`), and only the FP32 case of `test_no_mask_lets_one_query_attend_to_every_key` passes. Check: `uv run pytest tests/test_transformer_layers.py -q -k "is_causal or every_key"` on `develop` with only the tests added
- [ ] `grep -n "is_causal" src/nnx/nn/net/transformer_layers.py` shows the keyword in the signature, the two refusals, the SDPA call and the forward block; `grep -n "float masks" docs/external-contracts.md` shows "SDPA with `is_causal` and float masks". Check: `grep -n "is_causal" src/nnx/nn/net/transformer_layers.py`
- [ ] The CHANGELOG bullet from Proposal step 9 is under `## [Unreleased]` → `### Changed`. Check: `grep -n "Transformer attention lets SDPA apply the causal mask" CHANGELOG.md`
- [ ] Lint, format and types are clean. Check: `uv run ruff check src/ tests/ examples/ scripts/ && uv run ruff format --check src/ tests/ examples/ scripts/ && uv run pyright --warnings`
- [ ] The docs build is clean. Check: `uv run python -m scripts.docs.build_docs --check`

## Evidence

| Link | What it shows |
|---|---|
| [transformer_layers.py L159-L169](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/net/transformer_layers.py#L159-L169) | `build_causal_mask`: a fresh `zeros` + `triu` + `masked_fill` per call |
| [transformer_layers.py L172-L228](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/net/transformer_layers.py#L172-L228) | `multi_head_causal_attention`: SDPA with `attn_mask=mask` (L208), FP64 upcast (L206-L207), manual dropout path (L222-L228) |
| [transformer_layers.py L304-L311](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/net/transformer_layers.py#L304-L311) | `MultiHeadCausalAttention.forward` builds the full mask for every call, including one-token decode |
| [transformer_nn.py L86-L137](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/net/transformer_nn.py#L86-L137) | `forward` (no cache) and `forward_with_cache` thread each block's `(k, v)` |
| [generative_nn_model.py L373-L403](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/generative_nn_model.py#L373-L403) | `generate`: prefill with `past_kvs=None`, then one token per step |
| [prefix.py L364-L380](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/peft/prefix.py#L364-L380) | `PrefixTuner` builds its own rectangular mask and calls `multi_head_causal_attention` positionally; unchanged |
| [docs/lm.md L423-L426](https://github.com/thekaveh/NNx/blob/747ac31/docs/lm.md#L423-L426) | The attention paragraph this ticket extends |
| [docs/external-contracts.md L21](https://github.com/thekaveh/NNx/blob/747ac31/docs/external-contracts.md#L21) | "SDPA with float masks" in the PyTorch contract row |
| [performance_avenues.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/performance_avenues.md) | §1 (Flash refuses a mask), §2(h) (1.52× at T=1024 on CPU, identical output), §3 rank 3 |
| [nnx_inventory.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_inventory.md) | "Attention" row: `is_causal` never used |
| [nnx_mapping_architecture_b.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_architecture_b.md) | T=256 fwd+bwd: float mask 5.13 ms vs `is_causal` 4.78 ms on CPU |

## Scope

**In:** `multi_head_causal_attention`'s `is_causal` keyword, `mask=None` and refusals; the mask selection in `MultiHeadCausalAttention.forward`; the docs and CHANGELOG lines above; the four tests.

**Out:** `PrefixTuner`'s attention (its prefix columns always need a mask); FlashAttention-3/4 activation (`torch.nn.attention.activate_flash_attention_impl`); a padded batched cache (FEAT-165); the bidirectional option (FEAT-168); grouped-query attention (FEAT-171); a preallocated cache (FEAT-167); `vit_nn.py`, which already calls SDPA without a mask.

## Dependencies

**Blocked by:** none.
**Blocks:** FEAT-165, FEAT-168, FEAT-171 (they edit the mask block of Proposal step 5).
**Related:** #203 (FIX-004), #261 (FIX-026).
