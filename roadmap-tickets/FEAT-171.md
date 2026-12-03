---
id: FEAT-171
title: "[FEAT-171] Add grouped-query attention to TransformerNN"
labels: ["enhancement", "area: model-integration", "priority: P2", "roadmap: 2026-12-03"]
sources: ["AA P-TFM-OPTS GQA", "AA code/arch_a/01_gated_attention.py"]
depends_on: ["FEAT-170", "FEAT-165", "FEAT-174", "FEAT-175"]
related_issues: [525, 972]
status: READY
---

**Category:** Model Integration · **Priority:** P2 · **Size:** M · **Evidence:** read at `747ac31` (develop); re-checked at `a237f15`; measured in the roadmap study at `5235014`

## Summary

FEAT-171: every `TransformerNN` block projects as many key/value heads as query heads, so its KV cache cannot shrink the way Llama 3, Mistral and Qwen caches do. This ticket adds `NNTransformerParams.n_kv_heads: Optional[int] = None` for grouped-query attention (GQA). The fused QKV projection gets `d_model + 2 * n_kv_heads * head_dim` output rows, and the KV cache stores `n_kv_heads` heads. Each key/value head serves `n_heads // n_kv_heads` query heads. The field is left out of `state()` at its default. GGUF export (both architecture labels) writes `head_count_kv` and the smaller K and V tensors, and the Hugging Face Llama export writes `num_key_value_heads`, instead of refusing.

## Context

**What happens today.** The fused projection is sized for multi-head attention (`src/nnx/nn/net/transformer_layers.py` L255–L259):

```python
        # Fused QKV projection: 3x faster on small models than three separate
        # Linear layers. bias=False matches LLaMA conventions.
        self.w_qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)
        self.rope = RoPE(dim=self.head_dim, max_seq_len=max_seq_len, base=rope_base)
```

`forward` splits it into three equal parts and views every part with `n_heads` heads (L283–L287). `forward_with_cache` checks cached tensors against `n_heads` (`src/nnx/nn/net/transformer_nn.py` L141–L145):

```python
        cached_lengths: list[int] = []
        expected_heads = self.params.n_heads
        if expected_heads is None:  # Constructor validation makes this unreachable.
            raise RuntimeError("Transformer cache validation requires n_heads")
        expected_head_dim = self.params.d_model // expected_heads
```

The GGUF map slices three equal blocks (`src/nnx/interop/gguf/tensor_name_map.py` L251–L259):

```python
        # Split the fused QKV projection. Layout in NNx:
        #   w_qkv.weight has shape (3 * d_model, d_model) and the
        #   forward path does w_qkv(x).chunk(3, dim=-1) on the OUTPUT,
        #   i.e. the leading dim is the concatenated [Q | K | V] block.
        # That maps cleanly to a row-wise slice of the weight tensor.
        w_qkv = weight(block.attn.w_qkv)  # (3*d, d)
        out[f"blk.{i}.attn_q.weight"] = _to_numpy(w_qkv[0:d_model, :])
        out[f"blk.{i}.attn_k.weight"] = _to_numpy(w_qkv[d_model : 2 * d_model, :])
        out[f"blk.{i}.attn_v.weight"] = _to_numpy(w_qkv[2 * d_model : 3 * d_model, :])
```

and the writer records `writer.add_head_count_kv(n_heads)  # NNx is MHA (not GQA) — kv heads == q heads` (`writer.py` L274).

**Why it matters.** The roadmap study (reports/NNx research and ecosystem roadmap.md, [permalink](https://github.com/thekaveh/NNx/blob/173f95b/reports/NNx%20research%20and%20ecosystem%20roadmap.md)) lists `n_kv_heads` first among the transformer options in [`nnx_mapping_architecture_a.md`](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_architecture_a.md) P-TFM-OPTS. It requires `heads % kv_heads == 0`. Its gated-attention reference core (`code/arch_a/01_gated_attention.py`) already uses two key/value heads, which `TransformerNN` could not express. GQA divides the KV cache by `n_heads / n_kv_heads`, the main memory cost of long generations. Llama-family checkpoints use it, so the exports support it rather than refuse it. The Hugging Face Llama export (FEAT-174) and the llama-architecture GGUF (FEAT-175) both leave grouped-query attention to this ticket (their Scope: Out).

**History.**
- FEAT-168, FEAT-169 and FEAT-170 add `causal`, `qk_norm` and `attn_gate`, the pinned default run id test, and the GGUF and `PrefixTuner` refusal tables.
- FEAT-165 adds `attention_mask` and `position_ids` to `forward_with_cache` for left-padded batches. This ticket lands after it and keeps its validation.
- #972 (FEAT-123) made the writer read the feed-forward width from the network instead of recomputing it, so metadata matches tensors. This ticket does the same for the key/value head count.
- #525 set the GGUF refusal convention. GQA is not refused: GGUF's `head_count_kv` key expresses it.
- FEAT-174 adds `nnx.interop.write_hf_llama` (`src/nnx/interop/hf_llama.py`). It writes `"num_key_value_heads": n_heads` and refuses every `NNTransformerParams` state key missing from its allow-list `_MAPPED_PARAMS`, so today it refuses `n_kv_heads`. FEAT-175 adds `write_gguf(..., architecture="llama")` and the test helper `_llama_cpp_reference_logits`, which assumes `head_count_kv == head_count`.
- No board issue covers GQA.

**Background for the worker.**
- *Grouped-query attention (GQA)*: "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints" (Ainslie et al., EMNLP 2023, arXiv 2305.13245). Query heads are split into `n_kv_heads` groups and each group shares one key head and one value head. `n_kv_heads = n_heads` is ordinary multi-head attention, and `n_kv_heads = 1` is multi-query attention ("Fast Transformer Decoding: One Write-Head is All You Need", Shazeer, 2019, arXiv 1911.02150).
- *Effect on the KV cache*: the cache stores keys and values before they are shared, so it holds `n_kv_heads` heads per layer instead of `n_heads`. That cuts its memory by `n_heads / n_kv_heads`. The projection also shrinks: `w_qkv` has `d_model + 2 * n_kv_heads * head_dim` output rows.
- *Head mapping*: query head `h` reads key/value head `h // (n_heads // n_kv_heads)`. `torch.repeat_interleave(k, n_rep, dim=1)` produces it. Hugging Face's `repeat_kv` (`transformers` 5.25.0, `models/llama/modeling_llama.py` L168–L177) documents itself as "the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep)". llama.cpp's matrix multiply broadcasts the same way: `r2 = ne12 / ne02` and `i02 = i12 / r2`, so query head `h` uses key head `h / (n_head / n_head_kv)` (llama-cpp-python 0.3.38 sdist, vendored `ggml/src/ggml-cpu/ggml-cpu.c` L1216–L1256). So an NNx GQA checkpoint keeps its meaning in those runtimes.
- *Torch floor*: NNx supports torch 2.4 (`pyproject.toml` `torch>=2.4`). SDPA's `enable_gqa` argument is not in 2.4 (it came in 2.5), so this ticket expands K and V with `repeat_interleave`, which every supported torch has. FEAT-167 or a later ticket can switch to `enable_gqa` behind a version check.
- *One spelling for MHA*: `n_kv_heads=None` and `n_kv_heads=n_heads` describe the same net. `__post_init__` normalizes the second to `None`, so both have the same `state()` and run id, and `from_state(state()) == params` holds. `NNModelParams` normalizes precision values the same way.
- *`kv_heads`*: a new read-only property on `NNTransformerParams` returning `n_kv_heads`, or `n_heads` when it is `None`. Code that needs the count uses it.
- *Weights at the default*: with `n_kv_heads=None`, `w_qkv` keeps the shape `(3 * d_model, d_model)` and the same seeded initialization, and `split([d_model, d_model, d_model])` equals `chunk(3)`. Default checkpoints load and compute exactly as before.
- *Omit-when-default, pinned run id, refusal tables, class-level defaults*: see FEAT-168. A module pickled whole before this ticket has no `n_kv_heads` instance attribute; the class attribute `n_kv_heads = None` makes `forward` use `n_heads`.

**Proposal.**

1. `src/nnx/nn/params/nn_transformer_params.py`:
   - `from typing import TYPE_CHECKING, Literal, Optional`.
   - Append after `attn_gate`:
     ```python
         # Key/value heads for grouped-query attention: each key/value head serves
         # n_heads // n_kv_heads query heads, and the KV cache holds n_kv_heads
         # heads. None (and a value equal to n_heads, normalized to None) is
         # multi-head attention. Omitted from state() when None.
         n_kv_heads: Optional[int] = None
     ```
   - In `__post_init__`, after the `attn_gate` lines (`self.n_heads` is already validated there):
     ```python
             if self.n_kv_heads is not None:
                 n_kv_heads = require_count(
                     self.n_kv_heads, "n_kv_heads", owner="NNTransformerParams", minimum=0, exclusive_min=True
                 )
                 if self.n_heads % n_kv_heads != 0:
                     raise ValueError(
                         f"NNTransformerParams requires n_kv_heads to divide n_heads, "
                         f"got n_heads={self.n_heads}, n_kv_heads={n_kv_heads}"
                     )
                 # One spelling for multi-head attention keeps state() and the run id unique.
                 object.__setattr__(self, "n_kv_heads", None if n_kv_heads == self.n_heads else n_kv_heads)
     ```
     `require_count` rejects `0`, negatives, floats (also `2.0`), booleans and strings with a `ValueError` naming `n_kv_heads`, and turns a NumPy integer into `int`.
   - In `state()`: `if self.n_kv_heads is not None:` / `d["n_kv_heads"] = self.n_kv_heads`. In `from_state`: `n_kv_heads=state.get("n_kv_heads"),`.
   - Before `__str__`:
     ```python
         @property
         def kv_heads(self) -> int:
             """Key/value heads per block: `n_kv_heads`, or `n_heads` when None."""
             assert self.n_heads is not None  # validated in __post_init__
             return self.n_heads if self.n_kv_heads is None else self.n_kv_heads
     ```

2. `src/nnx/nn/params/nn_transformer_params_builder.py`: append `"n_kv_heads",` to `_PARAMS_FIELDS`; add before `build()`:
   ```python
       def kv_heads(self, n: Optional[int]) -> NNTransformerParamsBuilder:
           """Set the key/value head count for grouped-query attention
           (`n_kv_heads`); it must divide the `heads` of `.layers()`. `None`
           (or `n` equal to `heads`) is multi-head attention, the default. The
           fluent contract is "last call wins" — `.kv_heads(2)` followed by
           `.kv_heads(None)` leaves the dataclass at the default (which
           `state()` then omits)."""
           if n is None:
               self._fields.pop("n_kv_heads", None)
           else:
               self._fields["n_kv_heads"] = n
           return self
   ```
   Validation happens in `build()` through the dataclass, as for `ffn(mult=...)`.

3. `src/nnx/nn/net/transformer_layers.py`, `MultiHeadCausalAttention`:
   - Append to the class docstring: ```"``n_kv_heads`` (grouped-query attention) projects ``n_kv_heads`` key and value heads; each serves ``n_heads // n_kv_heads`` consecutive query heads. The KV cache holds the ``n_kv_heads`` heads."```
   - Class attribute `n_kv_heads: Optional[int] = None  # None: as many key/value heads as query heads` under `attn_gate: str = "none"`.
   - Keyword-only argument `n_kv_heads: Optional[int] = None` after `attn_gate`. After the `d_model % n_heads` check:
     ```python
             kv_heads = n_heads if n_kv_heads is None else n_kv_heads
             if kv_heads <= 0 or n_heads % kv_heads != 0:
                 raise ValueError(f"n_kv_heads={n_kv_heads} must be a positive divisor of n_heads={n_heads}")
     ```
     Store `self.n_kv_heads = kv_heads` after `self.attn_gate = attn_gate`. Replace the `w_qkv` lines (L255–L257) with:
     ```python
             # Fused QKV projection: 3x faster on small models than three separate
             # Linear layers. bias=False matches LLaMA conventions. Rows are
             # [Q (d_model) | K (kv_heads * head_dim) | V (kv_heads * head_dim)].
             self.w_qkv = nn.Linear(d_model, d_model + 2 * kv_heads * self.head_dim, bias=False)
     ```
   - In `forward`, replace L282–L287 (projection, `chunk(3)`, the three views) with:
     ```python
             kv_heads = self.n_heads if self.n_kv_heads is None else self.n_kv_heads
             kv_dim = kv_heads * self.head_dim
             qkv = self.w_qkv(x)  # (B, T, d_model + 2 * kv_dim)
             q, k, v = qkv.split([self.d_model, kv_dim, kv_dim], dim=-1)
             # Reshape to (B, H, T, D_head); K and V keep their kv_heads heads.
             q = q.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
             k = k.view(b, t, kv_heads, self.head_dim).transpose(1, 2)
             v = v.view(b, t, kv_heads, self.head_dim).transpose(1, 2)
     ```
     The QK-norm block (FEAT-169) stays directly after these views. RoPE works on any head count (`apply_rotary`, L116–L137).
   - Directly after the cache concatenation (`k = torch.cat([past_k, k], dim=-2)` / `v = ...`, L299–L302), and before the mask selection:
     ```python
             # The cache holds the kv_heads heads; attention sees one key/value
             # head per query head (query head h reads key/value head h // n_rep).
             new_kv = (k, v) if use_cache else None
             if kv_heads != self.n_heads:
                 n_rep = self.n_heads // kv_heads
                 k = k.repeat_interleave(n_rep, dim=1)
                 v = v.repeat_interleave(n_rep, dim=1)
     ```
     and delete the old `new_kv = (k, v) if use_cache else None` line before `return out, new_kv` (L316). The cache must be taken before the expansion.
     FEAT-165's attention mask is built over `(query, key)` positions and broadcasts over heads, so it is unaffected. If FEAT-167 has landed, the concatenation is its `if isinstance(past_kv, _StaticKVLayer): … elif use_cache and past_kv is not None: …` statement; put this block directly after that whole statement. Its static buffers take their head count from the keys, so they then hold the `n_kv_heads` heads.
   - `TransformerBlock.__init__`: keyword-only `n_kv_heads: Optional[int] = None` after `attn_gate`; pass `n_kv_heads=n_kv_heads` to `MultiHeadCausalAttention(...)`.

4. `src/nnx/nn/net/transformer_nn.py`:
   - Pass `n_kv_heads=params.n_kv_heads,` to `TransformerBlock(...)` after `attn_gate=params.attn_gate,`.
   - In `forward_with_cache`, replace the four lines L142–L145 with:
     ```python
             if self.params.n_heads is None:  # Constructor validation makes this unreachable.
                 raise RuntimeError("Transformer cache validation requires n_heads")
             expected_heads = self.params.kv_heads  # the cache holds the key/value heads (FEAT-171)
             expected_head_dim = self.params.d_model // self.params.n_heads
     ```
     The check at L168–L169 then reads `past_kvs layer {index} head count must be {kv_heads}, got {n}`. Its wording is unchanged.
   - Extend the `forward_with_cache` docstring's `past_kvs` entry: "each `(k, v)` has shape `(batch, n_kv_heads, cached_len, head_dim)`; `n_kv_heads` is `n_heads` unless the net uses grouped-query attention."

5. `src/nnx/interop/gguf/tensor_name_map.py`, `map_tensors`:
   - After `d_model = net.params.d_model` (L243):
     ```python
         assert net.params.n_heads is not None  # validated by NNTransformerParams
         kv_dim = net.params.kv_heads * (d_model // net.params.n_heads)  # K and V rows per block
     ```
   - Replace L251–L259 with:
     ```python
             # Split the fused QKV projection. Layout in NNx:
             #   w_qkv.weight has shape (d_model + 2 * kv_dim, d_model) and the
             #   forward path splits w_qkv(x) into [Q | K | V] on the OUTPUT
             #   (kv_dim = n_kv_heads * head_dim; d_model without GQA).
             # That maps cleanly to a row-wise slice of the weight tensor.
             w_qkv = weight(block.attn.w_qkv)  # (d + 2*kv_dim, d)
             out[f"blk.{i}.attn_q.weight"] = _to_numpy(w_qkv[0:d_model, :])
             out[f"blk.{i}.attn_k.weight"] = _to_numpy(w_qkv[d_model : d_model + kv_dim, :])
             out[f"blk.{i}.attn_v.weight"] = _to_numpy(w_qkv[d_model + kv_dim : d_model + 2 * kv_dim, :])
     ```
   - Update the module docstring sentence "a fused QKV projection (``blocks.{i}.attn.w_qkv.weight`` of shape ``(3 * d_model, d_model)``)" to "of shape ``(d_model + 2 * n_kv_heads * head_dim, d_model)``, ``(3 * d_model, d_model)`` without grouped-query attention".
   - Do not add `n_kv_heads` to `_UNEXPORTABLE_OPTIONS`.

6. `src/nnx/interop/gguf/writer.py` L274: replace with `writer.add_head_count_kv(params.kv_heads)  # n_kv_heads under GQA, else n_heads`.
   FEAT-175 leaves this line in place, so it covers both `architecture` labels (gguf-py prefixes the key with the file's architecture: `nnx_transformer.attention.head_count_kv` or `llama.attention.head_count_kv`).

7. `src/nnx/interop/hf_llama.py` (FEAT-174):
   - Add `"n_kv_heads",` to `_MAPPED_PARAMS`, after `"n_heads",`.
   - After `n_heads = params.n_heads`, add `kv_heads = params.kv_heads  # n_kv_heads under grouped-query attention, else n_heads (FEAT-171)`.
   - In the per-layer loop, rotate the key rows per key/value head: `state[f"{prefix}.self_attn.k_proj.weight"] = _rotate_half_rows(tensor(f"blk.{i}.attn_k.weight"), kv_heads)`. The query rows keep `n_heads`. `_rotate_half_rows` reorders each head's rows, so it must be given the head count of the tensor it reorders: with `n_heads` on a `(kv_heads * head_dim, d_model)` key weight it would cut the rows into heads of the wrong width.
   - In `config`: `"num_key_value_heads": kv_heads,`. `transformers`' `repeat_kv` then expands the key/value heads the way `repeat_interleave` does here.
   - `docs/hub.md` §5: replace the bullet "`num_key_value_heads` equals `num_attention_heads`: `TransformerNN` uses full multi-head attention." (wrapped over two lines) with "`num_key_value_heads` is `n_kv_heads` for a grouped-query network (`NNTransformerParams(n_kv_heads=k)`) and `num_attention_heads` otherwise."

8. `src/nnx/peft/prefix.py`: add `"n_kv_heads": None` to `_DEFAULT_ATTENTION_OPTIONS` (one entry per line, as `ruff format` lays it out). `PrefixTuner` allocates `(n_prefix, n_heads, head_dim)` prefixes (L149–L180) and its patched forward views K and V with `n_heads` heads (L328–L330), so it would fail on a GQA net. Extend the `Raises:` parenthesis.

9. Tests.
   - `tests/test_transformer_options.py`, under `# ---------------- n_kv_heads (FEAT-171) ----------------`; add `("n_kv_heads", 2)` to `_PREFIX_REFUSED_OPTIONS` and a docstring bullet ``` - ``n_kv_heads`` (FEAT-171): grouped-query attention. ```
     - `test_n_kv_heads_is_omitted_from_state_at_its_default_and_round_trips`: no key by default; `_params(n_kv_heads=4).n_kv_heads is None` with no key; `_params(n_kv_heads=2)` emits `2`, has `kv_heads == 2`, and round-trips; `_params().kv_heads == 4`.
     - `test_n_kv_heads_must_be_a_positive_divisor_of_n_heads`, parametrized `(3, "requires n_kv_heads to divide n_heads")`, `(0, "n_kv_heads")`, `(2.0, "n_kv_heads")`, `(8, "divide")`: `ValueError` matching.
     - `test_the_builder_kv_heads_setter_is_last_call_wins`: `.kv_heads(2)` builds `n_kv_heads == 2`; `.kv_heads(2).kv_heads(None)` leaves no key.
     - `test_grouped_query_attention_equals_attention_with_repeated_key_value_heads`: GQA `MultiHeadCausalAttention(32, 4, 16, n_kv_heads=2)` has `w_qkv.weight.shape == (64, 32)`. Build an MHA module whose `w_qkv` is `cat([wq, repeat(wk), repeat(wv)])`, where `repeat(w) = w.view(2, 8, 32).repeat_interleave(2, dim=0).reshape(32, 32)`, and copy `w_o`. Both eval outputs on `torch.randn(2, 6, 32)` `assert_close(rtol=1e-5, atol=1e-6)`. This pins the head mapping.
     - `test_grouped_query_attention_caches_the_key_value_heads`: eval `TransformerNN(_params(n_kv_heads=2))`; prefill of 5 tokens gives cache tensors of shape `(1, 2, 5, 8)`; prefill plus 3 single-token steps equals the full forward (`rtol=1e-5, atol=1e-5`); a cache with 4 heads raises `ValueError` matching `past_kvs layer 0 head count must be 2, got 4`.
   - `tests/test_interop_gguf_writer.py`:
     - `_rebuilt_from_gguf` (L882–L913): replace `for j, part in enumerate(("q", "k", "v")): put(..., slice(j * d, (j + 1) * d))` with row slices from `kv = params.kv_heads * (d // params.n_heads)`: `{"q": slice(0, d), "k": slice(d, d + kv), "v": slice(d + kv, d + 2 * kv)}`, plus `assert params.n_heads is not None`.
     - `test_write_gguf_exports_grouped_query_attention(tmp_path)`: `TransformerNN(params=dataclasses.replace(_tiny_transformer().params, n_kv_heads=2))` written with `_tiny_tokenizer(tmp_path)` and `quantization="F32"`. The file's `nnx_transformer.attention.head_count` is 4 and `head_count_kv` is 2. The `blk.0.attn_k.weight` and `attn_v.weight` shapes are `(32, 16)` as `GGUFReader` reports them (GGUF lists the fastest axis first). `_rebuilt_from_gguf(path, net.params)(x)` equals `net(x)` exactly for `x = torch.randint(0, 64, (2, 8), generator=torch.Generator().manual_seed(0))`.
     - FEAT-175's `_llama_cpp_reference_logits`: read the key/value head count and expand K and V as llama.cpp does. After `n_rot = key("rope.dimension_count")` add `n_head_kv = key("attention.head_count_kv")  # query head h reads key/value head h // (n_head // n_head_kv)`; replace the `k = ...` and `v = ...` lines with:
       ```python
                   k = rope((x @ w[f"blk.{i}.attn_k.weight"].T).view(t_len, n_head_kv, -1))
                   v = (x @ w[f"blk.{i}.attn_v.weight"].T).view(t_len, n_head_kv, -1)
                   k, v = k.repeat_interleave(n_head // n_head_kv, dim=1), v.repeat_interleave(n_head // n_head_kv, dim=1)
       ```
     - `test_a_llama_gguf_computes_a_grouped_query_network(tmp_path)`: `params = dataclasses.replace(_tiny_transformer().params, n_kv_heads=2, rope_base=500.0)`, `net = _nontrivial(TransformerNN(params=params))`, `path = write_gguf(net, _tiny_tokenizer(tmp_path), tmp_path / "model.gguf", architecture="llama", quantization="F32")`. Assert `llama.attention.head_count == 4` and `llama.attention.head_count_kv == 2` (read with `gguf.GGUFReader(path).get_field(...).contents()`, as FEAT-175's `test_a_llama_gguf_computes_the_network_under_llama_cpps_llama_graph` does), and that `_llama_cpp_reference_logits(path, ids)` equals `net(ids)` within `atol=1e-4, rtol=1e-4` for `ids = _llama_tokens(2)`.
   - `tests/test_interop_hf_llama.py` (FEAT-174):
     - Give `_net` a keyword `n_kv_heads: Optional[int] = None` (`from typing import Optional`) and pass `n_kv_heads=n_kv_heads` to `NNTransformerParams(...)`.
     - Add:
       ```python
       _HF_REFUSED_OPTIONS = [("causal", False), ("qk_norm", True), ("attn_gate", "elementwise")]


       @pytest.mark.parametrize("n_kv_heads", [2, 1])
       def test_transformers_computes_a_grouped_query_networks_logits(tmp_path, n_kv_heads):
           transformers = pytest.importorskip("transformers")
           net = _net(n_kv_heads=n_kv_heads, rope_base=500.0)
           out = write_hf_llama(net, _tokenizer(tmp_path), tmp_path / "llama")
           config = json.loads((Path(out) / "config.json").read_text())
           assert config["num_attention_heads"] == 4
           assert config["num_key_value_heads"] == n_kv_heads
           hf = transformers.LlamaForCausalLM.from_pretrained(out).eval()
           assert hf.model.layers[0].self_attn.k_proj.weight.shape == (n_kv_heads * 8, 32)
           ids = torch.randint(0, 64, (2, 12), generator=torch.Generator().manual_seed(0))
           with torch.no_grad():
               torch.testing.assert_close(hf(ids).logits, net(ids), atol=1e-4, rtol=1e-4)


       @pytest.mark.parametrize(("option", "value"), _HF_REFUSED_OPTIONS)
       def test_write_hf_llama_refuses_an_option_llama_cannot_express(tmp_path, option, value):
           net = TransformerNN(params=dataclasses.replace(_net().params, **{option: value}))
           with pytest.raises(ValueError, match=f"write_hf_llama cannot express {option} in a Hugging Face Llama checkpoint"):
               write_hf_llama(net, _tokenizer(tmp_path), tmp_path / "out")
           assert not (tmp_path / "out").exists()
       ```
       Add `import dataclasses`, `import json` and `from pathlib import Path` to the imports if FEAT-174's module lacks them. The refusal test pins, with real options, the refusal FEAT-174's allow-list already gives FEAT-168 to FEAT-170's options.
   - `tests/test_builder_branching.py::_full_transformer`: add `n_kv_heads=1,` after `attn_gate="headwise",`. That config has `n_heads=2`.

10. Docs.
   - `docs/lm.md` §1 row: add `` `n_kv_heads` `` after `` `attn_gate` ``.
   - `docs/lm.md` §6 "Architecture options", new sub-bullet:
     ```
         - `n_kv_heads=k` (builder: `.kv_heads(k)`) turns on grouped-query
           attention: `k` key/value heads, each shared by `n_heads // k`
           consecutive query heads. `k` must divide `n_heads`; `k == n_heads`
           is the default multi-head attention. The KV cache holds `k` heads,
           so it is `n_heads / k` times smaller, and `w_qkv` has
           `d_model + 2 * k * head_dim` output rows. GGUF export writes
           `head_count_kv = k`, and the Hugging Face Llama export writes
           `num_key_value_heads = k`. `PrefixTuner` refuses it.
     ```
   - `docs/gguf.md` §3, after "The fused QKV projection is split into `attn_q`, `attn_k`, and `attn_v`" (L48–L49), add: "With grouped-query attention (`NNTransformerParams(n_kv_heads=k)`), `attn_k` and `attn_v` hold `k` heads and `head_count_kv` records `k`."
   - Regenerate `docs/api.md`: `uv run python -m scripts.docs.build_api_reference`.

11. `CHANGELOG.md`, `## [Unreleased]` → `### Added`:
    ```markdown
    - **Grouped-query attention for `TransformerNN`.** `NNTransformerParams(n_kv_heads=k)` (builder: `.kv_heads(k)`) projects `k` key/value heads, each shared by `n_heads // k` query heads, so the KV cache is `n_heads / k` times smaller. The field is left out of `state()` at its default, and `n_kv_heads=n_heads` is stored as the default, so existing run ids do not change. GGUF export writes the smaller K and V tensors and `head_count_kv`, `write_hf_llama` writes `num_key_value_heads`, and `PrefixTuner` refuses a GQA net.
    ```

**Worker setup.** Branch from `develop`. `uv sync --frozen --all-extras` installs torch and every extra the tests need.

## Acceptance criteria

- [ ] The new `n_kv_heads` and grouped-query tests pass and fail on `develop` before the change. Check: `uv run pytest tests/test_transformer_options.py -k "kv_heads or grouped"`
- [ ] The default run id is unchanged: FEAT-168's pinned test passes unmodified, and `n_kv_heads` is absent from a default `state()` and from `n_kv_heads=n_heads`. Check: `uv run pytest tests/test_transformer_options.py::test_a_default_transformer_run_keeps_its_pinned_id tests/test_transformer_options.py::test_n_kv_heads_is_omitted_from_state_at_its_default_and_round_trips`
- [ ] GQA equals MHA with repeated key/value heads, and the cache holds `n_kv_heads` heads with cached == full decoding. Check: `uv run pytest tests/test_transformer_options.py::test_grouped_query_attention_equals_attention_with_repeated_key_value_heads tests/test_transformer_options.py::test_grouped_query_attention_caches_the_key_value_heads`
- [ ] A GQA net exports to GGUF with `head_count_kv` and K/V shapes for its key/value heads, and a net rebuilt from the file computes the same logits. Check: `uv run pytest tests/test_interop_gguf_writer.py::test_write_gguf_exports_grouped_query_attention`
- [ ] A GQA net written with `architecture="llama"` records `llama.attention.head_count_kv == 2` and computes the network's logits under the llama.cpp reference graph (measured 4.8e-7 on the same tensors). Check: `uv run pytest tests/test_interop_gguf_writer.py::test_a_llama_gguf_computes_a_grouped_query_network`
- [ ] Every existing GGUF test passes with the updated `_rebuilt_from_gguf` and `_llama_cpp_reference_logits`. Check: `uv run pytest tests/test_interop_gguf_writer.py`
- [ ] `transformers.LlamaForCausalLM` loads a GQA export with `num_key_value_heads == n_kv_heads` and computes the network's logits within 1e-4 (measured 3.6e-7 for `n_kv_heads=2`, 4.2e-7 for 1), and `write_hf_llama` refuses `causal=False`, `qk_norm=True` and a gated net, writing nothing. Check: `uv run pytest tests/test_interop_hf_llama.py -k "grouped_query or refuses_an_option"`
- [ ] FEAT-174's existing export tests pass. Check: `uv run pytest tests/test_interop_hf_llama.py`
- [ ] `PrefixTuner` refuses a GQA net. Check: `uv run pytest tests/test_transformer_options.py::test_prefix_tuner_refuses_a_non_default_attention_option`
- [ ] The cache-contract and generation suites pass unchanged, including FEAT-165's padded-batch tests. Check: `uv run pytest tests/test_transformer_nn.py tests/test_transformer_layers.py tests/test_generative_nn_model.py tests/test_builder_branching.py tests/test_params_round_trip.py tests/test_peft_prefix.py`
- [ ] `uv run ruff check src/ tests/ examples/ scripts/` and `uv run ruff format --check src/ tests/ examples/ scripts/` pass. Check: `uv run ruff check src/ tests/ examples/ scripts/ && uv run ruff format --check src/ tests/ examples/ scripts/`
- [ ] `uv run pyright --warnings` passes. Check: `uv run pyright --warnings`
- [ ] `docs/api.md` is regenerated and the docs build is clean. Check: `uv run python -m scripts.docs.build_docs --check`
- [ ] `CHANGELOG.md` has the `### Added` bullet. Check: `grep -c "Grouped-query attention for .TransformerNN." CHANGELOG.md` prints 1.

## Evidence

| Location | What it shows |
|---|---|
| [transformer_layers.py L255-L259](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/net/transformer_layers.py#L255-L259) | `w_qkv` is `3 * d_model` wide. |
| [transformer_layers.py L281-L302](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/net/transformer_layers.py#L281-L302) | `chunk(3)`, `n_heads` views for K and V, cache concatenation. |
| [transformer_layers.py L313-L317](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/net/transformer_layers.py#L313-L317) | `new_kv` is taken after the output projection today. |
| [transformer_layers.py L116-L137](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/net/transformer_layers.py#L116-L137) | `apply_rotary` works on any head count. |
| [transformer_nn.py L141-L145](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/net/transformer_nn.py#L141-L145) | Cache validation expects `n_heads` heads. |
| [transformer_nn.py L168-L169](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/net/transformer_nn.py#L168-L169) | The head-count error message. |
| [tensor_name_map.py L251-L259](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/interop/gguf/tensor_name_map.py#L251-L259) | Equal three-way QKV split. |
| [writer.py L273-L274](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/interop/gguf/writer.py#L273-L274) | `head_count_kv` is written as `n_heads`. |
| [prefix.py L149-L180](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/peft/prefix.py#L149-L180), [L328-L330](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/peft/prefix.py#L328-L330) | `PrefixTuner` allocates `n_heads` prefix heads and views K/V with `n_heads`. |
| [nn_transformer_params.py L99-L109](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/params/nn_transformer_params.py#L99-L109) | Head divisibility and head-width checks the new check sits beside. |
| [test_interop_gguf_writer.py L882-L913](https://github.com/thekaveh/NNx/blob/747ac31/tests/test_interop_gguf_writer.py#L882-L913) | `_rebuilt_from_gguf` slices equal thirds. |
| [test_transformer_nn.py L401-L425](https://github.com/thekaveh/NNx/blob/747ac31/tests/test_transformer_nn.py#L401-L425) | Cache tensor-contract tests that must keep passing. |
| [pyproject.toml](https://github.com/thekaveh/NNx/blob/747ac31/pyproject.toml) | `torch>=2.4`. |
| [nnx_mapping_architecture_a.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_architecture_a.md) | P-TFM-OPTS: `n_kv_heads=None`, `heads % kv_heads == 0`. |
| [arch_a/01_gated_attention.py](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/arch_a/01_gated_attention.py) | The research core uses two key/value heads. |
| `transformers` 5.25.0 `models/llama/modeling_llama.py` L168–L177 | `repeat_kv` equals `repeat_interleave(dim=1)`. |
| FEAT-174 `src/nnx/interop/hf_llama.py` | `_MAPPED_PARAMS` allow-list, `_rotate_half_rows(weight, n_heads)`, `"num_key_value_heads": n_heads`; Scope Out leaves GQA to this ticket. |
| llama-cpp-python 0.3.38 sdist, vendored `ggml/src/ggml-cpu/ggml-cpu.c` L1216–L1256 | `i02 = i12 / r2`: llama.cpp's GQA head mapping equals `repeat_interleave`. |
| FEAT-175 `tests/test_interop_gguf_writer.py` | `_llama_cpp_reference_logits` views K and V with `head_count`; Scope Out leaves GQA to this ticket. |
| #525, #972 | GGUF refusal convention; metadata read from the network. |

## Scope

**In:** `NNTransformerParams.n_kv_heads` and `kv_heads`, the builder setter and validation; the GQA projection, cache and expansion in `MultiHeadCausalAttention`; cache validation in `forward_with_cache`; GGUF `head_count_kv` and K/V split under both architecture labels; `num_key_value_heads` and the per-key-head row permutation in `write_hf_llama`; the `PrefixTuner` refusal; tests, docs and CHANGELOG.

**Out:**
- SDPA's `enable_gqa` (torch 2.5+) as a faster path; FEAT-167 or a later ticket.
- GQA for `ViTNN`.
- Converting an MHA checkpoint to GQA by mean-pooling heads (the GQA paper's uptraining recipe).
- Prefix tuning of GQA nets.
- Mapping `causal`, `qk_norm` or `attn_gate` into the Hugging Face or llama GGUF formats: they stay refused.

## Dependencies

**Blocked by:** FEAT-170 (the option chain), FEAT-165, FEAT-174 and FEAT-175 (this ticket extends their exporter and test helper).
- Assumes FEAT-165 keeps, in `TransformerNN.forward_with_cache`, the `expected_heads` and `expected_head_dim` variables and the check `past_kvs layer {index} head count must be {expected_heads}, got {…}`.
- Assumes FEAT-165 keeps the per-layer cache as `(k, v)` tensors of shape `(batch, heads, cached_len, head_dim)` that `MultiHeadCausalAttention.forward` concatenates with the new keys and values.
- Assumes FEAT-174 provides, in `src/nnx/interop/hf_llama.py`, the `_MAPPED_PARAMS` allow-list, `_rotate_half_rows(weight, n_heads)`, the line `n_heads = params.n_heads`, the `k_proj` line `_rotate_half_rows(tensor(f"blk.{i}.attn_k.weight"), n_heads)`, `"num_key_value_heads": n_heads` in `config`, and the refusal message `write_hf_llama cannot express {keys} in a Hugging Face Llama checkpoint; …`, plus `_net` and `_tokenizer` in `tests/test_interop_hf_llama.py`, as its ticket gives them.
- Assumes FEAT-175 leaves `writer.add_head_count_kv(n_heads)` in `write_gguf` for both labels, and provides `_llama_cpp_reference_logits`, `_nontrivial` and `_llama_tokens` in `tests/test_interop_gguf_writer.py`, as its ticket gives them.

**Blocks:** FEAT-172.

**Related:** #525, #972; FEAT-167 (static KV cache: whichever lands second keeps the `repeat_interleave` directly after the cache update).
