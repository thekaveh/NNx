---
id: FEAT-167
title: "[FEAT-167] Preallocate the KV cache instead of growing it with torch.cat"
labels: ["enhancement", "area: inference", "priority: P3", "roadmap: 2026-12-03"]
sources: ["PERF §2 (generation)", "PB P-GEN static cache"]
depends_on: ["FEAT-165", "FEAT-166"]
related_issues: [264, 444]
status: READY
---

**Category:** Inference · **Priority:** P3 · **Size:** M · **Evidence:** read at `747ac31` (develop); measured in the roadmap study at `5235014`

## Summary

FEAT-167: every decoding step of `TransformerNN.forward_with_cache` allocates a new key and value tensor per layer with `torch.cat`, copying the whole cached prefix. This ticket adds `nnx.StaticKVCache(capacity)`: per-layer buffers allocated once, which `forward_with_cache(tokens, past_kvs=cache)` writes in place. `generate`, `generate_ids` and `sample` use one for a built-in `TransformerNN` whose attention is not replaced, sized to the prompt plus `max_new_tokens` (at most `max_seq_len`). Logits and tokens are bit-identical to the tuple cache (`torch.equal`). A benchmark script, `scripts/bench/generate_throughput.py`, measures both caches. The gain shows for batched decoding: 1.7x to 2.5x more tokens per second for 32 rows on CPU, none at batch 1.

## Context

**What happens today.** `MultiHeadCausalAttention.forward` grows the cache by concatenation (`src/nnx/nn/net/transformer_layers.py` L299–L302):

```python
        if use_cache and past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat([past_k, k], dim=-2)
            v = torch.cat([past_v, v], dim=-2)
```

At step `L` each layer allocates two `(B, H, L + 1, D)` tensors and copies `L` cached positions into them, so a decode of `n` tokens copies `O(n²)` positions per layer. `GenerativeNNModel._generate_with_cache` threads that tuple cache (L377, L400, L403).

**Why it matters.** The roadmap study's performance notes (reports/NNx research and ecosystem roadmap.md, [permalink](https://github.com/thekaveh/NNx/blob/173f95b/reports/NNx%20research%20and%20ecosystem%20roadmap.md)) profiled generation in [`performance_avenues.md`](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/performance_avenues.md#L143) L143: a 4-layer `d_model` 128 `TransformerNN`, vocabulary 256, `max_seq_len` 512, 200 new tokens, top-k 50: "`use_cache=True` **535 tok/s (1.87 ms/token)**; `use_cache=False` 223 tok/s", with "`torch.cat` cache growth 1,592 calls". Its ranking ([L220](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/performance_avenues.md#L220), rank 6, "Generation fast path") lists "preallocated static KV cache (index_copy_ at position)" first, and its sketch ([L279–L285](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/performance_avenues.md#L279-L285)) writes each step into `k_cache[layer]` at the step's position. [`nnx_mapping_posttraining_b.md`](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_posttraining_b.md#L1048-L1060) P-KV-QUANT proposes the same buffer as `DenseKVCache`, "(preallocated; replaces the per-step `torch.cat`)". FEAT-166 decodes many rows at once, which multiplies each copy by the number of rows.

**Measured on a prototype of this ticket** (CPU, one thread, the configuration above, 8-token prompt, 200 new tokens, on a shared 4-core machine with load average 13, so the numbers are noisy):

| Decode | Tuple cache | `StaticKVCache` | Ratio |
|---|---|---|---|
| `forward_with_cache`, 1 row, run 1 | 389 tok/s | 381 tok/s | 0.98x |
| `forward_with_cache`, 32 rows, run 1 | 2131 tok/s | 3547 tok/s | 1.66x |
| `forward_with_cache`, 32 rows, run 2 | 816 tok/s | 2045 tok/s | 2.51x |

At one row the per-step cost is dominated by per-operator overhead, not by the copy, so the preallocated cache does not change it on CPU. The study's own benchmark script (`bench_generate.py`) is not in the repository, so this ticket adds one.

**History.**
- No board issue covers the cache layout.
- #264 (FEAT-029, compilation) excluded "the KV-cache (key-value cache) generation path" from compilation. CUDA graphs and `torch.compile` of the decode step stay out of scope here.
- #444 (FIX-031) set the 256-token workload of `test_kv_cache_speedup_at_long_context` (`tests/test_generative_nn_model.py` L670), which must keep passing.

**Background for the worker.**
- KV cache: during decoding, each attention layer keeps the keys and values of every earlier position so a new token attends to them without recomputing them. NNx stores them as a list with one `(k, v)` tuple per layer, each `(batch, heads, cached_len, head_dim)`.
- Preallocated ("static") cache: allocate `(batch, heads, capacity, head_dim)` buffers once and write each new token's keys and values at positions `[length, length + t)`. Attention then reads the view `[:length + t]`. Hugging Face transformers ships the same idea as `StaticCache` (`generate(..., cache_implementation="static")`), where the fixed shapes also enable CUDA graphs.
- `require_count` (`src/nnx/_validation.py` L140): NNx's integer validator; with `minimum=1` it raises "`StaticKVCache requires capacity >= 1, got 0`" and, for a non-integer, "`StaticKVCache requires capacity to be an integer >= 1`".
- `PrefixTuner` (`src/nnx/peft/prefix.py`) replaces each block's attention `forward` on the instance (L214) and concatenates its own prefix keys. It keeps the tuple cache; the static path refuses such a net.
- `typing.overload`: lets pyright give `forward_with_cache` a precise return type per `past_kvs` type.
- The FEAT-145 mask selection in the attention (`is_causal` when queries equal keys, no mask for one decoded token, an explicit mask for a chunk over a cache) reads `kv_len = k.size(-2)`. The static path returns the views `[:length + t]`, so `kv_len` is the same as with the tuple cache and the selection is unchanged.

**Proposal.** Written on top of FEAT-165 (padded `forward_with_cache`) and FEAT-166 (`sample`). Line numbers are at `747ac31`; the anchors are the code as those tickets leave it.

1. `src/nnx/nn/net/transformer_layers.py`:
   - L20: `from typing import Optional, Union`. `require_count` is already imported (L26).
   - Add before `def multi_head_causal_attention(` (L172):

     ```python
     class StaticKVCache:
         """Key/value buffers preallocated for ``capacity`` positions in every layer.

         Pass one as ``past_kvs`` to :meth:`TransformerNN.forward_with_cache`.
         Each call writes the new tokens' keys and values in place, at positions
         ``[length, length + new tokens)``, and advances ``length``; the buffers
         are allocated on the first call (from the first keys' batch size, head
         count, head size, dtype and device) and never grow. ``reset()`` empties
         the cache and keeps the buffers. The tuple cache, by contrast, builds a
         new ``(k, v)`` with ``torch.cat`` in every layer at every step.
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
     ```

     `length` advances once per `forward_with_cache` call (step 2), after every layer has written, so all layers write at the same positions.
   - `MultiHeadCausalAttention.forward` (L262): type `past_kv` as `Union[tuple[torch.Tensor, torch.Tensor], _StaticKVLayer, None] = None`. In its docstring, replace "past_kv: ignored when ``use_cache=False`` (training path)." with "past_kv: ignored when ``use_cache=False`` (training path); otherwise the cached ``(k, v)`` tuple, ``None`` for no history, or a :class:`StaticKVCache` layer handle, whose buffers receive the new keys and values in place."
   - In the RoPE block as FEAT-165 leaves it (its `else:` branch, which replaced L292–L295), read the offset from the static cache first:

     ```python
             else:
                 offset = 0
                 if isinstance(past_kv, _StaticKVLayer):
                     offset = past_kv.cache.length
                 elif use_cache and past_kv is not None:
                     offset = past_kv[0].size(-2)
                 cos, sin = self.rope(seq_len=t, offset=offset)
     ```

   - Replace the concatenation L299–L302 with:

     ```python
             if isinstance(past_kv, _StaticKVLayer):
                 k, v = past_kv.write(k, v)
             elif use_cache and past_kv is not None:
                 past_k, past_v = past_kv
                 k = torch.cat([past_k, k], dim=-2)
                 v = torch.cat([past_v, v], dim=-2)
     ```

     If FEAT-171 (grouped-query attention) has landed, its `repeat_interleave` of `k` and `v` stays directly after this whole `if`/`elif` statement, so the static buffers hold the `n_kv_heads` key/value heads (the buffers take their head count from the keys).
   - `TransformerBlock.forward` (L352): type `past_kv` the same way.

2. `src/nnx/nn/net/transformer_nn.py`:
   - `from typing import Any, Optional, Union, overload`; import `MultiHeadCausalAttention`, `StaticKVCache` and `_StaticKVLayer` from `.transformer_layers` beside FEAT-165's `padded_causal_mask`.
   - Put two `@overload` stubs before `forward_with_cache` (L103): one with `past_kvs: StaticKVCache` returning `tuple[torch.Tensor, StaticKVCache]`, one with `past_kvs: Optional[list[LayerKV]] = None` returning `tuple[torch.Tensor, list[LayerKV]]`; both keep FEAT-165's keyword-only `attention_mask` and `position_ids`. The implementation takes `past_kvs: Union[list[LayerKV], StaticKVCache, None] = None` and returns `tuple[torch.Tensor, Union[list[LayerKV], StaticKVCache]]`.
   - Docstring: append to the `past_kvs` entry "A :class:`StaticKVCache` instead is written in place and returned as ``new_kvs``; it needs the stock attention (no PrefixTuner) and room for ``length + seq`` positions." and to the `Returns` entry "(or the :class:`StaticKVCache` passed in, with ``length`` advanced by ``seq``)".
   - Directly after FEAT-165's PrefixTuner refusal (right after `b, t = tokens.shape`, L136), add:

     ```python
             if isinstance(past_kvs, StaticKVCache):
                 return self._forward_with_static_cache(
                     tokens, past_kvs, attention_mask=attention_mask, position_ids=position_ids
                 )
     ```

   - Move FEAT-165's padding block (from `padding: dict[str, torch.Tensor] = {}` to `padding["position_ids"] = position_ids`) unchanged into a method, and call it where the block was: `padding = self._padding_arguments(tokens, total_len, attention_mask, position_ids)`.

     ```python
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
             # ... FEAT-165's block, unchanged ...
             return padding
     ```

   - Add the static path after `forward_with_cache`:

     ```python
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
             if cache.keys:
                 if len(cache.keys) != len(self.blocks):
                     raise ValueError(
                         f"the StaticKVCache holds {len(cache.keys)} layers but the model has {len(self.blocks)}"
                     )
                 held = cache.keys[0]
                 expected_dtype = (
                     torch.get_autocast_dtype(tokens.device.type)
                     if torch.is_autocast_enabled(tokens.device.type)
                     else self.tok_embed.weight.dtype
                 )
                 if held.size(0) != b:
                     raise ValueError(f"the StaticKVCache holds batch size {held.size(0)}, got {b}")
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
     ```

     The `expected_dtype` expression is the one the tuple path uses (L146–L150). Every check runs before the first write, so a refused call leaves the cache unchanged.
   - Add at module level, after the `TransformerNN` class:

     ```python
     def _uses_stock_attention(net: TransformerNN) -> bool:
         """True when every block runs ``MultiHeadCausalAttention.forward`` itself:
         no PrefixTuner forward bound on the instance, no subclass override."""
         return all(
             isinstance(block.attn, MultiHeadCausalAttention)
             and "forward" not in vars(block.attn)
             and type(block.attn).forward is MultiHeadCausalAttention.forward
             for block in net.blocks
         )
     ```

3. `src/nnx/nn/generative_nn_model.py`:
   - Imports: `from .net.transformer_layers import StaticKVCache` and `from .net.transformer_nn import TransformerNN, _uses_stock_attention`.
   - Add the helper beside `_context_window` (FEAT-163):

     ```python
         def _static_kv_cache(self, capacity: int) -> Optional[StaticKVCache]:
             """A :class:`StaticKVCache` of ``capacity`` positions when the net is
             a TransformerNN with its own ``forward_with_cache`` and attention
             forward; ``None`` (the tuple cache) for any other net."""
             if (
                 isinstance(self.net, TransformerNN)
                 and type(self.net).forward_with_cache is TransformerNN.forward_with_cache
                 and _uses_stock_attention(self.net)
             ):
                 return StaticKVCache(capacity)
             return None
     ```

   - `_generate_with_cache` (L338): replace the prefill call (L377) with

     ```python
             static = self._static_kv_cache(min(max_seq_len, len(context_ids) + max_new_tokens))
             logits, past_kvs = cached_net.forward_with_cache(ctx, past_kvs=static)
     ```

     and in the window-full rebuild (L400) empty the buffers before refilling them:

     ```python
                     if static is not None:
                         static.reset()
                     logits, past_kvs = cached_net.forward_with_cache(ctx, past_kvs=static)
     ```

     The capacity is enough: without a slide the decode holds at most `len(context_ids) + max_new_tokens - 1` positions; with one it holds at most `max_seq_len`, and the rebuild feeds `max_seq_len` tokens into an empty cache.
   - FEAT-166's `sample`: replace `forward_with_cache(prompt_ids, past_kvs=None, **padding)` with

     ```python
                     static = self._static_kv_cache(longest + max_new_tokens)
                     logits, cache = forward_with_cache(prompt_ids, past_kvs=static, **padding)
     ```

4. Exports. `src/nnx/__init__.py`: `from .nn.net.transformer_layers import StaticKVCache` before the `TransformerNN` import (L156), and `"StaticKVCache"` after `"TransformerNN"` in `__all__` (L417). `tests/test_public_api_exports.py::test_core_public_exports_are_available_from_top_level`: add `"StaticKVCache"`. `scripts/docs/api_reference_catalog.txt`: add `@api nnx.nn.net.transformer_layers.StaticKVCache` and a blank line after `@api nnx.nn.net.transformer_nn.TransformerNN` (L773). Regenerate with `uv run python -m scripts.docs.build_api_reference`.

5. New `scripts/bench/generate_throughput.py` (FEAT-149 adds `train_step_overhead.py` to the same directory; whichever lands second keeps the other's file). If FEAT-149 has not landed, also create `scripts/bench/__init__.py` with the single line `"""Benchmarks of NNx's training and generation overhead."""` and add `"scripts/bench",` to `pyrightconfig.json` `include` after `"scripts/docs",` (L4), so `uv run pyright --warnings` checks the script; if FEAT-149 has landed, both already exist.

   ```python
   """Generation throughput benchmark (FEAT-167).

   The roadmap study's generation setup: a 4-layer, d_model 128 TransformerNN
   with a 256-token vocabulary and max_seq_len 512 decodes 200 new tokens with
   top-k 50 after an 8-token prompt. Prints tokens per second, the best of
   ``--repeats`` runs, for:

   * ``GenerativeNNModel.generate_ids`` with ``use_cache=True`` and ``False``;
   * a bare ``TransformerNN.forward_with_cache`` greedy decode loop over
     ``--rows`` copies of the prompt, with the tuple cache and with a
     :class:`nnx.StaticKVCache`.

   Run: ``uv run python -m scripts.bench.generate_throughput``. CPU, one thread
   unless ``--threads`` says otherwise.
   """

   from __future__ import annotations

   import argparse
   import time
   from collections.abc import Callable

   import torch

   from nnx import GenerativeNNModel, Losses, Nets, NNModelParams, NNTransformerParams, StaticKVCache, TransformerNN


   def _best_seconds(run: Callable[[], object], repeats: int) -> float:
       run()  # warm-up, not timed
       times = []
       for _ in range(repeats):
           start = time.perf_counter()
           run()
           times.append(time.perf_counter() - start)
       return min(times)


   def main(argv: list[str] | None = None) -> None:
       parser = argparse.ArgumentParser(description="Generation throughput benchmark.")
       parser.add_argument("--new-tokens", type=int, default=200)
       parser.add_argument("--repeats", type=int, default=3)
       parser.add_argument("--threads", type=int, default=1)
       parser.add_argument("--rows", type=int, default=1)
       args = parser.parse_args(argv)
       torch.set_num_threads(args.threads)
       torch.manual_seed(0)
       net_params = NNTransformerParams(
           input_dim=256,
           output_dim=256,
           vocab_size=256,
           dropout_prob=0.0,
           n_layers=4,
           n_heads=4,
           d_model=128,
           ffn_mult=4,
           max_seq_len=512,
       )
       model = GenerativeNNModel(
           net_params=net_params, params=NNModelParams(net=Nets.TRANSFORMER, loss=Losses.CROSS_ENTROPY)
       )
       net = model.net
       assert isinstance(net, TransformerNN)
       net.eval()
       prompt = [5, 17, 42, 99, 3, 250, 128, 64]
       n = args.new_tokens

       def generate(use_cache: bool) -> Callable[[], object]:
           return lambda: model.generate_ids(prompt, max_new_tokens=n, top_k=50, seed=0, use_cache=use_cache)

       def decode(static: bool) -> Callable[[], object]:
           def run() -> None:
               with torch.no_grad():
                   past = StaticKVCache(len(prompt) + n) if static else None
                   logits, past = net.forward_with_cache(torch.tensor([prompt] * args.rows), past_kvs=past)
                   for _ in range(n - 1):
                       token = logits[:, -1].argmax(-1, keepdim=True)
                       logits, past = net.forward_with_cache(token, past_kvs=past)

           return run

       rows = [
           ("generate_ids, use_cache=True", 1, generate(True)),
           ("generate_ids, use_cache=False", 1, generate(False)),
           (f"forward_with_cache x{args.rows}, tuple cache", args.rows, decode(False)),
           (f"forward_with_cache x{args.rows}, StaticKVCache", args.rows, decode(True)),
       ]
       print(f"torch {torch.__version__}, {args.threads} thread(s), {n} new tokens, best of {args.repeats}")
       for name, batch, run in rows:
           seconds = _best_seconds(run, args.repeats)
           print(f"{name:40s} {batch * n / seconds:8.0f} tok/s  ({1000 * seconds / n:.2f} ms/step)")


   if __name__ == "__main__":
       main()
   ```

6. Docs.
   - `docs/lm.md` §1 table: after the `nnx.TransformerNN` row add "| `nnx.StaticKVCache` | Preallocated KV cache: `StaticKVCache(capacity)` passed as `past_kvs` to `TransformerNN.forward_with_cache` is written in place; `.length`, `.reset()`. `generate`, `generate_ids` and `sample` use one for a built-in `TransformerNN`. |"
   - `docs/lm.md` §6: after FEAT-165's "Left-padded batches" bullet, add:

     ```markdown
     - **Preallocated cache** — for a built-in `TransformerNN` whose attention
       is not replaced (no `PrefixTuner`), `generate`, `generate_ids` and
       `sample` decode into an `nnx.StaticKVCache`: per-layer key/value buffers
       sized to the prompt plus `max_new_tokens` (at most `max_seq_len`) and
       written in place, instead of a tuple cache grown with `torch.cat` at
       every step. The tokens are identical. Call
       `net.forward_with_cache(tokens, past_kvs=nnx.StaticKVCache(capacity))`
       to use one directly. On CPU it speeds up batched decoding, not batch 1;
       `uv run python -m scripts.bench.generate_throughput --rows 32` measures
       both caches.
     ```

7. `CHANGELOG.md`, `[Unreleased]` → `### Added`:

   ```markdown
   - **`StaticKVCache`, a preallocated KV cache.** `TransformerNN.forward_with_cache(tokens, past_kvs=nnx.StaticKVCache(capacity))` writes each step's keys and values into buffers allocated once, instead of concatenating a new tuple per layer per step. `generate`, `generate_ids` and `sample` use it for a built-in `TransformerNN` (not with `PrefixTuner`); outputs are identical. `scripts/bench/generate_throughput.py` measures generation throughput.
   ```

8. Add `tests/test_static_kv_cache.py` with the tests below. Fixture: `VOCAB = 50`; `_params(window=32)` is `NNTransformerParams(input_dim=50, output_dim=50, vocab_size=50, dropout_prob=0.0, n_layers=2, n_heads=2, d_model=16, ffn_mult=2, max_seq_len=window)`; `_net(window)` builds `TransformerNN(_params(window)).eval()` after `torch.manual_seed(0)`; `_decode(net, prompt, steps, past)` prefills `prompt` in chunks of 3 tokens, then feeds `steps` one token at a time, and returns every logits tensor and the final cache.

**Worker setup.** Branch from `develop` after FEAT-165 and FEAT-166 have merged. `uv sync --frozen --all-extras` installs torch and every extra the tests need. Run the benchmark with one thread on an idle machine.

## Acceptance criteria

- [ ] `tests/test_static_kv_cache.py::test_a_static_cache_gives_the_tuple_cache_outputs`: for a `(3, 8)` prompt prefilled in chunks of 3 and 12 single-token steps, every logits tensor with `StaticKVCache(20)` is `torch.equal` to the tuple cache's; afterwards `cache.length == 20`, `len(cache.keys) == 2` and `cache.keys[0].shape == (3, 2, 20, 8)`. Check: `uv run pytest tests/test_static_kv_cache.py::test_a_static_cache_gives_the_tuple_cache_outputs`
- [ ] `test_a_static_cache_gives_the_tuple_cache_outputs_on_padded_rows`: the left-padded batch `[[0, 0, 5, 9, 2], [7, 1, 3, 3, 8]]` with `attention_mask=tokens.ne(0)` gives `torch.equal` logits with `StaticKVCache(9)` and with the tuple cache, for the prefill and 4 steps that each grow the mask by one True column. Check: `uv run pytest tests/test_static_kv_cache.py::test_a_static_cache_gives_the_tuple_cache_outputs_on_padded_rows`
- [ ] `test_the_buffers_are_written_in_place_and_reset_keeps_them`: each call returns the same cache object; `cache.keys[0].data_ptr()` does not change over 4 steps or after `reset()`; after `reset()` a fresh prefill equals a cache-free `forward_with_cache`. Check: `uv run pytest tests/test_static_kv_cache.py::test_the_buffers_are_written_in_place_and_reset_keeps_them`
- [ ] `test_generate_ids_and_sample_emit_the_tuple_cache_tokens`, parametrized over `{"temperature": 0.0}`, `{"top_k": 8, "seed": 3}` and `{"top_p": 0.9, "seed": 5}`: with `max_seq_len=16` and 40 new tokens (so the window slides and the cache is rebuilt), `generate_ids` returns the same ids with the static cache and with `GenerativeNNModel._static_kv_cache` monkeypatched to return `None`; `sample([[3, 1, 4], [1, 5, 9, 2, 6]], num_generations=2, max_new_tokens=10)` returns `torch.equal` `completion_ids` and `logprobs` both ways. Check: `uv run pytest tests/test_static_kv_cache.py::test_generate_ids_and_sample_emit_the_tuple_cache_tokens`
- [ ] `test_generate_allocates_the_prompt_plus_new_tokens`: a spy on `_static_kv_cache` records capacities `[8, 32, 9]` for `generate_ids([1, 2, 3], max_new_tokens=5)`, `generate_ids([1, 2, 3], max_new_tokens=50)` (window 32) and `sample([[1, 2], [3, 4, 5]], max_new_tokens=6)`. Check: `uv run pytest tests/test_static_kv_cache.py::test_generate_allocates_the_prompt_plus_new_tokens`
- [ ] `test_a_prefix_tuned_net_keeps_the_tuple_cache`: after `PrefixTuner(model.net, n_prefix=2)`, `model._static_kv_cache(8)` is `None`, `generate_ids` returns 4 tokens, and `net.forward_with_cache(..., past_kvs=StaticKVCache(4))` raises `ValueError` matching "a StaticKVCache needs TransformerNN's own attention forward". Check: `uv run pytest tests/test_static_kv_cache.py::test_a_prefix_tuned_net_keeps_the_tuple_cache`
- [ ] `test_static_cache_refusals`, all `ValueError`: `StaticKVCache(1.5)` → "StaticKVCache requires capacity to be an integer >= 1"; `StaticKVCache(0)` → "StaticKVCache requires capacity >= 1, got 0"; 3 cached plus 2 new in a capacity-4 cache → "= 5 exceeds the StaticKVCache capacity of 4"; a batch of 2 into a batch-1 cache → "the StaticKVCache holds batch size 1, got 2"; 9 tokens into a `max_seq_len=8` net → "= 9 exceeds max_seq_len=8"; the cache's `length` is still 3 after the refusals; a 3-layer net given the 2-layer cache → "the StaticKVCache holds 2 layers but the model has 3". Check: `uv run pytest tests/test_static_kv_cache.py::test_static_cache_refusals`
- [ ] Written first: the new tests fail on `develop` plus FEAT-165 and FEAT-166 (`ImportError: cannot import name 'StaticKVCache'`). Check: `uv run pytest tests/test_static_kv_cache.py -q` on that base with only the test added reports a collection error
- [ ] The cache, generation and padding suites pass unchanged, including `test_kv_cache_speedup_at_long_context`. Check: `uv run pytest tests/test_transformer_nn.py tests/test_transformer_layers.py tests/test_transformer_padded_cache.py tests/test_generative_nn_model.py tests/test_generate_ids.py tests/test_sample.py tests/test_peft_prefix.py tests/test_peft_prompt.py`
- [ ] The benchmark runs. Check: `uv run python -m scripts.bench.generate_throughput --new-tokens 20 --repeats 1 --rows 4` exits 0 and prints four `tok/s` lines
- [ ] The pull request description gives the output of `uv run python -m scripts.bench.generate_throughput` and of the same command with `--rows 32`, with the machine and torch version. Check: read the pull request description
- [ ] `tests/test_public_api_exports.py` lists `StaticKVCache` and passes, and `tests/test_imports.py` passes. Check: `uv run pytest tests/test_public_api_exports.py tests/test_imports.py`
- [ ] `docs/lm.md` has the table row and the "Preallocated cache" bullet, and `docs/api.md` is regenerated; the docs build passes. Check: `uv run python -m scripts.docs.build_docs --check`
- [ ] `uv run ruff check src/ tests/ examples/ scripts/` and `uv run ruff format --check src/ tests/ examples/ scripts/` pass. Check: `uv run ruff check src/ tests/ examples/ scripts/ && uv run ruff format --check src/ tests/ examples/ scripts/`
- [ ] `uv run pyright --warnings` passes. Check: `uv run pyright --warnings`
- [ ] The CHANGELOG bullet of step 7 is under `[Unreleased]` → `### Added`. Check: `grep -c "StaticKVCache., a preallocated KV cache" CHANGELOG.md` prints 1.

## Evidence

| Location | What it shows |
|---|---|
| [transformer_layers.py L262-L317](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/net/transformer_layers.py#L262-L317) | `MultiHeadCausalAttention.forward`: RoPE offset from the tuple cache (L292–L295) and `torch.cat` growth (L299–L302). |
| [transformer_layers.py L352-L361](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/net/transformer_layers.py#L352-L361) | `TransformerBlock.forward` passes `past_kv` through. |
| [transformer_nn.py L103-L200](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/net/transformer_nn.py#L103-L200) | `forward_with_cache`: tuple validation, including the autocast dtype rule the static path reuses (L146–L150). |
| [generative_nn_model.py L338-L415](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/generative_nn_model.py#L338-L415) | `_generate_with_cache`: prefill (L377), window rebuild (L400), step (L403). |
| [prefix.py L214](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/peft/prefix.py#L214) | `PrefixTuner` binds its own attention forward on the instance. |
| [test_generative_nn_model.py L670-L730](https://github.com/thekaveh/NNx/blob/747ac31/tests/test_generative_nn_model.py#L670-L730) | The cache speed-up test that must keep passing. |
| [api_reference_catalog.txt L773](https://github.com/thekaveh/NNx/blob/747ac31/scripts/docs/api_reference_catalog.txt#L773) | Catalog entry after which `StaticKVCache` goes. |
| [performance_avenues.md L143](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/performance_avenues.md#L143) | 535 vs 223 tok/s; 1,592 `torch.cat` calls for 200 tokens. |
| [performance_avenues.md L220](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/performance_avenues.md#L220) | Rank 6, generation fast path: preallocated static KV cache first. |
| [performance_avenues.md L279-L285](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/performance_avenues.md#L279-L285) | The static cache sketch. |
| [nnx_mapping_posttraining_b.md L1048-L1060](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_posttraining_b.md#L1048-L1060) | P-KV-QUANT: `KVCache` protocol and a preallocated `DenseKVCache`. |
| [Roadmap report](https://github.com/thekaveh/NNx/blob/173f95b/reports/NNx%20research%20and%20ecosystem%20roadmap.md) | The study's ranked performance avenues. |
| #264, #444 | History above. |

## Scope

**In:** `StaticKVCache` and its use in `MultiHeadCausalAttention`, `TransformerBlock` and `TransformerNN.forward_with_cache`; `_static_kv_cache` in `generate`, `generate_ids` and `sample`; the benchmark script; exports, docs, catalog and CHANGELOG.

**Out:**
- CUDA graphs and `torch.compile(mode="reduce-overhead")` of the decode step (the PERF sketch's last lines): no ticket; #264 kept the generation path out of compilation.
- A device-tensor write position (`index_copy_` at a 0-d tensor, as the PERF sketch has), which only matters for CUDA graphs: no ticket.
- The `KVCache` protocol with `truncate` and `nbytes`, and quantized caches (KIVI) from the post-training notes: no ticket.
- A static cache for `PrefixTuner` nets, registered nets and `TransformerNN` subclasses that override `forward_with_cache` or the attention forward: they keep the tuple cache.
- Removing the mask rebuild per layer per step: FEAT-145.
- A speed gate in CI: no ticket; the numbers above vary too much on shared CPUs.

## Dependencies

**Blocked by:** FEAT-165 (the padded `forward_with_cache` and attention that this ticket edits), FEAT-166 (`sample`, whose prefill this ticket changes; both tickets edit the same decode code).

**Blocks:** none.

- Assumes FEAT-145 provides the mask selection that reads `kv_len = k.size(-2)` after the cache update; the static path keeps that value.

**Related:** #264, #444; FEAT-171 (grouped-query attention; whichever lands second keeps its `repeat_interleave` after this ticket's cache update, and the buffers take the key/value head count from the keys); FEAT-149 (shares `scripts/bench/`).
