---
id: FEAT-163
title: "[FEAT-163] Let GenerativeNNModel host any registered net that implements forward_with_cache, and return token ids"
labels: ["enhancement", "area: inference", "priority: P2", "roadmap: 2026-12-03"]
sources: ["AA P-GEN", "PA Q12 P-GEN", "AA code/arch_a/01_gated_attention.out"]
depends_on: []
related_issues: [1000, 216, 84, 559, 964]
status: READY
---

**Category:** Inference · **Priority:** P2 · **Size:** M · **Evidence:** read at `747ac31` (develop); re-checked at `a237f15`; measured in the roadmap study at `5235014`

## Summary

FEAT-163: `GenerativeNNModel` refuses every net that is not a built-in `Nets.TRANSFORMER`, although its decoding loop only calls `forward_with_cache` and reads a context window. This ticket accepts a registered net (`NNModelParams(net=ModelSpec(...))`) whose built module has `forward_with_cache(tokens, past_kvs=None)` and an integer `max_seq_len`, and refuses one without them at construction with an exact message. It also adds `GenerativeNNModel.generate_ids(prompt_ids, ...) -> list[int]`, which runs `generate`'s loop on token ids without a tokenizer and returns the generated ids.

## Context

**What happens today.** The constructor refuses any non-built-in net (`src/nnx/nn/generative_nn_model.py` L47–L59):

```python
    def __init__(
        self,
        net_params: NNParams,
        params: NNModelParams,
        tokenizer: Optional[NNTokenizerParams] = None,
    ):
        if params is not None and not params.builtin:
            # generate() relies on the built-in transformer's cache and
            # max_seq_len; registered and runtime modules (FEAT-006) are
            # NNModel-only.
            raise TypeError(f"GenerativeNNModel builds a built-in Nets.TRANSFORMER, got {params.net}")
        super().__init__(net_params=net_params, params=params)
        self.tokenizer = tokenizer
```

Yet the decoding loop duck-types the net. It reads the window from `net_params`, then from the net (L210–L216):

```python
        max_seq_len = getattr(self.net_params, "max_seq_len", None)
        if max_seq_len is None:
            raise ValueError("net_params must expose `max_seq_len` (got a non-Transformer net?)")
        # Wrappers that consume window slots (PromptTuner's soft prompt)
        # advertise a smaller effective window — without this, the
        # sliding window overflows the wrapped model mid-generation.
        max_seq_len = getattr(self.net, "effective_max_seq_len", max_seq_len)
```

and it only needs `forward_with_cache` (L253–L257):

```python
        # The KV-cache path needs ``forward_with_cache`` on the net.
        # Plain LSTM/MLP nets (or older Transformer forks) don't have
        # it — fall back transparently rather than crashing.
        if use_cache and not hasattr(self.net, "forward_with_cache"):
            use_cache = False
```

The cached loop is the only place that looks inside the cache. It reads the cached length from the first layer's key tensor (L391–L392):

```python
        for _ in range(max_new_tokens - 1):
            cached_len = past_kvs[0][0].size(-2) if past_kvs and past_kvs[0] is not None else 0
```

`generate` takes and returns text only: it needs a tokenizer, encodes the prompt, and decodes the result (L199–L204 and L295).

**Why it matters.** The roadmap study (reports/NNx research and ecosystem roadmap.md, [permalink](https://github.com/thekaveh/NNx/blob/173f95b/reports/NNx%20research%20and%20ecosystem%20roadmap.md)) built three new attention variants as registered nets with a `forward_with_cache(tokens, past_kvs=None)` method ([`code/arch_a/01_gated_attention.py`](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/arch_a/01_gated_attention.py), `07_mhc.py`, `08_attnres.py`). None of them could use NNx's generation. The [output](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/arch_a/01_gated_attention.out) records: "refused GenerativeNNModel over a registered ModelSpec: TypeError: GenerativeNNModel builds a built-in Nets.TRANSFORMER, got arch.gated_attn_lm@v1". Each script wrote its own decoding loop instead. The post-training notes ([`nnx_mapping_posttraining_a.md`](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_posttraining_a.md), P-GEN) also need decoding on token ids: RL rollouts and rewards work on ids, and a text round trip through a tokenizer can change them. FEAT-166 builds the batched sampler on top of `generate_ids` and its parity tests compare against it.

**History.**
- #216 (FEAT-006) added registered and runtime modules to `NNModel`. The `GenerativeNNModel` refusal was added with it ("registered and runtime modules (FEAT-006) are NNModel-only", the comment above). This ticket lifts that refusal for registered nets only. A runtime module stays refused: `GenerativeNNModel` has no `module=` parameter, so `from_checkpoint` cannot rebuild one.
- #84 added `on_token`. `generate_ids` takes it too and calls it at the same point.
- #559 (FIX-091) made `stop=` read a one-shot iterable once. `stop_token_ids=` follows the same rule.
- #964 (FEAT-115) moved the generation counts to `require_count`. `generate_ids` validates its counts and token ids the same way.
- #1000 (DEC-024, open) decides whether `LogitsChain` is deprecated in favour of `OrderedLogitsPipeline`. `generate_ids` accepts `logits_chain=` and `logits_pipeline=` exactly as `generate` does and shares the same check, so either option applies to both methods without further change.

**Background for the worker.**
- `GenerativeNNModel`: the `NNModel` subclass for decoder-only language models (`src/nnx/nn/generative_nn_model.py`). It adds `generate(prompt: str, ...) -> str`.
- `NNModelParams.net`: either a built-in `Nets` member (built from `net_params`), a `ModelSpec` (a registered factory, built from its config), or a `RuntimeModule` descriptor (a module instance the caller passed with `NNModel(module=...)`). `params.builtin` is True only for a `Nets` member.
- `ModelSpec(id, version=1, config=None, *, seed=0)` and `register_model_factory(id, version, factory)` (`src/nnx/models.py`): a registered factory builds the net from a JSON config, so `NNModel.from_checkpoint` can rebuild it. For a `ModelSpec` net, `net_params` is `None` and `from_checkpoint` calls `cls(params=model_params, **model_kwargs)` (`src/nnx/nn/nn_model.py` L4675–L4676). That is why `net_params` needs a default of `None`.
- `forward_with_cache(tokens, past_kvs=None) -> (logits, cache)`: the KV-cache seam of `TransformerNN` (`src/nnx/nn/net/transformer_nn.py` L103). `tokens` is `(batch, seq)`, `logits` is `(batch, seq, vocab)`. The first call passes `past_kvs=None`; each later call passes back the cache the previous call returned. The loop never looks inside the cache after this ticket.
- KV cache: keys and values of the tokens already processed, kept so each new token runs attention against them instead of recomputing the whole prefix.
- Context window (`max_seq_len`): the most tokens the net attends to. When the generated text outgrows it, the loop slides the window: it keeps the last `max_seq_len` tokens and rebuilds the cache from them. `effective_max_seq_len` is a smaller window advertised by a wrapper (`PromptTuner`, whose soft prompt takes window slots).
- `require_count(value, field, *, owner, minimum, maximum)` (`src/nnx/_validation.py` L140): NNx's integer validator. Messages: "`{owner} requires {field} to be an integer >= 0, got 2.0 of type float`" for a non-integer and "`{owner} requires {field} >= 0, got -2`" for an out-of-range value.
- `on_token`: a callback `generate` calls with each new token id (#84).

**Proposal.**

1. `src/nnx/nn/net/transformer_nn.py`: add a read-only property after `__setstate__` (after L84), so a registered `TransformerNN` exposes its window the way the protocol below reads it:

   ```python
       @property
       def max_seq_len(self) -> int:
           """The context window: the most tokens ``forward`` and the KV cache hold."""
           return self._max_seq_len
   ```

2. `src/nnx/nn/generative_nn_model.py`, imports: `import inspect`; `from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence`; `from typing import Any, Optional, Union, cast`; `from ..models import ModelSpec`.

3. Replace the constructor (L47–L59) with:

   ```python
       def __init__(
           self,
           net_params: Optional[NNParams] = None,
           params: Optional[NNModelParams] = None,
           tokenizer: Optional[NNTokenizerParams] = None,
       ):
           if params is not None and not params.builtin and not isinstance(params.net, ModelSpec):
               # A runtime module (NNModel(module=...)) cannot be rebuilt from a
               # descriptor, and this constructor takes no module=.
               raise TypeError(
                   f"GenerativeNNModel hosts a built-in Nets.TRANSFORMER or a registered ModelSpec net, got {params.net}"
               )
           super().__init__(net_params=net_params, params=params)
           if not self.params.builtin:
               _require_generative_net(self.net, owner=f"GenerativeNNModel({self.params.net})")
           self.tokenizer = tokenizer
   ```

   Update the class docstring sentence that says the model wraps a built-in transformer to say it hosts a built-in `Nets.TRANSFORMER` or a registered net meeting the protocol of step 7.

4. Split `generate` (L89–L295) into a front end and a shared loop, without changing what `generate` computes:
   - Keep `generate`'s signature, docstring and validation (L175–L204) as they are, except replace the three `logits_chain` / `logits_pipeline` refusals (L191–L198) with a call `_check_decoding_config(logits_chain, logits_pipeline)` (step 7).
   - After the prompt is encoded (L204), build the stop test and call the shared loop:

     ```python
             should_stop: Optional[Callable[[list[int]], bool]] = None
             if stops:
                 tokenizer = self.tokenizer
                 n_prompt = len(prompt_ids)

                 def stop_string_seen(generated: list[int]) -> bool:
                     # Continuation-scoped: a stop string already in the prompt must
                     # not halt generation after one token. Only decodes when stops
                     # are configured, keeping the hot loop cheap otherwise.
                     continuation = tokenizer.decode(generated[n_prompt:])
                     return any(s in continuation for s in stops)

                 should_stop = stop_string_seen

             generated = self._decode(
                 list(prompt_ids),
                 max_new_tokens=max_new_tokens,
                 temperature=temperature,
                 top_k=top_k,
                 top_p=top_p,
                 repetition_penalty=repetition_penalty,
                 seed=seed,
                 use_cache=use_cache,
                 logits_chain=logits_chain,
                 logits_pipeline=logits_pipeline,
                 on_token=on_token,
                 should_stop=should_stop,
             )
             return self.tokenizer.decode(generated)
     ```

   - Add the private method `_decode(self, prompt_ids: list[int], *, max_new_tokens: int, temperature: float, top_k: Optional[int], top_p: Optional[float], repetition_penalty: float, seed: Optional[int], use_cache: bool, logits_chain: Optional[LogitsChain], logits_pipeline: Optional[OrderedLogitsPipeline], on_token: Optional[Callable[[int], None]], should_stop: Optional[Callable[[list[int]], bool]]) -> list[int]` with the docstring first line "The decoding loop shared by :meth:`generate` and :meth:`generate_ids`: returns ``prompt_ids`` followed by the generated ids." Its body is `max_seq_len = self._context_window()` followed by L218–L293 moved verbatim (processor chain, generator, `use_cache` fallback, mode snapshot, `try/finally`), with two changes: the two loop calls become one call `loop = self._generate_with_cache if use_cache else self._generate_no_cache` with the keyword arguments `generated, max_new_tokens, max_seq_len, processors, gen, should_stop, on_token`; and it ends `return generated`.
   - Add `_context_window(self) -> int`:

     ```python
         def _context_window(self) -> int:
             """The most tokens the net attends to: ``net_params.max_seq_len`` for a
             built-in net, the net's ``max_seq_len`` for a registered one, and the
             net's ``effective_max_seq_len`` instead when it has one (PromptTuner's
             soft prompt takes window slots)."""
             if self.params.builtin:
                 window = getattr(self.net_params, "max_seq_len", None)
                 if window is None:
                     raise ValueError("net_params must expose `max_seq_len` (got a non-Transformer net?)")
             else:
                 window = getattr(self.net, "max_seq_len", None)
                 if window is None:
                     raise ValueError(
                         f"GenerativeNNModel needs the net's context window: {type(self.net).__name__} has no max_seq_len"
                     )
             return getattr(self.net, "effective_max_seq_len", window)
     ```

5. Change both loop helpers, `_generate_no_cache` (L299–L336) and `_generate_with_cache` (L338–L415):
   - Replace the parameters `n_prompt: int` and `stop: tuple[str, ...]` with `should_stop: Optional[Callable[[list[int]], bool]]`.
   - Delete `assert self.tokenizer is not None` in both.
   - Replace each of the three stop-string blocks (L329–L336, L384–L388, L411–L415) with `if should_stop is not None and should_stop(generated):` followed by `break` (in the loops) or `return` (after the prefill sample in `_generate_with_cache`).
   - In `_generate_with_cache`, make the cache opaque: delete L392 (`cached_len = past_kvs[0][0].size(-2) ...`); set `cached_len = ctx.size(1)` right after the prefill call (after L377) and after the rebuild call in the window-full branch (after L400); add `cached_len += 1` after the incremental call (after L403). Add this paragraph to the end of its docstring: "The cache is opaque: the loop only passes back what ``forward_with_cache`` returned, and counts the cached tokens itself."

6. Add the public method `generate_ids` after `generate`:

   ```python
       def generate_ids(
           self,
           prompt_ids: Union[Sequence[int], torch.Tensor],
           *,
           max_new_tokens: int = 64,
           temperature: float = 1.0,
           top_k: Optional[int] = None,
           top_p: Optional[float] = None,
           repetition_penalty: float = 1.0,
           stop_token_ids: Optional[Sequence[int]] = None,
           seed: Optional[int] = None,
           use_cache: bool = True,
           logits_chain: Optional[LogitsChain] = None,
           logits_pipeline: Optional[OrderedLogitsPipeline] = None,
           on_token: Optional[Callable[[int], None]] = None,
       ) -> list[int]:
           """Autoregressive decode from token ids; returns the generated ids only.

           The decoding loop, the processor chain, seeding, the KV cache and the
           sliding window are those of :meth:`generate`, so the same seed and
           prompt ids give the same tokens ``generate`` emits (its ``on_token``
           ids). No tokenizer is needed.

           Args:
               prompt_ids: one prompt: a non-empty sequence of token ids or a 1-D
                   integer tensor.
               stop_token_ids: generation stops right after any of these ids is
                   emitted; the stop id is the last returned id. ``None`` (default)
                   stops only at ``max_new_tokens``.
               max_new_tokens, temperature, top_k, top_p, repetition_penalty,
                   seed, use_cache, logits_chain, logits_pipeline, on_token: as
                   for :meth:`generate`.

           Returns:
               The generated token ids, without the prompt.
           """
           owner = "GenerativeNNModel.generate_ids"
           max_new_tokens = require_count(max_new_tokens, "max_new_tokens", owner=owner, minimum=0)
           if seed is not None:
               seed = require_count(seed, "seed", owner=owner, minimum=0, maximum=2**64 - 1)
           stops = _stop_token_ids(stop_token_ids, owner=owner)
           _check_decoding_config(logits_chain, logits_pipeline)
           ids = _prompt_token_ids(prompt_ids, owner=owner, vocab_size=getattr(self.net_params, "vocab_size", None))
           should_stop: Optional[Callable[[list[int]], bool]] = None
           if stops:

               def stop_id_emitted(generated: list[int]) -> bool:
                   return generated[-1] in stops

               should_stop = stop_id_emitted

           generated = self._decode(
               ids,
               max_new_tokens=max_new_tokens,
               temperature=temperature,
               top_k=top_k,
               top_p=top_p,
               repetition_penalty=repetition_penalty,
               seed=seed,
               use_cache=use_cache,
               logits_chain=logits_chain,
               logits_pipeline=logits_pipeline,
               on_token=on_token,
               should_stop=should_stop,
           )
           return generated[len(ids) :]
   ```

7. Add these module-level helpers at the end of `generative_nn_model.py`.
   - `_check_decoding_config(logits_chain: Optional[LogitsChain], logits_pipeline: Optional[OrderedLogitsPipeline]) -> None`, docstring "The ``logits_chain`` / ``logits_pipeline`` refusals shared by ``generate`` and ``generate_ids``." Its body is `generate`'s L191–L198 moved verbatim (one indentation level less): the same `ValueError` and two `TypeError`s with the same messages, so the tests that assert them pass unchanged.
   - The three helpers below:

   ```python
   def _prompt_token_ids(value: object, *, owner: str, vocab_size: Optional[int]) -> list[int]:
       """One prompt as a list of token ids: a non-empty sequence of ints or a
       1-D integer tensor, every id >= 0 (and < ``vocab_size`` when known)."""
       if isinstance(value, torch.Tensor):
           if value.dim() != 1 or value.dtype == torch.bool or value.is_floating_point() or value.is_complex():
               raise ValueError(
                   f"{owner} takes one prompt: a 1-D integer tensor, got a {value.dim()}-D {value.dtype} tensor"
               )
           ids = [int(v) for v in value.tolist()]
       elif isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
           raise ValueError(f"{owner} takes one prompt as a sequence of token ids, got {value!r}")
       else:
           ids = [require_count(v, f"prompt_ids[{i}]", owner=owner, minimum=0) for i, v in enumerate(value)]
       if not ids:
           raise ValueError(f"{owner} needs at least one prompt token id")
       for i, token in enumerate(ids):
           if token < 0 or (vocab_size is not None and token >= vocab_size):
               limit = f" and < vocab_size={vocab_size}" if vocab_size is not None else ""
               raise ValueError(f"{owner} requires prompt_ids[{i}] >= 0{limit}, got {token}")
       return ids


   def _stop_token_ids(value: object, *, owner: str) -> frozenset[int]:
       """``stop_token_ids`` as a set of ids >= 0; ``None`` is no stop id. The
       iterable is read once."""
       if value is None:
           return frozenset()
       if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
           raise ValueError(f"{owner} stop_token_ids must be a list of token ids, got {value!r}")
       return frozenset(
           require_count(v, f"stop_token_ids[{i}]", owner=owner, minimum=0) for i, v in enumerate(tuple(value))
       )


   def _require_generative_net(net: torch.nn.Module, *, owner: str) -> None:
       """Refuse a registered net that the decoding loop cannot drive: it needs
       ``forward_with_cache(tokens, past_kvs=None)`` and an integer
       ``max_seq_len`` (or ``effective_max_seq_len``) of at least 1."""
       name = type(net).__name__
       method = getattr(net, "forward_with_cache", None)
       if not callable(method):
           raise TypeError(f"{owner}: {name} has no forward_with_cache(tokens, past_kvs=None) method")
       parameters = inspect.signature(method).parameters.values()
       if not any(p.name == "past_kvs" or p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters):
           raise TypeError(f"{owner}: {name}.forward_with_cache must accept a past_kvs= keyword argument")
       window = getattr(net, "effective_max_seq_len", getattr(net, "max_seq_len", None))
       if isinstance(window, bool) or not isinstance(window, int) or window < 1:
           raise TypeError(f"{owner}: {name} needs an integer max_seq_len >= 1, got {window!r}")
   ```

   The protocol a registered net meets is exactly what `_require_generative_net` checks: a callable `forward_with_cache` that takes `past_kvs` by keyword and returns `(logits, cache)` with `logits` shaped `(batch, seq, vocab)`, and an integer `max_seq_len` (or `effective_max_seq_len`) of at least 1. `forward(tokens)` is used by `use_cache=False`. The cache object is the net's own business.

8. Rewrite the enshrining test `tests/test_model_factories.py::test_unknown_factories_and_bad_factories_fail_before_anything_is_built` (L178–L179). The `Encoder` built by `encoder_spec` has no `forward_with_cache`, so it is now refused by the protocol check. Replace the two lines with:

   ```python
       with pytest.raises(TypeError, match=r"Encoder has no forward_with_cache\(tokens, past_kvs=None\) method"):
           GenerativeNNModel(params=NNModelParams(net=encoder_spec))
   ```

   No other test asserts the old message (`grep -rn "built-in Nets.TRANSFORMER" tests/` returns only these lines).

9. Add `tests/test_generate_ids.py` with the tests listed under Acceptance criteria. Fixtures:
   - `LM_CONFIG = {"vocab": 40, "layers": 2, "heads": 2, "d_model": 16, "window": 24}` and `_transformer_params(config)` returning `NNTransformerParams(input_dim=v, output_dim=v, vocab_size=v, dropout_prob=0.0, n_layers=..., n_heads=..., d_model=..., ffn_mult=2, max_seq_len=...)`.
   - `NoCacheLM(nn.Module)`: `max_seq_len = 8`, an `nn.Embedding(10, 10)`, and `forward` only. `NoWindowLM(NoCacheLM)`: sets the class attribute `max_seq_len = None` and adds `forward_with_cache(self, tokens, past_kvs=None)` returning `(self.embed(tokens), None)`.
   - A fixture `lm_spec` that registers `"tests.tiny_lm"` (a factory returning `TransformerNN(_transformer_params(config))`), `"tests.no_cache_lm"` and `"tests.no_window_lm"` at version 1, yields `ModelSpec("tests.tiny_lm", 1, LM_CONFIG, seed=3)`, and unregisters all three in `finally`.
   - A hand loop: prefill `net.forward_with_cache(torch.tensor([prompt]), past_kvs=None)`, then per step `sample_next_token(apply_chain(logits[:, -1], token_history=out, processors=...), generator=gen)` and `net.forward_with_cache(torch.tensor([[out[-1]]]), past_kvs=kv)`, under `torch.no_grad()` with the net in eval mode.

10. Docs.
    - `docs/concepts.md` L359: replace "`GenerativeNNModel` stays built-in only." with "`GenerativeNNModel` also hosts a registered net that has `forward_with_cache(tokens, past_kvs=None)` and an integer `max_seq_len` ([LM guide §4.7](lm.md#47-decode-token-ids-and-registered-nets)); a runtime module stays `NNModel`-only."
    - `docs/lm.md` §1 table, row `nnx.GenerativeNNModel` (L24): append "Also `generate_ids(prompt_ids, ..., stop_token_ids) -> list[int]` on token ids, and a registered net with `forward_with_cache` (§4.7)."
    - `docs/lm.md`: add a section after §4.6 (after L241):

      ````markdown
      ### 4.7. Decode token ids and registered nets

      `generate_ids` runs the same loop as `generate` on token ids and returns
      the generated ids only. It needs no tokenizer. `stop_token_ids` ends
      generation right after one of those ids is emitted:

      ```python
      ids = model.generate_ids([3, 7, 1, 9], max_new_tokens=32, top_k=20, seed=0, stop_token_ids=[2])
      ```

      With the same seed and prompt ids, `generate_ids` emits the tokens that
      `generate(..., on_token=...)` reports.

      `GenerativeNNModel` also hosts a registered net
      (`NNModelParams(net=ModelSpec(...))`) when the module the factory builds
      has `forward_with_cache(tokens, past_kvs=None) -> (logits, cache)` and an
      integer `max_seq_len`. The loop passes the cache back unchanged and never
      looks inside it. A net without these members is refused at construction,
      naming the missing member. A runtime module (`NNModel(module=...)`) stays
      `NNModel`-only.
      ````

11. `CHANGELOG.md`, `[Unreleased]` → `### Added`:

    ```markdown
    - **`GenerativeNNModel` hosts registered nets.** `GenerativeNNModel(params=NNModelParams(net=ModelSpec(...)))` decodes with a registered net whose module has `forward_with_cache(tokens, past_kvs=None)` and an integer `max_seq_len`; a net without them is refused at construction with a `TypeError` naming the missing member. A runtime module is still refused. `TransformerNN.max_seq_len` exposes the context window.
    - **`GenerativeNNModel.generate_ids`** decodes from token ids and returns the generated ids, with `generate`'s processors, seeding, KV cache and sliding window, plus `stop_token_ids=`. It needs no tokenizer.
    ```

12. Regenerate the API reference: `uv run python -m scripts.docs.build_api_reference`. `generate_ids` and `TransformerNN.max_seq_len` are documented through the existing `@api` entries for `GenerativeNNModel` and `TransformerNN` in `scripts/docs/api_reference_catalog.txt`; no catalog line is added.

**Worker setup.** Branch from `develop`. `uv sync --frozen --all-extras` installs torch and every extra the tests need.

## Acceptance criteria

- [ ] `tests/test_generate_ids.py::test_a_registered_net_with_forward_with_cache_generates_ids`: `GenerativeNNModel(params=NNModelParams(net=lm_spec, loss=Losses.CROSS_ENTROPY))` has `net_params is None` and `tokenizer is None`; `generate_ids([3, 7, 1, 9], max_new_tokens=12, temperature=0.0)` equals the hand loop with `[TemperatureScaling(0.0)]`; the same call with `torch.tensor([3, 7, 1, 9])` and `use_cache=False` gives the same ids; `generate_ids(..., top_k=5, seed=7)` equals the hand loop with `[TopKFilter(5), TemperatureScaling(1.0)]` and `torch.Generator().manual_seed(7)`. Check: `uv run pytest tests/test_generate_ids.py::test_a_registered_net_with_forward_with_cache_generates_ids`
- [ ] `tests/test_generate_ids.py::test_registered_nets_the_loop_cannot_drive_are_refused`: `ModelSpec("tests.no_cache_lm", 1)` raises `TypeError` matching `NoCacheLM has no forward_with_cache\(tokens, past_kvs=None\) method`; `ModelSpec("tests.no_window_lm", 1)` raises `TypeError` matching `NoWindowLM needs an integer max_seq_len >= 1, got None`; `NNModelParams(net=RuntimeModule.of(nn.Linear(2, 2)))` raises `TypeError` matching `hosts a built-in Nets.TRANSFORMER or a registered ModelSpec net`. Check: `uv run pytest tests/test_generate_ids.py::test_registered_nets_the_loop_cannot_drive_are_refused`
- [ ] `tests/test_generate_ids.py::test_generate_ids_matches_generate_on_token_ids` (skips without `tokenizers`): with a BPE tokenizer trained by `train_bpe` on two short texts and a built-in model with `max_seq_len=8` (so the window slides), for seeds 0–4 `generate("the cat", max_new_tokens=20, seed=s, top_p=0.9, on_token=seen.append)` reports the ids that `generate_ids(tok.encode("the cat"), max_new_tokens=20, seed=s, top_p=0.9)` returns. Check: `uv run pytest tests/test_generate_ids.py::test_generate_ids_matches_generate_on_token_ids`
- [ ] `tests/test_generate_ids.py::test_generate_ids_stops_after_a_stop_id`: with the greedy run `free` of 10 tokens from `[1, 2, 3]`, `stop_token_ids=[free[3]]` returns `free[: free.index(free[3]) + 1]`. Check: `uv run pytest tests/test_generate_ids.py::test_generate_ids_stops_after_a_stop_id`
- [ ] `tests/test_generate_ids.py::test_generate_ids_refuses_bad_prompts`, parametrized: `[]` → "needs at least one prompt token id"; `"abc"` → "takes one prompt as a sequence of token ids"; `[1, -2]` → `requires prompt_ids\[1\] >= 0, got -2`; `[1, 2.0]` → `requires prompt_ids\[1\] to be an integer >= 0`; `torch.tensor([[1, 2]])` → "a 1-D integer tensor, got a 2-D torch.int64 tensor"; `[1, 40]` (vocab 40) → `requires prompt_ids\[1\] >= 0 and < vocab_size=40, got 40`. All `ValueError`. Check: `uv run pytest tests/test_generate_ids.py::test_generate_ids_refuses_bad_prompts`
- [ ] `tests/test_generate_ids.py::test_a_registered_lm_reloads_from_its_checkpoint_and_generates`: after `monkeypatch.chdir(tmp_path)`, a registered LM trained for one epoch with `CausalLMTask(vocab_size=40).objective()` reloads with `GenerativeNNModel.from_checkpoint(NNCheckpoint.load(run=run.id, type=Checkpoints.LAST))` into a `GenerativeNNModel` whose net is a `TransformerNN`, and its greedy `generate_ids([1, 2, 3], max_new_tokens=8, temperature=0.0)` equals the trained model's. Check: `uv run pytest tests/test_generate_ids.py::test_a_registered_lm_reloads_from_its_checkpoint_and_generates`
- [ ] Written first: the new tests fail on `develop` (`AttributeError: 'GenerativeNNModel' object has no attribute 'generate_ids'`, and `TypeError: GenerativeNNModel builds a built-in Nets.TRANSFORMER` for the registered net). Check: `uv run pytest tests/test_generate_ids.py -q` on `develop` with only the test added
- [ ] The rewritten enshrining test passes: `test_unknown_factories_and_bad_factories_fail_before_anything_is_built` expects `Encoder has no forward_with_cache\(tokens, past_kvs=None\) method`. Check: `uv run pytest tests/test_model_factories.py::test_unknown_factories_and_bad_factories_fail_before_anything_is_built`
- [ ] `generate` is unchanged: the existing generation tests pass, including the ones that monkeypatch `nnx.nn.generative_nn_model.apply_chain`, the stop-string tests and the KV-cache speed test. Check: `uv run pytest tests/test_generative_nn_model.py tests/test_generation_sampling.py tests/test_logits_chain.py tests/test_peft_prompt.py tests/test_peft_prefix.py tests/test_hub_manifest.py`
- [ ] No test asserts the old refusal text. Check: `grep -rn "builds a built-in Nets.TRANSFORMER" src/ tests/` returns 0 lines.
- [ ] `docs/concepts.md` no longer says the model is built-in only, and `docs/lm.md` has §4.7. Check: `grep -c "stays built-in only" docs/concepts.md` prints 0 and `grep -c "### 4.7. Decode token ids and registered nets" docs/lm.md` prints 1.
- [ ] `docs/api.md` is regenerated and the docs build passes. Check: `uv run python -m scripts.docs.build_docs --check`
- [ ] `uv run ruff check src/ tests/ examples/ scripts/` and `uv run ruff format --check src/ tests/ examples/ scripts/` pass. Check: `uv run ruff check src/ tests/ examples/ scripts/ && uv run ruff format --check src/ tests/ examples/ scripts/`
- [ ] `uv run pyright --warnings` passes. Check: `uv run pyright --warnings`
- [ ] The two CHANGELOG bullets of step 11 are under `[Unreleased]` → `### Added`. Check: `grep -c "GenerativeNNModel.generate_ids\|hosts registered nets" CHANGELOG.md` prints 2.

## Evidence

| Location | What it shows |
|---|---|
| [generative_nn_model.py L47-L59](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/generative_nn_model.py#L47-L59) | `GenerativeNNModel.__init__` refuses every non-built-in net; `net_params` has no default. |
| [generative_nn_model.py L175-L216](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/generative_nn_model.py#L175-L216) | `generate` validation, the tokenizer requirement and the window lookup from `net_params`, then `effective_max_seq_len`. |
| [generative_nn_model.py L253-L257](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/generative_nn_model.py#L253-L257) | The loop duck-types `forward_with_cache`. |
| [generative_nn_model.py L259-L295](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/generative_nn_model.py#L259-L295) | Mode snapshot, the two loop calls and the text decode. |
| [generative_nn_model.py L338-L415](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/generative_nn_model.py#L338-L415) | `_generate_with_cache`; L392 reads the cache's internal layout. |
| [nn_model.py L4675-L4676](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L4675-L4676) | `from_checkpoint` builds a `ModelSpec` model as `cls(params=..., **model_kwargs)`, without `net_params`. |
| [transformer_nn.py L43](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/net/transformer_nn.py#L43) | `TransformerNN` keeps the window in the private `_max_seq_len`; there is no public attribute. |
| [transformer_nn.py L103-L110](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/net/transformer_nn.py#L103-L110) | The `forward_with_cache(tokens, past_kvs=None)` seam. |
| [test_model_factories.py L178-L179](https://github.com/thekaveh/NNx/blob/747ac31/tests/test_model_factories.py#L178-L179) | The enshrining test of the old refusal. |
| [concepts.md L359](https://github.com/thekaveh/NNx/blob/747ac31/docs/concepts.md#L359) | "`GenerativeNNModel` stays built-in only." |
| [lm.md L220-L241](https://github.com/thekaveh/NNx/blob/747ac31/docs/lm.md#L220-L241) | §4.6, after which §4.7 goes. |
| [01_gated_attention.out](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/arch_a/01_gated_attention.out) | Line 10: the refusal of a registered LM with `forward_with_cache`. |
| [nnx_mapping_architecture_a.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_architecture_a.md) | P-GEN: accept a `ModelSpec` net with `forward_with_cache` and `max_seq_len`, add `generate_ids`. |
| [nnx_mapping_posttraining_a.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_posttraining_a.md) | P-GEN: RL rollouts need token-id generation. |
| [Roadmap report](https://github.com/thekaveh/NNx/blob/173f95b/reports/NNx%20research%20and%20ecosystem%20roadmap.md) | The generation gaps the study ranked. |
| #216, #84, #559, #964, #1000 | History above. |

## Scope

**In:** registered (`ModelSpec`) nets in `GenerativeNNModel` behind a protocol check; `generate_ids` on one prompt; the shared `_decode` loop; the opaque cache in `_generate_with_cache`; `TransformerNN.max_seq_len`; docs and CHANGELOG.

**Out:**
- Batched prompts, per-token log-probs and `SampleBatch`: FEAT-166.
- Batched logits processors and `sample_next_tokens`: FEAT-164.
- Padding-aware `forward_with_cache`: FEAT-165.
- A preallocated KV cache: FEAT-167.
- Runtime modules (`NNModel(module=...)`) in `GenerativeNNModel`: no ticket; they cannot be rebuilt by `from_checkpoint`.
- Speculative decoding with MTP heads (AA P-GEN, part C): no ticket.
- Hub (`save_pretrained` / `from_pretrained`) for a registered `GenerativeNNModel`: unchanged by this ticket.

## Dependencies

**Blocked by:** none.

**Blocks:** FEAT-166.

**Related:** #1000 (open; `generate_ids` shares `generate`'s `logits_chain` / `logits_pipeline` handling, so either option applies unchanged), #216, #84, #559, #964.
