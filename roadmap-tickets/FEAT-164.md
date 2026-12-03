---
id: FEAT-164
title: "[FEAT-164] Batch the logits processors and next-token sampling"
labels: ["enhancement", "area: inference", "area: numerics", "priority: P2", "roadmap: 2026-12-03"]
sources: ["PA Q12 P-GEN G1-G2", "PB Q14 P-GEN"]
depends_on: []
related_issues: [1000, 578, 254, 964]
status: READY
---

**Category:** Inference · **Priority:** P2 · **Size:** M · **Evidence:** read at `747ac31` (develop); measured in the roadmap study at `5235014`

## Summary

FEAT-164: `sample_next_token` refuses anything but one row, `RepetitionPenalty` applies one shared history to every row, and `TemperatureScaling`'s overflow guard turns the whole batch greedy when one row overflows. This ticket adds `sample_next_tokens(logits, *, generator=None) -> LongTensor` (one token per row, one `torch.multinomial` call), lets `RepetitionPenalty` and `apply_chain` take a `(rows, T)` tensor history (one history per row, negative entries are padding), and makes the temperature guard per row. On one row every path stays bit-identical: same token, same random-number stream.

## Context

**What happens today.** `sample_next_token` takes exactly one row (`src/nnx/generation/sampling.py` L34–L35):

```python
    if logits.dim() != 2 or logits.size(0) != 1:
        raise ValueError(f"sample_next_token expects shape (1, vocab); got {tuple(logits.shape)}")
```

`RepetitionPenalty` takes one flat history and penalizes those ids in every row (`src/nnx/generation/logits_processors.py` L172–L184):

```python
    def __call__(self, logits: torch.Tensor, token_history: list[int]) -> torch.Tensor:
        if not token_history or self.penalty == 1.0:
            return logits
        out = logits.clone()
        # We assume batch size 1 throughout GenerativeNNModel.generate;
        # multi-batch generation would need a per-row history.
        idx = torch.tensor(sorted(set(token_history)), dtype=torch.long, device=logits.device)
        # Apply penalty per-token: divide positive, multiply negative.
        selected = out[..., idx]
        positive = selected > 0
        adjusted = torch.where(positive, selected / self.penalty, selected * self.penalty)
        out[..., idx] = adjusted
        return out
```

`TemperatureScaling` below 1 reduces its overflow test over the whole batch (L73–L86):

```python
        scaled = logits / self.temperature
        finite = torch.isfinite(logits)
        overflowed = (torch.isposinf(scaled) & finite).any()
        emptied = (finite.any(dim=-1) & ~torch.isfinite(scaled).any(dim=-1)).any()
        if overflowed or emptied:
            # Even fp32 overflows for a tiny T: several +inf would read as
            # the greedy marker and resolve to the first, and a row left
            # all -inf samples token 0, not the argmax. (A very negative
            # logit that underflows to -inf had no probability anyway.)
            # Such a T is greedy in effect, so mark the argmax as T=0 does.
            out = torch.full_like(logits, float("-inf"))
            out.scatter_(dim=-1, index=logits.argmax(dim=-1, keepdim=True), value=float("inf"))
            return out
        return scaled
```

`TopKFilter` and `TopPFilter` already work row by row on `(rows, vocab)` logits (per-row thresholds and per-row sorts, L101–L148); they need only the wider type hint.

**Why it matters.** The roadmap study (reports/NNx research and ecosystem roadmap.md, [permalink](https://github.com/thekaveh/NNx/blob/173f95b/reports/NNx%20research%20and%20ecosystem%20roadmap.md)) measured GRPO rollouts on NNx. [`code/post_a/01_grpo.out`](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/post_a/01_grpo.out) line 13: "rollout of 32 samples: NNx generate() x32 51.0 ms vs raw batched 3.8 ms"; line 12: the whole step is 5.3x slower than a raw loop. The post-training notes ([`nnx_mapping_posttraining_b.md`](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_posttraining_b.md), Q12 and P-GEN) built a batched sampler over `forward_with_cache` that is "identical to NNx generate(seed=s) for 30/30 (problem, seed) pairs" at one row and 6.4x faster for 8 samples. Batched sampling needs these two primitives; FEAT-166 builds `GenerativeNNModel.sample` on them. The batch-wide temperature fallback is also wrong for a batch: one overflowing row would make every other row greedy.

**History.**
- #578 (FEAT-056) skipped the temperature guard at `T >= 1` ("skip it, its upcast and its two tensor-to-bool syncs (default generate())"). This ticket keeps that early return and reduces the guard below 1 to one tensor-to-bool sync. `tests/test_logits_chain.py::test_temperature_below_one_keeps_the_overflow_guard` asserts the guard still syncs (count > 0); it passes unchanged.
- #254 (FEAT-037) added `OrderedLogitsPipeline` and kept `LogitsChain` "unchanged". This ticket edits neither `logits_chain.py` nor `pipeline.py`.
- #1000 (DEC-024, open) decides whether `LogitsChain` is deprecated in favour of `OrderedLogitsPipeline`. How this ticket relates to each option:
  - **Option A** (docstrings only, in `logits_chain.py` and `pipeline.py`): no overlap. This ticket does not touch those files. `LogitsChain.apply` and `OrderedLogitsPipeline.__call__` both run `apply_chain`, so they accept a tensor history at run time; their `token_history: list[int]` hints stay as they are until #1000 is decided.
  - **Option B** (deprecate `LogitsChain` / `LogitsChainBuilder`, add `OrderedLogitsPipeline.from_chain(chain)`): no conflict. `from_chain` copies built-in processors into `LogitsStage` specs, whose `processor()` (`pipeline.py` L135–L143) builds the same four classes this ticket makes per-row. Nothing here depends on `LogitsChain` staying.
- #964 (FEAT-115) moved processor counts to `require_count`; the constructors are untouched.

**Background for the worker.**
- Logits processor: a callable `(logits, token_history) -> logits` applied at each decoding step before sampling (`TemperatureScaling`, `TopKFilter`, `TopPFilter`, `RepetitionPenalty`). `apply_chain(logits, token_history=..., processors=[...])` runs them in order.
- Greedy marker: `TemperatureScaling(0)` returns a row of `-inf` with `+inf` at the argmax. The sampler reads a `+inf` as "pick this token" and takes the first one.
- Repetition penalty (Keskar et al. 2019, "CTRL: A Conditional Transformer Language Model for Controllable Generation", arXiv 1909.05858; the Hugging Face transformers `RepetitionPenaltyLogitsProcessor` semantics): for every id already in the history, a positive logit is divided by the penalty and a negative one multiplied by it.
- Top-k / top-p (nucleus) filtering (Holtzman et al. 2020, "The Curious Case of Neural Text Degeneration", arXiv 1904.09751): keep only the k largest logits, or the smallest set whose probability mass reaches p; the rest become `-inf`.
- Seeded sampling: `torch.multinomial(probs, 1, generator=g)` draws from a `torch.Generator`. Two calls with generators seeded alike give the same draw only if they consume the stream the same way, so the one-row path must make exactly the calls the old code made: no `multinomial` call for a greedy or degenerate row, one call for a sampled row.
- Left padding: a batch of histories of different lengths is right-aligned in a `(rows, T)` tensor and filled on the left with `-1`. A negative id names no token.
- Tensor-to-bool sync: `bool(t)` or `if t:` on a GPU tensor waits for the GPU; NNx counts these in tests (#578).

**Proposal.**

1. `src/nnx/generation/logits_processors.py`:
   - `from typing import Protocol, Union`.
   - After the imports, add the public alias:

     ```python
     TokenHistory = Union[list[int], torch.Tensor]
     """The token history a processor receives: one ``list[int]`` shared by every
     row of the logits, or a ``(rows, T)`` integer tensor with one history per
     row, padded with negative entries (which name no token)."""
     ```

   - Module docstring, replace "the same shape. Composing them into a chain" with "the same shape. Every built-in processor works row by row, so one call adjusts a whole batch. The history is one ``list[int]`` shared by every row (what ``GenerativeNNModel.generate`` passes) or a ``(batch, T)`` integer tensor with one history per row, where entries below 0 are padding (:data:`TokenHistory`). Composing them into a chain".
   - `LogitsProcessor` (L20–L29): change the `__call__` hint to `token_history: TokenHistory` and replace the docstring's second paragraph with: "``token_history`` is a :data:`TokenHistory`: a flat list of int token ids shared by every row (``GenerativeNNModel.generate`` passes the prompt and the ids generated so far), or a ``(rows, T)`` integer tensor with one history per logits row, padded with negative entries. Processors that don't care about history (temperature, top-k, top-p) simply ignore the arg. NNx's own decoding loops pass a list to custom processors."
   - Change the `token_history: list[int]` hint to `token_history: TokenHistory` in the `__call__` of `TemperatureScaling`, `TopKFilter`, `TopPFilter` and `RepetitionPenalty`, and in `apply_chain`.
   - `TemperatureScaling.__call__`: replace L75–L86 (from `overflowed = ...` to the final `return scaled`) with:

     ```python
             # Per row: an overflow in one row of a batch leaves the others alone.
             overflowed = (torch.isposinf(scaled) & finite).any(dim=-1)
             emptied = finite.any(dim=-1) & ~torch.isfinite(scaled).any(dim=-1)
             greedy_rows = overflowed | emptied
             if not bool(greedy_rows.any()):
                 return scaled
             # Even fp32 overflows for a tiny T: several +inf would read as
             # the greedy marker and resolve to the first, and a row left
             # all -inf samples token 0, not the argmax. (A very negative
             # logit that underflows to -inf had no probability anyway.)
             # Such a T is greedy in effect for that row, so mark its argmax
             # as T=0 does.
             out = torch.full_like(logits, float("-inf"))
             out.scatter_(dim=-1, index=logits.argmax(dim=-1, keepdim=True), value=float("inf"))
             return torch.where(greedy_rows.unsqueeze(-1), out, scaled)
     ```

   - `RepetitionPenalty`: add to the class docstring, before "A penalty of 1.0 is a no-op": "A list history applies to every row; a ``(rows, T)`` tensor history penalizes each row by its own ids (negative entries are padding)." In `__call__`, add as the first statement:

     ```python
             if isinstance(token_history, torch.Tensor):
                 return self._per_row(logits, _checked_history(logits, token_history, owner="RepetitionPenalty"))
     ```

     and replace the comment at L176–L177 with "# A list history is shared by every row (GenerativeNNModel.generate / # decodes one sequence); a tensor history goes through _per_row." The list path is otherwise unchanged. Add the method:

     ```python
         def _per_row(self, logits: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
             """Penalize row ``r`` of ``logits`` at the ids in ``history[r]``."""
             if self.penalty == 1.0 or history.size(-1) == 0:
                 return logits
             vocab = logits.size(-1)
             # Padding (< 0) is routed to an extra column that is dropped, so a
             # row's padding never marks token 0 as seen.
             index = torch.where(history >= 0, history, torch.full_like(history, vocab))
             seen = torch.zeros(logits.size(0), vocab + 1, dtype=torch.bool, device=logits.device)
             seen.scatter_(-1, index, True)
             seen = seen[:, :vocab]
             adjusted = torch.where(logits > 0, logits / self.penalty, logits * self.penalty)
             return torch.where(seen, adjusted, logits)
     ```

   - Add the private check, used by `RepetitionPenalty` and `apply_chain`:

     ```python
     def _checked_history(logits: torch.Tensor, history: torch.Tensor, *, owner: str) -> torch.Tensor:
         """``history`` once it is a ``(rows, T)`` integer tensor matching 2-D
         ``logits`` row for row, on their device, with no id >= the vocab width."""
         if logits.dim() != 2:
             raise ValueError(
                 f"{owner}: a tensor token_history needs 2-D (rows, vocab) logits, got shape {tuple(logits.shape)}"
             )
         if history.dim() != 2 or history.dtype == torch.bool or history.is_floating_point() or history.is_complex():
             raise ValueError(
                 f"{owner}: a tensor token_history must be a 2-D integer tensor (rows, T), "
                 f"got a {history.dim()}-D {history.dtype} tensor"
             )
         if history.size(0) != logits.size(0):
             raise ValueError(f"{owner}: token_history has {history.size(0)} rows but the logits have {logits.size(0)}")
         if history.device != logits.device:
             raise ValueError(f"{owner}: token_history is on {history.device} but the logits are on {logits.device}")
         if history.numel() and bool((history >= logits.size(-1)).any()):
             raise ValueError(f"{owner}: token_history holds a token id >= the vocabulary width {logits.size(-1)}")
         return history.long()
     ```

   - `apply_chain`: docstring becomes "Apply every processor in order. No-op when ``processors`` is empty.\n\nA tensor ``token_history`` is checked against ``logits`` once, before any processor runs (one history row per logits row)." Add before the loop:

     ```python
         if isinstance(token_history, torch.Tensor):
             _checked_history(logits, token_history, owner="apply_chain")
     ```

2. `src/nnx/generation/sampling.py`:
   - Module docstring: replace "``sample_next_token`` accepts an optional ``torch.Generator`` so the caller can reproduce a generation by constructing one with the same seed." with "``sample_next_token`` (one row) and ``sample_next_tokens`` (one token per row of a batch) accept an optional ``torch.Generator`` so the caller can reproduce a generation by constructing one with the same seed. ``sample_next_token`` is ``sample_next_tokens`` on one row."
   - `sample_next_token`: keep the signature, docstring and shape check (L34–L35); replace everything after it (L36–L63) with `return int(sample_next_tokens(logits, generator=generator)[0].item())`.
   - Add the public function:

     ```python
     def sample_next_tokens(
         logits: torch.Tensor,
         *,
         generator: Optional[torch.Generator] = None,
     ) -> torch.Tensor:
         """Draw one token id per row from ``softmax(logits)``.

         Each row is decided on its own, with the rules of
         :func:`sample_next_token`:

         * a row holding ``+inf`` (``TemperatureScaling(0)``'s greedy marker)
           takes its first ``+inf`` position;
         * a row that is all ``±inf`` (top-k / top-p left nothing finite), or
           whose softmax is NaN or sums to 0, takes ``argmax`` of its logits;
         * every other row is drawn with ``torch.multinomial`` from its softmax.

         ``torch.multinomial`` runs once for the whole batch, and only when at
         least one row is drawn, so a one-row call consumes ``generator`` exactly
         as ``sample_next_token`` does.

         Args:
             logits: shape ``(rows, vocab)`` with ``rows >= 1`` and ``vocab >= 1``.
             generator: optional ``torch.Generator`` (on the logits' device) for
                 reproducible sampling; ``None`` uses the default RNG.

         Returns:
             A ``torch.long`` tensor of shape ``(rows,)`` on the logits' device.
         """
         if logits.dim() != 2 or logits.size(0) < 1 or logits.size(1) < 1:
             raise ValueError(
                 f"sample_next_tokens expects shape (rows, vocab) with rows >= 1 and vocab >= 1; got {tuple(logits.shape)}"
             )
         pos_inf = torch.isposinf(logits)
         marked = pos_inf.any(dim=-1)
         first_marker = pos_inf.float().argmax(dim=-1)  # argmax returns the first +inf of a marked row
         # softmax(+inf) is NaN, so a marked row is also "degenerate" below; the
         # marker wins in the final selection.
         probs = torch.softmax(logits, dim=-1)
         total = probs.sum(dim=-1)
         degenerate = torch.isinf(logits).all(dim=-1) | ~torch.isfinite(total) | (total <= 0.0)
         drawn_rows = ~(marked | degenerate)
         fallback = logits.argmax(dim=-1)
         if bool(drawn_rows.any()):
             # Rows that are not drawn get a uniform row so multinomial accepts
             # the batch; their draw is discarded.
             safe = torch.where(drawn_rows.unsqueeze(-1), probs, torch.ones_like(probs))
             drawn = torch.multinomial(safe, num_samples=1, generator=generator).squeeze(-1)
             fallback = torch.where(drawn_rows, drawn, fallback)
         return torch.where(marked, first_marker, fallback)
     ```

     One generator serves the whole batch, by design: a generator per row would need one `multinomial` call per row per step, and the one-row stream would no longer match `sample_next_token`. Every API used here exists at the torch floor (2.4).

3. Exports.
   - `src/nnx/generation/__init__.py`: import `TokenHistory` from `.logits_processors` (sorted before `TopKFilter`) and `sample_next_tokens` from `.sampling`; add `"sample_next_tokens"` and `"TokenHistory"` to `__all__` after `"sample_next_token"`; in the module docstring's list, after the `sample_next_token` item, add "* :func:`sample_next_tokens` — the same rules for every row of a ``(rows, vocab)`` batch, returning a ``(rows,)`` long tensor." and "* :data:`TokenHistory` — the history a processor receives: one ``list[int]`` for every row, or a ``(rows, T)`` tensor (one per row)."
   - `src/nnx/__init__.py`: add `sample_next_tokens` to the `from .generation import (...)` block (L94–L111) and `"sample_next_tokens"` to `__all__` after `"sample_next_token"` (L431). `TokenHistory` stays in `nnx.generation` only.
   - `tests/test_public_api_exports.py::test_core_public_exports_are_available_from_top_level`: add `"sample_next_tokens"` after `"sample_next_token"`.
   - `scripts/docs/api_reference_catalog.txt` §18.1: add `@api nnx.generation.TokenHistory` after `@api nnx.generation.LogitsProcessor` (L1114) and `@api nnx.generation.sample_next_tokens` after `@api nnx.generation.sample_next_token` (L1148), each followed by a blank line like its neighbours.

4. `docs/lm.md` §1 table:
   - Row `nnx.{TemperatureScaling, TopKFilter, TopPFilter, RepetitionPenalty, apply_chain}` (L25): append "Each processes a `(rows, vocab)` batch; `token_history` is one `list[int]` for every row or a `(rows, T)` integer tensor with one history per row (negative entries are padding)."
   - Add a row after it: "| `nnx.sample_next_tokens` | One token per row of `(rows, vocab)` logits with `sample_next_token`'s rules (greedy marker, argmax fallback) and one `torch.multinomial` call; one row gives `sample_next_token`'s token and random stream. |"

5. `CHANGELOG.md`, `[Unreleased]`:
   - `### Added`:

     ```markdown
     - **`sample_next_tokens` samples a batch.** `nnx.sample_next_tokens(logits, generator=None)` draws one token per row of `(rows, vocab)` logits with `sample_next_token`'s rules and one `torch.multinomial` call. On one row it returns the same token and consumes the generator exactly as `sample_next_token`, which now delegates to it.
     - **Logits processors take one history per row.** `RepetitionPenalty` and `apply_chain` accept a `(rows, T)` integer tensor as `token_history` (negative entries are padding); a `list[int]` history still applies to every row. `nnx.generation.TokenHistory` names both forms.
     ```

   - `### Changed`:

     ```markdown
     - **`TemperatureScaling` falls back to greedy per row.** Below temperature 1, a row whose scaled logits overflow, or all underflow, becomes greedy on its own; before, one such row made every row of the batch greedy. One-row decoding (`generate`) is unchanged.
     ```

6. Regenerate the API reference: `uv run python -m scripts.docs.build_api_reference`.

7. Add `tests/test_batched_sampling.py` with the tests under Acceptance criteria. `EDGE_ROWS` is a list of five `(1, 4)` rows: `[[0.0, inf, 1.0, inf]]` (greedy marker, expects 1), `[[-inf] * 4]` (argmax 0), `[[0.5, nan, 1.0, 0.0]]` (NaN, argmax 1), `torch.tensor([[-1e30, -1e30, 3.0, 2.0]], dtype=torch.float16)` (half with `-inf` after the cast), and `[[1.0, 2.0, 3.0, 4.0]]`.

**Worker setup.** Branch from `develop`. `uv sync --frozen --all-extras` installs torch and every extra the tests need.

## Acceptance criteria

- [ ] `tests/test_batched_sampling.py::test_one_row_matches_sample_next_token_and_its_random_stream`, parametrized over `EDGE_ROWS`: for seeds 0–49, `int(sample_next_tokens(row, generator=g1)[0]) == sample_next_token(row, generator=g2)` and `torch.equal(g1.get_state(), g2.get_state())` afterwards. Check: `uv run pytest tests/test_batched_sampling.py::test_one_row_matches_sample_next_token_and_its_random_stream`
- [ ] `test_rows_are_decided_on_their_own`: the five `EDGE_ROWS` stacked (as float32) give a `torch.long` `(5,)` result whose first three entries are `[1, 0, 1]`, fourth in `{2, 3}`, fifth in `[0, 4)`. Check: `uv run pytest tests/test_batched_sampling.py::test_rows_are_decided_on_their_own`
- [ ] `test_greedy_rows_consume_no_random_numbers`: `[[0, inf], [inf, 0]]` returns `[1, 0]` and leaves the generator state unchanged. Check: `uv run pytest tests/test_batched_sampling.py::test_greedy_rows_consume_no_random_numbers`
- [ ] `test_sample_next_tokens_refuses_bad_shapes`: `torch.zeros(4)`, `torch.zeros(0, 4)`, `torch.zeros(2, 0)` and `torch.zeros(1, 2, 3)` raise `ValueError` matching `sample_next_tokens expects shape \(rows, vocab\)`. Check: `uv run pytest tests/test_batched_sampling.py::test_sample_next_tokens_refuses_bad_shapes`
- [ ] `test_a_batch_equals_its_rows_processed_one_by_one`: with `torch.manual_seed(0)`, `logits = torch.randn(4, 12) * 3`, histories `[[1, 5, 5], [], [0, 11], [3]]` left-padded with `-1` into a tensor, and `[RepetitionPenalty(1.7), TopKFilter(6), TopPFilter(0.8), TemperatureScaling(0.7)]`, `apply_chain` on the batch equals `torch.cat` of `apply_chain` on each row with its list history, exactly (`rtol=0, atol=0`). Check: `uv run pytest tests/test_batched_sampling.py::test_a_batch_equals_its_rows_processed_one_by_one`
- [ ] `test_padding_never_marks_token_zero_as_seen`: `RepetitionPenalty(2.0)([[2.0, 1.0, 1.0]], tensor([[-1, -1, 2]]))` gives `[[2.0, 1.0, 0.5]]`. Check: `uv run pytest tests/test_batched_sampling.py::test_padding_never_marks_token_zero_as_seen`
- [ ] `test_temperature_overflow_marks_only_the_overflowing_row`: `TemperatureScaling(1e-30)` on `[[1e30, 3e38, -1.0], [1.0, 2.0, 0.5]]` gives `[-inf, inf, -inf]` for row 0 and `logits[1] / 1e-30` for row 1. Check: `uv run pytest tests/test_batched_sampling.py::test_temperature_overflow_marks_only_the_overflowing_row`
- [ ] `test_a_tensor_history_must_match_the_logits`, parametrized, for both `apply_chain(torch.zeros(2, 5), token_history=h, processors=[])` and `RepetitionPenalty(1.5)(torch.zeros(2, 5), h)`: `tensor([[1, 2]])` → "token_history has 1 rows but the logits have 2"; `tensor([[1.0], [2.0]])` and `tensor([1, 2])` → "must be a 2-D integer tensor"; `tensor([[1], [5]])` → "holds a token id >= the vocabulary width 5". All `ValueError`. Check: `uv run pytest tests/test_batched_sampling.py::test_a_tensor_history_must_match_the_logits`
- [ ] Written first: the new tests fail on `develop` (`ImportError: cannot import name 'sample_next_tokens'`). Check: `uv run pytest tests/test_batched_sampling.py -q` on `develop` with only the test added reports a collection error
- [ ] The one-row paths are unchanged: the existing sampling, logits and generation tests pass, including `test_temperature_below_one_keeps_the_overflow_guard` and the tests that monkeypatch `apply_chain`. Check: `uv run pytest tests/test_generation_sampling.py tests/test_logits_chain.py tests/test_generative_nn_model.py tests/test_ordered_logits_pipeline.py`
- [ ] `tests/test_public_api_exports.py` lists `sample_next_tokens` and passes, and `tests/test_imports.py` passes. Check: `uv run pytest tests/test_public_api_exports.py tests/test_imports.py`
- [ ] `docs/api.md` is regenerated and the docs build passes. Check: `uv run python -m scripts.docs.build_docs --check`
- [ ] `uv run ruff check src/ tests/ examples/ scripts/` and `uv run ruff format --check src/ tests/ examples/ scripts/` pass. Check: `uv run ruff check src/ tests/ examples/ scripts/ && uv run ruff format --check src/ tests/ examples/ scripts/`
- [ ] `uv run pyright --warnings` passes. Check: `uv run pyright --warnings`
- [ ] The three CHANGELOG bullets of step 5 are under `[Unreleased]`. Check: `grep -c "sample_next_tokens. samples a batch\|take one history per row\|falls back to greedy per row" CHANGELOG.md` prints 3.

## Evidence

| Location | What it shows |
|---|---|
| [sampling.py L17-L63](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/generation/sampling.py#L17-L63) | `sample_next_token`: one row only; greedy marker, argmax fallbacks, one `multinomial` call. |
| [logits_processors.py L20-L29](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/generation/logits_processors.py#L20-L29) | The `LogitsProcessor` protocol with a flat `list[int]` history. |
| [logits_processors.py L57-L86](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/generation/logits_processors.py#L57-L86) | `TemperatureScaling`: the batch-wide overflow guard. |
| [logits_processors.py L101-L148](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/generation/logits_processors.py#L101-L148) | `TopKFilter` and `TopPFilter` already work per row. |
| [logits_processors.py L172-L184](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/generation/logits_processors.py#L172-L184) | `RepetitionPenalty`: "multi-batch generation would need a per-row history". |
| [logits_processors.py L187-L196](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/generation/logits_processors.py#L187-L196) | `apply_chain`. |
| [logits_chain.py L63-L66](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/generation/logits_chain.py#L63-L66) and [pipeline.py L298-L301](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/generation/pipeline.py#L298-L301) | Both public wrappers route through `apply_chain` (relevant to #1000). |
| [pipeline.py L135-L143](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/generation/pipeline.py#L135-L143) | A `LogitsStage` compiles to the same built-in processor classes. |
| [__init__.py L94-L111](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/__init__.py#L94-L111) | Top-level generation exports. |
| [api_reference_catalog.txt L1108-L1148](https://github.com/thekaveh/NNx/blob/747ac31/scripts/docs/api_reference_catalog.txt#L1108-L1148) | The Generation section of the API catalog. |
| [01_grpo.out](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/post_a/01_grpo.out) | Lines 12–13: 5.3x step overhead; 51.0 ms for 32 `generate` calls vs 3.8 ms batched. |
| [nnx_mapping_posttraining_a.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_posttraining_a.md) | P-GEN G1 (`sample_next_tokens(logits, *, generator=None)`) and G2 (batched processors). |
| [nnx_mapping_posttraining_b.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_posttraining_b.md) | Q12: the batched sampler is identical to `generate` for 30/30 seeds; P-GEN: `sample_next_tokens(logits (B,V), generator)`. |
| [Roadmap report](https://github.com/thekaveh/NNx/blob/173f95b/reports/NNx%20research%20and%20ecosystem%20roadmap.md) | The generation gaps the study ranked. |
| #1000, #578, #254, #964 | History above. |

## Scope

**In:** `sample_next_tokens`; `sample_next_token` delegating to it; tensor histories in `RepetitionPenalty` and `apply_chain`; the per-row temperature guard; the `TokenHistory` alias; exports, catalog, docs and CHANGELOG.

**Out:**
- A refusal of an all-`-inf` row (proposed in the post-training notes, G1): not adopted, because `sample_next_token` returns its argmax today and the one-row path must stay bit-identical.
- Per-row generators: one generator per batch, as above.
- Widening the `token_history` hints of `LogitsChain.apply` and `OrderedLogitsPipeline.__call__`, and any change to `logits_chain.py` or `pipeline.py`: left to #1000.
- Using the batched primitives in a decoding loop: FEAT-166.

## Dependencies

**Blocked by:** none.

**Blocks:** FEAT-166.

**Related:** #1000 (open; option A and option B both compatible, as described under History), #578, #254, #964.
