---
id: FEAT-151
title: "[FEAT-151] Read all of a microbatch's loss terms from the device in one transfer"
labels: ["enhancement", "area: training", "priority: P2", "roadmap: 2026-12-03"]
sources: ["GA Q5 (P-AMP A5)", "PERF §2 (host syncs)"]
depends_on: []
related_issues: [214, 576]
status: READY
---

**Category:** Training · **Priority:** P2 · **Size:** S · **Evidence:** read at `747ac31` (develop); re-checked at `a237f15`

## Summary

FEAT-151: The objective engine reads each `LossTerm` numerator from the device with its own `float()` call, one host-device sync per term per microbatch. Reading once per window is not possible without changing the record contract (every built-in objective records each microbatch's loss, and the non-finite guard checks each microbatch before its backward). This ticket does the part that keeps every recorded value and every refusal identical: read all of a microbatch's terms in one transfer, so a k-term objective pays one sync per microbatch instead of k.

## Context

**What happens today.** Each term reads itself (`src/nnx/objectives.py`, `LossTerm`):

```python
    @cached_property
    def _numerator_value(self) -> float:
        # Read from the device once per term: the engine, ``value`` and
        # ``ObjectiveResult.loss`` all reuse it.
        return float(self.numerator.detach())
```

and the engine's guard reads every term before any backward (`src/nnx/_update_engine.py`, `UpdateEngine.accumulate`):

```python
        for term in terms:
            value = term._numerator_value  # one host sync per term, cached on the term
            if not math.isfinite(value):
                if self.nonfinite == "fail":
                    raise FloatingPointError(
```

`ObjectiveResult.loss()` walks the terms one by one (`term.value` → `_numerator_value`).

**Why it matters.** On a GPU each `float()` stalls the host until the device queue drains. A two-term objective (`kd_objective`: `"distillation"` and `"supervised"`) pays two stalls per microbatch, a three-term user objective three. The roadmap study ([nnx_mapping_generative_a.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_generative_a.md), Q5 item A5; [performance_avenues.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/performance_avenues.md) §2 "Host reads in the step") asked to keep the detached tensors and read once per window.

**Where the study's proposal stops.** Reading once per window would change behaviour, so this ticket does not do it:
- Every built-in objective builds its per-microbatch record from the term value inside the objective, before the engine sees the terms (`SupervisedObjective` and `CausalLMObjective` use `term.value`; `KDObjective` and offline distillation use `ObjectiveResult(terms).loss()`; diffusion and JEPA read `term.value`). The loop then fills a record's missing loss from `result.loss()` (`_objective_microbatch`).
- The non-finite guard (`nonfinite="fail"`) refuses a microbatch **before** its backward ("nothing was stepped"), and a non-finite microbatch skips the detached-term refusal. Deferring the check to the window end changes both.
So one read per microbatch is the floor while records stay per microbatch. The NaN check stays exactly where it is (`UpdateEngine.accumulate`, before any backward of that microbatch) and refuses exactly the same cases.

**History.** #214 (FEAT-004) introduced the engine and the cached per-term read. #576 made the engine's gradient buffers in place; it did not touch the reads. `tests/test_objective_engine.py::test_each_term_is_read_from_the_device_once` pins today's count (two `float()` calls for two terms) and is rewritten below.

**Background for the worker.**
- `LossTerm(name, numerator, denominator, reduction, weight)`: one named part of an objective's loss; `numerator` is a one-element tensor (checked in `__post_init__`). The dataclass is frozen, but `functools.cached_property` stores its value in the instance `__dict__` under the attribute name, so writing `term.__dict__["_numerator_value"]` fills the cache.
- `ObjectiveResult(terms, record)`: an objective's output; `loss()` is the weighted sum of the trained terms' values.
- `UpdateEngine.accumulate(terms)`: per microbatch, checks finiteness, sums numerators per term into the window, and back-propagates.
- Bit identity: `torch.stack` of same-dtype one-element tensors keeps the dtype, and `Tensor.tolist()` converts each element to a Python float exactly as `float()` does (both widen to double without rounding). Terms of different devices or dtypes are read in separate groups, so no dtype promotion happens. `torch.stack`, `Tensor.reshape` and `Tensor.tolist` all exist at the torch floor (2.4).

**Proposal.**

1. `src/nnx/_update_engine.py`: add above `check_nonfinite_policy`:

   ```python
   def read_numerators(terms: Iterable[Any]) -> None:
       """Read every unread ``LossTerm`` numerator in ``terms`` from its device
       in one transfer per (device, dtype), and cache each value on its term
       as ``_numerator_value`` (FEAT-151). The values equal ``float()`` of each
       numerator bit for bit: the stack keeps the dtype, and ``tolist()``
       converts each element exactly as ``float()`` does."""
       groups: dict[tuple[torch.device, torch.dtype], list[Any]] = {}
       for term in terms:
           if "_numerator_value" not in term.__dict__:
               numerator = term.numerator
               groups.setdefault((numerator.device, numerator.dtype), []).append(term)
       for group in groups.values():
           values = torch.stack([term.numerator.detach().reshape(()) for term in group]).tolist()
           for term, value in zip(group, values, strict=True):
               term.__dict__["_numerator_value"] = float(value)
   ```
   (`Iterable` is already imported from `collections.abc` in this module.) It stays private to NNx: not added to any `__all__`.

2. Same file, `UpdateEngine.accumulate`: directly before `for term in terms:` add `read_numerators(terms)  # one host sync per microbatch, cached on the terms (FEAT-151)`, and change the loop's first line to `value = term._numerator_value` (drop the old trailing comment). Nothing else in `accumulate` moves.

3. `src/nnx/objectives.py`:
   - Import it: `from ._update_engine import REDUCTIONS, UpdateEvent, check_nonfinite_policy, read_numerators`.
   - `ObjectiveResult.loss()`: first line of the body becomes `read_numerators(self.terms)  # one host sync for every term (FEAT-151)`.
   - `LossTerm._numerator_value`: keep the property; extend its comment to `# ... all reuse it. read_numerators fills it for a microbatch's terms in one transfer (FEAT-151).`

4. `CHANGELOG.md`, `[Unreleased]` → `### Changed`: `- **An objective's loss terms are read from the device in one transfer per microbatch.** A k-term objective paid k host syncs per microbatch; it now pays one. Recorded values, the non-finite check and its errors are unchanged.`

**Worker setup.** Branch from `develop`. `uv sync --frozen --all-extras` installs torch and every extra the tests need.

## Acceptance criteria

- [ ] New `tests/test_term_reads.py`. Check: `uv run pytest tests/test_term_reads.py -q`
  - `test_a_microbatch_s_terms_are_read_in_one_transfer`: three terms on one leaf `x = torch.tensor([1., 2., 3.], requires_grad=True)` — `("a", x.sum(), 3, "mean")`, `("b", (x * x).sum(), 3, "mean", weight=0.5)`, `("c", x.max(), None, "sum", weight=2.0)`. With `torch.Tensor.tolist` monkeypatched to record each call's shape and `torch.Tensor.__float__` monkeypatched to raise, `ObjectiveResult(terms).loss() == 2.0 + 0.5 * (14.0 / 3) + 2.0 * 3.0`, exactly one `tolist` call of shape `(3,)` happened, and reading `term.value` afterwards adds none.
  - `test_batched_reads_equal_float_bit_for_bit[float32|bfloat16|float64]`: 64 summed terms from `torch.randn(64, generator=seed 0) * 1e3` cast to the dtype; after `read_numerators`, each cached value `==` `float(numerator)`.
  - `test_terms_of_different_dtypes_are_read_per_dtype`: a float64 `0.1` and a float32 `0.1` term keep `0.1` and `float(torch.tensor(0.1))` respectively.
- [ ] Written first: the new file fails on `develop` (it imports `read_numerators`). Check: `uv run pytest tests/test_term_reads.py -q` on `develop` with only the test added reports a collection error
- [ ] `tests/test_objective_engine.py::test_each_term_is_read_from_the_device_once` rewritten: also monkeypatch `torch.Tensor.tolist` to count calls; assert `len(reads) == 0` (no `float()` read) and exactly one `tolist` call for the two terms across `result.loss()`, `term.value`, `engine.accumulate(...)` and a second `result.loss()`. Check: `uv run pytest tests/test_objective_engine.py -q -k read_from_the_device`
- [ ] Recorded values are bit-identical: a KD run (`kd_objective(teacher, alpha=0.3)`, 7 batches of 5 rows, `accumulate_grad_batches=2`, 2 epochs, seeds 0/1) and a `supervised_objective()` run record the same `repr` of every `train_edp.loss`, `accuracy` and `error` before and after the change; add it as `tests/test_term_reads.py::test_kd_records_are_unchanged` comparing against values computed with the per-term `float()` path (monkeypatch `nnx._update_engine.read_numerators` and `nnx.objectives.read_numerators` to a no-op for the reference run). Check: `uv run pytest tests/test_term_reads.py -q -k unchanged`
- [ ] The objective suites pass unchanged. Check: `uv run pytest tests/test_objective_engine.py tests/test_objective_resume.py tests/test_offline_distillation.py tests/test_jepa_objective.py tests/test_diffusion_objective.py tests/test_causal_lm_task.py -q`
- [ ] The CHANGELOG bullet is under `[Unreleased]` → `### Changed`. Check: `grep -n "read from the device in one transfer per microbatch" CHANGELOG.md`
- [ ] `uv run ruff check src/ tests/ examples/ scripts/` and `uv run ruff format --check src/ tests/ examples/ scripts/` pass. Check: `uv run ruff check src/ tests/ examples/ scripts/ && uv run ruff format --check src/ tests/ examples/ scripts/`
- [ ] `uv run pyright --warnings` passes. Check: `uv run pyright --warnings`

## Evidence

| Location | What it shows |
|---|---|
| [objectives.py L139-L151](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/objectives.py#L139-L151) | `_numerator_value`: one `float()` per term; `value` reads it |
| [objectives.py L193-L199](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/objectives.py#L193-L199) | `ObjectiveResult.loss()` reads term by term |
| [objectives.py L316-L339](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/objectives.py#L316-L339) | `SupervisedObjective` records each microbatch from `term.value` |
| [objectives.py L445-L465](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/objectives.py#L445-L465) | `KDObjective` records each microbatch from `ObjectiveResult(terms).loss()` |
| [_update_engine.py L205-L243](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/_update_engine.py#L205-L243) | `accumulate`: per-term read and the non-finite check before any backward |
| [nn_model.py L3122-L3147](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L3122-L3147) | `_objective_microbatch` fills each record's loss from `result.loss()` |
| [monitors.py L1005-L1016](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/monitors.py#L1005-L1016) | the epoch summary reuses the cached `_numerator_value` |
| [test_objective_engine.py L686-L702](https://github.com/thekaveh/NNx/blob/747ac31/tests/test_objective_engine.py#L686-L702) | enshrining test: two `float()` reads for two terms |
| [nnx_mapping_generative_a.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_generative_a.md) | Q5 A5: "a host-device sync per term"; proposes one read per window |
| [performance_avenues.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/performance_avenues.md) | §2 host reads in the step, including "one host sync per term" |
| #214, #576 | engine origin; in-place term buffers |

## Scope

**In:** one transfer per microbatch for an objective's terms in the engine and in `ObjectiveResult.loss()`; tests; CHANGELOG.

**Out:** one read per window (needs window-level records and a deferred non-finite check: a separate decision, not planned); the LM task's other per-microbatch syncs (`token_sums`, input checks); the default step's host reads (FEAT-144 and the PERF items).

## Dependencies

**Blocked by:** none.
**Blocks:** FEAT-152 (plan order: lands first; the two touch neighbouring lines of `_objective_microbatch` and `objectives.py`).
**Related:** #214, #576.
