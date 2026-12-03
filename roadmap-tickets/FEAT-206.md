---
id: FEAT-206
title: "[FEAT-206] Gather confusion counts instead of outputs under DDP"
labels: ["enhancement", "area: execution", "priority: P3", "roadmap: 2026-12-03"]
sources: ["PERF §3 rank 15", "PERF §4 large-scale item 1", "PERF §2 (DDP)"]
depends_on: ["FEAT-144"]
related_issues: [576, 503]
status: READY
---

**Category:** Execution · **Priority:** P3 · **Size:** M · **Evidence:** read at `747ac31` (develop); re-checked at `a237f15`; measured in the roadmap study at `5235014`

## Summary

FEAT-206: Under `distributed=DDP()` every default-step batch gathers every rank's outputs, targets, predictions and validity masks to all ranks (one `all_gather_object` of pickled tensors), only to build a classification record that confusion counts determine exactly. When no `extra_metrics` and no output-based training metric need the arrays, gather each rank's bounded confusion counts in that same records gather instead, merge them in rank order, and build the identical global record from them.

## Context

**What happens today.** `_global_records` (`src/nnx/nn/nn_model.py`) ships the full tensors:

```python
    parts = ddp.gather(
        (
            _cpu(terms.output),
            _cpu(terms.target),
            _cpu(terms.prediction),
            _cpu(terms.valid),
            loss,
            terms.normalization_weight,
            window,
        )
    )
```

and `default_train_step` builds the record from the concatenation (`torch.cat` in rank order): `adapter.accumulator(...).update(output, target, valid)` for a task model, `_classification_edp_for_loss(...)` for a task-free one.

**Why it matters.** The payload grows with batch size × classes (the module docstring of `nnx.distributed` warns it is "sized for supervised models, not for huge vocabularies") and is pickled, copied to the CPU and unpickled on every rank every step. The roadmap study lists it as performance avenue 15, "DDP efficiency: removes O(outputs) all-gather per step … gather bounded metric counts (not outputs)", and as the first large-scale item ([performance_avenues.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/performance_avenues.md) §3 table rank 15, §4 item 1). DEC-031's recommended option keeps single-node DDP and makes it cheaper through this ticket.

**Why a gather, not the study's all-reduce.** The study sketched "gather `cm` (C×C counts) and `(loss_sum, n)` with one `all_reduce`". An all-reduce needs a fixed-size tensor known on every rank in advance; NNx's `ConfusionCounts` grows with the labels actually seen (a rank may see classes another never does), and the step already pays exactly one records gather, which also carries the window weight W (#576). Swapping that gather's tensor payload for the counts keeps the step at two `all_gather_object` calls and zero `all_reduce`, which `tests/test_ddp_adapter.py::test_each_default_step_takes_one_verdict_gather_and_one_records_gather` pins.

**Records stay identical.** Counts are integers, so merging them in any order is exact, and the scores computed from them equal scikit-learn's over the concatenated labels bit for bit (FEAT-144's premise). A local check at `747ac31` merged random per-rank splits (2–4 ranks, 2–40 classes, 0–20 rows each) and compared `record_scores` of the merged counts with `classification_edp` over the concatenation: 2996 cases, 0 mismatches. The loss and the window weight keep their current scalar path.

**History.**
- #576 merged the window weight W into the records gather and pinned two gathers per step; this ticket keeps that count.
- #503 defined the global loss of masked and additive (sum-reduction) ranks; the scalar part of the gather and its arithmetic are reused unchanged.

**Background for the worker.**
- `ddp.gather(obj)`: `torch.distributed.all_gather_object` of a picklable object; returns the list of every rank's object in rank order. `ConfusionCounts` uses `__slots__` and NumPy arrays and pickles as is.
- `ConfusionCounts` (`src/nnx/_confusion.py`): per-class true / predicted / true-positive counts; `update(target, prediction)`, `merge(other)`, `count`; `record_scores(counts) -> (accuracy, precision, recall, f1)` (macro, `zero_division=0`).
- `_CategoricalAdapter` (`src/nnx/tasks.py` L564): the adapter `task_adapter` returns for `TaskSpec.categorical`. `_counted_records` checks this class, not `adapter.kind`: another `TaskAdapter` subclass may declare `kind = "categorical"` with an accumulator that holds no `ConfusionCounts`, so it keeps the outputs gather.
- `_CategoricalCounts` (`src/nnx/tasks.py`): the categorical task's bounded accumulator (`adapter.accumulator(bounded=True)`), holding `_counts: ConfusionCounts` and `count`; its `result(loss=...)` gives the task record.
- `_classification_metric_tensors(loss_fn, target, prediction)`: for `CrossEntropyLoss` / `NLLLoss` with class targets, drops `ignore_index` positions; returns integer label tensors.
- `_TrainEpochSummary.observe(target, output, valid, loss_weight, error_weight)`: per batch, feeds output-based training metrics (`self._metrics`, empty unless `params.metrics` declares training metrics) and remembers the two weights.
- FEAT-144 makes `NNEvaluationDataPoint.of` (with `average="macro"`) score integer class labels and 0/1 indicator rows from `nnx._confusion` counts (`label_counts`, `record_scores`) instead of scikit-learn, with identical values. So after FEAT-144 the outputs-gather path already scores the concatenated labels from counts; this ticket only moves the counting before the gather.

**Proposal.**

1. `src/nnx/monitors.py`, `_TrainEpochSummary`: add

   ```python
       @property
       def observes_outputs(self) -> bool:
           """Whether a declared training metric needs each batch's outputs (FEAT-206)."""
           return bool(self._metrics._specs)

       def observe_weights(self, loss_weight: Optional[float], error_weight: Optional[float] = None) -> None:
           """:meth:`observe` for a batch whose outputs no training metric needs
           (FEAT-206): only its loss and error denominators."""
           self._pending = (loss_weight, error_weight)
   ```

2. `src/nnx/nn/nn_model.py`: split the scalar half out of `_global_records` so both gathers share it. Add:

   ```python
   def _global_loss(
       parts: Sequence[tuple[Any, ...]], terms: _StepLossTerms
   ) -> tuple[Optional[float], Optional[float], tuple[float, int]]:
       """The global display loss, total loss weight and window ``(W, additive
       ranks)`` from every rank's ``(loss, normalization_weight, window)``
       triple — the scalar half of the records gather (#503, #576)."""
   ```
   Its body is the current `_global_records` code from `weights = [part[5] for part in parts]` through the computation of `display`, reading each part's three scalars as `part[0]`, `part[1]`, `part[2]` instead of `part[4]`, `part[5]`, `part[6]`, and returning `display, total, (window_weight, additive_ranks)`. `_global_records` gathers `(output, target, prediction, valid, (loss, weight, window))` (the scalars nested as the last element) and calls `_global_loss([part[4] for part in parts], terms)`. Its results are unchanged.

3. Same file, add the counted path:

   ```python
   def _counted_records(model: Any, adapter: Any, ctx: TrainStepContext) -> bool:
       """Whether the default step's global record can come from gathered
       confusion counts instead of gathered outputs (FEAT-206): a categorical
       task driven by NNx's ``_CategoricalAdapter``, or a task-free
       CrossEntropyLoss / NLLLoss model, with no
       extra_metrics and no training metric that reads outputs. Every rank
       decides alike: the inputs are the same on every rank."""
       if ctx.extra_metrics or (ctx.epoch_summary is not None and ctx.epoch_summary.observes_outputs):
           return False
       if adapter is not None:
           return isinstance(adapter, _CategoricalAdapter)
       return isinstance(model.loss_fn, (torch.nn.CrossEntropyLoss, torch.nn.NLLLoss))


   def _rank_counts(model: Any, adapter: Any, terms: _StepLossTerms) -> ConfusionCounts:
       """This rank's confusion counts of one default-step batch (FEAT-206)."""
       counts = ConfusionCounts()
       if adapter is not None:
           assert terms.valid is not None
           valid = terms.valid
           if bool(valid.any()):
               counts.update(
                   terms.target[valid].detach().cpu().numpy(), terms.output[valid].argmax(dim=1).detach().cpu().numpy()
               )
           return counts
       assert terms.prediction is not None
       target, prediction = _classification_metric_tensors(model.loss_fn, terms.target, terms.prediction)
       counts.update(target.detach().cpu().numpy(), prediction.detach().cpu().numpy())
       return counts


   def _global_counts(
       ddp: Any, model: Any, adapter: Any, terms: _StepLossTerms, accumulation_state: Optional[GradientAccumulationState]
   ) -> tuple[ConfusionCounts, Optional[float], Optional[float], tuple[float, int]]:
       """The records gather with each rank's confusion counts in place of its
       outputs (FEAT-206): the merged counts (rank order), the display loss,
       the total loss weight and the global window — every value identical on
       every rank."""
       parts = ddp.gather((_rank_counts(model, adapter, terms), _rank_scalars(terms, accumulation_state)))
       merged = ConfusionCounts()
       for counts, _ in parts:
           merged.merge(counts)
       display, total, window = _global_loss([scalars for _, scalars in parts], terms)
       return merged, display, total, window
   ```
   where `_rank_scalars(terms, accumulation_state)` is the existing `(loss, terms.normalization_weight, window)` triple from `_global_records`, moved into a helper both functions call. Import `ConfusionCounts` and `record_scores` from `.._confusion` at module top, and add `_CategoricalAdapter` to the existing tasks import (L102), which becomes `from ..tasks import TaskAdapter, _bounded_extra_metrics_error, _CategoricalAdapter, _check_step_task, task_adapter` (ruff's order).

4. `default_train_step`, replace the DDP records branch and the record build:

   ```python
       counted: Optional[ConfusionCounts] = None
       global_window = (0.0, 0)
       if ddp is None:
           record_terms = terms
       elif _counted_records(model, adapter, ctx):
           counted, loss_value, total, global_window = _global_counts(ddp, model, adapter, terms, accumulation_state)
           record_terms = replace(terms, normalization_weight=total)
       else:
           record_terms, loss_value, global_window = _global_records(ddp, terms, accumulation_state)

       if ctx.epoch_summary is not None:
           if counted is not None:
               ctx.epoch_summary.observe_weights(
                   record_terms.normalization_weight, None if adapter is not None else float(counted.count)
               )
           else:
               _observe_epoch_summary(ctx.epoch_summary, model, record_terms, adapter)
   ```
   (`_StepLossTerms` is a dataclass; `replace` is already imported from `dataclasses`.) After the update block, before the existing record build, add:

   ```python
       if counted is not None:
           return _counted_record(counted, adapter, loss_value, record_terms.normalization_weight)
   ```
   with

   ```python
   def _counted_record(
       counts: ConfusionCounts, adapter: Any, loss: Optional[float], loss_weight: Optional[float]
   ) -> NNEvaluationDataPoint:
       """The global batch's record from merged confusion counts (FEAT-206),
       equal to the record built from the gathered outputs."""
       if adapter is not None:
           accumulator = adapter.accumulator(bounded=True)
           accumulator._counts, accumulator.count = counts, counts.count
           return accumulator.result(loss=loss if loss_weight != 0 else None)
       if not counts.count:
           return NNEvaluationDataPoint(loss=loss)
       accuracy, precision, recall, f1 = record_scores(counts)
       edp = NNEvaluationDataPoint(accuracy=accuracy, f1=f1, recall=recall, precision=precision, extra={})
       return edp.with_loss(value=cast(float, loss)).with_error(value=float(1 - accuracy))
   ```
   (Read the loss weight from `record_terms`, not from `total`: `total` is assigned only in the counted branch, and pyright reports it as possibly unbound.) The empty branch mirrors the all-masked record that FEAT-142 (#1144) gives `_classification_edp_for_loss`, the non-empty branch mirrors `classification_edp`, and the task branch mirrors the existing `accumulator.result(loss=... if normalization_weight != 0 else None)`. `_agreed_step_checks` already refused an unscorable target on every rank before the backward, so no scoring check is repeated.

5. Docs:
   - `src/nnx/distributed.py` module docstring: replace "Global records cost one gather of every batch's outputs and targets per step, and validation gathers every scored output once — sized for supervised models, not for huge vocabularies." with "Global records cost one gather per step: of each rank's confusion counts for a categorical task or a task-free CrossEntropyLoss / NLLLoss model without ``extra_metrics`` or output-based training metrics, and of every batch's outputs and targets otherwise. Validation gathers every scored output once. The outputs gathers suit supervised models, not huge vocabularies."
   - `docs/architecture.md` (lines 182–184): replace "Each step gathers the batch's outputs and targets, and validation gathers every scored output once. That traffic suits supervised models, not models with huge outputs such as large-vocabulary logits." with "Each step gathers every rank's confusion counts (a categorical task or a task-free cross-entropy model without `extra_metrics` or output-based training metrics) or else the batch's outputs and targets, and validation gathers every scored output once. The outputs traffic suits supervised models, not models with huge outputs such as large-vocabulary logits."
   - Regenerate `docs/api.md` with `uv run python -m scripts.docs.build_api_reference` (the `nnx.distributed` module docstring is in it).

6. `CHANGELOG.md`, `[Unreleased]` → `### Changed`: ``- **DDP gathers confusion counts instead of outputs.** For a categorical task or a task-free cross-entropy model without `extra_metrics` or output-based training metrics, each default step gathers every rank's confusion counts, not its outputs and targets. Records are unchanged.``

**Worker setup.** Branch from `develop` after FEAT-144 and FEAT-142 (#1144) have merged. `uv sync --frozen --all-extras` installs torch and every extra the tests need. The DDP tests launch 2 CPU ranks with `torchrun` over gloo (`tests/test_ddp_adapter.py`, scenarios in `tests/ddp_scenarios.py`); they run in the `torchrun` xdist group.

## Acceptance criteria

- [ ] New `tests/test_ddp_counts.py` (single process, no torchrun). Check: `uv run pytest tests/test_ddp_counts.py -q`
  - `test_merged_rank_counts_equal_the_concatenated_record`: 3000 random cases (NumPy generator seed 0; 2–4 ranks; 2–40 classes; 0–20 rows per rank), skipping an all-empty case: `_counted_record(merged, None, 0.5, 1.0)` equals `classification_edp(Y=cat targets, Y_hat=cat predictions, loss=0.5)` field for field (`==` on the dataclass).
  - `test_merged_task_counts_equal_the_task_accumulator`: for `TaskSpec.categorical(5, ignore_index=-100)`, per-rank `_rank_counts` merged and passed to `_counted_record` equal `adapter.accumulator().update(cat output, cat target, cat valid)` then `.result(loss=0.5)`, including an all-masked global batch (`loss=None`, `status="empty"`).
  - `test_counted_records_are_off_with_extra_metrics_or_output_metrics`: `_counted_records` is false with `extra_metrics={"x": fn}`, with an epoch summary built from an output-based training metric, for a regression task, for a task-free `BCEWithLogitsLoss` model, and for an adapter of a `TaskAdapter` subclass (not `_CategoricalAdapter`) that declares `kind = "categorical"`; true for the `ddp_scenarios.model()` model and the categorical task model with neither.
- [ ] DDP parity: in `tests/ddp_scenarios.py` add a scenario `counted_records` that runs `collective_fit(task, accumulate)` for the four `COLLECTIVE_FITS` cases twice, once as shipped and once with `nnx.nn.nn_model._counted_records` monkeypatched to return `False` (the outputs gather), and stores both runs' `train_edp` loss, accuracy, f1, recall, precision and error lists. Each `except` the scenario adds ends with the comment `# recorded for the test`, never `# noqa: BLE001`: FEAT-143 (#1145)'s guard rejects that marker in `tests/`. Register it as an `elif name == "counted_records":` branch next to `elif name == "collectives":` (`ddp_scenarios.py` L1285), and launch it from a module-scoped fixture `counted_records` in `test_ddp_adapter.py` built like `collectives` (L466-L470). `tests/test_ddp_adapter.py::test_counted_records_equal_the_gathered_output_records` asserts the two lists are equal with `==` (bit for bit) on both ranks. Check: `uv run pytest tests/test_ddp_adapter.py -q -k counted_records`
- [ ] Payload: the same scenario wraps `torch.distributed.all_gather_object` inside `default_train_step` (as `CountedCollectives` does) and records whether any gathered object contains a `torch.Tensor`; the test asserts none does on the counted run and some do on the forced-outputs run. Check: `uv run pytest tests/test_ddp_adapter.py -q -k counted_records`
- [ ] Written first: on `develop` plus FEAT-144, `test_ddp_counts.py` fails to import `_counted_record`. Check: `uv run pytest tests/test_ddp_counts.py -q` on that base with only the tests added
- [ ] Existing DDP tests pass unchanged, including `test_two_ranks_match_the_global_batch_reference`, `test_every_rank_returns_the_same_run_and_records` and `test_each_default_step_takes_one_verdict_gather_and_one_records_gather` (still 2 `all_gather_object`, 0 `all_reduce` per step). Check: `uv run pytest tests/test_ddp_adapter.py -q`
- [ ] Docs regenerated and consistent. Check: `uv run python -m scripts.docs.build_api_reference && uv run python -m scripts.docs.build_docs --check`
- [ ] The CHANGELOG bullet is under `[Unreleased]` → `### Changed`. Check: `grep -n "DDP gathers confusion counts instead of outputs" CHANGELOG.md`
- [ ] `uv run ruff check src/ tests/ examples/ scripts/` and `uv run ruff format --check src/ tests/ examples/ scripts/` pass. Check: `uv run ruff check src/ tests/ examples/ scripts/ && uv run ruff format --check src/ tests/ examples/ scripts/`
- [ ] `uv run pyright --warnings` passes. Check: `uv run pyright --warnings`

## Evidence

| Location | What it shows |
|---|---|
| [nn_model.py L2124-L2187](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L2124-L2187) | `_global_records`: gathers outputs, targets, predictions, validity and the scalars |
| [nn_model.py L3287-L3297](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L3287-L3297) | `default_train_step` uses it under DDP and feeds the epoch summary |
| [nn_model.py L3364-L3378](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L3364-L3378) | record built from the concatenated tensors |
| [nn_model.py L1851-L1879](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L1851-L1879) | `_classification_edp_for_loss`: the task-free record, empty case included |
| [nn_model.py L2708-L2719](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L2708-L2719) | `_observe_epoch_summary` |
| [tasks.py L657-L680](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/tasks.py#L657-L680) | `_CategoricalCounts` |
| [_confusion.py L44-L142](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/_confusion.py#L44-L142) | `ConfusionCounts.update` / `merge` |
| [_confusion.py L227-L234](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/_confusion.py#L227-L234) | `record_scores` |
| [monitors.py L924-L976](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/monitors.py#L924-L976) | `_TrainEpochSummary.observe` |
| [distributed.py L63-L68](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/distributed.py#L63-L68) | documented cost of the outputs gather |
| [docs/architecture.md L182-L184](https://github.com/thekaveh/NNx/blob/747ac31/docs/architecture.md#L182-L184) | same cost in the architecture page |
| [test_ddp_adapter.py L473-L487](https://github.com/thekaveh/NNx/blob/747ac31/tests/test_ddp_adapter.py#L473-L487) | two gathers per step, pinned |
| [ddp_scenarios.py L454-L505](https://github.com/thekaveh/NNx/blob/747ac31/tests/ddp_scenarios.py#L454-L505) | `COLLECTIVE_FITS`, `CountedCollectives`, `collective_fit` |
| [performance_avenues.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/performance_avenues.md) | §3 rank 15 and §4 item 1: gather counts, not outputs |
| #576, #503 | window weight in the records gather; masked and additive ranks |

## Scope

**In:** counted records for categorical tasks and task-free CE / NLL models under DDP; the shared scalar helper; docs; tests.

**Out:** multilabel and regression tasks and task-free BCE (they keep the outputs gather; regression sums are floats whose order changes rounding); runs with `extra_metrics` or output-based training metrics; DDP validation (`_distributed_validation`, once per epoch); bf16 or `compile=` under DDP (DEC-031); replacing the agreement gather.

## Dependencies

**Blocked by:** FEAT-144, FEAT-142 (#1144) (it makes `_classification_edp_for_loss`'s all-masked record `NNEvaluationDataPoint(loss=loss)`, which `_counted_record`'s empty branch copies).
**Blocks:** none.
**Related:** #576, #503, DEC-031, FEAT-143 (#1145).

Assumes FEAT-144 provides: the default classification step's records equal to `record_scores` of confusion counts over the same labels (bit for bit with today's scikit-learn values), so the counted global record equals the single-process record; and `_CategoricalCounts` with its `_counts` and `count` attributes as at `747ac31`.
