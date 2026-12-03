---
id: FEAT-154
title: "[FEAT-154] Add an on_batch_end callback hook"
labels: ["enhancement", "area: training", "priority: P2", "roadmap: 2026-12-03"]
sources: ["LT top-10 item 1", "AB §14 P-STEP-HOOKS"]
depends_on: ["FEAT-153"]
related_issues: [540, 768]
status: READY
---

**Category:** Training · **Priority:** P2 · **Size:** S · **Evidence:** read at `747ac31` (develop); re-checked at `a237f15`

## Summary

FEAT-154: A `Callback` sees training only at epoch and update boundaries; nothing fires per training batch, so per-batch logging, throughput meters and loss-spike checks need a custom step function. Add `Callback.on_batch_end(ctx, batch_idx, record)`, called after every training batch (microbatch) on every path of `NNModel.train` and `Trainer.train`, with the batch's recorded values.

## Context

**What happens today.** `Callback` has `on_train_begin`, `on_epoch_begin`, `on_epoch_end`, `on_train_end`, `on_optimizer_update` and `checkpoint_transforms` (`src/nnx/nn/callbacks.py`). After each batch `NNModel._train_impl` only appends the record and advances counters:

```python
                    records.append(
                        NNIterationDataPoint(
                            iter_idx=idx_iter,
                            epoch_idx=idx_epoch,
                            batch_idx=idx_batch,
                            train_edp=train_edp,
                            lr=lr_used if lr_used is not None else recorded_lr(optimizer),
                            update_count=engine.commits if engine is not None else None,
                        )
                    )

                    idx_iter += 1
                    tqdm_bar.update(1)
```

**Why it matters.** The roadmap study ranks per-step callback hooks first among missing loop features ([libraries_training_frameworks.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/libraries_training_frameworks.md), "Top 10 features", item 1: Lightning has 36 hooks, Hugging Face `Trainer` 16 events, NNx 5). FEAT-153 covers the per-update hook; this ticket adds the per-batch one. `NNIterationDataPoint` records are already detached Python values, so the hook adds no device sync.

**History.** #540 held an update listener's error under DDP until the batch's stop gather; #768 agreed `ddp_listening` once per epoch start. A per-batch hook under DDP needs the same treatment, because a writer-only callback that raises on rank 0 would otherwise leave the other ranks waiting for the process-group timeout. FEAT-153 adds `hooked` and the held-error path for `on_optimizer_update`; this ticket extends both.

**Background for the worker.**
- `NNEvaluationDataPoint` (`train_edp`): the batch's record as the step returned it (loss, accuracy, metrics, `count`); under DDP the default step returns the global batch's record, identical on every rank.
- Microbatch: one batch from the train loader. With `accumulate_grad_batches=k`, `k` microbatches make one optimizer update; `on_batch_end` fires for each of them, `on_optimizer_update` once per update.
- `Callback.distributed`: `"all"` runs on every rank and must not write files; `"writer"` runs on the writer rank only and must not change control flow; `"unsupported"` is refused under DDP; `None` is refused under DDP.
- `listener_errors` / `ddp_listening` (`NNModel._train_impl`): under DDP, errors raised by update listeners (and, after FEAT-153, by `on_optimizer_update`) are appended to `listener_errors` and agreed at the batch's stop gather, which runs only when `ddp_listening` is true.
- From FEAT-153: `hooked` (any callback overriding `on_optimizer_update`), `_refuse_update_stop(ctx)` in `trainer.py`.

**Proposal.**

1. `src/nnx/nn/callbacks.py`, `Callback`: add after `on_epoch_end`:

   ```python
       def on_batch_end(self, ctx: _CallbackContext, batch_idx: int, record: NNEvaluationDataPoint) -> None:
           """Called after every training batch (microbatch) of every training
           path — the default step, a ``train_step_fn``, an objective run and
           ``Trainer`` — with the batch's index in its epoch and the record the
           step returned (detached values; under ``distributed=DDP()`` the
           global batch's, identical on every rank). ``ctx.epoch`` is the
           epoch. It runs after the record is appended and before a mid-epoch
           stop is decided."""
   ```
   Import `NNEvaluationDataPoint` under the existing `TYPE_CHECKING` block: `from .params.nn_evaluation_data_point import NNEvaluationDataPoint`. Add, next to FEAT-153's `_hooks_updates`:

   ```python
   def _hooks_batches(callback: Any) -> bool:
       """Whether ``callback``'s type overrides ``Callback.on_batch_end`` (FEAT-154)."""
       hook = getattr(type(callback), "on_batch_end", None)
       return callable(hook) and hook is not Callback.on_batch_end
   ```
   In the module docstring of `callbacks.py` (L3-L4, wrapped over two lines), replace the hook list "(on_train_begin, on_epoch_begin, on_epoch_end, on_train_end)" with "(on_train_begin, on_epoch_begin, on_batch_end, on_epoch_end, on_train_end, on_optimizer_update)", re-wrapped at the same width.

2. `src/nnx/nn/nn_model.py`: add next to `_dispatch_update`:

   ```python
   def _dispatch_batch_end(
       callbacks: Sequence[Any], ctx: Any, batch_idx: int, record: Any, held: Optional[list[BaseException]]
   ) -> None:
       """Deliver one training batch's record to every ``on_batch_end``
       (FEAT-154). With ``held`` (under DDP), the first error is appended
       there for the batch's stop gather (#540) and the rest are skipped."""
       for callback in callbacks:
           hook = getattr(callback, "on_batch_end", None)
           if not callable(hook):
               continue
           if held is None:
               hook(ctx, batch_idx, record)
               continue
           try:
               hook(ctx, batch_idx, record)
           except Exception as error:
               held.append(error)
               return
   ```

3. `NNModel._train_impl`:
   - Next to FEAT-153's `hooked`, add `batch_hooked = any(_hooks_batches(cb) for cb in normalized_callbacks)` (import `_hooks_batches` with `_hooks_updates`).
   - In the DDP epoch-start agreement, the agreed value becomes `bool(ctx.update_listeners) or hooked or batch_hooked`.
   - After `tqdm_bar.update(1)` and before `if ddp is not None and ddp_listening:`, add:

     ```python
                     if batch_hooked:
                         _dispatch_batch_end(
                             normalized_callbacks, ctx, idx_batch, train_edp, listener_errors if ddp_listening else None
                         )
     ```
     A held error is then agreed by the stop gather that follows on every rank. A `"writer"` callback is only in the writer's `normalized_callbacks`, as for every other hook.

4. `src/nnx/trainer/trainer.py`, `Trainer._train_impl`: compute `batch_hooked` the same way after `normalized_callbacks` is known, and directly after the batch's `records.append(...)` add:

   ```python
                     if batch_hooked:
                         _dispatch_batch_end(normalized_callbacks, ctx, idx_batch, train_edp, None)
                         _refuse_update_stop(ctx)  # Trainer has no update-boundary stop
   ```
   (import `_dispatch_batch_end` from `..nn.nn_model`; `Trainer` refuses multi-rank runs, so nothing is held).

5. `docs/concepts.md` §5 (Callbacks): in the hook list sentence (line 631) add `on_batch_end(ctx, batch_idx, record)` after `on_epoch_begin`, and append: "`on_batch_end` fires after every training batch (each microbatch under gradient accumulation) on every training path, with the batch's record; it adds no device sync. Under DDP an `"all"` callback sees the global record on every rank, and an error from any rank's hook is agreed at that batch, as an update listener's is." Run `uv run python -m scripts.docs.build_api_reference` (`Callback` is in `docs/api.md`).

6. `CHANGELOG.md`, `[Unreleased]` → `### Added`: ``- **`Callback.on_batch_end(ctx, batch_idx, record)`.** Fires after every training batch in `NNModel.train` and `Trainer.train`, on every training path, with the batch's recorded values.``

**Worker setup.** Branch from `develop` after FEAT-153 merges. `uv sync --frozen --all-extras` installs torch and every extra the tests need.

## Acceptance criteria

- [ ] New `tests/test_batch_end_hook.py` (the 8-batch `FEED_FWD` setup of `tests/test_update_hooks.py`; a callback recording `(ctx.epoch, batch_idx, record.loss)`). Check: `uv run pytest tests/test_batch_end_hook.py -q`
  - `test_the_default_step_reports_every_batch`: 2 epochs → 16 calls, `batch_idx` 0..7 per epoch, each `record.loss == run.idps[i].train_edp.loss`.
  - `test_accumulation_reports_every_microbatch`: `accumulate_grad_batches=2` → 8 calls per epoch while `on_optimizer_update` fires 4 times.
  - `test_step_functions_and_objectives_report_every_batch`: a `train_step_fn` and `supervised_objective()` each give 8 calls per epoch.
  - `test_trainer_reports_every_batch`: `Trainer` with a step function, 8 calls per epoch; a callback setting `ctx.stop_at_update` in `on_batch_end` raises `ValueError` matching `stop_at_update`.
  - `test_a_mid_epoch_stop_from_on_batch_end`: `NNModel.train`, a callback setting `ctx.stop_at_update = True` at `batch_idx == 3` of epoch 1 stops after that batch, and epoch 1 is discarded (`len(run.idps) == 8`).
- [ ] DDP: `tests/ddp_scenarios.py` scenario `batch_end` (2 ranks, gloo, `parity` model): an `"all"` callback records `record.loss` per batch on both ranks, identical to each other; a `"writer"` callback raising in `on_batch_end` at batch 2 makes both ranks raise the agreed error. Each `except` the scenario adds ends with the comment `# recorded for the test`, never `# noqa: BLE001` (ruff does not select the BLE rules, and FEAT-143 (#1145) removes those markers). `tests/test_ddp_adapter.py::test_on_batch_end_is_global_and_agreed`. Check: `uv run pytest tests/test_ddp_adapter.py -q -k batch_end`
- [ ] Written first: the new tests fail on `develop` plus FEAT-153 (the hook is never called). Check: `uv run pytest tests/test_batch_end_hook.py -q` on that base with only the tests added
- [ ] Existing callback, trainer and DDP collective-count tests pass; `test_each_default_step_takes_one_verdict_gather_and_one_records_gather` is unchanged because its scenario registers no hooked callback. Check: `uv run pytest tests/test_callbacks.py tests/test_trainer.py tests/test_ddp_adapter.py -q`
- [ ] Docs regenerated and consistent. Check: `uv run python -m scripts.docs.build_api_reference && uv run python -m scripts.docs.build_docs --check`
- [ ] The CHANGELOG bullet is under `[Unreleased]` → `### Added`. Check: `grep -n "Callback.on_batch_end" CHANGELOG.md`
- [ ] `uv run ruff check src/ tests/ examples/ scripts/` and `uv run ruff format --check src/ tests/ examples/ scripts/` pass. Check: `uv run ruff check src/ tests/ examples/ scripts/ && uv run ruff format --check src/ tests/ examples/ scripts/`
- [ ] `uv run pyright --warnings` passes. Check: `uv run pyright --warnings`

## Evidence

| Location | What it shows |
|---|---|
| [callbacks.py L34-L71](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/callbacks.py#L34-L71) | `Callback` hooks and the `distributed` contract; no per-batch hook |
| [nn_model.py L5856-L5894](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L5856-L5894) | batch loop: step, record, counters, DDP stop gather |
| [nn_model.py L5807-L5820](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L5807-L5820) | per-epoch `ddp_listening` agreement (#768) |
| [nn_model.py L6916-L6922](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L6916-L6922) | `_dispatch_update`, the pattern the new dispatcher follows |
| [trainer.py L831-L862](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/trainer/trainer.py#L831-L862) | `Trainer` batch loop |
| [libraries_training_frameworks.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/libraries_training_frameworks.md) | top-10 item 1: per-step hooks, `on_train_batch_end(ctx, batch_idx, step)` sketch |
| [nnx_mapping_architecture_b.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_architecture_b.md) | §14 P-STEP-HOOKS |
| #540, #768 | held DDP errors; per-epoch listening agreement |

## Scope

**In:** `Callback.on_batch_end` on every path of both loops; DDP agreement and held errors; docs; tests.

**Out:** `on_batch_begin`, `on_before_backward`, `on_before_optimizer_step`, `on_validation_end`, `on_exception` (the study's other sketched hooks; no ticket yet); per-update hooks (FEAT-153); EMA (FEAT-160).

## Dependencies

**Blocked by:** FEAT-153.
**Blocks:** FEAT-079 (#928) (it extracts helpers from `_train_impl` as this ticket leaves it), FEAT-095 (#944) (it hoists the `_hooks_batches` import this ticket adds to `_train_impl`).
**Related:** #540, #768, FEAT-143 (#1145) (it removes the inert `# noqa: BLE001` markers from `tests/ddp_scenarios.py` after this ticket lands).
