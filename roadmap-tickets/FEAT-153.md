---
id: FEAT-153
title: "[FEAT-153] Fire on_optimizer_update on every training path and accept update listeners in Trainer"
labels: ["enhancement", "area: training", "priority: P1", "roadmap: 2026-12-03"]
sources: ["AA §5 (Does on_optimizer_update fire…)", "AB §14 P-STEP-HOOKS", "LT top-10 item 1"]
depends_on: []
related_issues: [928, 939, 768, 540, 214]
status: READY
---

**Category:** Training · **Priority:** P1 · **Size:** M · **Evidence:** read at `747ac31` (develop); re-checked at `a237f15`; measured in the roadmap study at `5235014`

## Summary

FEAT-153: `Callback.on_optimizer_update` fires only in objective runs. With the default step it fired 0 times over 8 committed updates, and `Trainer.train` refuses `ctx.update_listeners` outright. Dispatch `on_optimizer_update` from the update reporter that every non-objective path already calls (`ctx.report_update`), in `NNModel.train` and `Trainer.train`, and let `Trainer.train` call update listeners instead of refusing them.

## Context

**What happens today.** The hook is wired to the objective engine only (`src/nnx/nn/nn_model.py`, `NNModel._train_impl`):

```python
            if engine is not None:
                assert objective is not None
                # Committed updates are announced to every callback.
                engine.listeners.append(lambda event: _dispatch_update(normalized_callbacks, ctx, event))
                engine.listeners.append(lambda event: _announce_update())
```

The reporter the default step and step functions call announces to `ctx.update_listeners` only:

```python
                def __call__(self, *names: Any) -> None:
                    # A refused report is no update: refuse before the window
                    # closes, as Trainer checks its name first (#507).
                    refuse_optimizer_name(names)
                    resume_window.close()  # an update NNx sees: a resume's rollback window ends (#507)
                    clock_report(*names)
                    _announce_update()
```

`Trainer.train` refuses listeners after every callback dispatch (`src/nnx/trainer/trainer.py`, `_refuse_update_listeners`):

```python
    if ctx.update_listeners:
        raise ValueError(
            "a callback registered ctx.update_listeners, which Trainer.train does not deliver: use "
            "Callback.on_optimizer_update, or train with NNModel.train"
        )
```

and its step-function `report_update(name)` only advances the scheduler clock.

**Why it matters.** A callback that must act once per optimizer update (MoE bias balancing, QK-clip, EMA weights, per-update logging) needs two code paths today: `on_optimizer_update` for objective runs and a listener for the default step, and it cannot run under `Trainer` step functions at all. The roadmap study measured it ([nnx_mapping_architecture_a.md §5](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_architecture_a.md); script output [code/arch_a/05_moe_auxfree.out](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/arch_a/05_moe_auxfree.out)): objective run 48 calls for 48 updates; default step 0 calls over 8 updates; default step through `ctx.update_listeners` 8 calls; objective with `accumulate_grad_batches=2` 4 calls for 8 microbatches. FEAT-154 (`on_batch_end`) and FEAT-160 (EMA callback) build on this ticket.

**History.**
- #214 (FEAT-004) introduced `on_optimizer_update` with the objective engine; the docstring limits it to "a committed optimizer update of an objective run".
- #540 (FIX-072) made a listener's error under DDP "held until the batch's stop gather, which every rank reaches, and agreed there".
- #768 (DEC-014) chose to agree, at each epoch start, whether any rank listens (`ddp_listening`), so a listener registered in `on_epoch_begin` counts too. This ticket adds callbacks that override `on_optimizer_update` to that same agreement and holds their errors the same way.
- #928 (FEAT-079, open, P3) moves `_announce_update` and `_ReportUpdate` to module level (`_UpdateAnnouncer`, `_ReportUpdate(clock_report, resume_window, ctx, announcer, *, hooked)`) by pure extract-method. This ticket is written against `747ac31`. FEAT-079 (#928) lands after this ticket and rebases onto it; Proposal steps 3 and 4 edit the nested class where it stands on `develop`.
- #939 (FEAT-090, open) edits `trainer.py` (`_check_resume_horizons`, `_Optimization`); it does not touch the code below.

**Background for the worker.**
- *Committed update*: an optimizer step NNx counts. The default step reports it with `ctx.report_update()` after `optimizer.step()` (not for a masked window, not when a `GradScaler` skipped the step); a custom `train_step_fn` reports it the same way (`finalize_step` does it for you); the objective engine (`UpdateEngine.commit`) reports its own commits as `UpdateEvent`s.
- `ctx.report_update`: in `NNModel.train`, an instance of the nested class `_ReportUpdate`; calling it closes the resume rollback window, steps an `optimizer_update`-clock scheduler (`clock_report`) and runs `_announce_update()` (increments `ctx.committed_updates`, calls each `ctx.update_listeners` function). Its `listening` property tells the default step whether to judge a scaler step (`scaler_step(..., judge=listens(ctx.report_update))`).
- `UpdateEvent` (`nnx.objectives.UpdateEvent`, defined in `src/nnx/_update_engine.py`): frozen dataclass `optimizer, update_idx, epoch_idx, batch_idx, microbatches, losses, loss`.
- `_dispatch_update(callbacks, ctx, event)`: sets `ctx.update_count = event.update_idx` and calls every callback's `on_optimizer_update(ctx, event)`.
- `ddp_listening`: under `distributed=DDP()`, agreed once per epoch start; when true, every batch ends with a stop gather that also agrees any held listener error (#540).
- `Callback.distributed`: `"all"` callbacks run on every rank, `"writer"` callbacks on the writer rank only.
- Why not a `torch.optim.Optimizer.register_step_post_hook` (the study's first sketch): a post-hook fires for every `optimizer.step()` call, including steps NNx does not count (an LR finder, a callback stepping an optimizer), it fires once per optimizer instead of once per committed update, and in objective runs it would duplicate the engine's events. `report_update` is already NNx's single definition of a committed update.

**Proposal.**

1. `src/nnx/_update_engine.py`, `UpdateEvent`: make `loss` optional and document the empty case. Replace the docstring lines for `losses` / `loss` and the field:

   ```python
           losses: each term's window value (normalized terms divided by their
               window-total denominator); empty for an update that reports no
               loss terms (the default step and step functions).
           loss: the weighted total, or ``None`` for an update that reports no
               loss terms.
   ```
   and `loss: float` becomes `loss: Optional[float]`.

2. `src/nnx/nn/callbacks.py`:
   - Replace the `on_optimizer_update` docstring with:

     ```python
             """Called once per committed optimizer update, on every training
             path: the default step, a ``train_step_fn`` that calls
             ``ctx.report_update()``, an objective run, and ``Trainer`` step
             functions (once per ``ctx.report_update(name)``) — never per
             microbatch, for an all-masked window or a skipped step. ``event``
             is a detached ``nnx.objectives.UpdateEvent`` (optimizer name, its
             update index, epoch / batch, microbatches, loss values; ``loss`` is
             ``None`` and ``losses`` empty outside an objective run);
             ``ctx.update_count`` is the event's ``update_idx``."""
     ```
   - Add above `_changes_topology`:

     ```python
     def _hooks_updates(callback: Any) -> bool:
         """Whether ``callback``'s type overrides ``Callback.on_optimizer_update``
         (FEAT-153): only such callbacks make a step judge its update."""
         hook = getattr(type(callback), "on_optimizer_update", None)
         return callable(hook) and hook is not Callback.on_optimizer_update
     ```

3. `src/nnx/nn/nn_model.py`, `NNModel._train_impl`:
   - Import `UpdateEvent` at module top: `from .._update_engine import UpdateEvent, gradients_finite, scaler_step, warn_unowned_trainables`.
   - Directly after the nested `_announce_update` function, add:

     ```python
                 # FEAT-153: the callbacks that override on_optimizer_update hear
                 # every committed update, not only an objective's.
                 from .callbacks import _hooks_updates

                 hooked = any(_hooks_updates(cb) for cb in normalized_callbacks)

                 def _deliver(event: UpdateEvent) -> None:
                     if not ddp_listening:
                         _dispatch_update(normalized_callbacks, ctx, event)
                         return
                     try:  # #540: held until the batch's stop gather, as a listener's error
                         _dispatch_update(normalized_callbacks, ctx, event)
                     except Exception as error:
                         listener_errors.append(error)
     ```
   - Replace the body of `class _ReportUpdate` (its docstring stays) with:

     ```python
                 def __init__(self) -> None:
                     self.skipped_windows = 0
                     self.epoch_idx = 0
                     self.batch_idx = 0
                     self.window_start = 0  # the open window's first batch

                 def at(self, epoch_idx: int, batch_idx: int) -> None:
                     """Called before each batch's step (FEAT-153)."""
                     if batch_idx == 0:
                         self.window_start = 0
                     self.epoch_idx, self.batch_idx = epoch_idx, batch_idx

                 def skip_window(self) -> None:
                     self.skipped_windows += 1
                     self.window_start = self.batch_idx + 1

                 def __call__(self, *names: Any) -> None:
                     # A refused report is no update: refuse before the window
                     # closes, as Trainer checks its name first (#507).
                     refuse_optimizer_name(names)
                     resume_window.close()  # an update NNx sees: a resume's rollback window ends (#507)
                     if hooked:
                         # Before the clock steps the schedule: the callbacks see
                         # the learning rate the update was taken with, as in an
                         # objective run.
                         _deliver(
                             UpdateEvent(
                                 optimizer="default",
                                 update_idx=ctx.committed_updates + 1,
                                 epoch_idx=self.epoch_idx,
                                 batch_idx=self.batch_idx,
                                 microbatches=self.batch_idx - self.window_start + 1,
                                 losses={},
                                 loss=None,
                             )
                         )
                     self.window_start = self.batch_idx + 1
                     clock_report(*names)
                     _announce_update()

                 @property
                 def listening(self) -> bool:
                     return listens(clock_report) or bool(ctx.update_listeners) or hooked
     ```
     `update_idx` is `ctx.committed_updates + 1`, the value `_announce_update()` sets right after, so it continues across a planned resume. `microbatches` counts the batches since the previous committed update of the epoch (a default-step masked window that committed nothing is included in the next update's count).
   - In the DDP branch of the epoch start, change the agreement to include `hooked`:

     ```python
                         ddp_listening = any(
                             ddp.gather_agreed(
                                 bool(ctx.update_listeners) or hooked, start_error, f"epoch {idx_epoch}'s start"
                             )
                         )
     ```
   - In the batch loop, directly before `train_edp = step_fn(step_ctx)`, add `update_reporter.at(idx_epoch, idx_batch)`.
   - `_CallbackContext.__init__` (L6916): replace the comment line `# FEAT-004: committed optimizer updates so far (objective runs only).` above `self.update_count: Optional[int] = None` with:

     ```python
             # FEAT-004, FEAT-153: the ``update_idx`` of the last update event
             # delivered to on_optimizer_update, on every training path (a Trainer
             # step function counts per optimizer name). An objective run sets it
             # from the start; otherwise None before the first event.
     ```
   - The objective path is unchanged: `_ObjectiveStep` never calls `report_update`, so an objective run still dispatches once per commit, from the engine.

4. `src/nnx/trainer/trainer.py`:
   - Import `UpdateEvent`: `from .._update_engine import UpdateEvent, check_scaler_ownership, warn_unowned_trainables`.
   - Replace `_refuse_update_listeners` with two functions:

     ```python
     def _refuse_update_stop(ctx: Any) -> None:
         """``ctx.stop_at_update`` is an NNModel.train feature; under
         Trainer.train it would silently never stop. Checked after each callback
         dispatch and update, so a late request is refused too."""
         if ctx.stop_at_update:
             raise ValueError(
                 "a callback set ctx.stop_at_update, which Trainer.train does not deliver: Trainer has no "
                 "update-boundary stop; set ctx.should_stop in on_epoch_end, or train with NNModel.train"
             )


     def _call_update_listeners(ctx: Any) -> None:
         """Tell ``ctx.update_listeners`` of one committed update (FEAT-153)."""
         for listener in list(ctx.update_listeners):
             listener(ctx)
     ```
     Rename all four call sites `_refuse_update_listeners(ctx)` to `_refuse_update_stop(ctx)`.
   - In the objective branch, `_dispatch_and_refuse` becomes:

     ```python
                     def _dispatch_and_refuse(event: Any) -> None:
                         _dispatch_update(normalized_callbacks, ctx, event)
                         _call_update_listeners(ctx)
                         _refuse_update_stop(ctx)  # a stop set at an update is refused there
     ```
   - Replace the step-function `report_update` with:

     ```python
                 # FEAT-153: a step function's reported updates reach the callbacks
                 # and update listeners too, counted per optimizer name.
                 reported = dict.fromkeys(optimizers, 0)
                 window_starts = dict.fromkeys(optimizers, 0)
                 where = {"epoch": 0, "batch": 0}

                 def report_update(name: str) -> None:
                     if name not in optimizers:
                         raise ValueError(
                             f"report_update({name!r}): no optimizer of that name; this Trainer has {sorted(optimizers)}"
                         )
                     resume_window.close()  # an update NNx sees: a resume's rollback window ends (#507)
                     reported[name] += 1
                     event = UpdateEvent(
                         optimizer=name,
                         update_idx=reported[name],
                         epoch_idx=where["epoch"],
                         batch_idx=where["batch"],
                         microbatches=where["batch"] - window_starts[name] + 1,
                         losses={},
                         loss=None,
                     )
                     window_starts[name] = where["batch"] + 1
                     _dispatch_update(normalized_callbacks, ctx, event)  # before the clock steps the schedule
                     clock = clocks.get(name)
                     if clock is not None:
                         clock.committed()
                     _call_update_listeners(ctx)
                     _refuse_update_stop(ctx)
     ```
     `update_idx` counts this `train()` call's reports per name; `Trainer` restarts its step counter (`idx_iter = 0`) on every call too.
   - In the step-function branch of the batch loop, directly before `train_edp = trainer_step_fn(step_ctx)`, add:

     ```python
                             if idx_batch == 0:
                                 window_starts.update(dict.fromkeys(window_starts, 0))
                             where["epoch"], where["batch"] = idx_epoch, idx_batch
     ```

5. `docs/concepts.md`:
   - In §5 (line 631) replace "plus `on_optimizer_update` in objective runs (§6.5):" with "plus `on_optimizer_update` once per committed optimizer update on every training path:". In line 28 replace "plus `on_optimizer_update` in objective runs (§5)" with "plus `on_optimizer_update` once per committed update".
   - In line 646 replace "Objective runs (§6.5) also call `on_optimizer_update(ctx, event)` once per committed optimizer update." with "Every training path calls `on_optimizer_update(ctx, event)` once per committed optimizer update: the default step, a step function that calls `ctx.report_update()`, an objective run and a `Trainer` step function (per `ctx.report_update(name)`). Outside an objective run the event's `loss` is `None` and `losses` is empty."
   - Replace the paragraph starting "This is an `NNModel.train` feature." (lines 714–717) with: "`Trainer.train` calls update listeners after each committed update too (each `ctx.report_update(name)`, or each optimizer's event in an objective run), and refuses `ctx.stop_at_update`: it has no update-boundary stop. Set `ctx.should_stop` in `on_epoch_end` there."

6. Run `uv run python -m scripts.docs.build_api_reference` (the `on_optimizer_update` and `UpdateEvent` docstrings appear in `docs/api.md`).

7. `CHANGELOG.md`, `[Unreleased]`:
   - `### Added`: ``- **`on_optimizer_update` fires on every training path.** The default step, a step function that calls `ctx.report_update()` and `Trainer` step functions now call `Callback.on_optimizer_update` once per committed update, as objective runs do. Outside an objective run the event's `loss` is `None` and `losses` is empty.``
   - `### Changed`: ``- **`Trainer.train` calls update listeners.** A callback that appends to `ctx.update_listeners` is called after each committed update instead of being refused. `ctx.stop_at_update` stays refused under `Trainer`.``
   - `### Changed`: ``- **`UpdateEvent.loss` is `Optional[float]`.** It is `None` for an update that reports no loss terms.``

**Worker setup.** Branch from `develop`. `uv sync --frozen --all-extras` installs torch and every extra the tests need.

## Acceptance criteria

- [ ] New `tests/test_update_hooks.py` (CPU, `FEED_FWD` 4→8→2, SGD lr 0.1, 8 batches of 4 rows, 1 epoch; a `Callback` subclass that appends each `event` and `ctx.update_count`). Check: `uv run pytest tests/test_update_hooks.py -q`
  - `test_the_default_step_announces_each_of_its_8_updates`: 8 events, `update_idx` 1..8, `ctx.update_count` 1..8, `batch_idx` 0..7, `optimizer == "default"`, `microbatches == 1`, `loss is None`, `losses == {}`.
  - `test_the_default_step_announces_one_update_per_accumulated_window`: `accumulate_grad_batches=2`: 4 events, `update_idx` 1..4, `batch_idx` 1, 3, 5, 7, `microbatches == 2` each.
  - `test_a_step_function_announces_each_update_it_reports`: a `train_step_fn` that calls `ctx.report_update()` after each `optimizer.step()` gives 8 events; one that never reports gives 0.
  - `test_an_objective_run_announces_each_update_once`: `supervised_objective()` with accumulation 2 gives 4 events (no second dispatch), each with a float `loss`.
  - `test_an_update_listener_and_the_hook_both_hear_the_default_step`: a listener appended in `on_train_begin` sees `ctx.committed_updates` 1..8 and the hook fires 8 times.
  - `test_trainer_announces_each_reported_update_and_calls_its_listeners`: `Trainer` with optimizers `"a"` (`layers.0.*`) and `"b"` (`layers.1.*`); the step reports `"a"` every batch and `"b"` on odd batches. `"a"`: `update_idx` 1..8, `microbatches == 1`; `"b"`: `update_idx` 1..4, `batch_idx` 1, 3, 5, 7, `microbatches == 2`; 12 events in all; a listener appended in `on_train_begin` is called 12 times.
  - `test_trainer_still_refuses_a_stop_at_an_update`: a callback setting `ctx.stop_at_update = True` in `on_optimizer_update` raises `ValueError` matching `stop_at_update`.
- [ ] Written first: on a `develop` checkout with only `tests/test_update_hooks.py` added, every new test except `test_an_objective_run_announces_each_update_once` fails. Check: `uv run pytest tests/test_update_hooks.py -q` reports 6 failed, 1 passed there
- [ ] A DDP scenario `update_hooks` in `tests/ddp_scenarios.py` (2 ranks, gloo, the `parity` model, `accumulate_grad_batches=2`) with an `"all"` callback counting events; `tests/test_ddp_adapter.py::test_every_rank_hears_each_committed_update` asserts both ranks count the same `update_idx` sequence as the single-process reference, and a second callback raising in `on_optimizer_update` on rank 0 only makes every rank raise the agreed error (no timeout). Each `except` the scenario adds ends with the comment `# recorded for the test`, never `# noqa: BLE001` (ruff does not select the BLE rules, and FEAT-143 (#1145) removes those markers). Check: `uv run pytest tests/test_ddp_adapter.py -k update -q`
- [ ] Rewritten enshrining tests in `tests/test_trainer.py` (below). Check: `uv run pytest tests/test_trainer.py -q -k "update_listener or stop or refused_train"`
  - `test_trainer_refuses_update_listeners_it_would_never_call` becomes `test_trainer_calls_update_listeners`: the `Listening` callback's listener counts its calls. Add a step `_two_reporting_step`, a copy of `_two_step` that calls `ctx.report_update("body")` and `ctx.report_update("head")` after the two `optimizer.step()` calls. With `_two_optimizer_params(1)` the count equals `2 * len(run.idps)`.
  - `test_trainer_refuses_a_late_update_listener_or_stop` becomes `test_trainer_refuses_a_late_stop_at_update`: for both parametrized hooks (`on_epoch_begin`, `on_epoch_end`) `register` sets `ctx.stop_at_update = True`; match `"stop_at_update"`.
  - `test_a_refused_train_or_epoch_begin_after_a_resume_leaves_the_model_unchanged`: `register` sets `ctx.stop_at_update = True` instead of appending a listener; match `"stop_at_update"`.
- [ ] Existing hook and clock tests pass unchanged. Check: `uv run pytest tests/test_objective_engine.py tests/test_scheduler_clocks.py tests/test_callbacks.py tests/test_history_journal.py tests/test_search.py tests/test_jepa_objective.py tests/test_diffusion_objective.py -q`
- [ ] `grep -n "_refuse_update_listeners" -r src/ tests/` returns no lines. Check: `grep -rn "_refuse_update_listeners" src/ tests/ | wc -l` prints 0
- [ ] Docs regenerated and consistent. Check: `uv run python -m scripts.docs.build_api_reference && uv run python -m scripts.docs.build_docs --check`
- [ ] The three CHANGELOG bullets are under `[Unreleased]`. Check: `grep -n "fires on every training path\|calls update listeners\|UpdateEvent.loss" CHANGELOG.md`
- [ ] `uv run ruff check src/ tests/ examples/ scripts/` and `uv run ruff format --check src/ tests/ examples/ scripts/` pass. Check: `uv run ruff check src/ tests/ examples/ scripts/ && uv run ruff format --check src/ tests/ examples/ scripts/`
- [ ] `uv run pyright --warnings` passes. Check: `uv run pyright --warnings`

## Evidence

| Location | What it shows |
|---|---|
| [callbacks.py L60-L66](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/callbacks.py#L60-L66) | `on_optimizer_update` documented for objective runs only |
| [nn_model.py L5687-L5700](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L5687-L5700) | `_announce_update`: counts the update, calls listeners, holds errors under DDP |
| [nn_model.py L5702-L5728](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L5702-L5728) | `_ReportUpdate`: clock then listeners, never `on_optimizer_update` |
| [nn_model.py L5730-L5739](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L5730-L5739) | `_dispatch_update` attached only when an engine exists |
| [nn_model.py L5807-L5820](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L5807-L5820) | DDP agreement of `ddp_listening` at each epoch start (#768) |
| [nn_model.py L5876-L5894](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L5876-L5894) | per-batch stop gather that agrees held errors (#540) |
| [nn_model.py L3351-L3361](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L3351-L3361) | default step: `scaler_step(..., judge=listens(ctx.report_update))`, then `ctx.report_update()` |
| [nn_model.py L6916-L6922](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L6916-L6922) | `_dispatch_update` sets `ctx.update_count` |
| [_update_engine.py L92-L113](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/_update_engine.py#L92-L113) | `UpdateEvent` fields; `loss: float` |
| [trainer.py L282-L296](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/trainer/trainer.py#L282-L296) | `_refuse_update_listeners` messages |
| [trainer.py L709-L731](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/trainer/trainer.py#L709-L731) | Trainer dispatches only engine events; `report_update(name)` steps the clock only |
| [_step_helpers.py L342-L346](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/_step_helpers.py#L342-L346) | `finalize_step` reports each update, so paradigm steps get the hook too |
| [test_trainer.py L1719-L1751](https://github.com/thekaveh/NNx/blob/747ac31/tests/test_trainer.py#L1719-L1751) | enshrining refusal tests |
| [test_trainer.py L1870-L1895](https://github.com/thekaveh/NNx/blob/747ac31/tests/test_trainer.py#L1870-L1895) | resume test that uses the listener refusal as its trigger |
| [docs/concepts.md L705-L717](https://github.com/thekaveh/NNx/blob/747ac31/docs/concepts.md#L705-L717) | documents the objective-only hook and the Trainer refusal |
| [nnx_mapping_architecture_a.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_architecture_a.md) | §5: 0 of 8 default-step updates fire the hook; 48/48 objective; 4 for 8 microbatches with accumulation 2 |
| [nnx_mapping_architecture_b.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_architecture_b.md) | §14 P-STEP-HOOKS |
| #214, #540, #768, #928, #939 | hook origin; held DDP errors; per-epoch agreement; open extraction; textual neighbour |

## Scope

**In:** `on_optimizer_update` from the default step, `train_step_fn` runs that report, `finalize_step` paradigms and `Trainer` step functions; listeners under `Trainer`; DDP agreement and held errors for hooked callbacks; `UpdateEvent.loss` optional; docs and tests.

**Out:** an update-boundary stop under `Trainer` (stays refused); loss values in non-objective events (the default step's loss is per batch, not per window); `on_batch_end` (FEAT-154); an EMA callback (FEAT-160); per-step hooks before backward or before the optimizer step.

## Dependencies

**Blocked by:** none.
**Blocks:** FEAT-154, FEAT-160, FEAT-079 (#928) (it extracts the reporter this ticket edits, as this ticket leaves it), FEAT-095 (#944) (it hoists the `_hooks_updates` import this ticket adds to `_train_impl`).
**Related:** #939 (same file, no shared lines), #768, #540, #214, FEAT-143 (#1145) (it removes the inert `# noqa: BLE001` markers from `tests/ddp_scenarios.py` after this ticket lands).
