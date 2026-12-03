---
id: FEAT-159
title: "[FEAT-159] Add eval_step_fn to Trainer"
labels: ["enhancement", "area: training", "priority: P2", "roadmap: 2026-12-03"]
sources: ["AB §14 P-TRAINER-EVAL", "GB P-TRAINER-EVAL"]
depends_on: []
related_issues: [548, 565]
status: READY
---

**Category:** Training · **Priority:** P2 · **Size:** S · **Evidence:** read at `747ac31` (develop); re-checked at `a237f15`

## Summary

FEAT-159: `Trainer.train` validates only through the default evaluate path; it has no `eval_step_fn`. A multi-optimizer run that needs its own validation (a causal-LM objective's NLL, a link task's evaluator) must drop `val_loader` or hand-build an `EvalStepContext` in a callback. Add `eval_step_fn` to `Trainer.train` with exactly the contract of `NNModel.train(eval_step_fn=)`, sharing one implementation of the validation call.

## Context

**What happens today.** The signature has no validation override (`src/nnx/trainer/trainer.py`, `Trainer.train`):

```python
    def train(
        self,
        params: NNTrainerParams,
        trainer_step_fn: Optional[TrainerStepFn] = None,
        callbacks: Optional[list[CallbackLike]] = None,
        salt: Optional[str] = None,
        components: Optional[list[Any]] = None,
        objective: Optional[Callable[[Any], Any]] = None,
        provenance: Optional[ExperimentManifest] = None,
        history: Optional[HistoryJournal] = None,
    ) -> NNRun:
```

and validation is always the default path:

```python
                if validate:
                    assert params.val_loader is not None
                    val_edp = _default_validation(self.model, params, _TRAINER_VALIDATION_SCORING)
```

`NNModel.train` runs `eval_step_fn(EvalStepContext(model, val_loader, extra_metrics, epoch_idx, metrics))` in eval mode under `torch.no_grad()` and restores each module's training mode after.

**Why it matters.** The roadmap study needed a hand-built `EvalStepContext` for `Trainer` validation in its Muon and Schedule-Free scripts ([nnx_mapping_architecture_b.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_architecture_b.md) §14, P-TRAINER-EVAL) and in its residual-MLP script ([nnx_mapping_generative_b.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_generative_b.md), P-TRAINER-EVAL). Two places already apologise for the gap: the task-free scoring remedy `_TRAINER_VALIDATION_SCORING` (commented "Trainer: no eval_step_fn") and the link-task preflight, which tells Trainer users to switch to `NNModel.train`.

**History.**
- #565 introduced per-caller scoring remedies (`_Scoring`); Trainer's remedy omits "or pass eval_step_fn" because there was none. This ticket gives Trainer the same remedy as `NNModel.train`.
- #548 refused, before any run is reserved, a link predictor validated through the default path; the Trainer branch of that message names `NNModel.train` as the way out. With this ticket the way out is `eval_step_fn=task.eval_step()`, and a Trainer with a link evaluator is checked exactly as `NNModel.train` checks it.

**Background for the worker.**
- `EvalStepContext(model, val_loader, extra_metrics=None, epoch_idx=0, metrics=())` (`src/nnx/nn/nn_model.py`) and `EvalStepFn = Callable[[EvalStepContext], NNEvaluationDataPoint]`: the once-per-epoch validation override; it receives the whole validation loader.
- `_monitoring_preflight(..., default_eval_step=...)`: before any run is reserved, refuses declared validation metrics / monitors the default path cannot compute; a custom eval step is trusted to produce them.
- `_link_eval_preflight(model, val_loader, eval_step_fn, *, trainer=False, default_train_step=False)` (`src/nnx/link_tasks.py`): refuses link-task validation problems before the run starts. `trainer=True` selects the Trainer-only branch (default path only).
- `ComponentRegistry.discover(*sources, explicit=...)`: registers every step function or callback that implements the checkpointable-component protocol, so an eval step's state is saved and restored on resume.
- `_capture_training_modes(net)` / `_restore_training_modes(modes)`: remember and restore each submodule's `training` flag.

**Proposal.**

1. `src/nnx/nn/nn_model.py`:
   - Replace `_TRAINER_VALIDATION_SCORING = _Scoring("validation without a task scores", _DECLARE_TASK)  # Trainer: no eval_step_fn` with `_TRAINER_VALIDATION_SCORING = _TRAIN_VALIDATION_SCORING  # Trainer.train takes eval_step_fn too (FEAT-159)` (the old name stays, as an alias).
   - Add above `_classification_edp_for_loss` the shared helper:

     ```python
     def _eval_step_validation(model: Any, params: Any, eval_step_fn: EvalStepFn, epoch_idx: int) -> NNEvaluationDataPoint:
         """One epoch's validation through ``eval_step_fn`` (#86), shared by
         ``NNModel.train`` and ``Trainer.train`` (FEAT-159): LM / DPO /
         regression validation metrics computed inside the loop, so they persist
         through the incremental run save. Eval mode, as ``evaluate()`` scores:
         dropout off, no batch-norm statistics from validation batches; the
         modes come back after."""
         assert params.val_loader is not None
         training_modes = _capture_training_modes(model.net)
         model.net.eval()
         try:
             with torch.no_grad():
                 return eval_step_fn(
                     EvalStepContext(
                         model=model,
                         val_loader=params.val_loader,
                         extra_metrics=params.extra_metrics,
                         epoch_idx=epoch_idx,
                         metrics=params.metrics,
                     )
                 )
         finally:
             _restore_training_modes(training_modes)
     ```
   - In `NNModel._train_impl`, replace the whole `elif validate and eval_step_fn is not None:` block body (from `assert params.val_loader is not None` through `_restore_training_modes(eval_training_modes)`) with `val_edp = _eval_step_validation(self, params, eval_step_fn, idx_epoch)`.

2. `src/nnx/trainer/trainer.py`:
   - Add `EvalStepFn` and `_eval_step_validation` to the `from ..nn.nn_model import (...)` list (keep it sorted: `EvalStepFn` after `CallbackLike`, `_eval_step_validation` after `_enumerate_with_last`).
   - `Trainer.train`: add the last parameter `eval_step_fn: Optional[EvalStepFn] = None` (after `history`, so positional callers are unaffected). Docstring entry: `eval_step_fn: Optional once-per-epoch validation override that receives the complete validation loader, as NNModel.train's: called as eval_step_fn(EvalStepContext(...)) under no-grad in eval mode, each module's training mode restored after.`
   - In `train`, `_monitoring_preflight(..., default_eval_step=True, ...)` becomes `default_eval_step=eval_step_fn is None`.
   - The link preflight call becomes `_link_eval_preflight(self.model, params.val_loader, eval_step_fn, trainer=eval_step_fn is None)` with the comment: `# Without eval_step_fn, validation runs the default evaluate path, which refuses every batch of a link predictor; a link task's evaluator is checked as NNModel.train checks it. Refused here, not after the first epoch (#548).`
   - Pass `eval_step_fn=eval_step_fn` to `self._train_impl(...)`, and add `eval_step_fn: Optional[EvalStepFn] = None` as the last keyword parameter of `_train_impl`.
   - `ComponentRegistry.discover(normalized_callbacks, trainer_step_fn, objective, explicit=...)` becomes `ComponentRegistry.discover(normalized_callbacks, trainer_step_fn, eval_step_fn, objective, explicit=list(components or []))` (the order `NNModel.train` uses).
   - Validation dispatch becomes:

     ```python
                     if validate and eval_step_fn is not None:
                         val_edp = _eval_step_validation(self.model, params, eval_step_fn, idx_epoch)
                     elif validate:
                         assert params.val_loader is not None
                         val_edp = _default_validation(self.model, params, _TRAINER_VALIDATION_SCORING)
                     else:
                         val_edp = None
     ```

3. `src/nnx/link_tasks.py`, `_link_eval_problems`, the `trainer` branch message becomes: `"Trainer.train() without eval_step_fn validates through the default evaluate path, which cannot check link batches against their split: pass eval_step_fn=task.eval_step(), or drop val_loader and score with task.predict() and link_metrics() after training"`. Update the docstring's `trainer` sentence to "``trainer``: ``Trainer.train`` without ``eval_step_fn``, which validates through the default path only".

4. `docs/concepts.md`, §8 (Multi-optimizer training): append "`Trainer.train(..., eval_step_fn=fn)` validates through `fn` exactly as `NNModel.train(eval_step_fn=fn)` does (§6): once per epoch, with the whole validation loader, under no-grad in eval mode." Regenerate `docs/api.md` with `uv run python -m scripts.docs.build_api_reference` (the `Trainer.train` signature and docstring are there).

5. `CHANGELOG.md`, `[Unreleased]` → `### Added` (L65), as the last bullet of that list: ``- **`Trainer.train(eval_step_fn=...)`.** Trainer validates through a custom eval step with the same contract as `NNModel.train`; the task-free scoring and link-task refusals name it as a remedy.``

**Worker setup.** Branch from `develop`. `uv sync --frozen --all-extras` installs torch and every extra the tests need.

## Acceptance criteria

- [ ] New `tests/test_trainer_eval_step.py::test_trainer_validates_through_eval_step_fn_like_nnmodel`: `FEED_FWD` 4→8→2 with `dropout_prob=0.5`, CE, 4 train and 2 val batches of 4 rows (generator seed 1), SGD lr 0.1, 2 epochs. An eval step records `(ctx.epoch_idx, ctx.model.net.training, torch.is_grad_enabled())` and returns the mean val CE. Each model is built right after `torch.manual_seed(0)`, the loaders are plain lists, and both runs train through the same SGD step function (`trainer_step_fn` under `Trainer` with one optimizer `"main"`, `train_step_fn` under `NNModel.train`). Both record `[(0, False, False), (1, False, False)]` and the same val losses (`pytest.approx`). Check: `uv run pytest tests/test_trainer_eval_step.py -q`
- [ ] Same file, `test_trainer_eval_step_is_a_checkpointed_component`: an eval step object implementing `nnx.components.StatefulComponent` (`component_spec() -> ComponentSpec("tests.eval_counter", version=1)`, `component_state() -> {"calls": n}`, `load_component_state(state, *, version)`) has `NNCheckpoint.load_training_state(run=run.id, type=Checkpoints.LAST)["components"]["tests.eval_counter"]["state"] == {"calls": 2}` after 2 epochs. Check: `uv run pytest tests/test_trainer_eval_step.py -q -k component`
- [ ] Written first: both new tests fail on `develop` (`TypeError: unexpected keyword argument 'eval_step_fn'`). Check: `uv run pytest tests/test_trainer_eval_step.py -q` on `develop` with only the test added
- [ ] `tests/test_trainer.py::test_task_free_evaluate_and_trainer_validation_advise_only_a_task_declaration` (around L1258): the expected Trainer message becomes `f"validation without a task scores classification and cannot score MSELoss targets: {_DECLARE_TASK}, or pass eval_step_fn"`. Check: `uv run pytest tests/test_trainer.py -q -k "task_free or MSELoss or scor"`
- [ ] `tests/test_trainer.py::test_trainer_refuses_a_link_val_loader_before_the_first_update` (around L2690-2706): `caught.match("Trainer.train\\(\\) without eval_step_fn validates through the default evaluate path")`; replace `assert "eval_step_fn" not in str(caught.value)` with `assert "eval_step_fn=task.eval_step()" in str(caught.value)`; and add a fit with `eval_step_fn=task.eval_step()` and the same `val_loader` that trains 2 epochs and records a validation record each epoch. Check: `uv run pytest tests/test_trainer.py -q -k link`
- [ ] Existing suites pass. Check: `uv run pytest tests/test_trainer.py tests/test_link_tasks.py tests/test_params_boundary_validation.py tests/test_callbacks.py -q`
- [ ] Docs regenerated and consistent. Check: `uv run python -m scripts.docs.build_api_reference && git diff --exit-code docs/api.md && uv run python -m scripts.docs.build_docs --check`
- [ ] The CHANGELOG bullet is under `[Unreleased]` → `### Added`. Check: `grep -n "Trainer.train(eval_step_fn" CHANGELOG.md`
- [ ] `uv run ruff check src/ tests/ examples/ scripts/` and `uv run ruff format --check src/ tests/ examples/ scripts/` pass. Check: `uv run ruff check src/ tests/ examples/ scripts/ && uv run ruff format --check src/ tests/ examples/ scripts/`
- [ ] `uv run pyright --warnings` passes. Check: `uv run pyright --warnings`

## Evidence

| Location | What it shows |
|---|---|
| [trainer.py L317-L327](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/trainer/trainer.py#L317-L327) | `Trainer.train` signature, no `eval_step_fn` |
| [trainer.py L500-L516](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/trainer/trainer.py#L500-L516) | `default_eval_step=True`; link preflight with `None, trainer=True` |
| [trainer.py L648-L650](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/trainer/trainer.py#L648-L650) | component discovery without an eval step |
| [trainer.py L871-L876](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/trainer/trainer.py#L871-L876) | validation always `_default_validation` |
| [nn_model.py L1795-L1796](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L1795-L1796) | `_TRAIN_VALIDATION_SCORING` vs `_TRAINER_VALIDATION_SCORING` ("Trainer: no eval_step_fn") |
| [nn_model.py L5910-L5931](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L5910-L5931) | `NNModel`'s eval-step validation block (the contract to share) |
| [nn_model.py L1600-L1622](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L1600-L1622) | `EvalStepContext` and `EvalStepFn` |
| [link_tasks.py L1393-L1402](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/link_tasks.py#L1393-L1402) | Trainer link refusal naming `NNModel.train` |
| [test_trainer.py L1248-L1260](https://github.com/thekaveh/NNx/blob/747ac31/tests/test_trainer.py#L1248-L1260) | enshrining Trainer scoring message |
| [test_trainer.py L2700-L2706](https://github.com/thekaveh/NNx/blob/747ac31/tests/test_trainer.py#L2700-L2706) | enshrining `"eval_step_fn" not in` assertion |
| [nnx_mapping_architecture_b.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_architecture_b.md) | §14 P-TRAINER-EVAL (S) |
| [nnx_mapping_generative_b.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_generative_b.md) | P-TRAINER-EVAL as a sibling proposal |
| #548, #565 | link refusal before the run; per-caller scoring remedies |

## Scope

**In:** `Trainer.train(eval_step_fn=)`, the shared helper, preflights, component discovery, the two messages, docs, tests.

**Out:** the streaming eval step's preflight under `Trainer` (it takes `NNTrainParams`; `streaming_eval_step` still checks its inputs when called); `Trainer` under DDP (refused, unchanged); optimizer modes around validation (FEAT-156).

## Dependencies

**Blocked by:** none.
**Blocks:** FEAT-079 (#928) (it extracts helpers from `_train_impl` as this ticket leaves it).
**Related:** #548, #565.
