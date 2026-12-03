---
id: FEAT-156
title: "[FEAT-156] Call optimizer.train() and optimizer.eval() around validation and checkpoints"
labels: ["enhancement", "area: training", "priority: P2", "roadmap: 2026-12-03"]
sources: ["AB §14 P-OPT-MODE", "AB code/arch_b/16_schedule_free.out"]
depends_on: []
related_issues: []
status: READY
---

**Category:** Training · **Priority:** P2 · **Size:** S · **Evidence:** read at `747ac31` (develop); re-checked at `a237f15`; measured in the roadmap study at `5235014`

## Summary

FEAT-156: Some optimizers keep separate training and evaluation weights and expect `optimizer.train()` before training steps and `optimizer.eval()` before evaluating or saving (Schedule-Free). NNx never calls either, so such a run validates, checkpoints and returns the training iterate. Call `train()` before each epoch's batches and `eval()` right after them, in `NNModel.train` and `Trainer.train`, for every optimizer whose type defines both methods.

## Context

**What happens today.** Neither loop touches optimizer modes; the only mode calls are the module's (`grep -rn "\.eval()\|\.train()" src/nnx/nn/nn_model.py src/nnx/trainer/trainer.py` finds only `net` and `module` calls). After an epoch's batches both loops go straight to validation (`src/nnx/trainer/trainer.py`, `Trainer._train_impl`):

```python
                _require_epoch_batches(records, idx_epoch)
                # #541: as NNModel.train, a tensor learning rate's copies are
                # read back as floats once, before the callbacks and the commit.
                records.settle_lrs()

                if validate:
                    assert params.val_loader is not None
                    val_edp = _default_validation(self.model, params, _TRAINER_VALIDATION_SCORING)
```

and then to the callbacks and `_commit_epoch`, which writes LAST and BEST from the live parameters.

**Why it matters.** The roadmap study trained a causal LM with a Schedule-Free AdamW registered through `register_optimizer_factory` ([code/arch_b/16_schedule_free.py](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/arch_b/16_schedule_free.py), output [16_schedule_free.out](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/arch_b/16_schedule_free.out)). Without mode calls, NNx recorded validation NLL 1.5341 at the training iterate; the same run evaluated at the averaged iterate that Schedule-Free intends for evaluation and saving scores 1.6614, so the recorded number, BEST selection and the saved weights describe the wrong weights. With a callback that switched modes, the run matched a raw PyTorch loop (max parameter difference 3.58e-07), LAST held the averaged iterate, and a stateful resume matched the straight run exactly (0.00e+00).

**History.** No board issue covers optimizer modes (`grep -n "optimizer.eval\|optimizer.train\|Schedule-Free"` on the board finds none). Plan conflict 4: this ticket is independent of FEAT-153; it uses the existing epoch and validation boundaries.

**Background for the worker.**
- *Schedule-Free* (Defazio et al., "The Road Less Scheduled", 2024, arXiv 2405.15682; library `facebookresearch/schedule_free`, package `schedulefree`): an optimizer with no learning-rate schedule. It keeps three sequences: gradients are taken at `y`, the base step moves `z`, and `x` is a running average of `z`. Training must run at `y`, evaluation and saving at `x`. `optimizer.eval()` copies `x` into the parameters; `optimizer.train()` copies `y` back. The library's methods check a `train_mode` flag in each param group, so calling one twice is harmless.
- `torch.optim.Optimizer` defines neither `train` nor `eval` (checked on torch 2.15), so a type that defines both callables is the duck-typed signal. Should a later torch add no-op base methods, switching every optimizer stays harmless. Only `getattr` and `callable` are used, so the torch floor (2.4) needs nothing new.
- Registered optimizer factory: `register_optimizer_factory(id, version, factory)` plus `NNOptimFactoryParams(factory=OptimizerFactorySpec(id, version, config), max_lr=...)` lets a run use any `torch.optim.Optimizer` subclass.
- `_commit_epoch`: writes the epoch's history, LAST (with optimizer state for resume), phase checkpoints and BEST.
- Stateful resume: restores the optimizer's `state_dict`, including Schedule-Free's `train_mode` flags and its `x`/`y`/`z` state. The checkpoint was written in eval mode, so the first epoch of the resumed session must call `train()`.

**Proposal.**

1. `src/nnx/optimizers.py`: add `Iterable` to the `collections.abc` import and add above `_require_factory_id` (private: no `__all__` entry):

   ```python
   class _OptimizerModes:
       """Switches the optimizers that keep separate training and evaluation
       weights (Schedule-Free, FEAT-156) between them: ``train()`` before an
       epoch's batches, ``eval()`` once they are done, so validation, the
       epoch's callbacks and checkpoints and the end of training see the
       evaluation weights. Only an optimizer whose type defines callable
       ``train`` and ``eval`` is switched, and only when the mode changes."""

       def __init__(self, optimizers: Iterable[torch.optim.Optimizer]) -> None:
           self._optimizers = [optimizer for optimizer in optimizers if _has_modes(optimizer)]
           self._mode: Optional[str] = None  # unknown at first: a resumed optimizer may be in either

       def train(self) -> None:
           self._switch("train")

       def eval(self) -> None:
           self._switch("eval")

       def _switch(self, mode: str) -> None:
           if mode == self._mode:
               return
           for optimizer in self._optimizers:
               getattr(optimizer, mode)()
           self._mode = mode


   def _has_modes(optimizer: object) -> bool:
       """Whether ``optimizer``'s type defines callable ``train`` and ``eval``
       methods (``torch.optim.Optimizer`` defines neither)."""
       kind = type(optimizer)
       return callable(getattr(kind, "train", None)) and callable(getattr(kind, "eval", None))
   ```
   The first switch of a fit always calls the optimizer (mode `None`), so a resumed optimizer saved in eval mode is put back into train mode.

2. `src/nnx/nn/nn_model.py`, `NNModel._train_impl` (the import is function-local only to match the method's other imports; it breaks no cycle, since `nnx.optimizers` does not import `nnx.nn.nn_model`, and FEAT-095 (#944), which lands after this ticket, hoists it to module top):
   - Directly after `ctx.scheduler = scheduler  # read-only view for callbacks (#394)`:

     ```python
                 from ..optimizers import _OptimizerModes

                 optimizer_modes = _OptimizerModes([optimizer])
     ```
   - Directly before `for idx_batch, batch, is_last_batch in _enumerate_with_last(train_loader):` add `optimizer_modes.train()  # FEAT-156: train at the training weights`.
   - Directly after that batch loop, before `if stopped_mid_epoch:`, add:

     ```python
                 # FEAT-156: validate, call back, checkpoint and finish at the
                 # evaluation weights (a mid-epoch stop included).
                 optimizer_modes.eval()
     ```

3. `src/nnx/trainer/trainer.py`, `Trainer._train_impl`:
   - Directly after `ctx.trainer = self`:

     ```python
                 from ..optimizers import _OptimizerModes

                 optimizer_modes = _OptimizerModes(optimizers.values())
     ```
   - Directly before `for idx_batch, batch, is_last_batch in batches:` add `optimizer_modes.train()  # FEAT-156: train at the training weights`.
   - Directly after that batch loop, before `_require_epoch_batches(records, idx_epoch)`, add `optimizer_modes.eval()  # FEAT-156: validate, call back and checkpoint at the evaluation weights`.

   Resulting order per epoch in both loops: `on_epoch_begin` → `train()` → batches → `eval()` → validation → scheduler → `on_epoch_end` → `_commit_epoch`. The fit ends in eval mode, so the returned model, the final LAST refresh and `on_train_end` see the evaluation weights.

4. `docs/concepts.md`, end of §3.1 (directly before the `### 3.2.` heading), add:

   > **Optimizers with train and eval modes.** An optimizer whose class defines both `train()` and `eval()` (Schedule-Free, for example) is switched by both training loops: `train()` before each epoch's batches, `eval()` right after them. Validation, `on_epoch_end`, the epoch's checkpoints and the model `train()` returns therefore use the optimizer's evaluation weights, and a stateful resume trains on from its training weights. Other optimizers are never called.

5. `CHANGELOG.md`, `[Unreleased]` → `### Added`: ``- **Optimizer train and eval modes.** `NNModel.train` and `Trainer.train` call `optimizer.train()` before each epoch's batches and `optimizer.eval()` after them, for optimizers that define both (Schedule-Free). Validation, checkpoints and the returned model use the evaluation weights.``

**Worker setup.** Branch from `develop`. `uv sync --frozen --all-extras` installs torch and every extra the tests need.

## Acceptance criteria

- [ ] New `tests/test_optimizer_modes.py` with `_ZeroAtEval(torch.optim.SGD)`: `eval()` stores each parameter in `self.state[p]["y"]` and zeroes it; `train()` copies `y` back when present; both append to a class-level `calls` list. Registered in a fixture as `register_optimizer_factory("tests.zero_at_eval", 1, lambda groups, cfg: _ZeroAtEval(groups, lr=0.1), replace=True)` and unregistered after. Model: `FEED_FWD` 4→8→3, CE; 4 train batches and 2 val batches of 6 rows (generator seed 1). Check: `uv run pytest tests/test_optimizer_modes.py -q`
  - `test_validation_callbacks_checkpoints_and_the_end_see_the_eval_weights`: 2 epochs; `calls == ["train", "eval", "train", "eval"]`; each epoch's `val_edp.loss == pytest.approx(math.log(3))` (zero weights give uniform logits); a callback sees all-zero parameters in `on_epoch_end` both epochs; the returned model's parameters are zero; `NNCheckpoint.load(run=run.id, type=Checkpoints.LAST).net_state` is all zero.
  - `test_a_stateful_resume_trains_on_from_the_training_weights`: a callback stores `ctx.optimizer.state[p]["y"]` in `on_train_end`; 4 straight epochs equal 2 epochs plus a `resume_mode="stateful"` resume for 2 more, `torch.equal` per tensor; the resumed session logs `["train", "eval", "train", "eval"]`.
  - `test_trainer_switches_only_the_optimizers_with_modes`: `Trainer` with `"body"` = the factory on `layers.0.*` and `"head"` = plain SGD on `layers.1.*`, 2 epochs; `calls == ["train", "eval", "train", "eval"]`; `model.net.layers[0].weight` is all zero and `layers[1].weight` is not.
  - `test_an_optimizer_without_modes_is_left_alone`: `_has_modes(torch.optim.SGD(...))` is false and `_OptimizerModes([sgd]).eval()` raises nothing.
- [ ] Written first: the new tests fail on `develop`. Check: `uv run pytest tests/test_optimizer_modes.py -q` on `develop` with only the test added reports 4 failures
- [ ] Existing loops, resume and factory tests pass unchanged. Check: `uv run pytest tests/test_trainer.py tests/test_exact_resume.py tests/test_optimizer_factories.py -q`
- [ ] Docs build. Check: `uv run python -m scripts.docs.build_docs --check`
- [ ] The CHANGELOG bullet is under `[Unreleased]` → `### Added`. Check: `grep -n "Optimizer train and eval modes" CHANGELOG.md`
- [ ] `uv run ruff check src/ tests/ examples/ scripts/` and `uv run ruff format --check src/ tests/ examples/ scripts/` pass. Check: `uv run ruff check src/ tests/ examples/ scripts/ && uv run ruff format --check src/ tests/ examples/ scripts/`
- [ ] `uv run pyright --warnings` passes. Check: `uv run pyright --warnings`

## Evidence

| Location | What it shows |
|---|---|
| [nn_model.py L5834-L5902](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L5834-L5902) | `NNModel` batch loop, then validation, with no optimizer mode call |
| [nn_model.py L5987-L6022](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L5987-L6022) | `_commit_epoch` writes LAST/BEST from the live parameters |
| [trainer.py L810-L875](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/trainer/trainer.py#L810-L875) | `Trainer` batch loop, then validation |
| [trainer.py L915-L935](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/trainer/trainer.py#L915-L935) | `Trainer` epoch commit |
| [optimizers.py L72-L82](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/optimizers.py#L72-L82) | module exports (the new helper stays private) |
| [16_schedule_free.py](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/arch_b/16_schedule_free.py) | reference Schedule-Free AdamW and the mode-switching callback the loop replaces |
| [16_schedule_free.out](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/arch_b/16_schedule_free.out) | 1.5341 recorded vs 1.6614 at the averaged iterate; parity 3.58e-07; LAST holds x; resume 0.00e+00 |
| [nnx_mapping_architecture_b.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_architecture_b.md) | §14 P-OPT-MODE |

## Scope

**In:** duck-typed mode switching in both loops at the epoch boundaries above; tests; docs; CHANGELOG.

**Out:** mode switching around `predict` / `evaluate` called outside a fit (the fit already ends in eval mode); a public mode helper; bundling the `schedulefree` package as an extra; mode switching inside `lr_finder`.

## Dependencies

**Blocked by:** none.
**Blocks:** FEAT-095 (#944) (it hoists the `_OptimizerModes` import this ticket adds to `NNModel._train_impl`).
**Related:** none on the board.
