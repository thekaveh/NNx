---
id: FEAT-150
title: "[FEAT-150] Add a verbose switch to train()"
labels: ["enhancement", "area: fluent-api", "priority: P3", "roadmap: 2026-12-03"]
sources: ["PA Q12 (P-VERBOSE)"]
depends_on: []
related_issues: [190, 928]
status: READY
---

**Category:** Fluent API · **Priority:** P3 · **Size:** M · **Evidence:** read at `747ac31` (develop); re-checked at `a237f15`

## Summary

FEAT-150: `NNModel.train()` and `Trainer.train()` always print a "Run Details..." table of the run's configuration, a tqdm progress bar and a final "Run saved to …" line. The only switch today is the `NNX_TQDM_DISABLE` environment variable, which hides the bar and nothing else, so scripts that want a quiet run wrap `train()` in `contextlib.redirect_stdout`. Add `verbose: bool = True` to `NNTrainParams` and `NNTrainerParams`, plus a `verbose(...)` setter on `NNTrainerParamsBuilder`. `verbose=False` stops all three outputs. It is a runtime-only field like `overwrite_existing`: it is never in `state()`, so no run id changes. `NNX_TQDM_DISABLE` keeps working as it does today.

## Context

**What happens today.**

`NNModel._train_impl` prints the table on the writing rank (`src/nnx/nn/nn_model.py` L5631-L5632):

```python
            if writes:
                Utils.print_table(header=False, title="Run Details...", data=Utils.flatten_dict(data=run.state()))
```

It opens the bar at L5725 (`_training_bar(n_iter) as tqdm_bar`) and ends with `_print_run_saved(run.id)` under the same `if writes:` (L6071-L6072). `Trainer._train_impl` does the same without the `writes` guard: the "Trainer Run Details..." table at `src/nnx/trainer/trainer.py` L747-L751, the bar at L756 and `_print_run_saved(run.id)` at L969.

The bar's only switch is the environment (`nn_model.py` L2720-L2726):

```python
def _training_bar(n_iter: Optional[int]) -> tqdm:
    ...
    disabled = os.environ.get("NNX_TQDM_DISABLE", "").lower() in {"1", "true", "yes"}
    return tqdm(colour="blue", total=n_iter, desc="Training", disable=disabled)
```

`_print_run_saved` (`src/nnx/nn/params/nn_run.py` L166-L170) prints an empty line and then `Run saved to runs/<id> (relative to the working directory)`. Neither file has another `print`; warnings go through `warnings.warn` and are not affected.

**How the other non-run-id train options are passed.** `train()` takes the configuration in one params object; its other keyword arguments are objects, not switches (callbacks, step functions, `salt`, components, objective, provenance, history, compile, distributed; `nn_model.py` L5159-L5171, `trainer.py` L317-L326). The runtime-only switches live on the params classes as `field(repr=False, default=...)` and stay out of `state()`, because `state()` lists its keys explicitly:
- `NNTrainParams` (`src/nnx/nn/params/nn_train_params.py` L283-L285): `resume_from_run_id`, `resume_from_checkpoint`, `parent_run_id`, `overwrite_existing`; then `resume_mode` and `resume_epochs`.
- `NNTrainerParams` (`src/nnx/trainer/params.py` L94): `overwrite_existing`.
- Bool switches are checked by the shared `_validate_common(params, owner, flags)` (`nn_train_params.py` L153-L155), which refuses a non-bool with "`<owner>.<flag> must be a bool, got <value>`". `NNTrainParams` passes `("save_phase_checkpoints", "overwrite_existing")` at L313; `NNTrainerParams` passes three flags at L159-L161.
- `NNTrainerParamsBuilder` carries every field named in `_PARAMS_FIELDS` (`src/nnx/trainer/params_builder.py` L50-L58) and has one setter per field, for example `overwrite_existing` (L189-L193).

**Why the params field and not a `train()` keyword.** The study proposes `train(..., verbose: bool = True)`. This ticket puts the switch on the params instead, for three reasons found in the code:
1. It follows `overwrite_existing`, the closest existing switch: runtime-only, not in the run id, on both params classes and the builder.
2. Several library entry points take the params and call `train()` themselves, and `dataclasses.replace` carries every field through them: `ExperimentPlan._compile_train` (`src/nnx/plans.py` L1088-L1093), `born_again_train` (`src/nnx/paradigms/born_again.py` L172-L180) and the bundle resume in `src/nnx/bundles.py` L262-L274. A `train()` keyword would need a new argument on each of them. With the field, `ExperimentPlan().with_train(replace(train, verbose=False)).fit()` runs silently with no change to `plans.py`; this was run for this ticket.
3. The fluent API (`area: fluent-api`) reaches it through `NNTrainerParams.builder().verbose(False)`, and `from_params` copies it like any other field.

**Why it matters.** The roadmap study ([reports/NNx research and ecosystem roadmap.md](https://github.com/thekaveh/NNx/blob/173f95b/reports/NNx%20research%20and%20ecosystem%20roadmap.md), "P0: correctness and measured speed", the P-VERBOSE row; [nnx_mapping_posttraining_a.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_posttraining_a.md), Q12 "P-VERBOSE") found that its post-training scripts wrap every `train()` in `contextlib.redirect_stdout` to keep their output readable. The board's own reproduction scripts do the same: 16 issue bodies silence `train()` with `redirect_stdout` or a `quiet()` wrapper. Searches, plans and notebooks that train many small runs print one table and one bar per run.

**History.**
- #190 (closed) moved the completion message to one shared function, `_print_run_saved`, with a path relative to the working directory, and `tests/test_run_display_path.py` pins its wording. This ticket does not change the wording; it only skips the call.
- No board issue proposes a quiet mode or a `verbose` switch.

**Correction to the study.** The study's signature is a `train()` keyword that gates only the config table. This ticket uses a params field (reasons above) and gates all three outputs, because the bar and the "Run saved to" line are the rest of what `redirect_stdout` was hiding.

**Background for the worker.**
- `writes` in `NNModel._train_impl` is false on non-zero DDP ranks; keep that guard and add `params.verbose` to it.
- `_training_bar` is shared by both loops; give it a keyword so both pass `params.verbose`.
- `NNX_TQDM_DISABLE` keeps its meaning: with `verbose=True` the variable still hides the bar; with `verbose=False` the bar is hidden whatever the variable says.
- `train_contrastive` (`src/nnx/embeddings/contrastive_trainer.py` L337) has its own `verbose: bool = False` keyword for its own per-epoch print; it is a standalone loop and is not touched.
- `docs/api.md` shows both params signatures and the builder's methods, so it must be regenerated.

**Proposal.**

1. `src/nnx/nn/params/nn_train_params.py`: after `overwrite_existing` (L285), add:

   ```python
       # FEAT-150 — False silences what train() prints: the "Run Details..."
       # table, the progress bar and the "Run saved to" line. Runtime-only:
       # never part of state() or the run id. NNX_TQDM_DISABLE still hides the
       # progress bar on its own.
       verbose: bool = field(repr=False, default=True)
   ```

   and at L313 add the flag:

   ```python
           _validate_common(self, "NNTrainParams", ("save_phase_checkpoints", "overwrite_existing", "verbose"))
   ```

2. `src/nnx/trainer/params.py`: after `overwrite_existing` (L94), add:

   ```python
       # FEAT-150 — False silences what Trainer.train() prints (the "Trainer Run
       # Details..." table, the progress bar, the "Run saved to" line).
       # Runtime-only: never part of state() or the run id.
       verbose: bool = field(repr=False, default=True)
   ```

   and replace L159-L161 with:

   ```python
           _validate_common(
               self,
               "NNTrainerParams",
               ("save_phase_checkpoints", "auto_step_schedulers", "overwrite_existing", "verbose"),
           )
   ```

3. `src/nnx/trainer/params_builder.py`: add `"verbose",` to `_PARAMS_FIELDS` after `"overwrite_existing",` (L58), and after the `overwrite_existing` setter (L193) add:

   ```python
       def verbose(self, value: bool) -> NNTrainerParamsBuilder:
           """Whether ``Trainer.train()`` prints its run-details table, progress
           bar and "Run saved to" line. Default True; not part of `state()` or
           the run id."""
           self._fields["verbose"] = value
           return self
   ```

4. `src/nnx/nn/nn_model.py`:
   - replace `_training_bar` (L2720-L2726) with:

     ```python
     def _training_bar(n_iter: Optional[int], *, verbose: bool = True) -> tqdm:
         """The progress bar both training loops show: ``n_iter`` steps, blue,
         titled "Training", hidden when ``NNX_TQDM_DISABLE`` is ``1``, ``true`` or
         ``yes`` (any case), as in tests, CI and non-TTY runs, or when the run's
         params set ``verbose=False`` (FEAT-150). Use it as a context manager."""
         disabled = not verbose or os.environ.get("NNX_TQDM_DISABLE", "").lower() in {"1", "true", "yes"}
         return tqdm(colour="blue", total=n_iter, desc="Training", disable=disabled)
     ```

   - L5631: `if writes:` → `if writes and params.verbose:`;
   - L5725: `_training_bar(n_iter) as tqdm_bar,` → `_training_bar(n_iter, verbose=params.verbose) as tqdm_bar,`;
   - L6071: `if writes:` → `if writes and params.verbose:`.

5. `src/nnx/trainer/trainer.py`:
   - wrap the table at L747-L751 in `if params.verbose:`;
   - L756: `_training_bar(n_iter) as tqdm_bar,` → `_training_bar(n_iter, verbose=params.verbose) as tqdm_bar,`;
   - L969: `_print_run_saved(run.id)` → `if params.verbose:` followed by the indented call.

6. New `tests/test_train_verbose.py`:

   ```python
   """FEAT-150: `verbose=False` on the train params silences `train()`.

   `NNTrainParams.verbose` and `NNTrainerParams.verbose` (default True) gate
   the "Run Details..." table, the progress bar and the "Run saved to" line.
   They are runtime-only: never in `state()`, so no run id changes.
   """

   from __future__ import annotations

   import pytest
   import torch
   from torch.utils.data import DataLoader, TensorDataset

   from nnx import (
       Activations,
       Devices,
       Losses,
       Nets,
       NNEvaluationDataPoint,
       NNModel,
       NNModelParams,
       NNOptimParams,
       NNParams,
       NNTrainerParams,
       NNTrainParams,
       Trainer,
       TrainerStepContext,
   )


   def _model() -> NNModel:
       torch.manual_seed(0)
       return NNModel(
           net_params=NNParams(input_dim=4, output_dim=2, hidden_dims=[8], dropout_prob=0.0, activation=Activations.RELU),
           params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
       )


   def _loader() -> DataLoader:
       generator = torch.Generator().manual_seed(0)
       data = TensorDataset(torch.randn(16, 4, generator=generator), torch.randint(0, 2, (16,), generator=generator))
       return DataLoader(data, batch_size=8)


   def _train_params(**options) -> NNTrainParams:
       return NNTrainParams(
           n_epochs=1, train_loader=_loader(), optim=NNOptimParams.builder().sgd(max_lr=0.1).build(), **options
       )


   def _trainer_params(verbose: bool) -> NNTrainerParams:
       return (
           NNTrainerParams.builder()
           .n_epochs(1)
           .train_loader(_loader())
           .optimizer("main", NNOptimParams.builder().sgd(max_lr=0.1).build())
           .verbose(verbose)
           .build()
       )


   def _step(ctx: TrainerStepContext) -> NNEvaluationDataPoint:
       model, optimizer = ctx.model, ctx.optimizers["main"]
       optimizer.zero_grad()
       (x,), y = model.net.unpack_batch(ctx.batch)
       loss = model.loss_fn(model.net(x), y)
       loss.backward()
       optimizer.step()
       return NNEvaluationDataPoint(loss=float(loss.detach()), error=float(loss.detach()))


   @pytest.fixture
   def _bar_shown(tmp_path, monkeypatch):
       """Train in an empty directory with the progress bar enabled."""
       monkeypatch.chdir(tmp_path)
       monkeypatch.delenv("NNX_TQDM_DISABLE", raising=False)


   @pytest.mark.usefixtures("_bar_shown")
   def test_nnmodel_train_prints_by_default(capsys):
       _model().train(params=_train_params())
       out, err = capsys.readouterr()
       assert "Run Details..." in out and "Run saved to runs/" in out
       assert "Training" in err  # the progress bar


   @pytest.mark.usefixtures("_bar_shown")
   def test_nnmodel_train_with_verbose_false_prints_nothing(capsys):
       run = _model().train(params=_train_params(verbose=False))
       assert capsys.readouterr() == ("", "")
       assert run.idps  # it trained


   @pytest.mark.usefixtures("_bar_shown")
   @pytest.mark.parametrize("verbose", [True, False])
   def test_trainer_train_follows_verbose(capsys, verbose):
       Trainer(_model()).train(params=_trainer_params(verbose), trainer_step_fn=_step)
       out, err = capsys.readouterr()
       assert ("Trainer Run Details..." in out) is verbose
       assert ("Run saved to runs/" in out) is verbose
       assert ("Training" in err) is verbose
       if not verbose:
           assert (out, err) == ("", "")


   def test_verbose_is_not_part_of_the_run_id():
       assert _train_params(verbose=False).state() == _train_params().state()
       assert _trainer_params(False).state() == _trainer_params(True).state()
       builder = NNTrainerParams.builder().from_params(_trainer_params(False))
       assert builder.build().verbose is False


   @pytest.mark.parametrize("value", ["no", 0, None])
   def test_verbose_must_be_a_bool(value):
       with pytest.raises(ValueError, match=r"NNTrainParams\.verbose must be a bool"):
           _train_params(verbose=value)
       with pytest.raises(ValueError, match=r"NNTrainerParams\.verbose must be a bool"):
           NNTrainerParams(n_epochs=1, optims={"main": NNOptimParams.builder().sgd(max_lr=0.1).build()}, verbose=value)
   ```

7. `docs/quickstart-recipes.md` §2.7 "Silencing the progress bar (CI / non-TTY)": keep the heading and the three existing paragraphs, and after L357 add:

   > To silence one run from code, set `verbose=False` on its training parameters: `NNTrainParams(..., verbose=False)` for `NNModel.train()`, and `NNTrainerParams(..., verbose=False)` or `NNTrainerParams.builder().verbose(False)` for `Trainer.train()`. The run then prints nothing itself: no "Run Details..." table, no progress bar and no "Run saved to" line. Warnings still show. `verbose` is not part of the run id, so the same configuration keeps its id and run directory whichever value it has. With `verbose=True`, the default, `NNX_TQDM_DISABLE` still hides the bar.

8. `docs/concepts.md` L388: after "So notebook output that captures the line is identical wherever it executes." add "A run whose training parameters set `verbose=False` prints neither this line nor its run-details table nor the progress bar."

9. `CHANGELOG.md`, under `## [Unreleased]` → `### Added` (L65), after the last bullet of that list:

   ```markdown
   - **`train()` can run silently.** `NNTrainParams(verbose=False)` and `NNTrainerParams(verbose=False)` (or `NNTrainerParams.builder().verbose(False)`) stop `NNModel.train()` and `Trainer.train()` printing the run-details table, the progress bar and the "Run saved to" line. The default, `True`, keeps today's output; `verbose` is not part of the run id. `NNX_TQDM_DISABLE` still hides the progress bar on its own.
   ```

10. Regenerate `docs/api.md`: `uv run python -m scripts.docs.build_api_reference`. The diff is the two dataclass signatures (each gains `verbose: 'bool' = True`) and a new `NNTrainerParamsBuilder.verbose` entry.

This change was applied to a copy of `747ac31` and run there: the new file passes (8 tests), and 5,176 existing tests in the 112 files that build train params or read `state()` pass, including `tests/test_trainer.py`, `tests/test_nn_trainer_params_builder.py`, `tests/test_plan_execution.py`, `tests/test_run_display_path.py` and `tests/test_optimizer_factories.py`. Ruff and pyright report nothing new, and the docs build check passes.

**Worker setup.** Branch from `develop`. `uv sync --frozen --all-extras` installs torch and every extra the tests need.

## Acceptance criteria

- [ ] With `verbose=False`, `NNModel.train()` and `Trainer.train()` write nothing to stdout or stderr, with `NNX_TQDM_DISABLE` unset. Check: `uv run pytest tests/test_train_verbose.py -q -k "prints_nothing or follows_verbose"`
- [ ] By default both still print the table, the bar and the "Run saved to" line. Check: `uv run pytest tests/test_train_verbose.py -q -k "prints_by_default or follows_verbose"`
- [ ] `verbose` is not in `state()` of either params class, the builder carries it through `from_params`, and the built-in run ids are unchanged. Check: `uv run pytest tests/test_train_verbose.py -q -k run_id && uv run pytest tests/test_optimizer_factories.py::test_builtin_run_ids_are_unchanged -q`
- [ ] A non-bool `verbose` raises "`NNTrainParams.verbose must be a bool, got 'no'`" (and the `NNTrainerParams` equivalent). Check: `uv run pytest tests/test_train_verbose.py -q -k must_be_a_bool`
- [ ] Written first: the new tests fail on `develop`. Check: `uv run pytest tests/test_train_verbose.py -q` on `develop` with only the test file added: 7 of 8 fail; `test_nnmodel_train_prints_by_default` passes
- [ ] The existing trainer, builder, plan and display-path suites pass unchanged. Check: `uv run pytest tests/test_trainer.py tests/test_nn_trainer_params_builder.py tests/test_trainer_params.py tests/test_plan_execution.py tests/test_run_display_path.py -q`
- [ ] `NNX_TQDM_DISABLE` is still read in one place, `_training_bar`. Check: `grep -rn "NNX_TQDM_DISABLE" src/nnx` prints only `nn_model.py` lines inside `_training_bar`
- [ ] The docs say how to silence a run. Check: `grep -n "verbose=False" docs/quickstart-recipes.md docs/concepts.md`
- [ ] The CHANGELOG bullet is under `## [Unreleased]` → `### Added`. Check: ``grep -n "train()\` can run silently" CHANGELOG.md``
- [ ] `docs/api.md` is regenerated and lists the new setter. Check: `uv run python -m scripts.docs.build_api_reference && git diff --exit-code docs/api.md && grep -n "NNTrainerParamsBuilder.verbose" docs/api.md`
- [ ] Lint, format and types are clean. Check: `uv run ruff check src/ tests/ examples/ scripts/ && uv run ruff format --check src/ tests/ examples/ scripts/ && uv run pyright --warnings`
- [ ] The docs build is clean. Check: `uv run python -m scripts.docs.build_docs --check`

## Evidence

| Link | What it shows |
|---|---|
| [nn_model.py L5663-L5664](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L5663-L5664) | `NNModel.train` prints the "Run Details..." table on every writing run |
| [nn_model.py L5757](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L5757) | The progress bar is opened |
| [nn_model.py L6103-L6104](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L6103-L6104) | The "Run saved to" line |
| [nn_model.py L2722-L2728](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L2722-L2728) | `_training_bar`: the environment variable is the only switch |
| [trainer.py L747-L756](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/trainer/trainer.py#L747-L756) | `Trainer.train` prints its table and opens the bar |
| [trainer.py L968-L969](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/trainer/trainer.py#L968-L969) | `Trainer.train` prints the "Run saved to" line |
| [nn_run.py L166-L170](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/params/nn_run.py#L166-L170) | `_print_run_saved`, shared since #190 |
| [nn_train_params.py L283-L285](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/params/nn_train_params.py#L283-L285) | The runtime-only fields, `overwrite_existing` among them |
| [nn_train_params.py L153-L155](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/params/nn_train_params.py#L153-L155) | The shared bool-flag check |
| [nn_train_params.py L327-L342](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/params/nn_train_params.py#L327-L342) | `state()` lists its keys explicitly, so a new field stays out of the run id |
| [params.py L92-L94](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/trainer/params.py#L92-L94) | `NNTrainerParams`' switches |
| [params_builder.py L189-L193](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/trainer/params_builder.py#L189-L193) | The `overwrite_existing` setter the new one copies |
| [plans.py L1088-L1093](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/plans.py#L1088-L1093) | `ExperimentPlan` passes the train params through `replace`, so a params field reaches `fit()` |
| [born_again.py L172-L180](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/paradigms/born_again.py#L172-L180) | Another wrapper that calls `train()` with the caller's params |
| [quickstart-recipes.md L349-L357](https://github.com/thekaveh/NNx/blob/747ac31/docs/quickstart-recipes.md#L349-L357) | §2.7, today only about `NNX_TQDM_DISABLE` |
| [nnx_mapping_posttraining_a.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_posttraining_a.md) | Q12 P-VERBOSE: the scripts silence `train()` with `redirect_stdout` |

## Scope

**In:** the `verbose` field on `NNTrainParams` and `NNTrainerParams`, its validation and builder setter; the three gated outputs in both training loops; the tests, the two docs paragraphs, the CHANGELOG line and the regenerated `docs/api.md`.

**Out:** changing `NNX_TQDM_DISABLE`; a `train()` keyword; silencing warnings or logging; `train_contrastive`'s own `verbose`; evaluation, export or `predict` output; changing the "Run saved to" wording.

## Dependencies

**Blocked by:** none.
**Blocks:** none.
**Related:** #190 (closed; the shared "Run saved to" line), #928 (FEAT-079, open; it extracts helpers from `NNModel._train_impl` but does not move the three lines this ticket edits, so whichever lands second rebases).
