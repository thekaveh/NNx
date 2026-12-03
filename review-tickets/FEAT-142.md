---
id: FEAT-142
title: "[FEAT-142] Report an all-masked classification microbatch's metrics as unset"
labels: ["enhancement", "area: training", "priority: P3", "review: 2026-11-27"]
sources: ["sweep note on FIX-120"]
depends_on: []
related_issues: [877, 504]
status: READY
---

**Category:** Training · **Priority:** P3 · **Size:** S · **Evidence:** read at `9dff2a3` (develop)

## Summary

FEAT-142: When every target of a training microbatch is ignored (`ignore_index`), its classification record reports `f1`, `recall`, `accuracy` and `precision` as `0.0`, a value it never computed. The values reach users: `run.idps`, `idps.csv`, and the TensorBoard and W&B callbacks when the microbatch ends an epoch. This ticket makes `_classification_edp_for_loss` leave those four fields `None`, as FIX-120 (#877) did for the paradigm steps.

## Context

**What happens today.** `_classification_edp_for_loss` (`src/nnx/nn/nn_model.py` L1858–L1870):

```python
    """The classification record of one batch; ``loss`` may be ``None``
    (an objective's all-masked microbatch has no loss of its own)."""
    _check_scorable_target(loss_fn, target, scoring=scoring)
    metric_target, metric_prediction = _classification_metric_tensors(loss_fn, target, prediction)
    if metric_target.numel() == 0:
        return NNEvaluationDataPoint(
            f1=0.0,
            recall=0.0,
            accuracy=0.0,
            precision=0.0,
            loss=loss,
            error=None,
        )
```

It builds the per-microbatch record for the default training step (L3370), `SupervisedObjective` (`objectives.py` L331), `KDObjective` (L452), `kd_train_step_factory` (`paradigms/distillation.py` L212), `feature_kd_train_step_factory` (L398) and `moe_train_step_factory` (`paradigms/moe.py` L149).

**Investigation: can the `0.0`s reach a user?** Yes. Run at `9dff2a3` with a task-free `CROSS_ENTROPY` model, `accumulate_grad_batches=2` and the loader `[(X[:2], Y[:2]), (X[2:], tensor([-100]))]` (the second microbatch has no valid target):

| Path | Second microbatch's record | Seen by |
|---|---|---|
| Default step | `loss` = the window's running loss, `accuracy = f1 = precision = recall = 0.0` | `run.idps[1].train_edp`, the `idps.csv` row, and the epoch-end callbacks (`ctx.idp` is the epoch's last record): `TensorBoardCallback` writes `train/accuracy = 0.0` and `train/f1 = 0.0` |
| `supervised_objective()` or `kd_objective(teacher, alpha=0.0)` | `loss` = the running loss (`None` with one microbatch per window), the four fields `0.0` | the same |
| An objective run whose every target is masked | every record: `loss=None` and the four fields `0.0` | the same, for the whole run |

Where the values do **not** go:
- The whole-epoch training summary (`monitors._TrainEpochSummary.add`, L1029–L1049) reads only `loss` and `error`, and computes declared metrics from the outputs. BEST selection, plateau scheduling and named monitors read that summary or `loss` / `error`.
- `EarlyStopping` rejects accuracy and F1 monitors (`callbacks.py` L185–L187).
- The run chart (`nn_run._epoch_values`, L396–L403) reads only `loss` and `error`.
- Validation cannot be all-masked: `evaluate()` raises `ValueError("evaluate() loader produced zero non-ignored samples")` (`nn_model.py` L3473).
- Without accumulation, the default step with a mean-reduced loss refuses an all-masked microbatch (its loss is NaN: `FloatingPointError`), so the default step reaches the branch only inside an accumulation window that holds a valid microbatch.

So the `0.0`s are visible in records and logs, but nothing ranks or schedules on them. `None` is the right value: a reader cannot tell `accuracy=0.0` from a model that is always wrong.

**Why it matters.** `_edp_metric_iter` (`callbacks.py` L600–L605) already documents the intended behaviour, and it is false for this record today: "Skips None values, so a regression record emits no classification fields and an all-masked record emits nothing rather than zeros."

**History.** #877 (FIX-120) removed the fabricated `0.0`s from seven paradigm steps and scoped this record out: "The all-masked classification microbatch in `nn_model._classification_edp_for_loss` (L1872–L1879), which is a different code path and not a paradigm step (not ticketed)." That ticket checked that `mean_of`, every renderer and `idps.csv` already handle `None` in these fields (regression and causal-LM records leave them `None`), and that `run.id` hashes parameters, not records. #504 (FIX-037) made an all-masked microbatch record the window's running loss (or `None`) instead of NaN; its loss behaviour is unchanged here.

**Background for the worker.**
- `NNEvaluationDataPoint` (EDP): a batch's or an epoch's metric record (`src/nnx/nn/params/nn_evaluation_data_point.py`). `f1`, `recall`, `accuracy`, `precision`, `loss` and `error` default to `None`.
- All-masked microbatch: a microbatch whose every target equals the loss's `ignore_index` (`-100` for `CrossEntropyLoss`), so `_classification_metric_tensors` leaves nothing to score.
- Running loss: inside an accumulation window, an all-masked microbatch records the mean loss of the window's valid microbatches so far (`_record_accumulation_loss`, `nn_model.py` L1733–L1758).
- `_edp_metric_iter(edp)` (`src/nnx/nn/callbacks.py` L600): the `(name, value)` pairs `TensorBoardCallback` and `WandbCallback` log for a record; it skips `None` fields.
- `_MASKED_TAIL`, `_task_free_objective`, `_linear`, `_sgd`, `_train_via` (`tests/test_objective_engine.py` L1753–L1757 and above): the existing fixtures of the #504 tests. `_linear()` is a fixed-weight 1→2 linear classifier that scores the valid microbatch `accuracy=0.5`.

**Proposal.**
1. In `src/nnx/nn/nn_model.py`, `_classification_edp_for_loss`, replace the docstring (L1858–L1859) and the masked branch's `return` (L1863–L1870) so that L1858–L1870 become:

   ```python
       """The classification record of one batch; ``loss`` may be ``None``
       (an objective's all-masked microbatch has no loss of its own). A batch
       whose every target is ignored has nothing to score: its ``f1``,
       ``recall``, ``accuracy`` and ``precision`` stay ``None``, never ``0.0``."""
       _check_scorable_target(loss_fn, target, scoring=scoring)
       metric_target, metric_prediction = _classification_metric_tensors(loss_fn, target, prediction)
       if metric_target.numel() == 0:
           return NNEvaluationDataPoint(loss=loss)
   ```

   The function is private and not in `docs/api.md`; nothing needs regenerating.

2. In `tests/test_objective_engine.py`, directly above the comment `# --- #512: stock-forward elementwise loss subclasses -------------------------` (L1834), add:

   ```python
   @pytest.mark.parametrize("name", ["default", "supervised", "kd-alpha-0"])
   def test_an_all_masked_microbatch_leaves_its_classification_metrics_unset(tmp_path, monkeypatch, name):
       """FEAT-142: a microbatch whose every target is ignored has nothing to
       score, so its record leaves f1, recall, accuracy and precision unset
       instead of a fabricated 0.0, and a logging callback writes only its loss."""
       from nnx.nn.callbacks import _edp_metric_iter

       monkeypatch.chdir(tmp_path)
       monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
       if name == "default":
           params = NNTrainParams(n_epochs=1, train_loader=_MASKED_TAIL, optim=_sgd(2), save_phase_checkpoints=False)
           run = _linear().train(params=params)
       else:
           run = _train_via("model", _linear(), _MASKED_TAIL, objective=_task_free_objective(name), optim=_sgd(2))
       valid, masked = (i.train_edp for i in run.idps)
       assert valid.accuracy == 0.5
       assert (masked.f1, masked.recall, masked.accuracy, masked.precision) == (None, None, None, None)
       assert masked.loss == pytest.approx(valid.loss)  # the window's running loss, unchanged
       assert dict(_edp_metric_iter(masked)) == {"loss": masked.loss}
   ```

   No existing test asserts the `0.0`s: the related modules pass unchanged (acceptance criteria).

3. Add to `CHANGELOG.md` under `## [Unreleased]` → `### Changed` (L9), directly after the "**Paradigm steps leave classification metrics unset.**" bullet (L20):

   ```
   - **An all-masked classification microbatch leaves its metrics unset.** When every target of a training microbatch is ignored (`ignore_index`), its record reports `f1`, `recall`, `accuracy` and `precision` as `None` instead of `0.0`. This covers the default training step and the supervised and KD objectives, and `kd_train_step_factory`, `feature_kd_train_step_factory` and `moe_train_step_factory`, which build the same record. `TensorBoardCallback` and `WandbCallback` log only its loss, and saved records (`idps.csv`, checkpoint metadata) hold an empty value where they held `0.0`. Its loss is unchanged.
   ```

**Worker setup.** Branch from `develop`. `uv sync --frozen --all-extras` installs torch and every extra the tests need.

## Acceptance criteria

- [ ] The new test fails on `develop` before the source change, in all three cases (`(0.0, 0.0, 0.0, 0.0) != (None, None, None, None)`). Check: `uv run pytest "tests/test_objective_engine.py::test_an_all_masked_microbatch_leaves_its_classification_metrics_unset"`
- [ ] After the change, the three cases pass. Check: `uv run pytest "tests/test_objective_engine.py::test_an_all_masked_microbatch_leaves_its_classification_metrics_unset"`
- [ ] The modules that train with masked targets or build this record pass unchanged. Check: `uv run pytest tests/test_objective_engine.py tests/test_paradigms_distillation.py tests/test_paradigms_feature_kd.py tests/test_paradigms_born_again.py tests/test_paradigms_moe.py tests/test_feed_fwd_moe.py tests/test_task_adapters.py tests/test_train_integration.py tests/test_trainer.py tests/test_callbacks.py tests/test_causal_lm_task.py tests/test_resume_parity.py`
- [ ] No `0.0` is left in the masked branch. Check: `grep -n "f1=0.0" src/nnx/nn/nn_model.py` prints nothing
- [ ] The CHANGELOG bullet is under `[Unreleased]` → `### Changed`. Check: `grep -n "An all-masked classification microbatch leaves its metrics unset" CHANGELOG.md` prints one line numbered between the `### Changed` and `### Fixed` headings
- [ ] `uv run ruff check src/ tests/ examples/ scripts/` and `uv run ruff format --check src/ tests/ examples/ scripts/` pass. Check: both commands
- [ ] `uv run pyright --warnings` passes. Check: `uv run pyright --warnings`

## Evidence

| Location | What it shows |
|---|---|
| [nn_model.py L1849-L1876](https://github.com/thekaveh/NNx/blob/9dff2a3/src/nnx/nn/nn_model.py#L1849-L1876) | `_classification_edp_for_loss`: the `0.0` branch |
| [nn_model.py L1733-L1758](https://github.com/thekaveh/NNx/blob/9dff2a3/src/nnx/nn/nn_model.py#L1733-L1758) | `_record_accumulation_loss`: the running loss of a masked microbatch |
| [nn_model.py L3370-L3376](https://github.com/thekaveh/NNx/blob/9dff2a3/src/nnx/nn/nn_model.py#L3370-L3376) | the default step builds its record here |
| [objectives.py L331-L338](https://github.com/thekaveh/NNx/blob/9dff2a3/src/nnx/objectives.py#L331-L338), [L452-L459](https://github.com/thekaveh/NNx/blob/9dff2a3/src/nnx/objectives.py#L452-L459) | `SupervisedObjective` and `KDObjective` records |
| [distillation.py L212-L218](https://github.com/thekaveh/NNx/blob/9dff2a3/src/nnx/paradigms/distillation.py#L212-L218), [L398-L404](https://github.com/thekaveh/NNx/blob/9dff2a3/src/nnx/paradigms/distillation.py#L398-L404), [moe.py L149-L155](https://github.com/thekaveh/NNx/blob/9dff2a3/src/nnx/paradigms/moe.py#L149-L155) | the paradigm factories' records |
| [nn_model.py L5830-L5839](https://github.com/thekaveh/NNx/blob/9dff2a3/src/nnx/nn/nn_model.py#L5830-L5839) | each microbatch's record becomes `run.idps[i].train_edp` |
| [callbacks.py L600-L618](https://github.com/thekaveh/NNx/blob/9dff2a3/src/nnx/nn/callbacks.py#L600-L618) | `_edp_metric_iter`: "an all-masked record emits nothing rather than zeros" |
| [callbacks.py L661-L668](https://github.com/thekaveh/NNx/blob/9dff2a3/src/nnx/nn/callbacks.py#L661-L668) | `TensorBoardCallback` logs the epoch's last record |
| [monitors.py L1029-L1049](https://github.com/thekaveh/NNx/blob/9dff2a3/src/nnx/monitors.py#L1029-L1049) | the epoch summary reads only `loss` and `error` |
| [nn_run.py L396-L403](https://github.com/thekaveh/NNx/blob/9dff2a3/src/nnx/nn/params/nn_run.py#L396-L403) | the run chart reads only `loss` and `error` |
| [callbacks.py L185-L187](https://github.com/thekaveh/NNx/blob/9dff2a3/src/nnx/nn/callbacks.py#L185-L187) | `EarlyStopping` rejects accuracy and F1 monitors |
| [nn_model.py L3473](https://github.com/thekaveh/NNx/blob/9dff2a3/src/nnx/nn/nn_model.py#L3473) | `evaluate()` refuses an all-masked loader |
| [test_objective_engine.py L1753-L1757](https://github.com/thekaveh/NNx/blob/9dff2a3/tests/test_objective_engine.py#L1753-L1757) | `_MASKED_TAIL` and `_task_free_objective` |
| [CHANGELOG.md L20](https://github.com/thekaveh/NNx/blob/9dff2a3/CHANGELOG.md#L20) | FIX-120's bullet, which the new one follows |
| #877 | FIX-120: the same rule for paradigm steps; scoped this record out |
| #504 | FIX-037: an all-masked microbatch's loss (running loss or `None`) |

## Scope

**In:** the masked branch and docstring of `_classification_edp_for_loss`, one parametrized test, the CHANGELOG bullet.

**Out:**
- `loss` and `error` of a masked record: unchanged (#504's rule).
- The default step records `loss=0.0` for an all-masked microbatch that opens its accumulation window (before any valid microbatch), where `supervised_objective()` records `None`; `SupervisedObjective`'s docstring says the two agree. A separate finding; no ticket.
- Task records (`TaskSpec` models): their accumulators already return an empty record (`status="empty"`, `src/nnx/tasks.py` L641–L642) with these fields unset.

## Dependencies

**Blocked by:** none
**Blocks:** none
**Related:** #877, #504
