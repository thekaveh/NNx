---
id: FEAT-161
title: "[FEAT-161] Add a logger protocol and a CSV logger"
labels: ["enhancement", "area: training", "priority: P2", "roadmap: 2026-12-03"]
sources: ["LT top-10 item 2", "LS opportunity 3 (logging)"]
depends_on: []
related_issues: [1136, 540, 526]
status: READY
---

**Category:** Training · **Priority:** P2 · **Size:** M · **Evidence:** read at `747ac31` (develop); re-checked at `a237f15`

## Summary

FEAT-161: NNx's two experiment loggers, `TensorBoardCallback` and `WandbCallback`, each repeat the same per-epoch scalar collection, and there is no shared interface a new backend can implement. Add a `Logger` base class (`log_hparams(run_id, hparams, tags)`, `log_metrics(step, values)`, `finalize(status)`) whose hooks collect the run's configuration, NNx identity tags, the epoch's scalars and the fit's final status; move both callbacks onto it without changing what they write; and add `CSVLogger(path)`.

## Context

**What happens today.** Both callbacks build the same scalars in their own `on_epoch_end`. TensorBoard (`src/nnx/nn/callbacks.py` L661–L679):

```python
    def on_epoch_end(self, ctx: _CallbackContext) -> None:
        idp = ctx.idp
        if idp is None:
            return
        step = idp.epoch_idx

        for name, v in _edp_metric_iter(idp.train_edp):
            self._writer.add_scalar(f"train/{name}", v, step)
        for name, v in _edp_metric_iter(idp.val_edp):
            self._writer.add_scalar(f"val/{name}", v, step)
        for tag, v in _summary_metric_iter(idp):
            self._writer.add_scalar(tag, v, step)
        self._writer.add_scalar("lr", ctx.optimizer.param_groups[0]["lr"], step)
```

W&B (L710–L722) builds the same tags into one dict, `{"epoch": ..., "lr": ..., "train/...": ..., "val/...": ..., <summary tags>}`, and calls `self._run.log(log, step=idp.epoch_idx)`. Neither records the run's configuration, its NNx run id, or whether the fit completed or failed. `docs/comparison.md` §3.8 lists "Custom Logger API: Partial (Callback subclass)".

**Why it matters.** The roadmap study (reports/NNx research and ecosystem roadmap.md, [report](https://github.com/thekaveh/NNx/blob/173f95b/reports/NNx%20research%20and%20ecosystem%20roadmap.md)) ranks "a Logger protocol with MLflow/CSV" second among the features NNx should add (training-frameworks survey, top 10): Lightning ships MLflow, Comet, CSV and LitLogger loggers, Hugging Face 14 trackers, NNx two. The infrastructure survey adds that an NNx logger should carry NNx's identity into the tracker: "an MLflow logger should log `run.id`, the attempt id and the manifest SHA-256 as tags." FEAT-162 (MLflow) builds on this base.

**History.**
- #1136 (FIX-151, open) registers `tensorboard` and `wandb` in `nnx._optional` and rewrites the two callbacks' import guards in `__init__` (L651–L657, L698–L703). This ticket does not touch either `__init__`, so the two changes merge without overlap.
- #540: under DDP, `on_train_end` errors are kept and agreed on every rank (`_CallbackFinalizer(keep_error=True)`); the status this ticket adds is set in the same `__exit__`.
- #526 (FIX-059) added `ctx.failed_before_update`, set in `_CallbackFinalizer.__exit__` before `on_train_end` so QAT can hand the net back when nothing trained; `ctx.train_status` follows the same pattern.

**Background for the worker.**
- *`Callback`* (`src/nnx/nn/callbacks.py` L34–L70): hooks `on_train_begin`, `on_epoch_begin`, `on_epoch_end`, `on_train_end`, `on_optimizer_update`, each taking a `_CallbackContext` (`ctx.model`, `ctx.run`, `ctx.optimizer`, `ctx.idp`, …). `distributed` declares the rank behaviour under DDP: `"writer"` runs on the writer rank only and may write files; `None` is refused under DDP.
- *`_CallbackFinalizer`* (`src/nnx/nn/nn_model.py` L1451–L1514): a context manager around the fit. `start()` calls every `on_train_begin`; `__exit__(exc_type, exc, tb)` calls every started callback's `on_train_end`, also when the fit raised. `NNModel.train` and `Trainer.train` both use it (`src/nnx/trainer/trainer.py` L699, L757).
- *`_edp_metric_iter` / `_summary_metric_iter`* (L600–L632): the per-record scalars (loss, error, declared metrics) and the FEAT-003 summary tags.
- *`flatten_dict`* (`src/nnx/utils.py` L116–L129): `{"a": {"b": 1}}` → `{"a.b": 1}`.
- *Provenance* (`src/nnx/provenance.py`): with `train(provenance=ExperimentManifest(...))`, NNx writes the manifest, its fingerprint (SHA-256 of the canonical manifest) and the attempt record into `runs/<id>/` before the fit starts. `load_provenance(run_id)` returns a `ProvenanceRecord(manifest, fingerprint, attempt)` or `None`; `_load_provenance_tolerantly(run_id, root)` in `src/nnx/nn/params/nn_run.py` (L789–L802) warns instead of raising on unreadable files.
- *Run-id invariant*: callbacks are not part of `NNRun.state()`; nothing here changes a run id.

**Proposal.**

1. `src/nnx/nn/callbacks.py`, before `class TensorBoardCallback` (after `_summary_metric_iter`, L632), add:

```python
def _epoch_scalars(ctx: _CallbackContext) -> dict[str, float]:
    """The epoch's scalars every logger writes, keyed by tag: ``train/<name>``
    and ``val/<name>`` for the epoch records, the FEAT-003 summary tags
    (:func:`_summary_metric_iter`) and ``lr``, the primary optimizer's
    first-group learning rate, in that order."""
    idp = ctx.idp
    assert idp is not None
    values: dict[str, float] = {}
    for name, v in _edp_metric_iter(idp.train_edp):
        values[f"train/{name}"] = v
    for name, v in _edp_metric_iter(idp.val_edp):
        values[f"val/{name}"] = v
    for tag, v in _summary_metric_iter(idp):
        values[tag] = v
    values["lr"] = ctx.optimizer.param_groups[0]["lr"]
    return values


def _run_tags(run: Any) -> dict[str, str]:
    """The NNx identity tags a logger attaches to its run: ``nnx.run_id``
    always; ``nnx.provenance_fingerprint`` and ``nnx.attempt_id`` when the
    fit records a provenance manifest (``train(provenance=...)``)."""
    from .params.nn_run import _load_provenance_tolerantly

    tags = {"nnx.run_id": run.id}
    record = _load_provenance_tolerantly(run.id, None)  # unreadable files warn, as NNRun.load does
    if record is not None:
        tags["nnx.provenance_fingerprint"] = record.fingerprint
        if record.attempt is not None:
            tags["nnx.attempt_id"] = record.attempt.attempt_id
    return tags


class Logger(Callback):
    """Base class for experiment loggers: one hparams record, one metrics record per epoch, one final status.

    A subclass implements :meth:`log_metrics` and, when its backend
    stores them, :meth:`log_hparams` and :meth:`finalize`. The hooks call
    them: ``on_train_begin`` -> ``log_hparams(run_id, hparams, tags)`` with
    the run's flattened ``NNRun.state()`` (dotted keys, as in ``run.yaml``)
    and :func:`_run_tags`; ``on_epoch_end`` -> ``log_metrics(epoch_idx,
    values)`` with the epoch's ``train/...``, ``val/...``, summary and
    ``lr`` scalars; ``on_train_end`` -> ``finalize(status)``, where
    ``status`` is ``"completed"``, ``"failed"`` or ``"cancelled"`` (a
    ``KeyboardInterrupt``)."""

    def log_hparams(self, run_id: str, hparams: Mapping[str, Any], tags: Mapping[str, str]) -> None:
        """Record the run's configuration and identity tags. The default records nothing."""

    def log_metrics(self, step: int, values: Mapping[str, float]) -> None:
        """Record one epoch's scalars at ``step`` (the epoch index)."""
        raise NotImplementedError(f"{type(self).__name__} must implement log_metrics(step, values)")

    def finalize(self, status: str) -> None:
        """Close the logger's run with ``status``. The default does nothing."""

    def on_train_begin(self, ctx: _CallbackContext) -> None:
        from ..utils import flatten_dict

        self.log_hparams(ctx.run.id, flatten_dict(ctx.run.state()), _run_tags(ctx.run))

    def on_epoch_end(self, ctx: _CallbackContext) -> None:
        if ctx.idp is None:
            return
        self.log_metrics(ctx.idp.epoch_idx, _epoch_scalars(ctx))

    def on_train_end(self, ctx: _CallbackContext) -> None:
        self.finalize(ctx.train_status if ctx.train_status is not None else "completed")
```

   `Logger` is a base class, not a `typing.Protocol`: the hooks that call the three methods live on it, so a backend writes only the three methods. `Mapping` and `Any` are already imported (L19–L20).

2. `TensorBoardCallback` and `WandbCallback` (same file):
   - Change both base classes from `Callback` to `Logger`. Leave both `__init__` methods as they are (#1136 edits them).
   - TensorBoard: replace `on_epoch_end` and `on_train_end` (L661–L679) with
     ```python
         def log_metrics(self, step: int, values: Mapping[str, float]) -> None:
             """Write each scalar with ``add_scalar(tag, value, step)``; flush when ``flush_each_epoch``."""
             for tag, v in values.items():
                 self._writer.add_scalar(tag, v, step)
             if self._flush_each_epoch:
                 self._writer.flush()

         def finalize(self, status: str) -> None:
             """Close the SummaryWriter."""
             self._writer.close()
     ```
     The same `add_scalar` calls are made in the same order as today.
   - W&B: replace `on_epoch_end` and `on_train_end` (L710–L726) with
     ```python
         def log_metrics(self, step: int, values: Mapping[str, float]) -> None:
             """Log ``{"epoch": step, **values}`` at ``step``."""
             self._run.log({"epoch": step, **values}, step=step)

         def finalize(self, status: str) -> None:
             """Finish the W&B run when this callback started it."""
             if self._owns_run:
                 self._run.finish()
     ```
     The logged keys and values are the same as today; only the dict's key order changes (`lr` now comes after the metrics), which W&B ignores.
   - Neither overrides `log_hparams`, so neither writes anything new at `on_train_begin`.

3. `src/nnx/nn/nn_model.py`:
   - `_CallbackContext.__init__`, after `self.failed_before_update: bool = False` (L6969):
     ```python
             # FEAT-161: how the fit ended, set before on_train_end: "completed",
             # "failed", or "cancelled" (a KeyboardInterrupt). None until then.
             self.train_status: Optional[str] = None
     ```
   - `_CallbackFinalizer.__exit__`, directly after the two lines that set `failed_before_update` (L1479–L1480):
     ```python
             if exc is None:
                 self._ctx.train_status = "completed"
             elif isinstance(exc, KeyboardInterrupt):
                 self._ctx.train_status = "cancelled"
             else:
                 self._ctx.train_status = "failed"
     ```

4. New file `src/nnx/loggers.py`:

```python
"""Experiment loggers (FEAT-161): :class:`Logger`, the base every logger
subclasses, and :class:`CSVLogger`. ``TensorBoardCallback`` and
``WandbCallback`` (``nnx.nn.callbacks``) are loggers too."""

from __future__ import annotations

import csv
import os
from collections.abc import Mapping
from typing import IO, Any, Optional, Union

from .nn.callbacks import Logger

__all__ = ["CSVLogger", "Logger"]


class CSVLogger(Logger):
    """Write every epoch's scalars to a CSV file, one ``step,name,value`` row per scalar.

    Args:
        path: the CSV file. Its directory is created when missing; each fit
            overwrites the file (a resumed fit starts a new file).

    The file is opened at ``on_train_begin``, flushed after every epoch and
    closed at ``on_train_end`` whatever the fit's outcome. Values are written
    as Python floats. The run's configuration is not written: it is in
    ``runs/<id>/run.yaml``.
    """

    distributed = "writer"  # rank behaviour under DDP (FEAT-030): writes on the writer rank only

    def __init__(self, path: Union[str, os.PathLike[str]]) -> None:
        self.path = os.fspath(path)
        self._file: Optional[IO[str]] = None
        self._writer: Any = None

    def log_hparams(self, run_id: str, hparams: Mapping[str, Any], tags: Mapping[str, str]) -> None:
        """Open (truncate) the CSV file and write its ``step,name,value`` header."""
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        self._file = open(self.path, "w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow(("step", "name", "value"))
        self._file.flush()

    def log_metrics(self, step: int, values: Mapping[str, float]) -> None:
        """Append one row per scalar and flush."""
        if self._file is None:
            raise RuntimeError("CSVLogger.log_metrics called before on_train_begin opened the file")
        for name, value in values.items():
            self._writer.writerow((step, name, float(value)))
        self._file.flush()

    def finalize(self, status: str) -> None:
        """Close the file."""
        if self._file is not None:
            self._file.close()
            self._file = None
            self._writer = None
```

5. Exports, `src/nnx/__init__.py`:
   - Add `loggers,` to the `from . import (...)` list after `lm_tasks,`.
   - Add `Logger,` to the `from .nn.callbacks import (...)` block, before `LRMonitor,` (ruff's order).
   - Add `from .loggers import CSVLogger` directly before `from .lr_finder import LRFinderResult, lr_finder`.
   - In `__all__`, under `# Callbacks`, after `"WandbCallback",` add `"Logger",` and `"CSVLogger",`; after the `"lm_tasks",` entry add
     ```python
         # Experiment loggers: the Logger base and CSVLogger (FEAT-161)
         "loggers",
     ```
   - `tests/test_public_api_exports.py`: add `"loggers",` to `facades` after `"lm_tasks",`.

6. Docs:
   - `scripts/docs/api_reference_catalog.txt` §7.1: after `@api nnx.nn.callbacks.WandbCallback` add `@api nnx.nn.callbacks.Logger` and `@api nnx.loggers.CSVLogger` (blank line between, as the neighbours); then `uv run python -m scripts.docs.build_api_reference`.
   - `docs/concepts.md` §5: add `ctx.train_status   # "completed" / "failed" / "cancelled" in on_train_end` to the ctx listing after `ctx.failed_before_update`; in the "Built-in callbacks:" list (L646) and the listener list at L29, insert ", `Logger`, `CSVLogger`" directly after "`WandbCallback`" (at `747ac31` both lists then end "`TensorBoardCallback`, `WandbCallback`, `Logger`, `CSVLogger`."); and add after the `LRMonitor` paragraph:
     ```markdown
     **Loggers.** `Logger` (a `Callback`) is the base of NNx's experiment loggers: `TensorBoardCallback`, `WandbCallback` and `CSVLogger(path)` (`nnx.loggers`). A logger implements `log_metrics(step, values)` and, if its backend stores them, `log_hparams(run_id, hparams, tags)` and `finalize(status)`. NNx calls `log_hparams` at `on_train_begin` with the run's flattened `NNRun.state()` (dotted keys) and the tags `nnx.run_id`, plus `nnx.provenance_fingerprint` and `nnx.attempt_id` when the fit records a provenance manifest; `log_metrics` at every `on_epoch_end` with the epoch index and the `train/…`, `val/…`, summary and `lr` scalars; and `finalize` at `on_train_end` with `"completed"`, `"failed"` or `"cancelled"`. `CSVLogger` writes one `step,name,value` row per scalar and runs on the writer rank under DDP.
     ```
   - `docs/capabilities.md` Callbacks bullet (L53–L56): after "`WandbCallback` (`wandb` extra)" add "; both are `Logger`s, the base of NNx's experiment loggers, with `CSVLogger`".
   - `docs/comparison.md` §3.8: change the "Custom Logger API" row to ``| Custom Logger API | Yes (`Logger`: `log_hparams`, `log_metrics`, `finalize`) | Yes (Logger protocol) |`` and add a row after "Weights & Biases": ``| CSV | Yes (`CSVLogger`) | Yes |``.
   - `README.md` L318: in the listener list, insert ", `CSVLogger`" directly after "`WandbCallback`" (at `747ac31` it then ends "`TensorBoardCallback`, `WandbCallback`, `CSVLogger`)."). Then `uv run python -m scripts.docs.build_pypi_readme`: `PYPI_README.md` repeats that line, and `tests/test_pypi_publication.py` compares it with its render.
   - If FEAT-160 has landed first, these lists already name `EMACallback`; keep it.

7. `CHANGELOG.md`, `## [Unreleased]`, `### Added` (L65), as the last bullet of that list:
   ``- **Logger base class and CSV logger.** `nnx.Logger` (`log_hparams`, `log_metrics`, `finalize`) is the base of NNx's experiment loggers: it passes the run's configuration, the `nnx.run_id` and provenance tags, each epoch's scalars and the fit's final status. `TensorBoardCallback` and `WandbCallback` now subclass it and write the same values; `nnx.CSVLogger(path)` writes `step,name,value` rows. Callbacks see the fit's outcome as `ctx.train_status`.``

8. Tests, new file `tests/test_loggers.py` (`_model()`: a 3-in, 1-out `Nets.FEED_FWD` regression model built after `set_seed(0)`; `_params(n_epochs=2)` with 10 rows, `batch_size=4`, SGD `max_lr=0.01`, the same loader for training and validation; every test does `monkeypatch.chdir(tmp_path)` and sets `NNX_TQDM_DISABLE=1`). A `_Recording(Logger)` (`distributed = "writer"`) appends `("hparams", run_id, dict(hparams), dict(tags))`, `("metrics", step, dict(values))` and `("finalize", status)` to a list.
   - `test_logger_receives_hparams_metrics_and_completed_status`: the call kinds are `["hparams", "metrics", "metrics", "finalize"]`; `run_id == run.id`, `tags == {"nnx.run_id": run.id}`, `hparams["id"] == run.id`, `hparams["train.optim.max_lr"] == 0.01`; the metric steps are `[0, 1]`; for each, `values["train/loss"]`, `values["val/loss"]` equal the epoch records of `run.idps` (keep only idps with `val_edp is not None`: `run.idps` also holds per-batch entries) and `values["lr"] == 0.01`; the last call is `("finalize", "completed")`.
   - `test_logger_finalizes_with_the_failure_status`, parametrized over `(RuntimeError("boom"), "failed")` and `(KeyboardInterrupt(), "cancelled")`: `_Boom(error)`, a `Callback` placed after the logger, raises the error in `on_epoch_end`; the fit raises it and the logger's last call is `("finalize", status)`.
   - `test_logger_tags_carry_the_provenance_fingerprint_and_attempt`: `train(..., provenance=ExperimentManifest())`; the tags equal `{"nnx.run_id": run.id, "nnx.provenance_fingerprint": record.fingerprint, "nnx.attempt_id": record.attempt.attempt_id}` with `record = load_provenance(run.id)`.
   - `test_csv_logger_writes_one_row_per_scalar`: `CSVLogger(tmp_path / "logs" / "metrics.csv")` (the directory does not exist); the first row is `["step", "name", "value"]`; steps are `{0, 1}`; `train/loss`, `val/loss` and `lr` match the epoch records.
   - `test_a_logger_without_log_metrics_is_refused_at_the_first_epoch`: `class Incomplete(Logger)`, which implements nothing, raises `NotImplementedError` matching `Incomplete must implement log_metrics\(step, values\)`.
   - The TensorBoard and W&B tests in `tests/test_callbacks.py` (L765–L800), `tests/test_named_monitors.py` (L286–L308) and `tests/test_pass2_f_series.py` (F5/F6, L894–L945) pass without edits.

**Worker setup.** Branch from `develop`. `uv sync --frozen --all-extras` installs torch and every extra the tests need.

## Acceptance criteria

- [ ] The new tests fail on `develop` before the change. Check: `uv run pytest tests/test_loggers.py` fails on `develop` (the module does not exist).
- [ ] A logger receives the run's configuration, identity tags, every epoch's scalars and the final status. Check: `uv run pytest tests/test_loggers.py -k "hparams or failure_status or provenance"`
- [ ] `CSVLogger` writes one row per scalar; a logger without `log_metrics` is refused. Check: `uv run pytest tests/test_loggers.py -k "csv or without_log_metrics"`
- [ ] TensorBoard and W&B write the same values as before, with their tests unedited. Check: `uv run pytest tests/test_callbacks.py tests/test_named_monitors.py tests/test_pass2_f_series.py && git diff --exit-code develop -- tests/test_callbacks.py tests/test_named_monitors.py tests/test_pass2_f_series.py`
- [ ] Trainer runs and provenance attempts keep passing (the finalizer change). Check: `uv run pytest tests/test_trainer.py tests/test_attempt_provenance.py`
- [ ] The new names are exported. Check: `uv run pytest tests/test_public_api_exports.py`
- [ ] Docs describe the logger interface; `docs/api.md` and `PYPI_README.md` are regenerated. Check: `uv run python -m scripts.docs.build_api_reference && uv run python -m scripts.docs.build_pypi_readme && git diff --exit-code docs/api.md PYPI_README.md && uv run python -m scripts.docs.build_docs --check`
- [ ] `uv run ruff check src/ tests/ examples/ scripts/` and `uv run ruff format --check src/ tests/ examples/ scripts/` pass. Check: `uv run ruff check src/ tests/ examples/ scripts/ && uv run ruff format --check src/ tests/ examples/ scripts/`
- [ ] `uv run pyright --warnings` passes. Check: `uv run pyright --warnings`
- [ ] The CHANGELOG `### Added` bullet from step 7 is present. Check: `grep -c "Logger base class and CSV logger" CHANGELOG.md` prints `1`.

## Evidence

| Location | What it shows |
|---|---|
| [callbacks.py L34-L70](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/callbacks.py#L34-L70) | `Callback` and `distributed` |
| [callbacks.py L600-L632](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/callbacks.py#L600-L632) | The scalar iterators both loggers use |
| [callbacks.py L635-L726](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/callbacks.py#L635-L726) | `TensorBoardCallback` and `WandbCallback` |
| [nn_model.py L1451-L1514](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L1451-L1514) | `_CallbackFinalizer` and where `failed_before_update` is set |
| [nn_model.py L6925-L6969](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L6925-L6969) | `_CallbackContext` fields |
| [nn_run.py L789-L802](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/params/nn_run.py#L789-L802) | `_load_provenance_tolerantly` |
| [provenance.py L544-L585](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/provenance.py#L544-L585) | `ProvenanceRecord`, `load_provenance` |
| [comparison.md L128-L135](https://github.com/thekaveh/NNx/blob/747ac31/docs/comparison.md#L128-L135) | "Custom Logger API: Partial" |
| [LT top 10](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/libraries_training_frameworks.md) | Logger protocol with MLflow / CSV ranked second |
| [LS](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/libraries_specialized_infra.md) | Log `run.id`, the attempt id and the manifest SHA-256 as tags |
| #1136, #540, #526 | Optional-dependency registry for TB / W&B; DDP `on_train_end` errors; `failed_before_update` |

## Scope

**In:** `Logger`, `_epoch_scalars`, `_run_tags`, `ctx.train_status`, `CSVLogger`, TensorBoard and W&B on the base, exports, docs, tests.

**Out:** the MLflow logger (FEAT-162); per-step (batch) logging (it needs FEAT-154's hook); W&B or TensorBoard writing hparams or the final status (a behaviour change for existing users); the `nnx._optional` registration of `tensorboard` / `wandb` (#1136).

## Dependencies

**Blocked by:** —
**Blocks:** FEAT-162
**Related:** #1136 (merge note: this ticket leaves both `__init__` methods untouched), #540, #526
