"""Callback protocol and standard callbacks for NNModel.train().

The protocol gives `train()` discrete lifecycle hooks (on_train_begin, on_epoch_begin, on_batch_end, on_epoch_end, on_train_end, on_optimizer_update) and lets a callback signal
early termination by setting `ctx.should_stop = True`.

The legacy callable signature `Callable[[List[NNIterationDataPoint]], None]`
is preserved via _LegacyCallback (which adapts to on_epoch_end) so existing
notebooks keep working.
"""

from __future__ import annotations

import math
import os
import re
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, Optional, Union, cast

from .._metrics import _resolve_metric_with_provenance
from .._optional import require
from .._validation import require_count, require_finite_real
from .._warnings import _warn_at_user_frame
from ..components import ComponentSpec
from ..monitors import MetricSpec, MonitorSpec, MonitorTracker
from ..transforms import _snapshot_transforms
from .params.nn_checkpoint import _MODEL_CHECKPOINT_TAG, NNCheckpoint, NNCheckpointTransform, _snapshot_state_dict
from .params.nn_iteration_data_point import NNIterationDataPoint

if TYPE_CHECKING:
    from .nn_model import _CallbackContext
    from .params.nn_evaluation_data_point import NNEvaluationDataPoint


class Callback:
    """Base class for training callbacks. Override any subset of the hooks.

    ``distributed`` declares the callback's rank behaviour under
    ``train(distributed=DDP())``: ``"all"`` — run on every rank
    (it must not write files: records and decisions are identical on every
    rank); ``"writer"`` — run on the writer rank only (it may write; it must
    not change control flow such as ``ctx.should_stop``); ``"unsupported"``
    — refused (it writes when constructed: use
    ``nnx.distributed.writer_only``). ``None`` (undeclared) is refused under
    DDP and ignored otherwise."""

    distributed: Optional[str] = None

    def on_train_begin(self, ctx: _CallbackContext) -> None:
        pass

    def on_epoch_begin(self, ctx: _CallbackContext) -> None:
        pass

    def on_epoch_end(self, ctx: _CallbackContext) -> None:
        pass

    def on_batch_end(self, ctx: _CallbackContext, batch_idx: int, record: NNEvaluationDataPoint) -> None:
        """Called after every training batch (microbatch) of every training
        path — the default step, a ``train_step_fn``, an objective run and
        ``Trainer`` — with the batch's index in its epoch and the record the
        step returned (detached values; under ``distributed=DDP()`` the
        global batch's, identical on every rank). ``ctx.epoch`` is the
        epoch. It runs after the record is appended and before a mid-epoch
        stop is decided."""
        pass

    def on_train_end(self, ctx: _CallbackContext) -> None:
        pass

    def on_optimizer_update(self, ctx: _CallbackContext, event: Any) -> None:
        """Called once per committed optimizer update, on every training
        path: the default step, a ``train_step_fn`` that calls
        ``ctx.report_update()``, an objective run, and ``Trainer`` step
        functions (once per ``ctx.report_update(name)``) — never per
        microbatch, for an all-masked window or a skipped step. ``event``
        is a detached ``nnx.objectives.UpdateEvent`` (optimizer name, its
        update index, epoch / batch, microbatches, loss values; ``loss`` is
        ``None`` and ``losses`` empty outside an objective run);
        ``ctx.update_count`` is the event's ``update_idx``."""

    def checkpoint_transforms(self) -> tuple[NNCheckpointTransform, ...]:
        """Completed topology transforms to persist on the final checkpoint."""
        return ()


def _hooks_batches(callback: Any) -> bool:
    """Whether ``callback``'s type overrides ``Callback.on_batch_end`` (FEAT-154)."""
    hook = getattr(type(callback), "on_batch_end", None)
    return callable(hook) and hook is not Callback.on_batch_end


def _hooks_updates(callback: Any) -> bool:
    """Whether ``callback``'s type overrides ``Callback.on_optimizer_update``
    (FEAT-153): only such callbacks make a step judge its update."""
    hook = getattr(type(callback), "on_optimizer_update", None)
    return callable(hook) and hook is not Callback.on_optimizer_update


def _changes_topology(callback: Any) -> bool:
    """Whether ``callback`` changes ``model.net``'s topology mid-run (e.g.
    QAT): its type overrides ``Callback.checkpoint_transforms``. One
    predicate for the compile=, DDP and JEPA refusals (#510)."""
    return isinstance(callback, Callback) and type(callback).checkpoint_transforms is not Callback.checkpoint_transforms


class _LegacyCallback(Callback):
    """Adapts a plain Callable[[List[IDP]], None] into a Callback.

    Old notebook code: `model.train(params, callbacks=[lambda idps: plot(idps)])`.
    The original train() called the callable after each epoch with the running
    idps list and a `clear_output(wait=True)` first. This shim preserves both.
    """

    distributed = "writer"  # a plain function may write anything: writer rank only (FEAT-030)

    def __init__(self, fn: Callable[[list[NNIterationDataPoint]], None]):
        self._fn = fn
        # Lazy resolution of IPython.display.clear_output, cached on first
        # use. Keeps `import nnx` from pulling in IPython for users who
        # never use a legacy lambda-style callback, AND avoids the
        # per-epoch dict-lookup cost of `from ... import` in the hot path.
        self._clear_output: Optional[Callable] = None

    def on_epoch_end(self, ctx: _CallbackContext) -> None:
        if self._clear_output is None:
            try:
                from IPython.display import clear_output
            except ImportError:
                clear_output = lambda **_kwargs: None

            self._clear_output = clear_output

        self._clear_output(wait=True)
        self._fn(ctx.idps)


class EarlyStopping(Callback):
    """Stop training when the monitored metric stops improving.

    Args:
        monitor: which data-point field to track. ``None`` (default) selects
                 automatically from the validation data point, once per
                 ``train()`` call: ``val_edp.error`` when the first validated
                 epoch reports a finite error, otherwise ``val_edp.loss`` when it
                 reports a finite loss (regression and other evaluators that
                 leave ``error`` as ``None``). The choice then stays fixed for
                 that run; ``selected_monitor`` reports it. The default never
                 reads training metrics and only supports ``mode="min"``.
                 An explicit ``"val_edp.error"``, ``"val_edp.loss"``,
                 ``"train_edp.error"`` or ``"train_edp.loss"`` reads exactly that
                 field with no fallback. Unlike BEST selection and
                 ReduceLROnPlateau, there is no validation→training fallback.
                 When the tracked field (or its whole data point) is absent, the
                 epoch is not counted toward patience and one ``RuntimeWarning``
                 per run names the monitor and what is missing, instead of the
                 callback going silently inactive. A NaN/±inf value never
                 becomes the best and counts as an epoch without improvement
                 (also reported once per run).
        patience: epochs with no improvement before stopping — a nonnegative
                  integer count (NumPy integers accepted and normalized; zero
                  stops on the first non-improving epoch). Fractional, boolean
                  or string values raise ``ValueError`` at construction.
        min_delta: minimum change to qualify as improvement.
        mode: improvement direction for the monitored field. ``"min"``
              (default): lower is better — the meaning of every accepted
              monitor (loss / error), and the direction BEST selection and
              ReduceLROnPlateau also assume, so it is almost always right.
              ``"max"`` only reverses this callback's comparison for one of
              the four accepted keys; it does not enable accuracy/F1
              monitors, which are rejected, and it does not change how the
              rest of NNx ranks ``error`` / ``loss``. ``"max"`` requires an
              explicit ``monitor``.

              **Named monitors.** ``monitor`` may instead be a
              :class:`~nnx.MonitorSpec` — a split and metric (``loss``,
              ``error`` or a metric declared in ``NNTrainParams.metrics``)
              with its own direction, ``min_delta`` and missing / non-finite
              policy. It reads the epoch's whole-epoch training summary or
              validation record and applies
              :meth:`~nnx.MonitorSpec.improved`, the rule BEST selection and
              plateau scheduling use when the run declares the same monitor,
              so all three agree. ``mode`` and ``min_delta`` must then stay
              at their defaults (set them on the spec).

        name: component name under which the patience state is checkpointed.
              By default ``"early_stopping"``, numbered
              (``early_stopping.2`` …) in callback order when a run has
              several; an explicit name must be unique within the run.

    Checkpointable: the best value, the epochs waited and the selected
    monitor are saved with every checkpoint's training state and restored
    on a stateful warm resume *after* ``on_train_begin`` resets them, so a
    resumed run stops at the same epoch an uninterrupted one would. It is
    an optional component: resuming from a checkpoint written without it
    starts with fresh patience.

    Example::

        EarlyStopping(monitor="val_edp.loss", mode="min", patience=5)
    """

    distributed = "all"  # rank behaviour under DDP (FEAT-030)

    def __init__(
        self,
        monitor: Optional[Union[str, MonitorSpec]] = None,
        patience: int = 10,
        min_delta: float = 0.0,
        mode: str = "min",
        name: Optional[str] = None,
    ):
        if mode not in ("min", "max"):
            raise ValueError(f"mode must be 'min' or 'max', got {mode!r}")
        # FEAT-003 named monitor: the spec as declared, and the copy resolved
        # against the current run's metrics (re-resolved on every run).
        self._declared_spec: Optional[MonitorSpec] = None
        self._spec: Optional[MonitorSpec] = None
        self._tracker: Optional[MonitorTracker] = None
        if isinstance(monitor, MonitorSpec):
            if mode != "min" or min_delta != 0.0:
                raise ValueError(
                    "EarlyStopping(monitor=MonitorSpec(...)) takes its direction and min_delta from the spec; "
                    "leave mode and min_delta at their defaults"
                )
            self._declared_spec = self._spec = monitor
        valid_monitors = {
            "val_edp.error",
            "val_edp.loss",
            "train_edp.error",
            "train_edp.loss",
        }
        if monitor is not None and self._spec is None and monitor not in valid_monitors:
            raise ValueError(f"monitor must be None, a MonitorSpec or one of {sorted(valid_monitors)}, got {monitor!r}")
        if monitor is None and mode == "max":
            raise ValueError(
                "mode='max' requires an explicit monitor: the default (monitor=None) selects "
                "val_edp.error or val_edp.loss, which improve by decreasing"
            )
        # `patience` is an epoch count, not a real hyperparameter (FIX-021).
        patience = require_count(
            patience,
            "patience",
            owner="EarlyStopping",
            minimum=0,
            domain_message=f"patience must be >= 0, got {patience}",
        )
        require_finite_real(min_delta, "min_delta", owner="EarlyStopping", minimum=0.0)
        self.monitor = monitor
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self._component = (
            ComponentSpec("early_stopping", version=1, required=False, numbered=True)
            if name is None
            else ComponentSpec(name, version=1, required=False)
        )
        self._best: Optional[float] = None
        self._wait: int = 0
        # Field compared during the current run: the explicit monitor, or
        # the automatic choice once a validated epoch offers a finite value.
        self._selected: Optional[str] = self._spec.key if self._spec is not None else cast(Optional[str], monitor)
        # Diagnostics already emitted this run (one warning per reason).
        self._reported: set[str] = set()

    def _bind_metrics(self, metrics: tuple[MetricSpec, ...]) -> Optional[MonitorSpec]:
        """Resolve a named monitor against the run's declared metrics
        (called by ``train()`` before any run is reserved)."""
        if self._declared_spec is None:
            return None
        self._spec = self._declared_spec.resolve(metrics, owner="EarlyStopping monitor")
        return self._spec

    @property
    def selected_monitor(self) -> Optional[str]:
        """Field compared in the current run (``None`` until the automatic
        default has seen a validated epoch with a finite error or loss)."""
        return self._selected

    def _report_once(self, key: str, detail: str) -> None:
        if key in self._reported:
            return
        self._reported.add(key)
        label = f"EarlyStopping(monitor={self._spec.key if self._spec is not None else self.monitor!r})"
        if self.monitor is None and self._selected is not None:
            label += f" (automatically selected {self._selected!r})"
        _warn_at_user_frame(f"{label}: {detail}")

    def _observe(self, idp: NNIterationDataPoint, epoch: object) -> Optional[tuple[str, float]]:
        """Return ``(field, value)`` to compare this epoch, or ``None`` when
        the epoch does not count (the reason is reported once per run)."""
        # Named distinctly from nnx._metrics._resolve_metric (the
        # val→train / error→loss fallback resolver): this compares exactly
        # one field — the explicit monitor or the run's automatic choice.
        edp_name = self._selected.partition(".")[0] if self._selected else "val_edp"
        edp = getattr(idp, edp_name, None)
        if edp is None:
            if edp_name == "val_edp":
                hint = "Configure a val_loader"
                if self.monitor is None:
                    hint += ", or pass monitor='train_edp.loss' / 'train_edp.error' to stop on a training metric"
                self._report_once(
                    "val_edp:absent",
                    f"epoch {epoch} has no validation data point, so there is nothing to monitor and "
                    f"this epoch is not counted toward patience. {hint}.",
                )
            else:
                self._report_once(
                    "train_edp:absent",
                    f"epoch {epoch} has no training data point, so this epoch is not counted toward patience.",
                )
            return None
        if self._selected is None:
            # Same val-side preference and finiteness rule as BEST selection
            # and ReduceLROnPlateau: first finite of error → loss.
            value, source, _ = _resolve_metric_with_provenance(edp, None)
            if source is not None and value is not None:
                self._selected = source
                return source, float(value)
            for field in ("error", "loss"):
                present = getattr(edp, field, None)
                if present is not None:
                    # Only non-finite values so far (e.g. a run diverging from
                    # the first epoch): count the epoch, keep the choice open.
                    return f"val_edp.{field}", float(present)
            self._report_once(
                "val_edp:no-field",
                f"epoch {epoch}'s validation data point has neither an 'error' nor a 'loss', so this "
                "epoch is not counted toward patience. Have eval_step_fn return a loss (or an error).",
            )
            return None
        field = self._selected.partition(".")[2]
        value = getattr(edp, field, None)
        if value is None:
            self._report_once(
                f"{self._selected}:missing",
                f"epoch {epoch}'s {edp_name} has no {field!r} value, so this epoch is not counted "
                "toward patience. Monitor a field the evaluator populates (regression evaluators "
                "usually report 'loss' and leave 'error' as None).",
            )
            return None
        return self._selected, float(value)

    # ---------- checkpointable component (FEAT-005) ----------

    def component_spec(self) -> ComponentSpec:
        return self._component

    def _monitor_state(self) -> Any:
        return self._spec.state() if self._spec is not None else self.monitor

    def component_state(self) -> dict[str, Any]:
        return {
            "monitor": self._monitor_state(),
            "mode": self.mode,
            "best": self._best,
            "wait": self._wait,
            "selected": self._selected,
        }

    def check_component_state(self, state: Mapping[str, Any], *, version: int) -> list[str]:
        """Reject, before anything is restored, patience tracked for a
        different monitor or direction."""
        if state.get("monitor") != self._monitor_state() or state.get("mode") != self.mode:
            return [
                f"EarlyStopping tracked monitor={state.get('monitor')!r}, mode={state.get('mode')!r} in the "
                f"checkpoint but is configured with monitor={self._monitor_state()!r}, mode={self.mode!r}"
            ]
        return []

    def load_component_state(self, state: Mapping[str, Any], *, version: int) -> None:
        problems = self.check_component_state(state, version=version)
        if problems:
            raise ValueError(problems[0])
        best = state.get("best")
        self._best = None if best is None else float(best)
        self._wait = int(state["wait"])
        self._selected = state.get("selected")
        if self._tracker is not None:
            self._tracker.best = self._best

    def on_train_begin(self, ctx: _CallbackContext) -> None:
        # Fresh run, fresh patience: without this reset, reusing one
        # EarlyStopping instance across train() calls compares against
        # the previous run's best and can stop the new run immediately.
        # The automatic monitor choice and the once-per-run diagnostics
        # reset too, so a regression run followed by a classification run
        # each pick their own field.
        self._best = None
        self._wait = 0
        self._selected = self._spec.key if self._spec is not None else cast(Optional[str], self.monitor)
        self._reported = set()
        if self._spec is not None:
            if self._spec.mode is None:
                raise ValueError(
                    f"EarlyStopping monitor {self._spec.key!r} has no direction: declare the metric in the run's "
                    "metrics (NNTrainParams / NNTrainerParams) or set mode on the MonitorSpec"
                )
            # The shared FEAT-003 rule and missing / non-finite policies.
            self._tracker = MonitorTracker(self._spec)

    def _is_improvement(self, current: float, best: float) -> bool:
        if self.mode == "min":
            return current < best - self.min_delta
        return current > best + self.min_delta

    def _on_monitored_epoch_end(self, ctx: _CallbackContext, epoch: Any) -> None:
        """Named monitor (FEAT-003): the same MonitorTracker rule BEST and
        plateau scheduling use, applied to the epoch's summary."""
        spec, tracker = self._spec, self._tracker
        assert spec is not None and tracker is not None and ctx.idp is not None
        value = spec.value(train=ctx.idp.monitored_train_edp(), val=ctx.idp.val_edp)
        record = tracker.observe(value, epoch=epoch if isinstance(epoch, int) else -1)
        if record.status == "missing":
            self._report_once(
                f"{spec.key}:missing",
                f"epoch {epoch} has no {spec.key!r} value, so this epoch is not counted toward patience.",
            )
            return
        if record.improved:
            self._best = record.value
            self._wait = 0
            return
        if record.status == "nonfinite":
            self._report_once(
                "non-finite",
                f"epoch {epoch} reported {spec.key}={record.value}; a non-finite value never becomes the "
                "best and counts as an epoch without improvement.",
            )
        self._wait += 1
        if self._wait >= self.patience:
            ctx.should_stop = True

    def on_epoch_end(self, ctx: _CallbackContext) -> None:
        if ctx.idp is None:
            return
        epoch = getattr(ctx, "epoch", None)
        if self._spec is not None:
            if self._tracker is None:  # used without on_train_begin (direct callers)
                self._tracker = MonitorTracker(self._spec)
                self._tracker.best = self._best
            self._on_monitored_epoch_end(ctx, epoch)
            return
        observed = self._observe(ctx.idp, epoch)
        if observed is None:
            return
        field, current = observed
        if math.isfinite(current):
            if self._best is None or self._is_improvement(current, self._best):
                self._best = current
                self._wait = 0
                return
        else:
            # A NaN best would make every later comparison False; a
            # non-finite epoch is simply one without improvement.
            self._report_once(
                "non-finite",
                f"epoch {epoch} reported {field}={current}; a non-finite value never becomes the "
                "best and counts as an epoch without improvement.",
            )
        self._wait += 1
        if self._wait >= self.patience:
            ctx.should_stop = True


class ModelCheckpoint(Callback):
    """Save a custom-tagged checkpoint at user-specified epochs.

    The standard train() loop already saves FIRST / Q1 / Q2 / Q3 / LAST / BEST
    via the Checkpoints enum. This callback adds ad-hoc save points outside
    that cycle — useful for sampling at fixed milestones (e.g., epoch 10,
    20, 50) for downstream inspection.

    Each match writes ``<cwd>/runs/<run.id>/checkpoints/<tag>_e<epoch>.pt``
    — cwd-relative, matching what :meth:`NNRun.save` and :class:`NNCheckpoint`
    use when called from inside :meth:`NNModel.train` (the train() entry
    point doesn't accept a ``root=`` parameter). The epoch suffix
    prevents successive matches from overwriting each other when
    ``epochs`` has multiple entries.

    Files are **weights-only** and say so (``training_state_present`` is
    ``False``): pass ``resume_from_checkpoint="<tag>_e<epoch>"`` with
    ``resume_mode="weights_only"`` (or the default ``"auto"``) to
    warm-start from one; ``resume_mode="stateful"`` rejects it before
    anything is restored.

    Args:
        epochs: 0-indexed epoch numbers at which to save, as a list or
            another iterable of integers (a range, a NumPy array). Empty /
            None means the callback never fires (and never saves anything).
        tag: prefix in the filename, defaults to ``"custom"``.
    """

    distributed = "writer"  # rank behaviour under DDP (FEAT-030)

    def __init__(self, epochs: Optional[list[int]] = None, tag: str = "custom"):
        if re.fullmatch(_MODEL_CHECKPOINT_TAG, tag) is None:
            raise ValueError(
                f"ModelCheckpoint tag must be a non-empty filename-safe slug "
                f"containing only letters, digits, '.', '_', or '-'; got {tag!r}"
            )
        if epochs is not None and (isinstance(epochs, (str, bytes)) or not hasattr(epochs, "__iter__")):
            raise ValueError(f"ModelCheckpoint epochs must be a list of epoch numbers, got {epochs!r}")
        # Entries that never match an epoch (strings, negatives) would save nothing silently.
        self.epochs = {
            require_count(epoch, f"epochs[{i}]", owner="ModelCheckpoint", minimum=0)
            for i, epoch in enumerate(() if epochs is None else epochs)
        }
        self.tag = tag

    def on_epoch_end(self, ctx: _CallbackContext) -> None:
        if ctx.epoch not in self.epochs or ctx.idp is None:
            return
        # Build the NNCheckpoint inline — same shape as NNModel._save_checkpoints
        # but with a custom path so it doesn't collide with the Checkpoints enum
        # tags. Goes through NNCheckpoint.to_file for the atomic-write guarantee.
        # Weights-only by declaration (FEAT-005): no training-state sidecar
        # is written, so a stateful resume from this file fails before
        # anything is restored; resume_mode="weights_only" (or "auto")
        # warm-starts from its weights.
        ckpt = NNCheckpoint(
            idp=ctx.idp,
            model_params=ctx.model.params,
            net_params=ctx.model.net_params,
            net_state=_snapshot_state_dict(ctx.model.net.state_dict()),
            training_state_present=False,
            # FEAT-016: a recorded recipe rebuilds this snapshot's topology too.
            transforms=_snapshot_transforms(getattr(ctx.model, "_topology_transforms", ())),
        )
        # Same cwd-relative `runs/<id>/checkpoints/` layout NNCheckpoint.save
        # uses through _checkpoint_path; we hand-build the path here because
        # the user-supplied tag isn't part of the Checkpoints enum.
        path = os.path.join(
            "runs",
            ctx.run.id,
            "checkpoints",
            f"{self.tag}_e{ctx.epoch}.pt",
        )
        # The training loop flushes this only after history and LAST have
        # committed, so callback artifacts cannot advertise a partial epoch.
        ctx.deferred_checkpoint_writes.append(lambda: ckpt.to_file(path))


class LRMonitor(Callback):
    """Logs the current LR each epoch. History exposed at `.history`.

    `.history` keeps one entry per epoch (the primary optimizer's LR at the
    epoch's end) whatever the scheduler's clock. An ``optimizer_update``-clock
    scheduler also records `.update_history`: ``(update index, LR
    after that update's scheduler step)`` for the primary optimizer, a
    separate trace of the steps NNx takes — empty on the epoch clock and
    under ``Trainer``'s ``auto_step_schedulers=False``, where the step
    function steps the schedule itself.

    In a run with a history journal (``nnx.history``) the log is
    bounded too: it keeps the LRs of the last ``retention`` epochs (the
    journal's bound, applied per epoch), and `.update_history` the updates
    of those epochs. ``bounded=False`` keeps every epoch's LR (one float
    each), and every update's, in any run.
    """

    distributed = "all"  # rank behaviour under DDP (FEAT-030)

    def __init__(self, bounded: bool = True):
        self.history: list[float] = []
        self.update_history: list[tuple[int, float]] = []
        self.bounded = bounded
        self._epoch_updates: list[int] = []  # `.update_history` entries per retained epoch

    def on_epoch_end(self, ctx: _CallbackContext) -> None:
        # A float, never a tensor learning rate the scheduler updates in place (#541).
        lr = float(ctx.optimizer.param_groups[0]["lr"])
        self.history.append(lr)
        updates = tuple(getattr(ctx, "update_lrs", ()))
        self.update_history.extend(updates)
        epoch_updates = self.__dict__.setdefault("_epoch_updates", [])
        epoch_updates.append(len(updates))
        retention = getattr(ctx, "history_retention", None)
        if retention is not None and getattr(self, "bounded", True) and len(self.history) > retention:
            del self.history[:-retention]
            del self.update_history[: sum(epoch_updates[:-retention])]
            del epoch_updates[:-retention]


def _edp_metric_iter(edp):
    """Yield (name, value) pairs for the standard EDP fields, a task
    record's own metrics (``mse`` / ``mae``, ``subset_accuracy`` /
    ``element_accuracy`` — FEAT-002) and any user-supplied extras. Skips
    None values, so a regression record emits no classification fields and
    an all-masked record emits nothing rather than zeros."""
    if edp is None:
        return
    fields = ("loss", "error", "accuracy", "f1", "precision", "recall")
    for name in fields:
        v = getattr(edp, name, None)
        if v is not None:
            yield name, v
    for name, v in (getattr(edp, "metrics", None) or {}).items():
        # A declared metric named like a record field (MetricSpec("accuracy")
        # on a multilabel task) is another value: never a second same-named tag.
        yield (f"metrics/{name}" if name in fields else name), v
    for name, v in (getattr(edp, "extra", None) or {}).items():
        yield f"extra/{name}", v


def _summary_metric_iter(idp):
    """Yield ``(tag, value)`` pairs for an epoch's FEAT-003 summary: the
    whole-epoch training record under ``train_epoch/`` and the monitored
    value (plus ``monitor/improved`` as 0/1) under ``monitor/``. Nothing
    for runs without declared metrics or a monitor."""
    summary = getattr(idp, "train_summary", None)
    for name, v in _edp_metric_iter(summary):
        yield f"train_epoch/{name}", v
    record = getattr(idp, "selection", None)
    if record is not None and record.value is not None:
        yield f"monitor/{record.monitor.key}", record.value
        yield "monitor/improved", float(record.improved)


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
    # A tensor learning rate is changed in place: read it now (#541).
    values["lr"] = float(ctx.optimizer.param_groups[0]["lr"])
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


class TensorBoardCallback(Logger):
    """Stream train/val metrics + LR to a TensorBoard SummaryWriter.

    Requires `tensorboard` to be installed — imported lazily so users who
    don't use this callback don't pay the dependency cost.

    Args:
        log_dir: directory passed to SummaryWriter. None lets TensorBoard
            pick its default (runs/<datetime>).
        flush_each_epoch: when True (default), calls writer.flush() so
            partial training is visible in TB even if the process crashes.
    """

    distributed = "unsupported"  # rank behaviour under DDP (FEAT-030)

    def __init__(self, log_dir: Optional[str] = None, flush_each_epoch: bool = True):
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError:
            # torch.utils.tensorboard needs `tensorboard`: name the extra when it is missing,
            # and keep the cause when it is installed but broken.
            require("tensorboard", "TensorBoardCallback")
            raise

        self._writer = SummaryWriter(log_dir=log_dir)
        self._flush_each_epoch = flush_each_epoch

    def log_metrics(self, step: int, values: Mapping[str, float]) -> None:
        """Write each scalar with ``add_scalar(tag, value, step)``; flush when ``flush_each_epoch``."""
        for tag, v in values.items():
            self._writer.add_scalar(tag, v, step)
        if self._flush_each_epoch:
            self._writer.flush()

    def finalize(self, status: str) -> None:
        """Close the SummaryWriter."""
        self._writer.close()


class WandbCallback(Logger):
    """Stream train/val metrics + LR to Weights & Biases.

    Requires `wandb` — lazily imported. Pass `project=` to start a new run,
    or `wandb_run=` to attach to an externally-managed run.
    """

    distributed = "unsupported"  # rank behaviour under DDP (FEAT-030)

    def __init__(
        self,
        project: Optional[str] = None,
        wandb_run=None,
        **init_kwargs,
    ):
        if wandb_run is None:
            wandb = require("wandb", "WandbCallback")
            self._run = wandb.init(project=project, **init_kwargs)
            self._owns_run = True
        else:
            self._run = wandb_run
            self._owns_run = False

    def log_metrics(self, step: int, values: Mapping[str, float]) -> None:
        """Log ``{"epoch": step, **values}`` at ``step``."""
        self._run.log({"epoch": step, **values}, step=step)

    def finalize(self, status: str) -> None:
        """Finish the W&B run when this callback started it."""
        if self._owns_run:
            self._run.finish()


class _WriterOwned(Callback):
    """``nnx.distributed.writer_only(factory)``: built by NNx — on the
    writer rank only under DDP (FEAT-030), or directly otherwise."""

    distributed = "writer"

    def __init__(self, factory: Callable[[], Any]) -> None:
        self.factory = factory

    def build(self) -> Any:
        callback = self.factory()
        if not isinstance(callback, Callback):
            raise TypeError(f"writer_only's factory must return a Callback, got {type(callback).__name__}")
        return callback
