"""Task adapters: declare what a supervised model's outputs and targets mean.

By default ``NNModel`` assumes categorical classification: the default
training step, :meth:`NNModel.evaluate` and :meth:`NNModel.predict` decode
by argmax (or the ``BCEWithLogitsLoss`` threshold) and every evaluation
record carries accuracy / f1 / recall / precision. A :class:`TaskSpec` on
``NNModelParams(task=...)`` opts a model into an explicit task instead::

    params = NNModelParams(net=Nets.FEED_FWD, loss=Losses.MEAN_SQUARED_ERROR, task=TaskSpec.regression(2))

The task's adapter then owns, for the default step, ``evaluate()``,
``predict()`` and ``predict_proba()`` (and for the hard-label term of the
built-in KD, feature-KD, Mixup, CutMix and MoE steps and ``kd_objective``,
which train categorical and multilabel tasks and refuse a regression or
quantile one):

* **validation** — each batch's outputs and targets are checked for the
  declared shape, dtype and value range *before* any backward pass or
  optimizer update (:class:`TaskValidationError`);
* **masking** — categorical targets equal to ``ignore_index``, and NaN
  multilabel / regression targets, are excluded from the loss and every
  metric alike;
* **loss units** — the loss is averaged over the valid targets, with the
  same denominators the default step already uses for gradient
  accumulation, so uneven batches and accumulated windows reduce exactly
  like one full batch;
* **decoding and metrics** — argmax and accuracy / macro f1 / recall /
  precision (``categorical``), independent sigmoid probabilities with a
  declared threshold plus subset and element accuracy (``multilabel``),
  continuous values with MSE / MAE and no classification fields
  (``regression``).

Four kinds exist; the kind is always declared, never inferred:

* ``"categorical"`` — mutually exclusive classes along axis 1 of the
  output (``(N, C)`` or ``(N, C, ...)``); integer targets shaped like the
  output without the class axis. Needs ``Losses.CROSS_ENTROPY`` or
  ``Losses.NEGATIVE_LOG_LIKELIHOOD``.
* ``"multilabel"`` — independent binary labels: ``(N, L)`` logits and
  0/1 targets of the same shape (NaN = masked). Needs
  ``Losses.BINARY_CROSS_ENTROPY`` (``BCEWithLogitsLoss``).
* ``"regression"`` — continuous targets shaped like the output (a
  ``(N,)`` target is accepted for an ``(N, 1)`` output; NaN = masked).
  Needs a regression loss (``Losses.MEAN_SQUARED_ERROR``, or any
  non-classification loss module assigned to ``model.loss_fn``).
* ``"quantile"`` — predictions at declared quantile levels along axis 1
  (``(N, Q)`` or ``(N, Q, ...)``); float targets shaped like the output
  without that axis (NaN = masked). Needs ``Losses.PINBALL``; records carry
  ``pinball``, ``wql``, ``coverage``, ``crossing_rate`` and ``mae_median``.

Language-model, ranking, link-prediction and structured-prediction tasks
are out of scope; ``Nets.TRANSFORMER`` and ``Nets.VIT`` models are rejected. Models without
a task keep the legacy classification behaviour and serialization.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import Any, ClassVar, Optional

import numpy as np
import torch

from ._confusion import ConfusionCounts, average_scores, record_scores
from ._dtypes import full_precision
from ._probability import class_labels, read_array, row_ids
from ._validation import checked, plain_str, require_finite_real, require_integer, shown
from .monitors import _not_ignored
from .nn.enum.losses import Losses
from .nn.enum.nets import Nets
from .nn.params.nn_evaluation_data_point import NNEvaluationDataPoint
from .prediction import (
    PredictionResult,
    PredictionValidationError,
    ProbabilitySpec,
    _check_spec_fits,
    prediction_from_logits,
)

__all__ = [
    "TASK_SPEC_VERSION",
    "TaskAdapter",
    "TaskMetricAccumulator",
    "TaskSpec",
    "TaskValidationError",
    "task_adapter",
]

TASK_SPEC_VERSION = 1
TASK_KINDS = ("categorical", "multilabel", "regression", "quantile")
_DEFAULT_THRESHOLD = 0.5
_STATE_KEYS = frozenset({"version", "kind", "num_outputs", "ignore_index", "threshold", "labels", "quantiles"})


class TaskValidationError(ValueError):
    """An invalid :class:`TaskSpec`, a model the task cannot drive, or a
    batch whose outputs / targets do not satisfy the declared task."""


def _levels(value: Any) -> tuple[float, ...]:
    """Quantile levels: a non-empty, strictly increasing sequence of numbers in (0, 1)."""
    if value is None:
        raise TaskValidationError("a quantile TaskSpec needs quantiles=(...): its levels, each in (0, 1)")
    if isinstance(value, (str, bytes, Mapping)) or not hasattr(value, "__len__") or not hasattr(value, "__iter__"):
        raise TaskValidationError(f"TaskSpec quantiles must be a sequence of numbers in (0, 1), got {value!r}")
    levels = tuple(
        checked(
            require_finite_real,
            level,
            f"quantiles[{index}]",
            owner="TaskSpec",
            error=TaskValidationError,
            minimum=0.0,
            maximum=1.0,
            exclusive_min=True,
            exclusive_max=True,
        )
        for index, level in enumerate(value)
    )
    if not levels:
        raise TaskValidationError("a quantile TaskSpec needs at least one quantile level")
    if any(high <= low for low, high in pairwise(levels)):
        raise TaskValidationError(f"TaskSpec quantiles must be strictly increasing, got {list(levels)}")
    return levels


def _count(value: Any, name: str, *, minimum: int) -> int:
    count = require_integer(value, f"TaskSpec {name}", error=TaskValidationError)
    if count < minimum:
        raise TaskValidationError(f"TaskSpec {name} must be >= {minimum}, got {value!r}")
    return count


@dataclass(frozen=True, slots=True)
class TaskSpec:
    """Declaration of a supervised task (see the module docstring).

    Prefer the constructors :meth:`categorical`, :meth:`multilabel`,
    :meth:`regression` and :meth:`quantile`.

    Args:
        kind: ``"categorical"``, ``"multilabel"``, ``"regression"`` or
            ``"quantile"``.
        num_outputs: classes / labels / targets along output axis 1, or
            ``None`` to accept the net's width. When set, a model whose
            ``output_dim`` differs is rejected at construction.
        ignore_index: categorical only — the target value excluded from
            the loss and every metric (e.g. ``-100`` for padding).
        threshold: multilabel only — probability at or above which a label
            is decoded as positive (default ``0.5``, i.e. ``logit >= 0``).
        labels: optional ordered names, one per output: unique, non-empty
            strings in a sequence, NumPy array or pandas ``Index`` (stored
            as a tuple of ``str``). A string, mapping, set or iterator (a
            generator) is refused.
        quantiles: quantile only, and required there — the strictly
            increasing levels in (0, 1), one per output along axis 1
            (stored as a tuple of ``float``). ``num_outputs`` is their
            count, and a quantile task takes no ``labels``.

    Serializes with :meth:`state` / :meth:`from_state` as a versioned
    mapping (``version`` = :data:`TASK_SPEC_VERSION`).
    """

    kind: str
    num_outputs: Optional[int] = None
    ignore_index: Optional[int] = None
    threshold: float = _DEFAULT_THRESHOLD
    labels: Optional[tuple[str, ...]] = None
    quantiles: Optional[tuple[float, ...]] = None

    def __post_init__(self) -> None:
        if self.kind not in TASK_KINDS:
            raise TaskValidationError(
                f"TaskSpec kind must be one of {', '.join(repr(k) for k in TASK_KINDS)}, got {self.kind!r}"
            )
        object.__setattr__(self, "kind", plain_str(self.kind))  # a numpy.str_ kind is not YAML-safe (#515)
        minimum = 2 if self.kind == "categorical" else 1
        if self.num_outputs is not None:
            object.__setattr__(self, "num_outputs", _count(self.num_outputs, "num_outputs", minimum=minimum))
        if self.kind == "quantile":
            levels = _levels(self.quantiles)
            object.__setattr__(self, "quantiles", levels)
            if self.num_outputs is not None and self.num_outputs != len(levels):
                raise TaskValidationError(
                    f"TaskSpec has {len(levels)} quantile level(s) but num_outputs={self.num_outputs}"
                )
            object.__setattr__(self, "num_outputs", len(levels))
            if self.labels is not None:
                raise TaskValidationError(
                    "a quantile TaskSpec takes no labels: output axis 1 holds its quantile levels"
                )
        elif self.quantiles is not None:
            raise TaskValidationError(f"TaskSpec quantiles apply to quantile tasks only, not {self.kind}")
        if self.ignore_index is not None:
            if self.kind != "categorical":
                raise TaskValidationError(f"TaskSpec ignore_index applies to categorical tasks only, not {self.kind}")
            if isinstance(self.ignore_index, bool) or not isinstance(self.ignore_index, numbers.Integral):
                raise TaskValidationError(f"TaskSpec ignore_index must be an integer, got {self.ignore_index!r}")
            object.__setattr__(self, "ignore_index", int(self.ignore_index))
        # A bool, NaN, ±inf or an integer too large for a float (10**400) is
        # refused by name; NumPy numbers are stored as the float they equal.
        threshold = checked(
            require_finite_real, self.threshold, "threshold", owner="TaskSpec", error=TaskValidationError
        )
        if self.kind == "multilabel":
            if not 0.0 < threshold < 1.0:
                raise TaskValidationError(f"TaskSpec threshold must be in (0, 1), got {shown(self.threshold)}")
        elif threshold != _DEFAULT_THRESHOLD:
            raise TaskValidationError(f"TaskSpec threshold applies to multilabel tasks only, not {self.kind}")
        object.__setattr__(self, "threshold", threshold)
        if self.labels is None:
            return
        # The shared rule (NumPy arrays and pandas indexes accepted; a string,
        # mapping or set refused), stored as plain str: numpy.str_ is not YAML-safe.
        labels = class_labels(self.labels, error=TaskValidationError, minimum=0, what="TaskSpec labels")
        if len(labels) < minimum:
            raise TaskValidationError(f"a {self.kind} TaskSpec needs at least {minimum} label(s), got {len(labels)}")
        if self.num_outputs is not None and len(labels) != self.num_outputs:
            raise TaskValidationError(f"TaskSpec has {len(labels)} label(s) but num_outputs={self.num_outputs}")
        object.__setattr__(self, "labels", labels)
        if self.num_outputs is None:
            object.__setattr__(self, "num_outputs", len(labels))

    # ---------- constructors ----------

    @classmethod
    def categorical(
        cls,
        num_classes: Optional[int] = None,
        *,
        ignore_index: Optional[int] = None,
        labels: Optional[Sequence[str]] = None,
    ) -> TaskSpec:
        """Mutually exclusive classes along output axis 1."""
        return cls("categorical", num_classes, ignore_index=ignore_index, labels=_labels(labels))

    @classmethod
    def multilabel(
        cls,
        num_labels: Optional[int] = None,
        *,
        threshold: float = _DEFAULT_THRESHOLD,
        labels: Optional[Sequence[str]] = None,
    ) -> TaskSpec:
        """Independent binary labels, decoded at ``probability >= threshold``."""
        return cls("multilabel", num_labels, threshold=threshold, labels=_labels(labels))

    @classmethod
    def regression(cls, num_targets: Optional[int] = None, *, labels: Optional[Sequence[str]] = None) -> TaskSpec:
        """Continuous targets shaped like the output."""
        return cls("regression", num_targets, labels=_labels(labels))

    @classmethod
    def quantile(cls, quantiles: Sequence[float]) -> TaskSpec:
        """Predictions at ``quantiles`` along output axis 1; targets are the output without that axis."""
        return cls("quantile", quantiles=_levels(quantiles))

    # ---------- serialization ----------

    def state(self) -> dict[str, Any]:
        """Versioned, YAML-safe representation (defaults omitted)."""
        d: dict[str, Any] = {"version": TASK_SPEC_VERSION, "kind": self.kind}
        if self.num_outputs is not None:
            d["num_outputs"] = self.num_outputs
        if self.ignore_index is not None:
            d["ignore_index"] = self.ignore_index
        if self.threshold != _DEFAULT_THRESHOLD:
            d["threshold"] = self.threshold
        if self.labels is not None:
            d["labels"] = list(self.labels)
        if self.quantiles is not None:
            d["quantiles"] = list(self.quantiles)
        return d

    @staticmethod
    def from_state(state: Mapping[str, Any]) -> TaskSpec:
        """Rebuild a spec from :meth:`state`, rejecting an unknown version or key."""
        if not isinstance(state, Mapping):
            raise TaskValidationError(f"TaskSpec state must be a mapping, got {type(state).__name__}")
        version = state.get("version")
        if version != TASK_SPEC_VERSION:
            raise TaskValidationError(
                f"unsupported TaskSpec version {version!r}; this NNx reads version {TASK_SPEC_VERSION}"
            )
        unknown = sorted(set(state) - _STATE_KEYS)
        if unknown:
            raise TaskValidationError(f"unknown TaskSpec key(s) {unknown}")
        if "kind" not in state:
            raise TaskValidationError("a TaskSpec state needs its 'kind'")
        return TaskSpec(
            kind=state["kind"],
            num_outputs=state.get("num_outputs"),
            ignore_index=state.get("ignore_index"),
            threshold=state.get("threshold", _DEFAULT_THRESHOLD),
            labels=_labels(state.get("labels")),
            quantiles=state.get("quantiles"),
        )

    def probability_spec(self) -> Optional[ProbabilitySpec]:
        """The :class:`~nnx.prediction.ProbabilitySpec` this task implies:
        categorical softmax or multilabel (bernoulli) sigmoid over axis 1,
        or ``None`` for regression and quantile tasks (no probabilities)."""
        if self.kind in ("regression", "quantile"):
            return None
        kind = "categorical" if self.kind == "categorical" else "bernoulli"
        return ProbabilitySpec(kind=kind, class_axis=1, labels=self.labels)

    def __str__(self) -> str:
        return self.kind if self.num_outputs is None else f"{self.kind}[{self.num_outputs}]"


def _labels(labels: Any) -> Any:
    """Freeze a label sequence into a tuple; anything else (None, a bare
    string, a non-sequence) passes through for TaskSpec to validate."""
    if labels is None or isinstance(labels, (str, bytes)) or not isinstance(labels, Sequence):
        return labels
    return tuple(labels)


# Carried by a built-in paradigm step or objective (#513): a _StepTasks naming
# it and the task kinds its hard term scores through the adapter.
STEP_TASKS = "__nnx_step_tasks__"


@dataclass(frozen=True, slots=True)
class _StepTasks:
    """The task kinds a built-in paradigm step or objective trains. One rule
    for ``NNModel.train``, ``Trainer.train``, ``ExperimentPlan.validate()``
    and ``born_again_train``: :meth:`check` refuses any other declared kind
    before a run is reserved."""

    name: str
    kinds: tuple[str, ...] = ("categorical", "multilabel")

    def check(self, task: Optional[TaskSpec], *, hint: Optional[str] = None) -> None:
        if task is None or task.kind in self.kinds:
            return
        raise TaskValidationError(
            f"{self.name} trains {' and '.join(self.kinds)} tasks only, but this model declares a {task.kind} task "
            f"(TaskSpec.{task.kind}): "
            + (hint or "train it with the default step, supervised_objective() or a custom train_step_fn")
        )


def _check_step_task(step: Any, task: Optional[TaskSpec], *, hint: Optional[str] = None) -> None:
    """Refuse ``step`` (a step function or an objective) for a declared task
    whose kind its :data:`STEP_TASKS` marker does not list; an unmarked step
    is the caller's own and passes. ``hint`` replaces the NNModel-oriented
    advice that ends the message (Trainer has its own hooks)."""
    marker = getattr(step, STEP_TASKS, None)
    if isinstance(marker, _StepTasks):
        marker.check(task, hint=hint)


# ---------------------------------------------------------------- adapters


def _elementwise_losses() -> dict[type[torch.nn.Module], Callable[..., torch.Tensor]]:
    """Per-element forms of the stock elementwise losses (``reduction="none"``),
    keyed by exact type, honouring each module's own settings (``beta``,
    ``delta``, BCE ``weight`` / ``pos_weight``)."""
    functional = torch.nn.functional
    return {
        torch.nn.MSELoss: lambda fn, o, t: functional.mse_loss(o, t, reduction="none"),
        torch.nn.L1Loss: lambda fn, o, t: functional.l1_loss(o, t, reduction="none"),
        torch.nn.SmoothL1Loss: lambda fn, o, t: functional.smooth_l1_loss(o, t, reduction="none", beta=fn.beta),
        torch.nn.HuberLoss: lambda fn, o, t: functional.huber_loss(o, t, reduction="none", delta=fn.delta),
        torch.nn.BCEWithLogitsLoss: lambda fn, o, t: functional.binary_cross_entropy_with_logits(
            o, t, weight=fn.weight, pos_weight=fn.pos_weight, reduction="none"
        ),
    }


_ELEMENTWISE = _elementwise_losses()


def _elementwise_form(loss_fn: torch.nn.Module) -> Optional[Callable[..., torch.Tensor]]:
    """The per-element form of a stock loss whose ``forward`` is the stock one;
    ``None`` for any other module (a subclass may reduce differently)."""
    for base, form in _ELEMENTWISE.items():
        if type(loss_fn) is base or (isinstance(loss_fn, base) and type(loss_fn).forward is base.forward):
            return form
    return None


class TaskMetricAccumulator:
    """Mergeable per-task statistics over any number of batches.

    ``update`` takes one prepared batch; ``result`` builds the
    :class:`~nnx.NNEvaluationDataPoint` for everything seen so far.
    Metrics are computed over the whole accumulation (not averaged per
    batch), so uneven batches give the same numbers as one full batch.
    ``keep_arrays`` retains the valid targets and predictions for
    user ``extra_metrics``; it is off unless those are requested.
    """

    def __init__(self, adapter: TaskAdapter, *, keep_arrays: bool = False, bounded: bool = False) -> None:
        if bounded:
            _check_bounded(keep_arrays)
        self.adapter = adapter
        self.count = 0
        self.keep_arrays = keep_arrays
        self.bounded = bounded  # counts and sums only (FEAT-020)
        self._targets: list[np.ndarray] = []
        self._predictions: list[np.ndarray] = []

    def update(self, output: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> None:
        raise NotImplementedError

    def result(
        self,
        *,
        loss: Optional[float],
        extra_metrics: Optional[Mapping[str, Callable]] = None,
    ) -> NNEvaluationDataPoint:
        raise NotImplementedError

    def _record(self, **fields: Any) -> NNEvaluationDataPoint:
        return NNEvaluationDataPoint(
            kind=self.adapter.spec.kind,
            count=self.count,
            status="ok" if self.count else "empty",
            **fields,
        )

    def _keep(self, target: np.ndarray, prediction: np.ndarray) -> None:
        if self.keep_arrays:
            self._targets.append(target)
            self._predictions.append(prediction)

    def _refuse_bounded_extras(self, extra_metrics: Optional[Mapping[str, Callable]]) -> None:
        """A bounded accumulator keeps no arrays for ``extra_metrics``
        (FEAT-020): refused before any record is built, empty or not."""
        if extra_metrics and self.bounded:
            raise _bounded_extra_metrics_error("a bounded accumulator")

    def _extras(self, extra_metrics: Optional[Mapping[str, Callable]]) -> dict[str, float]:
        """User metrics, called as ``fn(y_true, y_pred)`` on the valid
        (unmasked) targets only — never on masked positions."""
        if not extra_metrics:
            return {}
        if not self.keep_arrays:
            raise RuntimeError("extra_metrics need an accumulator built with keep_arrays=True")
        Y = np.concatenate(self._targets)
        Y_hat = np.concatenate(self._predictions)
        return {name: float(fn(Y, Y_hat)) for name, fn in extra_metrics.items()}


class TaskAdapter:
    """Validation, masking, loss units, decoding and metrics for one
    :class:`TaskSpec` kind. Obtain one with :func:`task_adapter`."""

    kind: ClassVar[str]
    _enum_losses: ClassVar[tuple[Losses, ...]] = ()

    def __init__(self, spec: TaskSpec) -> None:
        if spec.kind != self.kind:
            raise TaskValidationError(f"{type(self).__name__} drives {self.kind} tasks, got {spec.kind}")
        self.spec = spec

    # ---------- model preflight ----------

    def check_model(self, *, net: Any, loss: Losses, output_dim: Optional[int]) -> None:
        """Reject a model configuration this task cannot drive — before
        any net is built or loader is iterated. ``net`` is a ``Nets`` member
        or a registered / runtime descriptor, whose output width
        is unknown until the first batch (``output_dim=None``)."""
        if net is Nets.TRANSFORMER:
            raise TaskValidationError(
                "task adapters drive (N, C) supervised outputs; language-model tasks on Nets.TRANSFORMER "
                "are out of scope — use GenerativeNNModel or a custom step"
            )
        if net is Nets.VIT:
            raise TaskValidationError(
                "task adapters drive (N, C) supervised outputs; Nets.VIT is an encoder returning one "
                "d_model vector per token (B, n_patches + 1, d_model) — put a head on it in a custom step"
            )
        if loss not in self._enum_losses:
            allowed = ", ".join(f"Losses.{item.name}" for item in self._enum_losses)
            raise TaskValidationError(f"a {self.kind} task needs {allowed}, got Losses.{loss.name}")
        if self.spec.num_outputs is not None and output_dim is not None and output_dim != self.spec.num_outputs:
            raise TaskValidationError(
                f"the {self.kind} task declares {self.spec.num_outputs} output(s) but the net's "
                f"output_dim is {output_dim}"
            )

    def check_loss_fn(self, loss_fn: torch.nn.Module) -> None:
        """Reject a runtime ``model.loss_fn`` that cannot score this task."""
        raise NotImplementedError

    # ---------- per batch ----------

    def prepare(self, output: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Validate one batch and return ``(output, target, valid)``:
        tensors shaped for the loss plus a boolean mask of the targets
        that count. Raises :class:`TaskValidationError` before any
        backward pass for a shape, dtype or value the task rejects."""
        raise NotImplementedError

    def loss_terms(
        self,
        loss_fn: torch.nn.Module,
        output: torch.Tensor,
        target: torch.Tensor,
        valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[float]]:
        """``(display loss, additive numerator, normalization weight)`` over
        the valid targets only — the same contract as the default step's
        loss terms, so accumulation windows normalize once by their valid
        count. A stock elementwise loss reads a float16 / bfloat16 batch as
        float32. An all-masked batch contributes a differentiable zero with
        weight 0 and a NaN display loss."""
        from .nn.nn_model import _loss_terms

        n_valid = int(valid.sum())
        if n_valid == 0:
            # A graph-connected exact zero: output.sum() * 0.0 is NaN when an
            # output is +-inf (a -inf class mask), which would poison the
            # evaluated loss sum through a batch that adds no weight.
            zero = output.reshape(-1)[:0].sum()
            return zero + float("nan"), zero, 0.0
        if _elementwise_form(loss_fn) is not None:
            # Not every CPU torch has the reduced-precision kernels (2.4 has no bf16 MSE).
            output, target = full_precision(output), full_precision(target)
        if n_valid == valid.numel():
            # Nothing masked: the loss sees the batch exactly as without a task.
            if _elementwise_form(loss_fn) is not None and getattr(loss_fn, "reduction", "mean") == "mean":
                # Weighted per element, as a masked batch is: the no-task
                # weight counts a stock-forward subclass's rows (FIX-045).
                loss = loss_fn(output, target)
                weight = float(valid.numel())
                return loss, loss * weight, weight
            return _loss_terms(loss_fn, output, target)
        return self._masked_loss_terms(loss_fn, output, target, valid, n_valid)

    def _masked_loss_terms(
        self,
        loss_fn: torch.nn.Module,
        output: torch.Tensor,
        target: torch.Tensor,
        valid: torch.Tensor,
        n_valid: int,
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[float]]:
        # Elementwise losses are evaluated at full shape (so per-label
        # weights still broadcast) and masked afterwards.
        form = _elementwise_form(loss_fn)
        if form is None:
            raise TaskValidationError(
                f"masked (NaN) {self.kind} targets need an elementwise loss (MSELoss, L1Loss, SmoothL1Loss, "
                f"HuberLoss, BCEWithLogitsLoss) to exclude them; {type(loss_fn).__name__} cannot be masked"
            )
        filled = torch.where(valid, target, torch.zeros_like(target))
        per_element = torch.where(
            valid, form(loss_fn, output, filled), torch.zeros((), dtype=output.dtype, device=output.device)
        )
        numerator = per_element.sum()
        if getattr(loss_fn, "reduction", "mean") == "sum":
            return numerator, numerator, None
        return numerator / n_valid, numerator, float(n_valid)

    def decode(self, output: torch.Tensor) -> torch.Tensor:
        """Decoded predictions for a prepared ``output``."""
        raise NotImplementedError

    def decode_array(self, logits: np.ndarray) -> np.ndarray:
        """Decoded predictions for raw ``predict()`` logits (numpy)."""
        raise NotImplementedError

    def accumulator(self, *, keep_arrays: bool = False, bounded: bool = False) -> TaskMetricAccumulator:
        """A fresh :class:`TaskMetricAccumulator`; pass ``keep_arrays=True``
        when ``extra_metrics`` will be computed from it. ``bounded=True``
        keeps only counts and sums, so memory does not grow with
        the number of samples; it cannot keep arrays."""
        raise NotImplementedError

    def record(
        self,
        output: torch.Tensor,
        target: torch.Tensor,
        *,
        loss: Optional[float],
        extra_metrics: Optional[Mapping[str, Callable]] = None,
    ) -> NNEvaluationDataPoint:
        """Validate one batch and return its task record — for custom
        training steps that want the same record the default step writes."""
        output, target, valid = self.prepare(output, target)
        accumulator = self.accumulator(keep_arrays=bool(extra_metrics))
        accumulator.update(output, target, valid)
        return accumulator.result(loss=loss, extra_metrics=extra_metrics)

    def check_logits(self, logits: np.ndarray) -> None:
        """Shape check for raw prediction logits (a loader's first batch,
        or an in-memory input's whole output), so a mismatched net fails
        before the rest of inference runs or any result is built."""
        if np.ndim(logits) < 2:
            raise TaskValidationError(
                f"{self.kind} task needs outputs with a sample axis and axis 1, got shape {np.shape(logits)}"
            )
        self._check_width(int(np.shape(logits)[1]), "outputs")
        spec = self.spec.probability_spec()
        if spec is not None:
            _check_spec_fits(logits, spec)

    def prediction(self, logits: np.ndarray, sample_ids: np.ndarray) -> PredictionResult:
        """The rich prediction this task implies (see ``predict_proba``)."""
        spec = self.spec.probability_spec()
        assert spec is not None
        return prediction_from_logits(logits, spec, sample_ids=sample_ids)

    def _check_width(self, width: int, what: str) -> None:
        if self.spec.num_outputs is not None and width != self.spec.num_outputs:
            raise TaskValidationError(
                f"{self.kind} task declares {self.spec.num_outputs} {what} but the output has {width} along axis 1"
            )


def _require_float_output(kind: str, output: torch.Tensor) -> None:
    if not output.is_floating_point():
        raise TaskValidationError(f"{kind} task needs floating-point outputs, got {output.dtype}")
    if output.ndim < 2:
        raise TaskValidationError(
            f"{kind} task needs outputs with a sample axis and axis 1, got shape {tuple(output.shape)}"
        )


class _CategoricalAdapter(TaskAdapter):
    kind = "categorical"
    _enum_losses = (Losses.CROSS_ENTROPY, Losses.NEGATIVE_LOG_LIKELIHOOD)

    def check_loss_fn(self, loss_fn):
        if not isinstance(loss_fn, (torch.nn.CrossEntropyLoss, torch.nn.NLLLoss)):
            raise TaskValidationError(
                f"a categorical task needs a CrossEntropyLoss or NLLLoss loss_fn, got {type(loss_fn).__name__}"
            )

    def prepare(self, output, target):
        _require_float_output(self.kind, output)
        n_classes = int(output.size(1))
        self._check_width(n_classes, "classes")
        if n_classes < 2:
            raise TaskValidationError(f"categorical task needs at least 2 classes along axis 1, got {n_classes}")
        if target.is_floating_point() or target.dtype == torch.bool or target.is_complex():
            raise TaskValidationError(f"categorical targets must be integer class indices, got {target.dtype}")
        expected = (output.size(0), *output.shape[2:])
        if tuple(target.shape) != tuple(expected):
            raise TaskValidationError(
                f"categorical targets must have shape {tuple(expected)} (the output without its class axis), "
                f"got {tuple(target.shape)}"
            )
        # (N, C, *rest) -> (M, C) rows, one per target position.
        flat_output = output.movedim(1, -1).reshape(-1, n_classes)
        # int64 first, as the loss needs (int32 / int16 fail there): in a narrow
        # dtype ignore_index would wrap (-100 is class 156 in uint8, FIX-044).
        flat_target = target.reshape(-1).long()
        ignore = self.spec.ignore_index
        valid = (
            _not_ignored(flat_target, ignore, unsigned=not target.dtype.is_signed)
            if ignore is not None
            else torch.ones_like(flat_target, dtype=torch.bool)
        )
        valid_targets = flat_target[valid]
        if valid_targets.numel():
            low, high = torch.stack(torch.aminmax(valid_targets)).tolist()  # one device sync
            if low < 0 and not target.dtype.is_signed:  # a uint64 the cast wrapped
                raise TaskValidationError("categorical targets above 2**63 - 1 do not fit int64 class indices")
            if low < 0 or high >= n_classes:
                raise TaskValidationError(
                    f"categorical targets must be class indices in [0, {n_classes})"
                    + (f" or ignore_index={ignore}" if ignore is not None else "")
                    + f", got values in [{low}, {high}]"
                )
        return flat_output, flat_target, valid

    def _masked_loss_terms(self, loss_fn, output, target, valid, n_valid):
        # Rows are masked by selection: (M', C) keeps the class axis, so class
        # weights and CE/NLL's own normalization apply unchanged.
        from .nn.nn_model import _loss_terms

        return _loss_terms(loss_fn, output[valid], target[valid])

    def decode(self, output):
        return output.argmax(dim=1)

    def decode_array(self, logits):
        return logits.argmax(axis=1)

    def accumulator(self, *, keep_arrays=False, bounded=False):
        if bounded:
            return _CategoricalCounts(self, keep_arrays=keep_arrays)
        # Macro f1 / recall / precision from every (target, prediction) pair.
        return _CategoricalAccumulator(self, keep_arrays=True)


class _CategoricalAccumulator(TaskMetricAccumulator):
    def update(self, output, target, valid):
        n_valid = int(valid.sum())
        if not n_valid:
            return
        self._keep(target[valid].detach().cpu().numpy(), output[valid].argmax(dim=1).detach().cpu().numpy())
        self.count += n_valid

    def result(self, *, loss, extra_metrics=None):
        if not self.count:
            return self._record(loss=None)
        Y = np.concatenate(self._targets)
        Y_hat = np.concatenate(self._predictions)
        edp = NNEvaluationDataPoint.of(Y=Y, Y_hat=Y_hat, extra_metrics=extra_metrics)
        assert edp.accuracy is not None
        return replace(
            edp,
            loss=loss,
            error=float(1 - edp.accuracy),
            kind=self.adapter.spec.kind,
            count=self.count,
            status="ok",
        )


class _CategoricalCounts(TaskMetricAccumulator):
    """The categorical record from confusion counts (FEAT-020): the same
    accuracy and macro f1 / recall / precision as :class:`_CategoricalAccumulator`,
    with memory bounded by the number of classes."""

    def __init__(self, adapter, *, keep_arrays=False):
        super().__init__(adapter, keep_arrays=keep_arrays, bounded=True)
        self._counts = ConfusionCounts()

    def update(self, output, target, valid):
        n_valid = int(valid.sum())
        if not n_valid:
            return
        self._counts.update(target[valid].detach().cpu().numpy(), output[valid].argmax(dim=1).detach().cpu().numpy())
        self.count += n_valid

    def result(self, *, loss, extra_metrics=None):
        self._refuse_bounded_extras(extra_metrics)
        if not self.count:
            return self._record(loss=None)
        accuracy, precision, recall, f1 = record_scores(self._counts)
        return self._record(
            accuracy=accuracy, f1=f1, recall=recall, precision=precision, loss=loss, error=float(1 - accuracy)
        )


def _bounded_extra_metrics_error(who: str) -> ValueError:
    """The one refusal of ``extra_metrics`` by a bounded evaluation (FEAT-020)."""
    return ValueError(
        f"{who} keeps no arrays, so it cannot compute extra_metrics (callables on every target and "
        "prediction); drop them or use the default evaluate()"
    )


def _check_bounded(keep_arrays: bool) -> None:
    if keep_arrays:
        raise _bounded_extra_metrics_error("a bounded accumulator")


class _MultilabelAdapter(TaskAdapter):
    kind = "multilabel"
    _enum_losses = (Losses.BINARY_CROSS_ENTROPY,)

    def __init__(self, spec: TaskSpec) -> None:
        super().__init__(spec)
        # One decoding rule everywhere: sigmoid(logit) >= threshold  <=>
        # logit >= log(threshold / (1 - threshold)), with no exp overflow.
        self._logit_threshold = math.log(spec.threshold / (1.0 - spec.threshold))

    def check_loss_fn(self, loss_fn):
        if not isinstance(loss_fn, torch.nn.BCEWithLogitsLoss):
            raise TaskValidationError(
                f"a multilabel task needs a BCEWithLogitsLoss loss_fn, got {type(loss_fn).__name__}"
            )

    def prepare(self, output, target):
        _require_float_output(self.kind, output)
        self._check_width(int(output.size(1)), "labels")
        if tuple(target.shape) != tuple(output.shape):
            raise TaskValidationError(
                f"multilabel targets must match the output shape {tuple(output.shape)}, got {tuple(target.shape)}"
            )
        if target.is_complex():
            raise TaskValidationError(f"multilabel targets must be real 0/1 values, got {target.dtype}")
        if not target.is_floating_point():
            # Integer / bool 0-1 labels: BCE needs a floating target. 0 and 1
            # are exact in every float dtype, so the output's dtype is safe.
            target = target.to(dtype=output.dtype)
        valid = ~torch.isnan(target)
        values = target[valid]
        if values.numel() and not bool(((values == 0) | (values == 1)).all()):
            raise TaskValidationError("multilabel targets must be 0 or 1 (NaN marks a masked label)")
        return output, target, valid

    def decode(self, output):
        return (output >= self._logit_threshold).to(dtype=torch.long)

    def decode_array(self, logits):
        return (np.asarray(logits) >= self._logit_threshold).astype(np.int64)

    def accumulator(self, *, keep_arrays=False, bounded=False):
        return _MultilabelAccumulator(self, keep_arrays=keep_arrays, bounded=bounded)

    def prediction(self, logits, sample_ids):
        result = super().prediction(logits, sample_ids)
        if self.spec.threshold == _DEFAULT_THRESHOLD:
            return result
        return replace(result, decoded=self.decode_array(result.logits))


class _MultilabelAccumulator(TaskMetricAccumulator):
    def __init__(self, adapter, *, keep_arrays=False, bounded=False):
        super().__init__(adapter, keep_arrays=keep_arrays, bounded=bounded)
        self._tp: Optional[np.ndarray] = None
        self._fp: Optional[np.ndarray] = None
        self._fn: Optional[np.ndarray] = None
        self._label_valid: Optional[np.ndarray] = None
        self._element_correct = 0
        self._rows = 0
        self._rows_correct = 0

    def update(self, output, target, valid):
        prediction = self.adapter.decode(output).detach().cpu().numpy()
        # float32: NumPy has no bfloat16, and 0 / 1 / NaN are exact in it.
        truth = target.detach().to(torch.float32).cpu().numpy()
        mask = valid.detach().cpu().numpy()
        n_labels = truth.shape[1]
        if self._tp is None:
            self._tp = np.zeros(n_labels, dtype=np.int64)
            self._fp = np.zeros(n_labels, dtype=np.int64)
            self._fn = np.zeros(n_labels, dtype=np.int64)
            self._label_valid = np.zeros(n_labels, dtype=np.int64)
        assert self._fp is not None and self._fn is not None and self._label_valid is not None
        truth_1 = (truth == 1) & mask
        truth_0 = (truth == 0) & mask
        pred_1 = prediction == 1
        # Per-label counts over valid entries, reduced over every non-label axis.
        axes = tuple(i for i in range(truth.ndim) if i != 1)
        self._tp += (truth_1 & pred_1).sum(axis=axes)
        self._fp += (truth_0 & pred_1).sum(axis=axes)
        self._fn += (truth_1 & ~pred_1).sum(axis=axes)
        self._label_valid += mask.sum(axis=axes)
        hits = (truth == prediction) & mask
        self._element_correct += int(hits.sum())
        # An explicit row width: reshape(rows, -1) cannot infer it for zero rows.
        width = int(np.prod(mask.shape[1:]))
        rows_with_valid = mask.reshape(mask.shape[0], width).any(axis=1)
        rows_correct = (hits | ~mask).reshape(mask.shape[0], width).all(axis=1) & rows_with_valid
        self._rows += int(rows_with_valid.sum())
        self._rows_correct += int(rows_correct.sum())
        self.count += int(mask.sum())
        self._keep(truth[mask], prediction[mask])

    def result(self, *, loss, extra_metrics=None):
        self._refuse_bounded_extras(extra_metrics)
        if not self.count:
            return self._record(loss=None)
        assert self._tp is not None and self._fp is not None and self._fn is not None and self._label_valid is not None
        present = self._label_valid > 0  # averaged over the labels with a valid target
        tp, fp, fn = self._tp[present], self._fp[present], self._fn[present]
        precision, recall, f1 = average_scores(tp, tp + fp, tp + fn, "macro")
        subset_accuracy = self._rows_correct / self._rows
        element_accuracy = self._element_correct / self.count
        return self._record(
            accuracy=float(subset_accuracy),
            f1=f1,
            recall=recall,
            precision=precision,
            loss=loss,
            error=float(1 - subset_accuracy),
            metrics={"subset_accuracy": float(subset_accuracy), "element_accuracy": float(element_accuracy)},
            extra=self._extras(extra_metrics),
        )


class _RegressionAdapter(TaskAdapter):
    kind = "regression"
    _enum_losses = (Losses.MEAN_SQUARED_ERROR,)
    _classification_losses = (torch.nn.CrossEntropyLoss, torch.nn.NLLLoss, torch.nn.BCEWithLogitsLoss, torch.nn.BCELoss)

    def check_loss_fn(self, loss_fn):
        if isinstance(loss_fn, self._classification_losses):
            raise TaskValidationError(
                f"a regression task needs a regression loss (e.g. MSELoss, L1Loss, HuberLoss), "
                f"got {type(loss_fn).__name__}"
            )

    def prepare(self, output, target):
        _require_float_output(self.kind, output)
        self._check_width(int(output.size(1)), "targets")
        if not target.is_floating_point():
            raise TaskValidationError(f"regression targets must be floating point, got {target.dtype}")
        target = _flat_regression_target(output, target)
        if tuple(target.shape) != tuple(output.shape):
            raise TaskValidationError(
                f"regression targets must match the output shape {tuple(output.shape)}, got {tuple(target.shape)} "
                "(no broadcasting: an (N,) target is only accepted for an (N, 1) output)"
            )
        # The target keeps its own dtype (no cast to a reduced-precision
        # autocast output): the loss promotes exactly as without a task.
        if bool(torch.isinf(target).any()):
            raise TaskValidationError("regression targets must be finite (NaN marks a masked target; ±inf is rejected)")
        return output, target, ~torch.isnan(target)

    def decode(self, output):
        return output

    def decode_array(self, logits):
        return np.array(logits, copy=True)

    def accumulator(self, *, keep_arrays=False, bounded=False):
        return _RegressionAccumulator(self, keep_arrays=keep_arrays, bounded=bounded)

    def prediction(self, logits, sample_ids):
        # The categorical and multilabel adapters' rules (prediction_from_logits):
        # one integer id per row, else PredictionValidationError, never a silent cast.
        values = read_array(logits, copy=False, error=PredictionValidationError)
        if values.ndim < 1:
            raise PredictionValidationError(f"regression outputs need a sample axis, got shape {values.shape}")
        ids = row_ids(sample_ids, values.shape[0], error=PredictionValidationError)
        return PredictionResult(logits=values, probabilities=None, decoded=values.copy(), sample_ids=ids, spec=None)


def _flat_regression_target(output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """An ``(N,)`` target (or mask) for an ``(N, 1)`` output, as ``(N, 1)``;
    any other target unchanged. The regression task's one shape rule beyond
    equal shapes (never a broadcast), shared with
    ``StreamingMetrics.update_logits``."""
    if target.ndim == 1 and output.ndim == 2 and output.size(1) == 1 and target.size(0) == output.size(0):
        return target.unsqueeze(1)
    return target


class _RegressionAccumulator(TaskMetricAccumulator):
    def __init__(self, adapter, *, keep_arrays=False, bounded=False):
        super().__init__(adapter, keep_arrays=keep_arrays, bounded=bounded)
        self._sse = 0.0
        self._sae = 0.0

    def update(self, output, target, valid):
        # float64 on the CPU: MPS has no float64.
        prediction = output.detach().cpu().to(dtype=torch.float64)
        truth = target.detach().cpu().to(dtype=torch.float64)
        valid = valid.cpu()
        diff = (prediction - truth)[valid]
        sums = torch.stack([(diff * diff).sum(), diff.abs().sum()]).tolist()  # one device sync
        self._sse += sums[0]
        self._sae += sums[1]
        self.count += int(diff.numel())
        if self.keep_arrays:
            self._keep(truth[valid].cpu().numpy(), prediction[valid].cpu().numpy())

    def result(self, *, loss, extra_metrics=None):
        self._refuse_bounded_extras(extra_metrics)
        if not self.count:
            return self._record(loss=None)
        return self._record(
            loss=loss,
            metrics={"mse": self._sse / self.count, "mae": self._sae / self.count},
            extra=self._extras(extra_metrics),
        )


class _QuantileAdapter(TaskAdapter):
    kind = "quantile"
    _enum_losses = (Losses.PINBALL,)

    def check_loss_fn(self, loss_fn):
        from .losses import PinballLoss

        if not isinstance(loss_fn, PinballLoss):
            raise TaskValidationError(f"a quantile task needs a PinballLoss loss_fn, got {type(loss_fn).__name__}")
        if loss_fn.quantiles is not None and loss_fn.quantiles != self.spec.quantiles:
            raise TaskValidationError(
                f"the PinballLoss levels {list(loss_fn.quantiles)} differ from the task's {list(self.spec.quantiles or ())}"
            )

    def prepare(self, output, target):
        _require_float_output(self.kind, output)
        self._check_width(int(output.size(1)), "quantile levels")
        if not target.is_floating_point():
            raise TaskValidationError(f"quantile targets must be floating point, got {target.dtype}")
        expected = (output.size(0), *output.shape[2:])
        if tuple(target.shape) != tuple(expected):
            raise TaskValidationError(
                f"quantile targets must have shape {tuple(expected)} (the output without its quantile axis), "
                f"got {tuple(target.shape)}"
            )
        if bool(torch.isinf(target).any()):
            raise TaskValidationError("quantile targets must be finite (NaN marks a masked target; ±inf is rejected)")
        return output, target, ~torch.isnan(target)

    def loss_terms(self, loss_fn, output, target, valid):
        from .losses import _pinball_terms

        n_valid = int(valid.sum())
        if n_valid == 0:
            zero = output.reshape(-1)[:0].sum()
            return zero + float("nan"), zero, 0.0
        assert self.spec.quantiles is not None
        filled = torch.where(valid, target, torch.zeros_like(target))
        terms = _pinball_terms(output, filled, self.spec.quantiles)
        numerator = torch.where(valid, terms, torch.zeros_like(terms)).sum()
        return numerator / n_valid, numerator, float(n_valid)

    def decode(self, output):
        return output

    def decode_array(self, logits):
        return np.array(logits, copy=True)  # the quantile values, never an argmax over the levels

    def accumulator(self, *, keep_arrays=False, bounded=False):
        return _QuantileAccumulator(self, keep_arrays=keep_arrays, bounded=bounded)

    def prediction(self, logits, sample_ids):
        raise TypeError("a quantile task's outputs are quantiles, not probabilities: call NNModel.predict_quantiles(X)")


class _QuantileAccumulator(TaskMetricAccumulator):
    def __init__(self, adapter, *, keep_arrays=False, bounded=False):
        super().__init__(adapter, keep_arrays=keep_arrays, bounded=bounded)
        levels = adapter.spec.quantiles
        assert levels is not None  # a quantile TaskSpec always carries its levels
        self._levels: tuple[float, ...] = levels
        self._median = levels.index(0.5) if 0.5 in levels else None
        self._pinball = 0.0
        self._abs_target = 0.0
        self._covered = 0
        self._crossed = 0
        self._median_error = 0.0

    def update(self, output, target, valid):
        from .losses import _pinball_terms

        # float64 on the CPU, as the regression record: MPS has no float64.
        values = output.detach().cpu().to(dtype=torch.float64)
        truth = target.detach().cpu().to(dtype=torch.float64)
        mask = valid.cpu()
        n_valid = int(mask.sum())
        if not n_valid:
            return
        filled = torch.where(mask, truth, torch.zeros_like(truth))
        terms = _pinball_terms(values, filled, self._levels)[mask]
        per_level = values.movedim(1, -1)[mask]  # (n_valid, Q)
        y = truth[mask]
        self._pinball += float(terms.sum())
        self._abs_target += float(y.abs().sum())
        if len(self._levels) >= 2:
            self._covered += int(((y >= per_level[:, 0]) & (y <= per_level[:, -1])).sum())
            self._crossed += int((per_level[:, 1:] < per_level[:, :-1]).any(dim=1).sum())
        if self._median is not None:
            self._median_error += float((per_level[:, self._median] - y).abs().sum())
        self.count += n_valid
        self._keep(y.numpy(), per_level.numpy())

    def result(self, *, loss, extra_metrics=None):
        self._refuse_bounded_extras(extra_metrics)
        if not self.count:
            return self._record(loss=None)
        metrics = {"pinball": self._pinball / self.count}
        if self._abs_target > 0.0:
            metrics["wql"] = self._pinball / (len(self._levels) * self._abs_target)
        if len(self._levels) >= 2:
            metrics["coverage"] = self._covered / self.count
            metrics["crossing_rate"] = self._crossed / self.count
        if self._median is not None:
            metrics["mae_median"] = self._median_error / self.count
        return self._record(loss=loss, metrics=metrics, extra=self._extras(extra_metrics))


_ADAPTERS: dict[str, type[TaskAdapter]] = {
    "categorical": _CategoricalAdapter,
    "multilabel": _MultilabelAdapter,
    "regression": _RegressionAdapter,
    "quantile": _QuantileAdapter,
}


def task_adapter(spec: TaskSpec) -> TaskAdapter:
    """Return the adapter that drives ``spec``."""
    if not isinstance(spec, TaskSpec):
        raise TypeError(f"task_adapter() needs a TaskSpec, got {type(spec).__name__}")
    return _ADAPTERS[spec.kind](spec)
