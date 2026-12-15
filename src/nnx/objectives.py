"""Objective-based training over one shared update engine.

An imperative ``train_step_fn`` owns everything — forward, backward,
accumulation, mixed precision, clipping and ``optimizer.step`` — so each
paradigm re-implements (or, through ``finalize_step``, refuses) the update
mechanics. An **objective** only describes the loss; NNx's shared update
engine does the rest, for ``NNModel.train`` and ``Trainer.train`` alike
(both apply an explicit ``NNModelParams.precision``; ``Trainer``
never applies the legacy ``mixed_precision`` flag, so without a policy it
runs objectives in full precision)::

    from nnx.objectives import kd_objective

    model.train(params=NNTrainParams(...), objective=kd_objective(teacher, alpha=0.5, temperature=4.0))

For each microbatch an objective returns :class:`LossTerm`s: a
differentiable **numerator** (a sum over the term's samples) and either an
explicit **denominator** (``reduction="mean"``: the number — or total
weight — of samples the numerator sums over) or none (``reduction="sum"``).
The engine never infers a reduction from a scalar. At the end of an update
window (``accumulate_grad_batches`` microbatches, fewer at the epoch's end)
every normalized term is ``Σ numerators / Σ denominators`` over the window
and summed terms are ``Σ numerators``, so uneven microbatches, a short last
window and masked (ignored) targets give exactly the full-batch update. The
engine then runs autocast (around the objective's forward) → unscale →
clip → step, applies the objective's non-finite policy (``"fail"`` raises
before anything is stepped; ``"skip"`` drops the window) and fires one
committed-update event per named optimizer per committed window (an
optimizer without gradients is not stepped but still counts), delivered to
``Callback.on_optimizer_update``.

Imperative step functions and ``finalize_step`` are unchanged; a run uses
either a step function or an objective, never both. An imperative paradigm
step passed as ``objective=`` (it would step the optimizer itself, then the
engine again) and an objective passed as ``train_step_fn=`` are refused
before any run is reserved.

**Paradigm objectives.** ``nnx.diffusion.diffusion_objective``
(DDPM noise prediction) and ``nnx.paradigms.jepa_objective`` (I-JEPA latent
prediction) are the objective counterparts of the diffusion and JEPA step
factories. An objective may also define ``check_run(model, *, optimizers,
callbacks)`` — run before any run is reserved, to refuse a combination it
cannot train — and ``after_update(events)``, run once per committed update
after the window's step (an optimizer without gradients is not stepped; the
JEPA EMA target advances there).
"""

from __future__ import annotations

import contextlib
import importlib
import numbers
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Any, ClassVar, Optional, Union

import torch

from ._update_engine import REDUCTIONS, UpdateEvent, check_nonfinite_policy, read_numerators
from ._validation import require_count, require_finite_real, shown
from .components import ComponentSpec

if TYPE_CHECKING:
    from .nn.nn_model import NNModel
    from .nn.params.nn_evaluation_data_point import NNEvaluationDataPoint
    from .paradigms.kd_objective import KDObjective, kd_objective
    from .precision import ResolvedPrecision

__all__ = [
    "KDObjective",
    "LossTerm",
    "Objective",
    "ObjectiveContext",
    "ObjectiveResult",
    "StochasticObjective",
    "SupervisedObjective",
    "UpdateEvent",
    "kd_objective",
    "supervised_objective",
]


@dataclass(frozen=True)
class LossTerm:
    """One named part of an objective's loss for one microbatch.

    Args:
        name: identifies the term across the microbatches of a window.
        numerator: differentiable scalar — the **sum** of the term over its
            samples (or, for ``reduction="sum"``, the term's total).
        denominator: for ``reduction="mean"``, the number (or total weight)
            of samples ``numerator`` sums over — ``0`` when every sample is
            masked; must be ``None`` for ``reduction="sum"``.
        reduction: ``"mean"`` (divided by the window-total denominator) or
            ``"sum"`` (the window total). A term keeps its reduction for
            the whole window; mixing them fails, except that a normalized
            microbatch with no samples (denominator ``0``) adds nothing
            and may share a window with the term summed (a sum-reduction
            ``TaskSpec`` loss over an all-masked microbatch).
        weight: finite factor applied to the term's window value. Only a
            term with a nonzero weight and samples trains: a window
            without one (every term masked, or of weight ``0``) takes no
            committed update, and a weight-0 term adds nothing to the
            recorded loss.
    """

    name: str
    numerator: torch.Tensor
    denominator: Optional[Union[int, float]] = None
    reduction: str = "mean"
    weight: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError(f"LossTerm name must be a non-empty string, got {self.name!r}")
        if not isinstance(self.numerator, torch.Tensor) or self.numerator.numel() != 1:
            raise ValueError(f"LossTerm {self.name!r} numerator must be a scalar tensor")
        if self.reduction not in REDUCTIONS:
            raise ValueError(f"LossTerm {self.name!r} reduction must be 'mean' or 'sum', got {self.reduction!r}")
        if self.reduction == "sum":
            if self.denominator is not None:
                raise ValueError(
                    f"LossTerm {self.name!r} is summed (reduction='sum') and takes no denominator; pass "
                    "reduction='mean' to normalize it"
                )
        else:
            denominator = self.denominator
            needs = (
                f"LossTerm {self.name!r} is normalized (reduction='mean') and needs an explicit finite "
                f"denominator >= 0 (the number of samples its numerator sums over), got {shown(denominator, real=True)}"
            )
            if denominator is None or isinstance(denominator, bool) or not isinstance(denominator, numbers.Real):
                raise ValueError(needs)
            # NaN, ±inf and an integer too large for a float (10**400) are refused by name.
            denominator = require_finite_real(
                denominator, "denominator", owner=f"LossTerm {self.name!r}", minimum=0, domain_message=needs
            )
            object.__setattr__(self, "denominator", denominator)
        object.__setattr__(self, "weight", require_finite_real(self.weight, "weight", owner=f"LossTerm {self.name!r}"))

    @cached_property
    def _numerator_value(self) -> float:
        # Read from the device once per term: the engine, ``value`` and
        # ``ObjectiveResult.loss`` all reuse it. ``read_numerators`` fills it for a
        # microbatch's terms in one transfer (FEAT-151).
        return float(self.numerator.detach())

    @property
    def value(self) -> Optional[float]:
        """This microbatch's own value (``None`` when fully masked)."""
        numerator = self._numerator_value
        if self.reduction == "sum":
            return numerator
        return numerator / self.denominator if self.denominator else None


@dataclass(frozen=True)
class ObjectiveContext:
    """What an objective sees for one microbatch.

    ``precision`` is the run's resolved precision (``None`` when
    called outside a run). The objective runs under its autocast, so a
    reduced run's forward outputs are float16 / bfloat16:
    :meth:`full_precision` returns them as float32 for the loss's
    bookkeeping and the records (bf16 has no NumPy dtype).
    """

    model: NNModel
    batch: Any
    epoch_idx: int
    batch_idx: int
    extra_metrics: Optional[Mapping[str, Callable]] = None
    precision: Optional[ResolvedPrecision] = None

    def forward(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        """``model.net``'s output for ``args`` — through the compiled
        forward under ``train(compile=...)`` — after the model's batch
        adapter, if any. Use it instead of calling ``model.net`` directly."""
        return self.model._net_forward(args, kwargs)

    def full_precision(self, tensor: torch.Tensor) -> torch.Tensor:
        """``tensor`` in full precision: a reduced run's float16 / bfloat16
        output as float32 (differentiable), anything else unchanged."""
        return self.precision.output(tensor) if self.precision is not None else tensor

    @property
    def device(self) -> torch.device:
        """The model's device (``model.device``): where an objective moves
        what it draws on a CPU generator, e.g.
        ``torch.rand(n, 1, generator=self.generator).to(ctx.device)``."""
        return self.model.device


@dataclass(frozen=True)
class ObjectiveResult:
    """An objective's output: the loss terms and, optionally, the
    microbatch's metric record (its ``loss`` is filled from the terms when
    absent)."""

    terms: Sequence[LossTerm]
    record: Optional[NNEvaluationDataPoint] = None

    def __post_init__(self) -> None:
        terms = tuple(self.terms)
        if not terms or not all(isinstance(term, LossTerm) for term in terms):
            raise ValueError("ObjectiveResult.terms must be a non-empty sequence of LossTerm")
        object.__setattr__(self, "terms", terms)

    def loss(self) -> Optional[float]:
        """The microbatch's weighted loss over the terms that train (a
        nonzero weight and samples); ``None`` when none does — every term
        masked or of weight ``0``."""
        read_numerators(self.terms)  # one host sync for every term (FEAT-151)
        values = [(term.weight, term.value) for term in self.terms if term.weight]
        present = [(w, v) for w, v in values if v is not None]
        return sum(w * v for w, v in present) if present else None


class Objective:
    """Base class for objectives: override :meth:`__call__`.

    ``nonfinite`` (``"fail"`` default, or ``"skip"``) is the engine's policy
    for a non-finite loss term or gradient. Any callable
    ``(ObjectiveContext) -> ObjectiveResult`` works as an objective; a plain
    function uses ``"fail"``.

    ``batch_coupled`` (``False`` default) declares that the objective's loss
    on a microbatch is not a sum of per-sample terms: it scores each sample
    against the other samples of its microbatch (in-batch negatives, a batch
    statistic, a minibatch coupling), so splitting a batch into microbatches
    changes the loss. ``NNModel.train`` and ``Trainer.train`` refuse
    ``accumulate_grad_batches`` other than 1 for such an objective, before
    any run is reserved. Set it as a class attribute, or on the instance when
    one of the objective's options couples the batch.
    """

    nonfinite: str = "fail"
    batch_coupled: bool = False

    def __init__(self, *, nonfinite: str = "fail") -> None:
        self.nonfinite = check_nonfinite_policy(nonfinite)

    def __call__(self, ctx: ObjectiveContext) -> ObjectiveResult:  # pragma: no cover - abstract
        raise NotImplementedError

    def check_run(
        self, model: NNModel, *, optimizers: Mapping[str, torch.optim.Optimizer], callbacks: Sequence[Any]
    ) -> None:
        """Refuse a run this objective cannot train — called by
        ``NNModel.train`` and ``Trainer.train`` with the built optimizers
        and the callbacks, before any run is reserved or parameter changes.
        Raise to refuse; the default accepts every run."""

    def check_accumulation(self, accumulate_grad_batches: int) -> None:
        """Refuse an update window this objective cannot train: called by
        ``NNModel.train`` and ``Trainer.train`` with the run's
        ``accumulate_grad_batches`` (microbatches per committed update),
        before any run is reserved. Raise to refuse; the default accepts
        every window."""

    def spec(self) -> Optional[Mapping[str, Any]]:
        """The configuration that changes what this objective trains, folded
        into the run id (FIX-161): a JSON-like mapping, or ``None`` (the
        default) when the class name says it all."""
        return None

    def after_update(self, events: tuple[UpdateEvent, ...]) -> None:
        """Called once per committed update — after the window's step (an
        optimizer without gradients is not stepped), never for a microbatch
        or a skipped window — with its
        events (one per optimizer), before callbacks see them. The default
        does nothing."""


class StochasticObjective(Objective):
    """Base class for an objective that draws its own random numbers (noise,
    timesteps, collocation points, random projections).

    It owns a CPU :class:`torch.Generator`, :attr:`generator`, seeded from
    ``seed`` or, when ``seed`` is ``None``, from one draw of the global RNG
    at first use (reproducible under ``set_seed``). Each run starts the
    stream afresh (:meth:`check_run`), and the generator's state is
    checkpointed component state, so a stateful warm resume continues the
    stream an uninterrupted run would have drawn, on any device. Draw on the
    generator, then move the result with ``.to(ctx.device)``.

    A subclass sets the class attribute ``component_id`` (its checkpoint
    component name, a filename-safe slug unique within a run, e.g.
    ``"my.pinn"``) and defines :meth:`spec`. It may set
    ``component_version`` (default ``1``), and ``spec_label`` and
    ``resume_hint``, the wording of a refused resume. A subclass that
    overrides :meth:`check_run` calls ``super().check_run(...)`` first.

    Args:
        seed: seeds the generator: an integer in ``[0, 2**64 - 1]``; ``None``
            draws one seed from the global RNG at first use.
        nonfinite: the engine's non-finite policy (``"fail"`` / ``"skip"``).
    """

    component_id: ClassVar[str] = ""
    component_version: ClassVar[int] = 1
    spec_label: ClassVar[str] = "objective"
    resume_hint: ClassVar[str] = "resume with the same objective settings"

    def __init__(self, *, seed: Optional[int] = None, nonfinite: str = "fail") -> None:
        super().__init__(nonfinite=nonfinite)
        owner = type(self).__name__
        if not self.component_id:
            raise TypeError(
                f"{owner} must set the class attribute component_id, its checkpoint component name "
                "(e.g. 'my.objective')"
            )
        self.component_spec()  # a malformed name or version fails here, not at the first checkpoint
        if seed is not None:
            seed = require_count(seed, "seed", owner=owner, minimum=0, maximum=2**64 - 1)
        self.seed: Optional[int] = seed
        self._generator: Optional[torch.Generator] = None

    def check_run(
        self, model: NNModel, *, optimizers: Mapping[str, torch.optim.Optimizer], callbacks: Sequence[Any]
    ) -> None:
        """A new run starts the stream afresh — from ``seed``, or from one
        draw of the (just seeded) global RNG — whatever an earlier run of
        this instance drew; a stateful resume then restores the saved
        stream. A :meth:`spec` that is not a dict is refused here, before
        any run is reserved."""
        spec = self.spec()
        if not isinstance(spec, dict):
            raise TypeError(f"{type(self).__name__}.spec() must return a dict, got {type(spec).__name__}")
        self._generator = None

    @property
    def generator(self) -> torch.Generator:
        """The objective's own CPU generator (created at first use)."""
        if self._generator is None:
            seed = self.seed
            if seed is None:
                seed = int(torch.randint(0, 2**62, (1,)).item())  # one draw: reproducible under set_seed
            self._generator = torch.Generator().manual_seed(seed)
        return self._generator

    def spec(self) -> dict[str, Any]:
        """The settings a resume must match, saved with the generator's state
        (``{}`` when there are none). Its values must be
        ``torch.load(weights_only=True)``-safe: numbers, strings, booleans,
        ``None`` and lists or dicts of those."""
        raise NotImplementedError(
            f"{type(self).__name__} must define spec() -> dict, the settings a resume must match "
            "(return {} when there are none)"
        )

    def resume_spec(self) -> dict[str, Any]:
        """What a resume compares with the checkpoint: ``spec()`` unless a
        subclass keeps an older resume identity (``DiffusionObjective`` does)."""
        return self.spec()

    # ---------- checkpointable component (FEAT-005) ----------

    def component_spec(self) -> ComponentSpec:
        return ComponentSpec(self.component_id, version=self.component_version)

    def component_state(self) -> dict[str, Any]:
        state = self._generator.get_state() if self._generator is not None else None
        return {"spec": self.resume_spec(), "generator": state}

    def check_component_state(self, state: Mapping[str, Any], *, version: int) -> list[str]:
        spec = state.get("spec")
        if spec != self.resume_spec():
            return [
                f"the checkpoint's {self.spec_label} {spec!r} does not match this one {self.resume_spec()!r}: "
                f"{self.resume_hint}"
            ]
        generator = state.get("generator")
        if generator is not None and not (isinstance(generator, torch.Tensor) and generator.dtype == torch.uint8):
            return [f"malformed {self.spec_label} generator state {type(generator).__name__}"]
        return []

    def load_component_state(self, state: Mapping[str, Any], *, version: int) -> None:
        generator = state["generator"]
        if generator is None:
            self._generator = None
            return
        restored = torch.Generator()
        restored.set_state(generator)
        self._generator = restored


def _check_update_owner(train_step_fn: Any, objective: Any, *, step_name: str = "train_step_fn") -> None:
    """One owner per optimizer update (FEAT-004 / FEAT-040), checked before
    anything else: a step function or an objective, never both, and each
    passed as what it is."""
    from ._step_helpers import IMPERATIVE_STEP

    if objective is not None and train_step_fn is not None:
        raise ValueError(
            f"pass {step_name} or objective, not both: a step function owns its own optimizer updates, "
            "an objective hands them to NNx's shared update engine"
        )
    if objective is not None and not callable(objective):
        raise TypeError(f"objective must be callable, got {type(objective).__name__}")
    paradigm = getattr(objective, IMPERATIVE_STEP, None)
    if paradigm is not None:
        raise ValueError(
            f"objective= got the imperative {paradigm} step, which steps the optimizer itself — the engine would "
            f"step it again. Pass it as the step function"
            + (f", or use the {paradigm} objective" if paradigm in ("diffusion", "jepa", "kd") else "")
        )
    if isinstance(train_step_fn, Objective):
        raise ValueError(
            f"{step_name} got {type(train_step_fn).__name__}, an objective: pass it as objective=, where NNx's "
            "shared update engine takes its backward, accumulation and optimizer step"
        )


def _check_objective_run(
    objective: Any,
    model: NNModel,
    *,
    optimizers: Mapping[str, torch.optim.Optimizer],
    callbacks: Optional[Sequence[Any]],
    accumulate_grad_batches: int = 1,
) -> None:
    """The objective's own refusals, before any run is reserved: its update
    window first (``check_accumulation``, then the engine's refusal of a
    ``batch_coupled`` objective), so a refused window never runs
    ``check_run``, which may freeze a teacher or reset a stream; then
    ``check_run``."""
    check_window = getattr(objective, "check_accumulation", None)
    if callable(check_window):
        check_window(accumulate_grad_batches)
    if accumulate_grad_batches != 1 and getattr(objective, "batch_coupled", False) is True:
        name = getattr(objective, "__name__", None) or type(objective).__name__
        raise ValueError(
            f"{name} is batch-coupled (batch_coupled=True): its loss scores each sample against the other samples "
            f"in its microbatch, so accumulate_grad_batches={accumulate_grad_batches} would add "
            f"{accumulate_grad_batches} separate microbatch losses instead of taking one loss over the whole "
            "batch. Set accumulate_grad_batches=1 and raise the batch size instead"
        )
    check = getattr(objective, "check_run", None)
    if callable(check):
        check(model, optimizers=dict(optimizers), callbacks=list(callbacks or []))


def _callable_name(obj: Any) -> str:
    """The name a run id records for a class, a function or a bound method
    (for any other object, an instance or a ``functools.partial``: its
    class): ``module.qualname``, or the bare ``qualname`` for NNx's own, so
    moving one inside the package keeps every run id."""
    import inspect

    kind = obj if inspect.isclass(obj) or inspect.isfunction(obj) or inspect.ismethod(obj) else type(obj)
    module = getattr(kind, "__module__", None) or ""
    qualname = str(getattr(kind, "__qualname__", None) or type(kind).__qualname__)
    return qualname if module == "nnx" or module.startswith("nnx.") else f"{module}.{qualname}"


def _objective_identity(objective: Callable[[Any], Any]) -> dict[str, Any]:
    """An objective's part of the run id (FIX-161): the qualified name of its
    class (of the function, for a plain function), its ``nonfinite`` policy
    when not ``"fail"``, and its ``spec()`` when it returns one."""
    import json

    name = _callable_name(objective)
    identity: dict[str, Any] = {"name": name}
    nonfinite = getattr(objective, "nonfinite", "fail")
    if nonfinite != "fail":
        identity["nonfinite"] = nonfinite
    spec_fn = getattr(objective, "spec", None)
    spec = spec_fn() if callable(spec_fn) else None
    if spec is not None:
        try:
            if not isinstance(spec, Mapping):
                raise TypeError
            identity["spec"] = json.loads(json.dumps(dict(spec), sort_keys=True, allow_nan=False))
        except (TypeError, ValueError):
            raise TypeError(
                f"{name}.spec() must return None or a JSON-like mapping (string keys; strings, finite numbers, "
                f"booleans, None, and lists or mappings of them), got {spec!r}"
            ) from None
    return identity


def _supervised_terms(model: Any, logits: torch.Tensor, target: torch.Tensor, name: str, weight: float) -> LossTerm:
    from .nn.nn_model import _loss_terms

    _, numerator, denominator = _loss_terms(model.loss_fn, logits, target)
    return _loss_term(name, numerator, denominator, weight)


def _loss_term(name: str, numerator: torch.Tensor, denominator: Optional[float], weight: float = 1.0) -> LossTerm:
    """A normalized term over ``denominator`` samples, or a summed one when
    the loss reduces by sum (``denominator`` ``None``)."""
    if denominator is None:
        return LossTerm(name, numerator, None, "sum", weight)
    return LossTerm(name, numerator, denominator, "mean", weight)


class SupervisedObjective(Objective):
    """The standard supervised loss as an objective: the model's
    ``loss_fn`` on its outputs, normalized by the loss's own denominator
    (non-ignored targets, class weights) — or summed for a
    ``reduction="sum"`` loss — and, with a ``TaskSpec``, the task's masked
    loss over its valid targets. A microbatch whose every target is
    ignored has no loss of its own: it records the window's running loss
    so far, as the default step does (``None`` before any valid target,
    and always for a ``TaskSpec`` model), never NaN."""

    def __call__(self, ctx: ObjectiveContext) -> ObjectiveResult:
        from .nn.nn_model import _SUPERVISED_OBJECTIVE_SCORING, _classification_edp_for_loss

        model = ctx.model
        model.net.train()
        adapter = getattr(model, "task_adapter", None)
        if adapter is not None:
            _, target, logits = model._fwd_outputs(ctx.batch)
            output, target, valid = adapter.prepare(ctx.full_precision(logits), target)
            _, numerator, weight = adapter.loss_terms(model.loss_fn, output, target, valid)
            term = _loss_term("loss", numerator, weight)
            accumulator = adapter.accumulator(keep_arrays=bool(ctx.extra_metrics))
            with torch.no_grad():
                accumulator.update(output.detach(), target, valid)
            record = accumulator.result(loss=term.value, extra_metrics=ctx.extra_metrics)
            return ObjectiveResult((term,), record)
        _, target, logits, prediction = model._fwd_pass(ctx.batch)
        logits = ctx.full_precision(logits)
        term = _supervised_terms(model, logits, target, "loss", 1.0)
        record = _classification_edp_for_loss(
            loss_fn=model.loss_fn,
            target=target,
            prediction=prediction,
            loss=term.value,
            extra_metrics=ctx.extra_metrics,
            scoring=_SUPERVISED_OBJECTIVE_SCORING,
        )
        return ObjectiveResult((term,), record)


def supervised_objective(*, nonfinite: str = "fail") -> SupervisedObjective:
    """The standard supervised loss as an objective (see
    :class:`SupervisedObjective`)."""
    return SupervisedObjective(nonfinite=nonfinite)


@contextlib.contextmanager
def _own_precision(ctx: ObjectiveContext, frozen: NNModel) -> Iterator[ResolvedPrecision]:
    """Run a frozen model (a KD teacher) in its own inference precision
    (FEAT-028) — its explicit policy, else full precision — never in the
    student's: the run's autocast (the legacy flag's too, which never governs
    inference) is suspended around it."""
    from .nn.nn_model import _inference_precision

    own = _inference_precision(frozen)
    run = ctx.precision
    with contextlib.ExitStack() as stack:
        if run is not None and run.reduced:
            stack.enter_context(torch.autocast(device_type=run.device_type, enabled=False))
        stack.enter_context(own.autocast())
        yield own


def __getattr__(name: str) -> Any:
    """``KDObjective`` and ``kd_objective``, which live in
    :mod:`nnx.paradigms.kd_objective`: imported at first use, because that
    module imports ``nnx.nn.nn_model``, which this module must not import
    at load time."""
    if name in ("KDObjective", "kd_objective"):
        return getattr(importlib.import_module(".paradigms.kd_objective", __package__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
