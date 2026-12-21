"""The resume, rollback and resume-check machinery NNModel and Trainer share (#536). Moved from nn_model (FEAT-074). Internal."""

from __future__ import annotations

import contextvars
import functools
import json
import os
import re
import uuid
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, NamedTuple, Optional, cast

import torch
import yaml
from torch.optim import lr_scheduler

from .._scheduler_clock import HORIZON_KINDS, uses_update_clock
from .._warnings import _warn_at_user_frame, _warn_while_failing
from ..components import _BUNDLE_ATTEMPT_PREFIX, ComponentRegistry, ComponentRestoreError, ResumeStatus
from ..models import _qualified
from ..monitors import MonitorSpec
from ..optimizers import _canonical_factory_state
from ..precision import ResolvedPrecision
from ..seeding import _capture_rng_state, _restore_rng_state
from ..transforms import _recipe_transforms
from .enum.checkpoints import Checkpoints
from .params.nn_checkpoint import (
    _MODEL_CHECKPOINT_TAG,
    NNCheckpoint,
    ResumePointError,
    _checkpoint_path,
    _snapshot_state_dict,
    _TrainingStateParts,
)
from .params.nn_optim_params import NNOptimParams
from .params.nn_run import (
    _may_name_best_pointer,
    _read_run_yaml,
    _recorded_attempt_token,
    _resolve_run_id,
    _runs_root,
    _validate_run_id,
)
from .params.nn_train_params import NNTrainParams


def _component_type(value: Any) -> str:
    return _qualified(type(value))


def _optimizer_topology(optimizer: torch.optim.Optimizer, net: torch.nn.Module) -> list[list[dict[str, Any]]]:
    """Describe optimizer groups by model parameter identity, not position.
    An uninitialized lazy parameter (a wrapped module's ``nn.LazyLinear``
    before its first forward, FEAT-006) has no shape yet: ``None``."""
    names = {id(param): name for name, param in net.named_parameters()}
    return [
        [
            {
                "name": names.get(id(param), "<external>"),
                "shape": None if torch.nn.parameter.is_lazy(param) else list(param.shape),
            }
            for param in group["params"]
        ]
        for group in optimizer.param_groups
    ]


def _loader_num_workers(train_loader: Any) -> int:
    """Worker count of a batch source, treating absent metadata as zero.

    Training accepts any re-iterable of batches, not only ``DataLoader``
    (FIX-012); only a real loader can spawn workers whose local RNG state
    is not reconstructible on resume. Never iterates the source.
    """
    workers = getattr(train_loader, "num_workers", 0)
    try:
        return int(workers or 0)
    except (TypeError, ValueError):
        return 0


def _resume_checkpoint_type(value: Any) -> Any:
    """The checkpoint a resume reads: a :class:`Checkpoints` tag, or a
    ``ModelCheckpoint`` file stem ``"<tag>_e<epoch>"`` such as
    ``"custom_e3"`` (FEAT-005). Anything else — ``"LAST"`` included — is
    rejected with the list of valid tags."""
    try:
        return Checkpoints(value)
    except ValueError:
        if isinstance(value, str) and re.fullmatch(rf"{_MODEL_CHECKPOINT_TAG}_e[0-9]+", value):
            return value
        raise ValueError(
            f"resume_from_checkpoint must be a Checkpoints tag ({', '.join(c.value for c in Checkpoints)}) "
            f"or a ModelCheckpoint file stem '<tag>_e<epoch>', got {value!r}"
        ) from None


def _check_resume_horizon(
    scheduler_params: Any,
    *,
    n_epochs: int,
    start_epoch: Optional[int] = None,
    owner: str = "",
    planned: bool = False,
) -> None:
    """A resumed one-cycle / warmup-decay schedule needs one explicit
    horizon covering the original and resumed epochs (checked before the
    checkpoint is read, and again against its completed epoch)."""
    kind = getattr(scheduler_params, "kind", None)
    if kind is None or str(kind) not in HORIZON_KINDS:
        return
    total_steps = scheduler_params.total_steps
    if total_steps is None:
        raise ValueError(
            f"resuming {kind}{owner} requires scheduler.total_steps to be set explicitly "
            "to one shared horizon covering the original and resumed epochs"
        )
    # On the epoch clock the default warm-up is a tenth of *this* session's
    # n_epochs, and it lives in the LambdaLR closure, not in the restored
    # scheduler state: a resume would silently warm up over another length.
    # A planned resume (resume_epochs="planned") passes the whole plan's
    # n_epochs, so the default warm-up is the original session's.
    if (
        str(kind) in ("linear_warmup_decay", "wsd")
        and not planned
        and not uses_update_clock(scheduler_params)
        and getattr(scheduler_params, "warmup_steps", None) is None
    ):
        raise ValueError(
            f"resuming {kind}{owner} on the epoch clock requires scheduler.warmup_steps to be set explicitly "
            "(its default is a tenth of each session's n_epochs, so the resumed schedule would differ)"
        )
    # An optimizer_update clock counts updates, not epochs: its horizon is
    # checked against the restored update count (SchedulerClock).
    if start_epoch is not None and not uses_update_clock(scheduler_params) and start_epoch + n_epochs > total_steps:
        raise ValueError(
            f"resumed {kind}{owner} would reach epoch {start_epoch + n_epochs}, beyond "
            f"scheduler.total_steps={total_steps}; configure one shared horizon covering the original and "
            "resumed epochs"
        )


def _manifest_lineage(manifest: Optional[Mapping[str, Any]]) -> dict[str, Any]:
    """The resume point's generation and checkpoint id for ``ResumeStatus``
    (#394); nothing for a checkpoint without a manifest."""
    if manifest is None:
        return {}
    return {"source_generation": manifest.get("generation"), "source_checkpoint_id": manifest.get("checkpoint_id")}


def _session_epochs(params: Any, start_epoch: int, counters: Optional[Mapping[str, Any]], where: str) -> int:
    """How many epochs this session trains (#394). ``resume_epochs="additional"``:
    ``n_epochs`` more. ``"planned"``: up to the run's planned ``n_epochs`` in
    total — refused, before anything is restored, when the source planned a
    different total or has already completed it."""
    if getattr(params, "resume_epochs", "additional") != "planned":
        return params.n_epochs
    if counters is None:
        raise ValueError(
            f"{where}: resume_epochs='planned' continues a run's training state; this resume restores the weights "
            "only (resume_mode='weights_only', or a checkpoint without training state) — resume statefully, or "
            "use resume_epochs='additional'"
        )
    saved_plan = counters.get("planned_n_epochs")
    if saved_plan is None or counters.get("global_step") is None:
        raise ValueError(
            f"{where}: its checkpoint predates resume counters, so its plan and logical step are unknown — "
            "resume it with resume_epochs='additional'"
        )
    if saved_plan != params.n_epochs:
        raise ValueError(
            f"{where} planned {saved_plan} epochs; a planned resume continues that plan — set n_epochs={saved_plan}, "
            "or resume with resume_epochs='additional' to train n_epochs more"
        )
    remaining = params.n_epochs - start_epoch
    if remaining <= 0:
        raise ValueError(
            f"{where} already completed its planned {params.n_epochs} epochs (through epoch {start_epoch - 1}): "
            "nothing is left to resume"
        )
    return remaining


@dataclass(frozen=True)
class _ResumeSource:
    checkpoint: NNCheckpoint
    # The training-state bundle after ``resume_mode`` was applied (None:
    # restore the weights only).
    training_state: Optional[dict[str, Any]]
    net_state: dict[str, Any]
    label: str
    # #394: the verified resume-point manifest, of the generation loaded
    # (#537; None for a checkpoint written before manifests, or an in-memory
    # source).
    manifest: Optional[dict[str, Any]] = None
    # #553: the attempt the resume reads from (ResumeStatus.source_attempt_token).
    attempt: Optional[str] = None
    # The run read: resume_from_run_id itself, or the run runs/best named
    # (_resume_source_id). The recorded lineage keeps resume_from_run_id.
    run_id: str = ""


def _new_attempt_token() -> str:
    """A fresh attempt token: one per ``train()`` call (#553), recorded in
    the run's ``ResumeStatus`` (under DDP, the writer rank's, shared by
    :func:`_resume_fit`). Drawn from the OS, never from a seeded random
    stream."""
    return uuid.uuid4().hex


# A checkpoint and its training state held in memory under (run id, label) for
# one train() call — a run bundle's (nnx.bundles), which never becomes a pickle.
_IN_MEMORY_RESUME: contextvars.ContextVar[Optional[tuple[str, str, NNCheckpoint, Optional[dict[str, Any]]]]] = (
    contextvars.ContextVar("nnx_in_memory_resume", default=None)
)

# Told (source run id, checkpoint, the run read) once a resume has read its
# source, for one train() call recording an attempt: its parent is that
# checkpoint (#537). The run read differs from the source run id for runs/best.
_RESUME_SOURCE_LISTENER: contextvars.ContextVar[Optional[Callable[[str, NNCheckpoint, str], None]]] = (
    contextvars.ContextVar("nnx_resume_source_listener", default=None)
)


def _attached_submodules_error(
    error: Exception, net: torch.nn.Module, state: Mapping[str, Any], call: str, excluded: Sequence[str] = ()
) -> Optional[Exception]:
    """``error`` (a strict load's or a state-schema check's), explained when
    the weights hold top-level submodules or tensors the rebuilt ``net``
    lacks — a JEPA predictor the training run registered under ``model.net``,
    or a ``logit_scale`` parameter registered on it, say: ``call``, the
    caller's entry point formatted with ``names`` (the ``excluded`` names
    already passed plus these), rebuilds without them. The net's own
    top-level tensors (``ViTNN.cls_token``) are not attached. ``None`` when
    nothing is attached (FEAT-047, #509)."""
    own = {name for name, _ in net.named_children()} | {key for key in net.state_dict() if "." not in key}
    attached = sorted({key.split(".", 1)[0] for key in state} - own)
    if not attached:
        return None
    return type(error)(
        f"{error}\nThe weights hold top-level submodules or tensors the rebuilt {type(net).__name__} does not have "
        f"({', '.join(attached)}): {call.format(names=(*excluded, *attached))} rebuilds the architecture without them"
    )


def _excluded_names(names: Any) -> Any:
    """``exclude_submodules`` read once: a tuple of its names (``None`` is
    none); a string is passed on for :func:`_without_submodules` to refuse."""
    return names if isinstance(names, str) else tuple(names or ())


def _without_submodules(state: Mapping[str, Any], names: Sequence[str]) -> Mapping[str, Any]:
    """``state`` without the weights of the named top-level submodules, and
    without the named top-level tensors (an undotted key such as
    ``logit_scale``, #509) (``from_checkpoint(exclude_submodules=...)``);
    every name must be present."""
    if isinstance(names, str):
        raise TypeError("exclude_submodules must be a sequence of submodule names, not a string")
    names = tuple(names or ())  # a one-shot iterable is read once
    if not names:
        return state
    held = {key.split(".", 1)[0] for key in state}
    unknown = sorted(set(names) - held)
    if unknown:
        raise ValueError(
            f"exclude_submodules names {unknown}, which the saved weights do not hold (their top-level submodules "
            f"and tensors: {sorted(held)})"
        )
    excluded = tuple(f"{name}." for name in names)
    kept: OrderedDict[str, Any] = OrderedDict(
        (key, value) for key, value in state.items() if key not in names and not key.startswith(excluded)
    )
    metadata = getattr(state, "_metadata", None)  # per-module versions load_state_dict reads
    if metadata is not None:
        kept._metadata = OrderedDict(  # type: ignore[attr-defined]
            (key, value) for key, value in metadata.items() if not key.startswith(excluded) and key not in names
        )
    return kept


def _verified_resume_point(run_id: str, ckpt_type: Any, ddp: Any) -> Optional[dict[str, Any]]:
    """``NNCheckpoint.verify`` of the resume point, once (FEAT-046): under
    DDP the writer rank verifies it and shares the manifest or its refusal
    (``ddp.gather``), so the other ranks never hash it — and every rank
    refuses a torn, mixed or corrupted point together, naming the reason.
    Everything before it in the "resuming the run" block is decided alike on
    every rank (the same parameters), so every rank reaches the gather."""
    if ddp is None:
        return NNCheckpoint.verify(run=run_id, type=ckpt_type)
    from ..distributed import DistributedFailure

    _checkpoint_path(run_id, ckpt_type)  # an invalid run id fails alike on every rank, as itself
    refusal: Optional[BaseException] = None
    verdict: Any = None
    if ddp.writer:
        try:
            verdict = ("verified", NNCheckpoint.verify(run=run_id, type=ckpt_type))
        except Exception as error:  # shared below, then raised on every rank
            refusal = error
            verdict = ("refused", type(error).__name__, str(error))
    verdict = ddp.gather(verdict)[ddp.spec.writer_rank]
    if verdict[0] == "verified":
        return verdict[1]
    if refusal is not None:
        raise refusal
    kind, message = verdict[1], verdict[2]
    if kind == ResumePointError.__name__:
        raise ResumePointError(message)
    # Anything else (an unreadable file, say) is the writer's: named, with its type.
    raise DistributedFailure(f"verifying the resume point failed on rank {ddp.spec.writer_rank}: {kind}: {message}")


def _resume_source_id(run_id: str, ddp: Any) -> Optional[str]:
    """The run a resume from ``run_id`` reads: ``run_id`` itself, or for the
    ``runs/best`` pointer the run it names (``None`` when no run holds it),
    resolved once, so the source attempt, the verified point, its load and
    the recorded hyperparameters all read one run, in the symlink and the
    ``best/POINTER.txt`` layout alike. The recorded lineage keeps
    ``run_id``. Under DDP a run id that is ``"best"`` in some case (decided
    from the string, alike on every rank) is resolved by the writer rank,
    which also decides whether a case variant addresses the pointer, and
    shares the id or its failure (``ddp.gather``), so a repoint between two
    ranks' reads cannot split them; an invalid run id fails alike on every
    rank, as itself."""
    if ddp is None or not _may_name_best_pointer(_validate_run_id(run_id)):
        return _resolve_run_id(run_id, None)
    from ..distributed import DistributedFailure

    failure: Optional[BaseException] = None
    verdict: Any = None
    if ddp.writer:
        try:
            verdict = ("resolved", _resolve_run_id(run_id, None))
        except Exception as error:  # shared below, then raised on every rank
            failure = error
            verdict = ("refused", type(error).__name__, str(error))
    verdict = ddp.gather(verdict)[ddp.spec.writer_rank]
    if verdict[0] == "resolved":
        return verdict[1]
    if failure is not None:
        raise failure
    raise DistributedFailure(
        f"resolving the runs/best pointer failed on rank {ddp.spec.writer_rank}: {verdict[1]}: {verdict[2]}"
    )


def _load_verified_resume_point(run_id: str, ckpt_type: Any, manifest: dict[str, Any], ddp: Any) -> tuple[Any, Any]:
    """Load the verified resume point (``NNCheckpoint._load_resume_point``,
    #537). Under DDP every rank loads it itself, so a republish landing
    between two ranks' loads is refused by the later one only: the ranks
    share their refusals, and every rank raises the same
    :class:`ResumePointError` (as :func:`_verified_resume_point` does), not
    a peer's ``DistributedFailure``: the lowest refusing rank's, with a
    rank's own different failure as its cause. Every rank reaches the
    gather: each one's own failure is caught first, then raised."""
    if ddp is None:
        return NNCheckpoint._load_resume_point(run_id, ckpt_type, manifest)
    loaded: Any = None
    failure: Optional[Exception] = None
    try:
        loaded = NNCheckpoint._load_resume_point(run_id, ckpt_type, manifest)
    except Exception as error:  # shared below, then raised
        failure = error
    refusal = str(failure) if isinstance(failure, ResumePointError) else None
    refusals = [message for message in ddp.gather(refusal) if message is not None]
    if refusals:  # the same message on every rank, also when several refused
        if isinstance(failure, ResumePointError) and str(failure) == refusals[0]:
            raise failure
        raise ResumePointError(refusals[0]) from failure
    if failure is not None:  # anything else is agreed on by the "resuming the run" block
        raise failure
    return loaded


def _load_resume_source(
    run_id: str,
    checkpoint: Any,
    mode: str,
    *,
    trainer: bool,
    live_transforms: Sequence[Any] = (),
    ddp: Any = None,
) -> _ResumeSource:
    """Read the checkpoint a resume starts from — shared by ``NNModel.train``
    and ``Trainer.train`` — and reject, before anything is mutated, a
    missing checkpoint, a transformed one without pre-transform state, and
    a bundle ``resume_mode`` cannot use. Under DDP (``ddp``, the fit's
    session) only the writer rank verifies the point (FEAT-046), and
    ``runs/best`` is resolved once (:func:`_resume_source_id`)."""
    ckpt_type = _resume_checkpoint_type(checkpoint)
    in_memory = _IN_MEMORY_RESUME.get()
    manifest: Optional[dict[str, Any]] = None
    missing = f"resume_from_run_id={run_id!r}/{ckpt_type} not found on disk"
    source_id = run_id
    if in_memory is not None and in_memory[:2] == (run_id, str(ckpt_type)):
        ckpt, training_state = in_memory[2], in_memory[3]
        attempt: Optional[str] = f"{_BUNDLE_ATTEMPT_PREFIX}{ckpt.training_state_id or 'unknown'}"
    else:
        resolved = _resume_source_id(run_id, ddp)
        if resolved is None:  # no run holds runs/best: on every rank alike
            raise ValueError(missing)
        source_id = resolved
        # #553: the source's attempt, read before its checkpoint: a source
        # retrained in place in between is then recorded as the earlier
        # attempt, which its lineage no longer stitches.
        try:
            attempt = _recorded_attempt_token(os.path.join(_runs_root(), source_id))
        except ValueError:  # a metadata.yaml that is not UTF-8: no recorded attempt
            attempt = None
        # #394: a torn, mixed or corrupted resume point is refused here, with
        # its reason, before anything is restored from it — and #537: one
        # published again since it was verified, on every rank (the load
        # compares the verified generation in its own lock hold).
        manifest = _verified_resume_point(source_id, cast(Any, ckpt_type), ddp)
        if manifest is None:  # a checkpoint without a manifest loads as before
            ckpt, training_state = NNCheckpoint.load_with_training_state(run=source_id, type=cast(Any, ckpt_type))
        else:
            ckpt, training_state = _load_verified_resume_point(source_id, cast(Any, ckpt_type), manifest, ddp)
    if ckpt is None:
        raise ValueError(missing)
    resume_net_state = training_state.get("model") if training_state is not None else None
    # FEAT-016: the resuming model must carry exactly the recipe the source
    # was trained with (ids, versions, targets and config) — its weights
    # only fit that topology and that configuration.
    saved_recipe, live_recipe = _recipe_transforms(ckpt.transforms), _recipe_transforms(live_transforms)
    if saved_recipe != live_recipe:
        raise ValueError(
            f"resume_from_run_id={run_id!r}/{ckpt_type} was trained with the transformation recipe "
            f"{[t.state() for t in saved_recipe]}, but this model carries {[t.state() for t in live_recipe]}: "
            "materialize the same nnx.transforms.TransformRecipe on the model before resuming"
        )
    # A checkpoint whose transforms are exactly the ones the model already
    # carries (its recipe, or a recipe and the conversion of a converted
    # model trained again) holds weights of the live topology, which load
    # directly; any other transformed checkpoint needs its pre-transform
    # state.
    if ckpt.transforms and resume_net_state is None and tuple(ckpt.transforms) != tuple(live_transforms):
        raise ValueError(
            "this transformed checkpoint has no pre-transform training state and cannot be warm-resumed; "
            "use NNModel.from_checkpoint() for inference or resume from an untransformed checkpoint"
        )
    label = str(ckpt_type)
    training_state = _resume_training_state(training_state, mode, f"{run_id}/{label}", trainer=trainer)
    listener = _RESUME_SOURCE_LISTENER.get()
    if listener is not None:  # the attempt's parent is the checkpoint read here (#537)
        listener(run_id, ckpt, source_id)
    return _ResumeSource(ckpt, training_state, resume_net_state or ckpt.net_state, label, manifest, attempt, source_id)


def _rollback_resume(
    net: torch.nn.Module, net_state: dict[str, Any], rng_state: dict[str, Any], train_loader: Any
) -> None:
    """Put the model and RNG back after a resume fails, from its restore
    until its first committed update (:class:`_ResumeWindow`). A callback
    may have changed the network by then (QAT preparation swaps modules); a
    rollback that cannot load is reported as a warning instead of replacing
    the original error, and the RNG streams go back either way."""
    try:
        net.load_state_dict(net_state)
    except Exception as error:
        # an error filter (-W error) must not replace the original error either (#507)
        _warn_while_failing(
            "the resume failed after its restore and the model could not be rolled back "
            f"({type(error).__name__}: {error})",
        )
    finally:
        _restore_rng_state(rng_state, train_loader)


class _ResumeWindow:
    """A resume's rollback transaction (#507), shared by ``NNModel.train`` and
    ``Trainer.train`` — their one rollback guard (#536). From the restore
    until the first committed update, nothing has trained from the loaded
    state: a failure in that window (the restore itself, a warning raised
    as an error, another rank's failure under DDP, the post-restore setup, a
    refused ``on_train_begin`` or first ``on_epoch_begin``, the component
    restore, the first fetch, an empty first epoch, a first step raising
    before its update, a fetch or step between accumulated micro-steps)
    hands the caller's model and RNG back once (:func:`_rollback_resume`)
    before the error propagates. :func:`_resume_fit` arms it with the
    pre-restore snapshots. The window closes when NNx sees the first update
    (``report_update``, which the default step calls, or an objective's
    engine committing); a custom step may never report one, so its first
    return closes the window too. A later failure keeps the trained state,
    as in a fresh fit. Used as a context manager, as often as the guarded
    code needs; unarmed (no resume) it rolls nothing back. Armed or not,
    ``updated`` says whether it closed: :class:`_CallbackFinalizer` tells
    ``on_train_end`` that a failing fit trained nothing (#526)."""

    def __init__(self) -> None:
        self._rollback: Optional[Callable[[], None]] = None
        self._engine: Any = None
        self._engine_commits = 0
        self.updated = False

    def arm(self, net: torch.nn.Module, train_loader: Any) -> None:
        """Snapshot the model and RNG a resume is about to replace; a failure
        from now until the window closes puts them back."""
        net_state = _snapshot_state_dict(net.state_dict())
        rng_state = _capture_rng_state(train_loader)
        self._rollback = functools.partial(_rollback_resume, net, net_state, rng_state, train_loader)

    def watch(self, engine: Any) -> None:
        """Close at the engine's next commit (counted from now, after a
        stateful resume restored its counters)."""
        if engine is not None:
            self._engine, self._engine_commits = engine, engine.commits

    def close(self) -> None:
        self._rollback = None
        self.updated = True

    def __enter__(self) -> _ResumeWindow:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:  # never suppresses the error
        if exc_type is not None and self._engine is not None and self._engine.commits != self._engine_commits:
            self.close()  # the objective's update committed before the failure
        rollback = self._rollback
        if exc_type is not None and rollback is not None:
            self._rollback = None  # used once; the fit still trained nothing
            rollback()


def _resume_training_state(
    training_state: Optional[dict[str, Any]], mode: str, source: str, *, trainer: bool
) -> Optional[dict[str, Any]]:
    """Apply ``resume_mode`` to a loaded training-state bundle (FEAT-005),
    failing before anything is restored when it cannot be honoured."""
    if mode == "weights_only":
        return None
    if training_state is None:
        if mode == "stateful":
            raise ValueError(
                f"checkpoint {source} is weights-only (it carries no training state), so a stateful resume is "
                "impossible; resume from a checkpoint written by train(), or pass resume_mode='weights_only'"
            )
        return None
    written_by_trainer = training_state.get("optimizers") is not None and training_state.get("optimizer") is None
    if written_by_trainer and not trainer:
        raise ValueError(
            f"checkpoint {source} was written by Trainer (named optimizers); resume it with Trainer.train, "
            "or pass resume_mode='weights_only' to warm-start NNModel.train from its weights"
        )
    if trainer and not written_by_trainer:
        raise ValueError(
            f"checkpoint {source} was written by NNModel.train (one optimizer); resume it with NNModel.train, "
            "or pass resume_mode='weights_only' to warm-start the Trainer from its weights"
        )
    return training_state


def _plan_component_restore(registry: ComponentRegistry, training_state: Mapping[str, Any]) -> Any:
    """Validate saved component state against ``registry`` without mutating
    anything. Sidecars written before FEAT-005 carry no component state:
    every component then starts fresh (with a warning when there are any),
    unless a component says it cannot (an optimizer_update scheduler clock,
    FEAT-014): that is refused before anything is restored."""
    saved = training_state.get("components")
    if saved is None:
        problems = registry._legacy_problems(training_state)
        if problems:
            raise ComponentRestoreError(problems)
        if len(registry):
            _warn_at_user_frame(
                f"checkpoint predates component state; {', '.join(registry.names)} start fresh",
            )
        return registry.fresh_plan()
    return registry.plan(saved)


@dataclass(frozen=True)
class _Optimization:
    """The optimizers and schedulers a fit trains, resumes and checkpoints
    (#536): ``NNModel.train``'s one, keyed ``""``, or a ``Trainer``'s named
    ones (``named``), with each one's registered-factory identity and
    configured hyperparameters (#502)."""

    optimizers: Mapping[str, torch.optim.Optimizer]
    schedulers: Mapping[str, Any]
    factories: Mapping[str, Optional[dict[str, Any]]]
    hyperparameters: Mapping[str, Mapping[str, Any]]

    @property
    def named(self) -> bool:
        """A Trainer's named optimizers: any name but ``""`` (NNTrainerParams
        refuses an empty name)."""
        return set(self.optimizers) != {""}

    def owner(self, name: str) -> str:
        return _owner(name)

    def topologies(self, net: torch.nn.Module) -> dict[str, Any]:
        return {name: _optimizer_topology(optimizer, net) for name, optimizer in self.optimizers.items()}

    def save_state(self, net: torch.nn.Module, topologies: Optional[Mapping[str, Any]] = None) -> _TrainingStateParts:
        """The optimizer and scheduler states, types, parameter ``topologies``
        (now, unless given), factories and configured hyperparameters (#502),
        keyed by optimizer name, for ``NNCheckpoint.save``
        (:meth:`_TrainingStateParts.save_keywords`)."""
        topologies = self.topologies(net) if topologies is None else topologies
        configured = self.hyperparameters
        return _TrainingStateParts(
            optimizers={name: optimizer.state_dict() for name, optimizer in self.optimizers.items()},
            schedulers={name: scheduler.state_dict() for name, scheduler in self.schedulers.items()},
            optimizer_types={name: _component_type(optimizer) for name, optimizer in self.optimizers.items()},
            scheduler_types={name: _component_type(scheduler) for name, scheduler in self.schedulers.items()},
            topologies=dict(topologies),
            factories={name: self.factories.get(name) for name in self.optimizers},
            optimizer_configs={n: configured[n]["optimizer"] for n in self.optimizers if n in configured} or None,
            scheduler_configs={n: configured[n]["scheduler"] for n in self.optimizers if n in configured} or None,
        )

    def saved(self, training_state: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
        """A training-state bundle's optimizer and scheduler entries, keyed
        like :attr:`optimizers` whichever loop wrote it."""
        if self.named:
            return {
                "optimizer": training_state["optimizers"],
                "scheduler": training_state.get("schedulers") or {},
                "optimizer_type": training_state.get("optimizer_types") or {},
                "scheduler_type": training_state.get("scheduler_types") or {},
                "optimizer_factory": training_state.get("optimizer_factories") or {},
                "optimizer_topology": training_state.get("optimizer_topologies") or {},
            }
        return {key: {"": training_state.get(key)} for key in _ONE_OPTIMIZER_KEYS}


def _owner(name: str) -> str:
    """The suffix naming a Trainer's optimizer in a refusal: none for
    ``NNModel.train``'s one (named ``""``)."""
    return f" for {name!r}" if name else ""


def _check_resume_horizons(params: Any, scheduler_params: Mapping[str, Any]) -> None:
    """The first of :func:`_resume_fit`'s checks, which both loops run
    before they build their schedulers (#536), so a schedule's own refusal
    never hides the resume's: a stateful resume of a one-cycle /
    warmup-decay schedule needs one explicit horizon (a weights-only resume
    starts a fresh schedule and needs none)."""
    if params.resume_from_run_id is None or params.resume_mode == "weights_only":
        return
    planned = getattr(params, "resume_epochs", "additional") == "planned"
    for name, sched_params in scheduler_params.items():
        _check_resume_horizon(sched_params, n_epochs=params.n_epochs, owner=_owner(name), planned=planned)


_ONE_OPTIMIZER_KEYS = (
    "optimizer",
    "scheduler",
    "optimizer_type",
    "scheduler_type",
    "optimizer_factory",
    "optimizer_topology",
)


class _SavedCheckpoints(NamedTuple):
    """What ``NNModel._save_checkpoints`` published for one epoch: its
    checkpoint, and whether it was published as BEST (#536)."""

    checkpoint: NNCheckpoint
    best: bool


@dataclass(frozen=True)
class _Resumed:
    """What :func:`_resume_fit` hands its loop: where the session starts,
    how many epochs it trains, the planned-resume counters it continues
    (#394), the validated component plan restored after ``on_train_begin``,
    the run's ``ResumeStatus`` and the restored RNG streams applied again
    after ``on_train_begin`` (#538)."""

    start_epoch: int
    session_epochs: int
    counters: Mapping[str, Any] = field(default_factory=dict)
    component_plan: Any = None
    status: ResumeStatus = field(default_factory=ResumeStatus)
    rng_state: Optional[dict[str, Any]] = None


def _resume_fit(
    model: Any,
    params: Any,
    *,
    window: _ResumeWindow,
    optimization: _Optimization,
    scheduler_params: Mapping[str, Any],
    registry: ComponentRegistry,
    train_loader: Any,
    precision: ResolvedPrecision,
    scaler: Any,
    monitor: Optional[MonitorSpec],
    default_scheduler: Any = None,
    ddp: Any = None,
    planned_session: Optional[Callable[[int], None]] = None,
) -> _Resumed:
    """The warm resume of ``NNModel.train`` and ``Trainer.train`` — one
    implementation (#536) over ``optimization``'s one or named optimizers.

    Everything is validated before anything is mutated: the scheduler
    horizons (once before the loop builds its schedulers,
    :func:`_check_resume_horizons`, and again against the restored epoch),
    the resume point (verified, and refused when republished since, #537),
    the optimizer and scheduler names, types, registered factories and
    parameter topologies, the precision, each plateau rule, the configured
    hyperparameters (#502), the epochs (#394), the component set and —
    under DDP (``ddp``, ``NNModel.train`` only) — the world and partition.
    Then ``window`` is armed and the state restored: a failure from here,
    this function's own included, rolls back once through ``window``.
    ``Trainer`` has no ``resume_epochs``: it always resumes ``"additional"``
    epochs. ``planned_session`` (``NNModel.train`` only) is told a planned
    resume's remaining epochs before the components are validated, which
    check the update budget."""
    # #553: this session's attempt — under DDP the writer rank's on every
    # rank, the one its metadata.yaml records. First in the "resuming the
    # run" block, so every rank reaches the gather.
    attempt_token = _new_attempt_token()
    if ddp is not None:
        attempt_token = ddp.gather(attempt_token)[ddp.spec.writer_rank]
    run_id = params.resume_from_run_id
    if run_id is None:
        return _Resumed(start_epoch=0, session_epochs=params.n_epochs, status=ResumeStatus(attempt_token=attempt_token))
    planned = getattr(params, "resume_epochs", "additional") == "planned"
    where = f"resume_from_run_id={run_id!r}"
    net = model.net
    source = _load_resume_source(
        run_id,
        params.resume_from_checkpoint,
        params.resume_mode,
        trainer=optimization.named,
        live_transforms=model._topology_transforms,
        ddp=ddp,
    )
    lineage = {
        "source_run_id": run_id,
        "source_checkpoint": source.label,
        "source_epoch": source.checkpoint.idp.epoch_idx,
        **_manifest_lineage(source.manifest),
        # #553: this session's attempt, and the source attempt it resumed from.
        "attempt_token": attempt_token,
        "source_attempt_token": source.attempt,
    }
    training_state = source.training_state
    if training_state is None:
        # Epoch numbering continues after the checkpoint's epoch; the
        # optimizers, schedulers, scaler and components start fresh.
        start_epoch = source.checkpoint.idp.epoch_idx + 1
        session_epochs = _session_epochs(params, start_epoch, None, where)
        window.arm(net, train_loader)
        with window:
            net.load_state_dict(source.net_state)
            if params.resume_mode != "weights_only":  # inside the window: a warnings-as-errors filter raises here
                _warn_at_user_frame(
                    "checkpoint has no training-state sidecar; model weights were restored, but optimizer, "
                    "scheduler, scaler, RNG and component state restart from their configured defaults",
                )
            status = ResumeStatus(mode="weights_only", fresh_components=registry.names, **lineage)
        return _Resumed(start_epoch=start_epoch, session_epochs=session_epochs, status=status)

    saved = optimization.saved(training_state)
    if optimization.named:
        for kind in ("optimizer", "scheduler"):
            if set(saved[kind]) != set(optimization.optimizers):
                raise ValueError(
                    f"resume {kind} names do not match: checkpoint has {sorted(saved[kind])}, "
                    f"configuration builds {sorted(optimization.optimizers)}"
                )
    for kind, built in (("optimizer", optimization.optimizers), ("scheduler", optimization.schedulers)):
        for name, component in built.items():
            expected = saved[f"{kind}_type"].get(name)
            if expected is not None and expected != _component_type(component):
                raise ValueError(
                    f"resume {kind} type mismatch{optimization.owner(name)}: checkpoint has {expected}, "
                    f"configuration builds {_component_type(component)}"
                )
    for name, optimizer in optimization.optimizers.items():
        # A registered factory is identified by id, version and config (None
        # for a built-in, and for sidecars written before factories
        # existed): any difference is a different optimizer.
        expected_factory, configured_factory = saved["optimizer_factory"].get(name), optimization.factories[name]
        if _canonical_factory_state(expected_factory) != _canonical_factory_state(configured_factory):
            raise ValueError(
                f"resume optimizer factory mismatch{optimization.owner(name)}: checkpoint has {expected_factory}, "
                f"configuration builds {configured_factory}"
            )
        expected_topology = saved["optimizer_topology"].get(name)
        if expected_topology is not None and expected_topology != _optimizer_topology(optimizer, net):
            raise ValueError(
                f"resume optimizer parameter topology{optimization.owner(name)} does not match the checkpoint"
            )
    # FEAT-028: the same effective precision, and a scaler exactly when the
    # checkpoint saved one.
    _check_resume_precision(training_state, precision, scaler)
    for name, scheduler in optimization.schedulers.items():
        _check_plateau_resume(saved["scheduler"].get(name), scheduler, monitor)
    # #502: the checkpoint's param groups and scheduler states would replace
    # the configured hyperparameters.
    _check_resume_hyperparameters(
        _saved_hyperparameters(
            training_state,
            source.run_id,
            optimization.schedulers,
            default_scheduler=default_scheduler,
        ),
        optimization.hyperparameters,
    )
    completed = training_state.get("completed_epoch")
    start_epoch = int(completed) + 1 if completed is not None else source.checkpoint.idp.epoch_idx + 1
    counters = training_state.get("counters") or {}
    session_epochs = _session_epochs(params, start_epoch, counters, where)
    for name, sched_params in scheduler_params.items():
        _check_resume_horizon(
            sched_params,
            n_epochs=session_epochs,
            start_epoch=start_epoch,
            owner=optimization.owner(name),
            planned=planned,
        )
    if planned and planned_session is not None:
        planned_session(session_epochs)
    # Components are validated against the checkpoint before any state is
    # mutated (one report listing every problem).
    component_plan = _plan_component_restore(registry, training_state)
    # Ordinary training accepts any re-iterable batch source, which has no
    # `num_workers`: only a real DataLoader with workers keeps the warning.
    warn_worker_rng = training_state.get("rng") is not None and _loader_num_workers(train_loader) > 0
    # FEAT-030: same world size and partition, or nothing is restored.
    rank_rng: Optional[Mapping[str, Any]] = None
    if ddp is None and training_state.get("distributed") is not None:
        raise ValueError(
            f"this checkpoint was written by a {training_state['distributed']['world_size']}-rank distributed run: "
            "resume it with train(distributed=DDP()) on the same world size, or start from its weights with "
            "resume_mode='weights_only'"
        )
    if ddp is not None:
        # Agreed by the caller's "resuming the run" block: a collective block
        # is never nested in another (a rank failing before the inner one
        # would skip its gather).
        rank_rng = _check_distributed_resume(training_state, ddp, train_loader)
    window.arm(net, train_loader)
    with window:
        net.load_state_dict(source.net_state)
        for name, optimizer in optimization.optimizers.items():
            optimizer.load_state_dict(saved["optimizer"][name])
        for name, scheduler in optimization.schedulers.items():
            if saved["scheduler"].get(name) is not None:
                scheduler.load_state_dict(saved["scheduler"][name])
        if scaler is not None and training_state.get("scaler") is not None:
            scaler.load_state_dict(training_state["scaler"])
        rng_state: Optional[dict[str, Any]] = None
        if training_state.get("rng") is not None:
            _restore_rng_state(training_state["rng"], train_loader)
        if rank_rng is not None:  # this rank's own streams (FEAT-030)
            _restore_rng_state(dict(rank_rng), train_loader)
        if training_state.get("rng") is not None or rank_rng is not None:
            rng_state = _capture_rng_state(train_loader)
        if warn_worker_rng:  # a warnings-as-errors filter raises here: rolled back too
            _warn_at_user_frame(
                "exact warm-resume continuity requires train_loader.num_workers=0; "
                "worker-local RNG state cannot be reconstructed",
            )
        status = ResumeStatus(mode="stateful", fresh_components=tuple(component_plan.fresh), **lineage)
    return _Resumed(
        start_epoch=start_epoch,
        session_epochs=session_epochs,
        counters=counters if planned else {},
        component_plan=component_plan,
        status=status,
        rng_state=rng_state,
    )


def _check_resume_precision(
    training_state: Mapping[str, Any], precision: ResolvedPrecision, scaler: Optional[Any]
) -> None:
    """Refuse a stateful resume into a different effective precision
    (FEAT-028), or with a scaler that appears or disappears, before anything
    is restored. A sidecar written before precision was recorded trained in
    fp16 exactly when it saved an enabled scaler (a disabled GradScaler saves
    an empty state); a weights-only warm start may switch."""
    record = training_state.get("precision")
    if isinstance(record, Mapping) and record.get("effective") is not None:
        saved = str(record["effective"])
    else:
        saved = "fp16" if training_state.get("scaler") else "fp32"
    if saved != precision.effective:
        raise ValueError(
            f"resume precision mismatch: the checkpoint trained in {saved}, this run resolves {precision.effective}; "
            "resume with the same precision, or start from its weights with resume_mode='weights_only' to switch"
        )
    if (training_state.get("scaler") is None) != (scaler is None):
        raise ValueError(
            "resume GradScaler presence mismatch: checkpoint and configuration must both use AMP or neither"
        )


def _check_distributed_resume(training_state: Mapping[str, Any], ddp: Any, train_loader: Any) -> Mapping[str, Any]:
    """A DDP resume needs the same world size and train partition (FEAT-030),
    checked before anything is restored; returns this rank's RNG state."""
    from ..distributed import rng_restore

    saved = training_state.get("distributed")
    if saved is None:
        raise ValueError(
            "this checkpoint was not written by a distributed run: a distributed resume needs the world size and "
            "partition it was trained with (resume_mode='weights_only' starts fresh from its weights)"
        )
    if saved["world_size"] != ddp.world_size:
        raise ValueError(
            f"the checkpoint was trained on {saved['world_size']} ranks, this world has {ddp.world_size}: "
            "resume with the same world size (or resume_mode='weights_only')"
        )
    if saved["train"] != train_loader.descriptor():
        raise ValueError(
            f"the train partition changed since the checkpoint: {saved['train']} vs {train_loader.descriptor()}"
        )
    state = rng_restore(saved.get("rng_by_rank"), ddp.rank, ddp.world_size)
    assert state is not None
    return state


def _check_plateau_resume(saved: Optional[Mapping[str, Any]], scheduler: Any, monitor: Optional[MonitorSpec]) -> None:
    """A plateau scheduler resumes only from a plateau state saved under the
    improvement rule this run builds — direction, threshold mode and
    threshold — whether or not the run declares a monitor (FEAT-003).
    Loading the state replaces the built rule with the saved one, so a
    state saved while monitoring accuracy (``mode='max'``) would cut the LR
    of a run stepping on validation loss exactly when it improves. Checked
    before anything is restored."""
    if saved is None or not isinstance(scheduler, lr_scheduler.ReduceLROnPlateau):
        return
    fields = ("mode", "threshold_mode", "threshold")
    saved_rule = {name: saved.get(name) for name in fields}
    built_rule = {name: getattr(scheduler, name) for name in fields}
    differing = [name for name in fields if saved_rule[name] != built_rule[name]]
    if not differing:
        return

    def rule(values: Mapping[str, Any]) -> str:
        return ", ".join(f"{name}={values[name]!r}" for name in fields)

    decider = (
        f"this run's monitor {monitor.key!r} decides"
        if monitor is not None
        else "this run declares no monitor, so its scheduler decides"
    )
    raise ValueError(
        f"resume plateau scheduler was saved with {rule(saved_rule)}, but {decider} with {rule(built_rule)} "
        f"(differing: {', '.join(differing)}); resume with the monitor and scheduler threshold the checkpoint "
        "was trained with, or pass resume_mode='weights_only'"
    )


# #502: the scheduler settings a stateful resume takes from the checkpoint's
# scheduler state, by kind (None is the legacy plateau default). Horizons
# keep their own rules: a cosine T_max is the checkpoint's (with a warning
# once passed), as is a step_size left at its horizon-derived default (None
# on both sides, so nothing differs), a total_steps is checked by
# _check_resume_horizon and by the update clock's component, the plateau
# rule by _check_plateau_resume. A warm-up/decay schedule's settings live
# in its LambdaLR closure, which is rebuilt, so they apply.
_RESTORED_SCHEDULER_FIELDS: dict[Optional[str], tuple[type, tuple[str, ...]]] = {
    None: (lr_scheduler.ReduceLROnPlateau, ("factor", "patience", "cooldown", "min_lr")),
    "reduce_lr_on_plateau": (lr_scheduler.ReduceLROnPlateau, ("factor", "patience", "cooldown", "min_lr")),
    "step": (lr_scheduler.StepLR, ("factor", "step_size")),
    "cosine_annealing": (lr_scheduler.CosineAnnealingLR, ("min_lr",)),
    "one_cycle": (lr_scheduler.OneCycleLR, ("max_lr",)),
}


def _optimizer_config(params: Any) -> dict[str, Any]:
    """The configured hyperparameters an optimizer's param groups start
    from (#502) — the checkpoint's param groups replace them on a stateful
    resume, so the sidecar records them and a resume compares them.
    ``grad_clip_norm`` and ``accumulate_grad_batches`` are read live and a
    registered factory's identity is checked on its own, so neither is
    here."""
    builtin = isinstance(params, NNOptimParams)  # a registered factory has no name, momentum or eps
    config: dict[str, Any] = {"name": str(params.name)} if builtin else {}
    config.update(max_lr=params.max_lr, weight_decay=params.weight_decay)
    if builtin:
        config.update(momentum=params.momentum, eps=params.eps)
    config["param_groups"] = None if params.param_groups is None else [group.state() for group in params.param_groups]
    return config


def _scheduler_config(params: Any, scheduler: Any) -> Optional[dict[str, Any]]:
    """The configured scheduler settings a stateful resume would replace
    with the checkpoint's (``_RESTORED_SCHEDULER_FIELDS``), or ``None`` when
    the built scheduler is not the one ``params`` describes (a subclass's
    own ``_build_scheduler``) or keeps none of them."""
    kind = getattr(params, "kind", None)
    restored = _RESTORED_SCHEDULER_FIELDS.get(None if kind is None else str(kind))
    if restored is None or not isinstance(scheduler, restored[0]):
        return None
    return {name: getattr(params, name) for name in restored[1]}


def _resume_hyperparameters(optim: Any, scheduler_params: Any, scheduler: Any) -> dict[str, Any]:
    """One optimizer's configured hyperparameters as a training-state
    sidecar records them (#502)."""
    return {"optimizer": _optimizer_config(optim), "scheduler": _scheduler_config(scheduler_params, scheduler)}


def _source_hyperparameters(
    run_id: str, schedulers: Mapping[str, Any], *, default_scheduler: Any = None
) -> dict[str, dict[str, Any]]:
    """For a sidecar written before #502: the hyperparameters the source
    run's ``run.yaml`` records, keyed like ``schedulers`` (``""`` for
    ``NNModel.train``'s one optimizer). Empty when the run has no readable
    ``run.yaml`` (a bundle, a removed run), or when that run has a parent:
    it may itself be a stateful resume made before #502 that trained with
    its parent's values while recording changed ones, so its ``run.yaml``
    is no record of what trained. The check is then skipped."""
    try:
        rep = _read_run_yaml(os.path.join(_runs_root(), _validate_run_id(run_id)))
        if set(schedulers) != {""}:
            from ..trainer.params import NNTrainerParams

            source = NNTrainerParams.from_state(rep["trainer"])
            if source.parent_run_id is not None:
                return {}
            return {
                name: _resume_hyperparameters(
                    source.optims[name], source.schedulers.get(name, default_scheduler), scheduler
                )
                for name, scheduler in schedulers.items()
                if name in source.optims
            }
        recorded = NNTrainParams.from_state(rep["train"])
        if recorded.parent_run_id is not None:
            return {}
        return {"": _resume_hyperparameters(recorded.optim, recorded.scheduler, schedulers[""])}
    except (OSError, yaml.YAMLError, KeyError, TypeError, ValueError, AttributeError):
        return {}


def _check_resume_hyperparameters(
    saved: Mapping[str, Mapping[str, Any]], built: Mapping[str, Mapping[str, Any]]
) -> None:
    """Refuse a stateful resume whose configured optimizer or scheduler
    hyperparameters differ from the ones the checkpoint was trained with
    (#502): ``optimizer.load_state_dict`` / ``scheduler.load_state_dict``
    would train on with the checkpoint's values while ``run.yaml`` and the
    run id recorded these. Compared type-strictly (``1`` is not ``1.0``, as
    in the run id) against the recorded configuration, never against the
    live param groups — a plateau cut or a one-cycle phase moves those.
    Shared by ``NNModel.train`` and ``Trainer.train``; checked before
    anything is restored, with one report listing every difference."""
    differences: list[str] = []
    for name, configured in built.items():
        recorded = saved.get(name)
        if recorded is None:
            continue
        for component in ("optimizer", "scheduler"):
            before, after = recorded.get(component), configured.get(component)
            if before is None or after is None:
                continue
            for key in [*after, *(key for key in before if key not in after)]:
                old, new = before.get(key), after.get(key)
                if json.dumps(old, sort_keys=True) != json.dumps(new, sort_keys=True):
                    owner = f"{component} {name!r}" if name else component
                    differences.append(f"{owner} {key} (checkpoint {old!r}, configuration {new!r})")
    if differences:
        raise ValueError(
            f"resume hyperparameter mismatch: {'; '.join(differences)}. A stateful resume restores the "
            "checkpoint's optimizer and scheduler state, so the run would train with the checkpoint's values while "
            "recording the configured ones; resume with the checkpoint's configuration, or pass "
            "resume_mode='weights_only' to start a fresh optimizer and scheduler from its weights"
        )


def _saved_hyperparameters(
    training_state: Mapping[str, Any],
    run_id: str,
    schedulers: Mapping[str, Any],
    *,
    default_scheduler: Any = None,
) -> dict[str, dict[str, Any]]:
    """The hyperparameters a training-state sidecar records (#502), keyed
    like ``schedulers``; a sidecar written before them falls back to the
    source run's ``run.yaml``."""
    named = set(schedulers) != {""}
    if named:
        optimizer_configs = training_state.get("optimizer_configs")
        if optimizer_configs is not None:
            scheduler_configs = training_state.get("scheduler_configs") or {}
            return {
                name: {"optimizer": optimizer_configs.get(name), "scheduler": scheduler_configs.get(name)}
                for name in schedulers
            }
    elif training_state.get("optimizer_config") is not None:
        return {
            "": {"optimizer": training_state["optimizer_config"], "scheduler": training_state.get("scheduler_config")}
        }
    return _source_hyperparameters(run_id, schedulers, default_scheduler=default_scheduler)
