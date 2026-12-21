from __future__ import annotations

import contextlib
import contextvars
import copy
import functools
import inspect
import json
import math
import os
import re
import shutil
import tempfile
import uuid
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence, Sized
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, NamedTuple, NoReturn, Optional, Self, Union, cast

import numpy as np
import torch
import yaml
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader
from tqdm import tqdm

from .. import _atomic_io
from .._artifacts import file_digest, parse_json
from .._confusion import ConfusionCounts, LabelCounts, label_counts, label_kind, record_scores
from .._json_depth import MAX_JSON_DEPTH
from .._metrics import _resolve_metric_with_provenance, _resolve_scheduler_metric, classification_edp
from .._onnx import example_inputs, export_accepts_dynamo, export_default_is_dynamo, export_kwargs
from .._optional import require, require_onnx, require_onnxscript
from .._reparameterization import UNNAMED, legacy_reparameterized_paths, qualified_name
from .._scheduler_clock import (
    HORIZON_KINDS,
    NO_UPDATE_REPORTER,
    SchedulerClock,
    listens,
    planned_updates,
    recorded_lr,
    refuse_optimizer_name,
    uses_update_clock,
)
from .._update_engine import UpdateEvent, gradients_finite, scale_in_place, scaler_step, warn_unowned_trainables
from .._validation import is_sha256_hex
from .._warnings import _warn_at_user_frame, _warn_while_failing
from ..compilation import CompileSpec, _CompileHolder, _CompileSession
from ..components import _BUNDLE_ATTEMPT_PREFIX, ComponentRegistry, ComponentRestoreError, ResumeStatus
from ..history import (
    HistoryJournal,
    _check_history,
    _dispatch_epoch_end,
    _lend_idps,
    _ReplicaHistory,
    _training_history,
)
from ..models import _LAZY_RELOAD as _LAZY_RELOAD
from ..models import _LAZY_RULE as _LAZY_RULE
from ..models import (
    BatchAdapter,
    MissingModelFactoryError,
    ModelSpec,
    RuntimeModule,
    _as_inputs,
    _dry_run_materialization,
    _finish_materialization,
    _has_pending_lazy,
    _is_pending_lazy,
    _lazy_layers_emulable,
    _module_registrations,
    _pending_lazy_modules,
    _qualified,
    _same_class_once_materialized,
    _settle_loaded_lazy_layers,
    _submodule_at,
    _UnpackBatch,
    build_module,
    check_state_schema,
    default_batch_adapter,
)
from ..models import _descriptor_mismatch as _descriptor_mismatch
from ..models import _fits_state as _fits_state
from ..models import _LazyReload as _LazyReload
from ..models import _match_lazy_module as _match_lazy_module
from ..models import _resolve_net_descriptor as _resolve_net_descriptor
from ..models import _saved_dtypes as _saved_dtypes
from ..monitors import (
    MetricSpec,
    MonitorRecord,
    MonitorSpec,
    MonitorTracker,
    _check_metric_inputs,
    _ignore_index,
    _metric_domain,
    _MetricSet,
    _not_ignored,
    _TrainEpochSummary,
)
from ..peft.lora import _merged_state_as_base
from ..precision import EVALUATE as _PRECISION_EVALUATE
from ..precision import FULL_PRECISION_ONLY as _FULL_PRECISION_ONLY
from ..precision import PREDICT as _PRECISION_PREDICT
from ..precision import TRAIN as _PRECISION_TRAIN
from ..precision import PrecisionPolicy, PrecisionUnsupportedError, ResolvedPrecision, resolve_precision
from ..provenance import ExperimentManifest
from ..seeding import _capture_rng_state, _restore_rng_state  # the loop's checkpointed RNG streams
from ..tasks import TaskAdapter, _bounded_extra_metrics_error, _CategoricalAdapter, _check_step_task, task_adapter
from ..transforms import (
    _canonical_transforms,
    _is_qat_conversion,
    _module_types,
    _recipe_transforms,
    _replay_on,
    _replayable,
    _snapshot_transforms,
    _state_shapes,
    _unportable_transform,
)
from ..utils import Utils, _capture_training_modes, _restore_training_modes, _writable
from .enum.checkpoints import Checkpoints, phase_tag
from .enum.devices import Devices
from .enum.nets import Nets
from .enum.optims import uses_fused
from .params.nn_checkpoint import (
    _MODEL_CHECKPOINT_TAG,
    NNCheckpoint,
    NNCheckpointTransform,
    ResumePointError,
    _refuse_non_dense_state,
    _refuse_non_tensor_state,
    _snapshot_state_dict,
    _tensor_state_dict,
    _TrainingStateParts,
)
from .params.nn_evaluation_data_point import NNEvaluationDataPoint
from .params.nn_iteration_data_point import NNIterationDataPoint
from .params.nn_model_params import NNModelParams
from .params.nn_optim_params import NNOptimParams, _validate_step_knobs
from .params.nn_params import NNParams
from .params.nn_run import (
    NNRun,
    _best_err,
    _commit_export_dir,
    _discard_export_dir,
    _may_name_best_pointer,
    _print_run_saved,
    _read_run_yaml,
    _recorded_attempt_token,
    _reserve_export_dir,
    _resolve_run_id,
    _runs_root,
    _validate_run_id,
)
from .params.nn_train_params import NNTrainParams

if TYPE_CHECKING:
    from ..prediction import PredictionResult, ProbabilitySpec
    from ..streaming import PredictionStream
    from .callbacks import Callback


# HuggingFace Hub integration — the mixin is OPTIONAL. We only import it
# at module load when the `thekaveh-nnx[hub]` extra is installed; otherwise we use
# a thin stub that defers errors to call time. This keeps `pip install thekaveh-nnx`
# working without huggingface_hub.
try:
    from huggingface_hub import PyTorchModelHubMixin as _HubMixinBase  # pyright: ignore[reportAssignmentType]

    _HUB_AVAILABLE = True
except ImportError as _hub_error:  # pragma: no cover — gated by optional dep
    _HUB_IMPORT_ERROR = _hub_error  # the except target is unbound when the block ends
    _HUB_IMPORTED_LATE = "huggingface_hub became importable after nnx was imported; restart Python to use the Hub"

    def _raise_hub_unavailable() -> NoReturn:
        """Raise why the Hub mixin is missing (FIX-186): the ``hub`` extra's install command when
        ``huggingface_hub`` is not installed; the error that importing ``huggingface_hub`` or its
        ``hub_mixin`` module raises now; else the restart message, caused by the error ``import nnx`` saw."""
        require("huggingface_hub", "Hugging Face Hub integration")
        require("huggingface_hub.hub_mixin", "Hugging Face Hub integration")
        raise ImportError(_HUB_IMPORTED_LATE) from _HUB_IMPORT_ERROR

    class _HubMixinBase:
        """No-op stub installed when ``huggingface_hub`` could not be imported.

        Any attempt to call save_pretrained / from_pretrained / push_to_hub
        raises the ImportError :func:`nnx._optional.require` gives: one
        naming the ``thekaveh-nnx[hub]`` extra when the package is
        missing, or the import error of an installed package or of its
        ``hub_mixin`` module. When both import by then, it says to restart
        Python, with the error ``import nnx`` saw as the cause.
        """

        _optional_stub = True  # the API reference renders the real mixin's methods only

        def _hub_unavailable(self) -> NoReturn:
            _raise_hub_unavailable()

        def save_pretrained(self, *args, **kwargs):
            self._hub_unavailable()

        def push_to_hub(self, *args, **kwargs):
            self._hub_unavailable()

        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            _raise_hub_unavailable()

    _HUB_AVAILABLE = False


# Name of the safetensors file inside a save_pretrained directory. Matches
# the constant huggingface_hub publishes (SAFETENSORS_SINGLE_FILE) — kept
# duplicated here so the no-hub stub doesn't reach into hf_hub internals.
_HUB_MODEL_FILENAME = "model.safetensors"
_HUB_CONFIG_FILENAME = "config.json"
# The tokenizer an NNx save writes beside the weights (GenerativeNNModel), and the manifest that lists the
# files of a save with their SHA-256 and size: a load refuses a listed file that changed after the save.
_HUB_TOKENIZER_FILENAME = "tokenizer.json"
_HUB_MANIFEST_FILENAME = "nnx_hub_manifest.json"
_HUB_MANIFEST_FORMAT = "nnx-hub-manifest"
_HUB_MANIFEST_VERSION = 1
_HUB_MOVE_ORDER = {_HUB_CONFIG_FILENAME: 1, _HUB_MANIFEST_FILENAME: 2}  # the last two moved into place


# Legacy callback signature retained for backwards compatibility with notebooks
# that pass `callbacks=[lambda idps: plot(...)]`. Adapted internally via
# _LegacyCallback (in callbacks.py).
LegacyCallback = Callable[[list[NNIterationDataPoint]], None]
CallbackLike = Union["Callback", LegacyCallback]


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
    from .params.nn_checkpoint import _checkpoint_path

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

    from ..optimizers import _canonical_factory_state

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


def _topology_preflight(model: Any, *, nnx_updates: bool) -> None:
    """The reconstructible-topology preflight of both ``train()`` methods
    (#508, #536), before any run is reserved: when NNx owns the update
    (``NNModel.train``'s default step, or an objective in either loop) or
    the model carries a recipe (FEAT-016), the run's checkpoints must be
    reconstructible from the params and recorded recipe. A custom step
    owns its topology."""
    if nnx_updates or _recipe_transforms(model._topology_transforms):
        model._assert_reconstructible_topology()
        model._warn_live_hooks()  # FIX-160: the checkpoints will not store them


def _collect_checkpoint_transforms(callbacks: list[Callback]) -> tuple[NNCheckpointTransform, ...]:
    # on_train_end runs in reverse callback order, so persist transforms in
    # that same order for deterministic topology replay during reconstruction.
    return tuple(transform for callback in reversed(callbacks) for transform in callback.checkpoint_transforms())


def _replay_checkpoint_transform(
    net: torch.nn.Module, transform: NNCheckpointTransform, recorded: Sequence[NNCheckpointTransform]
) -> Optional[NNCheckpointTransform]:
    """Rebuild one recorded transform's topology on ``net``, after the
    transforms ``recorded`` (already replayed on it): a recipe operation
    (FEAT-016), whose canonical form is returned for the caller to record,
    or the torchao QAT conversion, which records nothing here (``None``)."""
    if _replayable(transform):
        # FEAT-016: a recorded recipe operation — its topology is rebuilt
        # (low-rank factors allocated, never re-factorized) before the
        # saved tensors are loaded.
        return _replay_on(net, transform, recorded)
    if _is_qat_conversion(transform):
        from ..quantize.qat import _replay_conversion

        try:
            qat_config = transform.options["qat_config"]
            groupsize = transform.options["groupsize"]
        except KeyError as error:
            raise ValueError(f"invalid torchao_qat checkpoint transform: missing option {error.args[0]!r}") from error
        _replay_conversion(net, qat_config, groupsize)
        return None

    raise ValueError(
        f"unsupported checkpoint transform {transform.name!r} version {transform.version}: either an operation of a "
        "newer NNx (upgrade NNx, or load it with the producer's compatible version) or a callback's own transform, "
        "which only its producer can rebuild"
    )


def _replay_transforms_on(
    net: torch.nn.Module,
    transforms: Sequence[NNCheckpointTransform],
    recorded: Sequence[NNCheckpointTransform] = (),
) -> tuple[NNCheckpointTransform, ...]:
    """Replay a checkpoint's recorded transforms on ``net`` in order — before
    any saved tensor is loaded — naming the transform that cannot be replayed;
    return ``recorded`` followed by the recipe operations replayed, in
    canonical form."""
    replayed = tuple(recorded)
    for index, transform in enumerate(transforms):
        try:
            canonical = _replay_checkpoint_transform(net, transform, replayed)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"topology transform {index} ({transform.name!r} version {transform.version}) cannot be replayed: "
                f"{error}"
            ) from error
        if canonical is not None:
            replayed = (*replayed, canonical)
    return replayed


def _replay_transforms(model: NNModel, transforms: Sequence[NNCheckpointTransform]) -> None:
    """Replay a checkpoint's recorded transforms on ``model.net`` (see
    :func:`_replay_transforms_on`) and record the recipe operations."""
    model._topology_transforms = _replay_transforms_on(model.net, transforms, model._topology_transforms)


def _is_batch_list(X: Any) -> bool:
    """A list of graph batches (``NNGraphDataset(sampler="full")``'s loaders),
    not rows: every item is a PyG-style batch with node features and edges."""
    return (
        isinstance(X, (list, tuple))
        and len(X) > 0
        and all(hasattr(item, "x") and hasattr(item, "edge_index") for item in X)
    )


def _parametrized_prefix(key: str) -> str:
    """Where a parametrization moves ``key`` (``X.name`` ->
    ``X.parametrizations.name.original*``; a top-level ``name`` has no ``X.``)."""
    head, _, name = key.rpartition(".")
    return f"{head}.parametrizations.{name}.original" if head else f"parametrizations.{name}.original"


def _reparameterizing_hooks(net: torch.nn.Module, base_keys: set[str]) -> tuple[set[str], set[str]]:
    """The tensors (``X.base.weight``) an unbaked prune mask and a legacy
    ``weight_norm`` / ``spectral_norm`` recompute in a forward pre-hook,
    found by hook type wherever they sit (below a PEFT wrapper too), unless
    the descriptor's own net carries that reparameterization."""
    masked: set[str] = set()
    normed: set[str] = set()
    masked_at, normed_at = legacy_reparameterized_paths(net)
    for pairs, found, own in ((masked_at, masked, ("_mask",)), (normed_at, normed, ("_g", "_orig"))):
        for path, name in pairs:
            if name == UNNAMED:
                continue
            key = qualified_name(path, name)
            if not any(f"{key}{suffix}" in base_keys for suffix in own):
                found.add(key)
    return masked, normed


def _replaced_layers(state_keys: Iterable[str], base_keys: Iterable[str]) -> tuple[list[str], list[str]]:
    """The base layers ``X`` a state holds as LoRA wrappers (``X.base.weight``
    or ``X.lora_A``) and as low-rank factors (``X.0.weight`` and
    ``X.1.weight``) instead of ``X.weight`` — the topology an nnx.transforms
    recipe (FEAT-016) records and unrecorded surgery leaves behind."""
    keys = set(state_keys)
    lora_layers: list[str] = []
    low_rank_layers: list[str] = []
    for key in base_keys:
        if not key.endswith(".weight") or key in keys:
            continue
        layer = key[: -len(".weight")]
        if f"{layer}.lora_A" in keys or f"{layer}.base.weight" in keys:
            lora_layers.append(layer)
        if f"{layer}.0.weight" in keys and f"{layer}.1.weight" in keys:
            low_rank_layers.append(layer)
    return lora_layers, low_rank_layers


def _check_trained_recipe(
    model: NNModel,
    trained_recipe: Sequence[NNCheckpointTransform],
    declared: Sequence[NNCheckpointTransform] = (),
) -> None:
    """Refuse, before a checkpoint is written, a model whose topology no
    checkpoint of this run could rebuild (FEAT-016): recipe operations a
    callback applied or declared during training (a recipe is materialized
    before training — the one the run id records), or unrecorded surgery
    on a recipe model. A train-end transform callbacks declared (QAT)
    rebuilds its own topology, so drift is not checked against it."""
    live = _recipe_transforms(model._topology_transforms)
    late = [t for t in declared if _replayable(t)]
    if live != tuple(trained_recipe) or late:
        added = live[len(trained_recipe) :] if live[: len(trained_recipe)] == tuple(trained_recipe) else live
        raise ValueError(
            "a transformation recipe is materialized before training, but recipe operations "
            f"{[t.state() for t in (*added, *late)]} were applied or declared during it, which no checkpoint could "
            "resume — materialize the nnx.transforms.TransformRecipe before calling train() (refused before this "
            "checkpoint was written; the run's earlier checkpoints are kept)"
        )
    if trained_recipe and all(_replayable(t) for t in declared):
        drift = model._topology_drift()
        if drift is not None:
            raise ValueError(
                f"{drift}; refused before the checkpoint is written (the run's earlier checkpoints are kept) — apply "
                "topology changes through nnx.transforms.TransformRecipe before training"
            )


def _final_transforms(
    model: NNModel, callbacks: list[Callback], trained_recipe: Sequence[NNCheckpointTransform]
) -> tuple[tuple[NNCheckpointTransform, ...], bool]:
    """The transforms the final LAST records — the model's own followed by
    those its callbacks applied at train end — and whether that LAST keeps
    the pre-transform state for resuming. A recipe recorded before training
    (FEAT-016) is the live topology already, so it alone keeps none; the
    model is checked first (:func:`_check_trained_recipe`)."""
    declared = _collect_checkpoint_transforms(callbacks)
    _check_trained_recipe(model, trained_recipe, declared)
    final = (*model._topology_transforms, *declared)
    return final, any(not _replayable(t) for t in final)


def _hook_ids(net: torch.nn.Module) -> frozenset[int]:
    """The handle ids of every forward hook and forward pre-hook registered
    on ``net``'s modules (``with_kwargs`` and ``always_call`` ones included:
    torch keeps them in the same two dicts)."""
    return frozenset(
        handle
        for module in net.modules()
        for hooks in (module._forward_hooks, module._forward_pre_hooks)
        for handle in hooks
    )


def _live_hooks(net: torch.nn.Module, reference: frozenset[int]) -> list[str]:
    """Where ``net`` runs code a reload would not (FIX-160): forward hooks and
    pre-hooks, and instance-level ``forward`` overrides. Not counted: hooks
    the descriptor's own build registered (``reference``), the pre-hook a
    pending lazy module infers its shapes with, and the prune / legacy
    ``weight_norm`` / ``spectral_norm`` pre-hooks the reconstructibility
    check refuses with its own message."""
    from torch.nn.modules.lazy import LazyModuleMixin
    from torch.nn.utils.prune import BasePruningMethod
    from torch.nn.utils.spectral_norm import SpectralNorm
    from torch.nn.utils.weight_norm import WeightNorm

    lazy_infer = vars(LazyModuleMixin).get("_infer_parameters")  # the pre-hook a pending lazy module removes itself
    found: list[str] = []
    for path, module in net.named_modules():
        name = path or "the root module"
        for kind, hooks in (("forward hook", module._forward_hooks), ("forward pre-hook", module._forward_pre_hooks)):
            for handle, hook in hooks.items():
                if handle in reference or isinstance(hook, (BasePruningMethod, WeightNorm, SpectralNorm)):
                    continue
                if lazy_infer is not None and getattr(hook, "__func__", None) is lazy_infer:
                    continue
                found.append(f"{name} has a {kind} ({getattr(hook, '__qualname__', type(hook).__qualname__)})")
        if "forward" in module.__dict__:
            found.append(f"{name} has an instance-level forward (a patched method, as nnx.peft.PrefixTuner installs)")
    return found


def _refuse_unrecorded_recipe_state(net_state: Mapping[str, Any], base_state: Mapping[str, Any]) -> None:
    if any(_replaced_layers(net_state, base_state)):
        raise ValueError(
            "the weights come from a transformed topology (LoRA wrappers or low-rank factors) but record no "
            "transformation recipe: a raw state dict or an adapter-only export cannot rebuild the topology alone — "
            "materialize the same nnx.transforms.TransformRecipe on a fresh model, then load the weights into it"
        )


_SAFETENSORS_MAX_HEADER_BYTES = 100 * 1024 * 1024  # the limit safetensors itself enforces on its header


def _safetensors_shapes(path: str) -> dict[str, tuple[int, ...]]:
    """``{name: shape}`` of a safetensors file, read from its JSON header
    alone: no tensor's bytes are read, so an untrusted artifact's declared
    shapes are known before any network is built from its config."""
    with open(path, "rb") as handle:
        prefix = handle.read(8)
        size = int.from_bytes(prefix, "little") if len(prefix) == 8 else 0
        if not 0 < size <= _SAFETENSORS_MAX_HEADER_BYTES:
            raise ValueError(f"{path!r} is not a safetensors file: its header length is invalid")
        raw = handle.read(size)
    if len(raw) != size:
        raise ValueError(f"{path!r} is not a safetensors file: its header is truncated")
    try:
        header = parse_json(raw.decode("utf-8"), "safetensors header", ValueError, max_depth=MAX_JSON_DEPTH)
    except UnicodeDecodeError as error:
        raise ValueError(f"{path!r} is not a safetensors file: its header is not UTF-8") from error
    if not isinstance(header, Mapping):
        raise ValueError(f"{path!r} is not a safetensors file: its header is not an object")
    shapes: dict[str, tuple[int, ...]] = {}
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        shape = entry.get("shape") if isinstance(entry, Mapping) else None
        if not isinstance(shape, list) or not all(type(dim) is int and dim >= 0 for dim in shape):
            raise ValueError(f"{path!r} is not a safetensors file: tensor {name!r} has no valid shape")
        shapes[name] = tuple(shape)
    return shapes


def _declared_module(
    net_params: Optional[NNParams], params: NNModelParams, transforms: Sequence[Any]
) -> Optional[torch.nn.Module]:
    """The module a built-in net's config declares, built on the meta device
    so no tensor is allocated, with the recorded topology transforms replayed
    on it as a load replays them. ``None`` for a registered factory
    (``ModelSpec``), which is never run twice, and when the constructor or a
    transform cannot run on meta: the load then builds the network once and
    checks it after the build, before any weight loads."""
    from ..seeding import _global_rng_kept

    if isinstance(params.net, Nets) and net_params is not None:

        def build() -> torch.nn.Module:
            return params.net(params=net_params)  # type: ignore[union-attr]

    else:
        # A registered factory (ModelSpec) is user code that may download, torch.load or log: it runs once, in the
        # load's real build, which checks its module against the weights before any weight loads.
        return None
    try:
        with torch.device("meta"), _global_rng_kept():
            module = build()
            _replay_transforms_on(module, transforms)
    except Exception:  # the constructor cannot run on meta: the real build raises any real error
        return None
    return module


def _load_hub_state(
    module: torch.nn.Module,
    state: Mapping[str, Any],
    *,
    net_params: Optional[NNParams],
    params: NNModelParams,
    transforms: Sequence[Any],
    excluded: Any,
    strict: bool,
    call: str,
    before_build: bool,
) -> None:
    """Load a Hub artifact's ``state`` into ``module`` as ``from_pretrained``
    does: a transformed topology with no recorded recipe is refused first
    (strict loads only), a registered module's state is checked against its
    schema, then the state loads. A strict refusal that top-level submodules
    or tensors explain gets the ``exclude_submodules`` hint (``call``: the
    entry point, formatted with ``names``). ``before_build`` (the preflight,
    on the meta module) prefixes the strict load's refusals with "refused
    before the network was built: "; the recipe refusal is never prefixed."""
    if not transforms and strict:
        _refuse_unrecorded_recipe_state(state, module.state_dict())
    try:
        if net_params is None and strict:
            check_state_schema(module, state, what=f"Hub artifact of {params.net}")
        module.load_state_dict(state, strict=strict)
    except (RuntimeError, ValueError) as error:
        explained = _attached_submodules_error(error, module, state, call, excluded) if strict else None
        if before_build:
            refusal = explained if explained is not None else error
            raise type(refusal)(f"refused before the network was built: {refusal}") from error
        if explained is not None:
            raise explained from error
        raise


def _refuse_shapes_before_build(
    weights_path: str,
    net_params: Optional[NNParams],
    params: NNModelParams,
    transforms: Sequence[Any],
    excluded: Any,
    strict: bool,
    call: str,
) -> None:
    """Refuse a Hub artifact whose weights do not hold the tensors its config
    declares, before the network is allocated: the module is built on meta and
    compared with the safetensors header. The messages keep the strict load's
    (``RuntimeError`` naming the missing, unexpected or resized keys, and the
    ``exclude_submodules`` hint for attached ones)."""
    module = _declared_module(net_params, params, transforms)
    if module is None:
        return
    # The header's tensors as meta tensors: the strict load's own checks (the same ones, with the same messages and
    # exception types, as the load runs after building the network) run on the declared module, and nothing is allocated.
    state = {
        name: torch.empty(shape, device="meta")
        for name, shape in _without_submodules(_safetensors_shapes(weights_path), excluded).items()
    }
    _load_hub_state(
        module,
        state,
        net_params=net_params,
        params=params,
        transforms=transforms,
        excluded=excluded,
        strict=strict,
        call=call,
        before_build=True,
    )


# FEAT-086: the shared digest; the old name stays for the Hub manifest code.
_file_digest = file_digest


def _manifest_files(raw: str, *, source: str) -> dict[str, tuple[str, int]]:
    """``{name: (sha256, size)}`` an NNx hub manifest lists; ``ValueError`` when
    the text is not one. Each name must be a plain file name of the artifact."""
    manifest = parse_json(raw, _HUB_MANIFEST_FILENAME, ValueError, max_depth=MAX_JSON_DEPTH)
    if not (
        isinstance(manifest, Mapping)
        and manifest.get("format") == _HUB_MANIFEST_FORMAT
        and type(manifest.get("version")) is int
        and manifest["version"] == _HUB_MANIFEST_VERSION
        and isinstance(manifest.get("files"), Mapping)
    ):
        raise ValueError(f"{source}: {_HUB_MANIFEST_FILENAME} is not an NNx hub manifest of version 1")
    listed: dict[str, tuple[str, int]] = {}
    for name, entry in manifest["files"].items():
        if Path(name).name != name or name in ("", ".", "..", _HUB_MANIFEST_FILENAME) or "\\" in name:
            raise ValueError(f"{source}: {_HUB_MANIFEST_FILENAME} lists {name!r}, which is not a file of the artifact")
        digest = entry.get("sha256") if isinstance(entry, Mapping) else None
        size = entry.get("size") if isinstance(entry, Mapping) else None
        if not is_sha256_hex(digest) or type(size) is not int or size < 0:
            raise ValueError(f"{source}: {_HUB_MANIFEST_FILENAME} has no valid sha256 and size for {name!r}")
        listed[name] = (digest, size)
    return listed


def _previous_hub_files(target: Path) -> Optional[dict[str, tuple[str, int]]]:
    """The files the artifact at ``target`` was last saved with, or ``None`` when
    it holds no readable manifest: then nothing in it is known to be NNx's."""
    try:
        with open(target / _HUB_MANIFEST_FILENAME, encoding="utf-8") as handle:
            return _manifest_files(handle.read(), source=str(target))
    except (OSError, ValueError):
        return None


def _remove_if_unchanged(path: Path, listed: tuple[str, int]) -> None:
    """Remove the file at ``path`` if it is still the one a previous NNx save
    wrote: a regular file, not a symlink, with the SHA-256 and size ``listed``
    (the previous manifest's entry). A file the user wrote or changed after
    that save stays. Best effort: the new save no longer lists the file, so it
    is complete without the removal."""
    with contextlib.suppress(OSError):
        if path.is_file() and not path.is_symlink() and _file_digest(str(path)) == listed:
            os.remove(path)


def _write_hub_manifest(save_dir: Path) -> None:
    """Write the manifest that lists the files this save produced (the weights,
    the config, and the tokenizer when one was written) with their SHA-256 and
    size. The README is not listed: the Hub model card is edited by hand."""
    files: dict[str, dict[str, Any]] = {}
    for name in (_HUB_MODEL_FILENAME, _HUB_CONFIG_FILENAME, _HUB_TOKENIZER_FILENAME):
        if (save_dir / name).is_file():
            digest, size = _file_digest(str(save_dir / name))
            files[name] = {"sha256": digest, "size": size}
    manifest = {"files": files, "format": _HUB_MANIFEST_FORMAT, "version": _HUB_MANIFEST_VERSION}
    _atomic_io.atomic_write_text(
        str(save_dir / _HUB_MANIFEST_FILENAME),
        json.dumps(manifest, sort_keys=True, indent=2),
        plain_mode=True,
        full_flush=True,
    )


def _verify_hub_manifest(directory: str, model_id: str) -> Optional[dict[str, tuple[str, int]]]:
    """Verify every file the manifest in ``directory`` lists against its digest
    and size before anything is built from them. A missing or changed file is
    refused. An artifact with no manifest (saved before manifests existed) loads
    with a warning, and ``None`` is returned."""
    manifest_path = os.path.join(directory, _HUB_MANIFEST_FILENAME)
    if not os.path.isfile(manifest_path):
        # The load runs under huggingface_hub's from_pretrained: its frames are passed too, so the warning names the
        # caller's line (and the default filter shows it once per caller line).
        _warn_at_user_frame(
            f"{model_id!r} has no {_HUB_MANIFEST_FILENAME}, so its files load without digest verification; "
            "save it again with this NNx to add one",
            UserWarning,
            once_per_location=True,
            skip=("nnx", "huggingface_hub"),
        )
        return None
    with open(manifest_path, encoding="utf-8") as handle:
        listed = _manifest_files(handle.read(), source=repr(model_id))
    for required in (_HUB_CONFIG_FILENAME, _HUB_MODEL_FILENAME):
        if required not in listed:
            raise ValueError(f"{model_id!r}: {_HUB_MANIFEST_FILENAME} does not list {required}; refusing to load it")
    for name, (digest, size) in listed.items():
        path = os.path.join(directory, name)
        if not os.path.isfile(path):
            raise ValueError(
                f"{model_id!r}: {name} is listed in {_HUB_MANIFEST_FILENAME} but is missing; refusing to load it"
            )
        if os.path.getsize(path) != size or _file_digest(path)[0] != digest:
            raise ValueError(
                f"{model_id!r}: {name} does not match its digest in {_HUB_MANIFEST_FILENAME} (it changed or was "
                "corrupted after it was saved); refusing to load it"
            )
    return listed


def _looks_like_converted_qat_state(net_state: Mapping[str, Any]) -> bool:
    return any("scales" in key or "zeros" in key for key in net_state)


class _CallbackFinalizer:
    """Runs ``on_train_begin`` (``start``) and, as the block closes, the
    started callbacks' ``on_train_end``. With ``keep_error`` (DDP, #540) the
    first ``on_train_end`` error of a fit that trained is kept in ``error``
    instead of raised, for the caller to agree on every rank. A fit failing
    while its ``window`` is still open trained nothing: ``on_train_end`` then
    sees ``ctx.failed_before_update`` set (#526)."""

    def __init__(
        self, callbacks: list[Any], ctx: Any, *, keep_error: bool = False, window: Optional[_ResumeWindow] = None
    ):
        self._callbacks = callbacks
        self._ctx = ctx
        self._started: list[Any] = []
        self._keep_error = keep_error
        self._window = window
        self.error: Optional[BaseException] = None

    def __enter__(self):
        return self

    def start(self) -> None:
        for cb in self._callbacks:
            cb.on_train_begin(self._ctx)
            self._started.append(cb)

    def __exit__(self, exc_type, exc, tb):
        cleanup_errors: list[BaseException] = []
        if exc is not None and self._window is not None and not self._window.updated:
            self._ctx.failed_before_update = True
        if exc is None:
            self._ctx.train_status = "completed"
        elif isinstance(exc, KeyboardInterrupt):
            self._ctx.train_status = "cancelled"
        else:
            self._ctx.train_status = "failed"
        # FEAT-036: a journal run lends history_access="full" callbacks the
        # whole history (read back once); everyone else sees ctx.idps as is.
        history = getattr(self._ctx, "history_records", None)
        view = history.lender(tolerant=True) if history is not None else (lambda callback: None)
        for cb in reversed(self._started):
            try:
                _lend_idps(self._ctx, view(cb), lambda cb=cb: cb.on_train_end(self._ctx))
            except BaseException as cleanup_error:
                cleanup_errors.append(cleanup_error)

        if exc is not None:
            for cleanup_error in cleanup_errors:
                # an error filter (-W error) must not replace the training error (#507)
                _warn_while_failing(
                    f"on_train_end cleanup failed while handling {type(exc).__name__}: {cleanup_error}",
                )
            return False

        if cleanup_errors:
            for cleanup_error in cleanup_errors[1:]:
                # nor the first on_train_end error
                _warn_while_failing(
                    f"additional on_train_end cleanup failed: {cleanup_error}",
                )
            if self._keep_error:
                self.error = cleanup_errors[0]
                return False
            raise cleanup_errors[0]
        return False


class PredictResult(NamedTuple):
    """Structured result of NNModel.predict().

    Unpacks positionally as ``(logits, classes)`` so callers doing
    ``log, hat = model.predict(X)`` keep working after the upgrade from
    the original 2-tuple. Field access (``result.logits``, ``result.classes``)
    is preferred for new code.
    """

    logits: np.ndarray
    classes: np.ndarray


@dataclass(slots=True)
class GradientAccumulationState:
    """Scalar loss-normalization state shared by consecutive step contexts."""

    normalization_weight: float = 0.0
    loss_numerator: float = 0.0
    normalization_required: bool = True


@dataclass(frozen=True, slots=True)
class TrainStepContext:
    """Frozen bundle of state passed into a training-step function.

    The default `default_train_step` runs the standard supervised
    forward/backward/step. Users can pass their own
    `train_step_fn: Callable[[TrainStepContext], NNEvaluationDataPoint]`
    to NNModel.train() for non-supervised paradigms (autoencoder, VAE,
    link prediction, recommendation, diffusion, etc.). The custom step
    is fully responsible for forward, backward, optimizer.step,
    gradient accumulation, AMP scale/unscale, grad clipping, and the
    NaN/Inf guard — the context tells it what knobs are set; honoring
    them is on the caller.

    ``accumulate_grad_batches`` (an integer >= 1) and ``grad_clip_norm``
    (``None`` or a finite real > 0) are checked at construction against the
    same domain as ``NNOptimParams``, so a context built by hand cannot
    divide by zero, ascend the gradient or zero / flip every gradient.
    """

    model: NNModel
    batch: Any
    optimizer: torch.optim.Optimizer
    scaler: Optional[torch.amp.GradScaler]
    grad_clip_norm: Optional[float]
    extra_metrics: Optional[Mapping[str, Callable]]
    accumulate_grad_batches: int
    batch_idx: int
    epoch_idx: int
    is_last_batch: bool = False
    accumulation_state: Optional[GradientAccumulationState] = None
    # FEAT-003: the whole-epoch training summary a run with declared metrics
    # or a monitor keeps; `default_train_step` reports each batch's outputs
    # and denominators to it. Custom steps may ignore it.
    epoch_summary: Optional[_TrainEpochSummary] = None
    # FEAT-028: the run's resolved precision — `precision.autocast()` is the
    # forward context, and `scaler` is set for fp16 only. A custom step owns
    # applying it; a context built by hand without it keeps the legacy rule
    # (autocast and the scaler only for a scaler on CUDA).
    precision: Optional[ResolvedPrecision] = None
    # FEAT-014: call (without a name) once after each optimizer step the
    # step function takes itself; an ``optimizer_update``-clock scheduler
    # steps on every report. ``default_train_step`` (never for a step the
    # AMP scaler skipped) and ``finalize_step`` report their own steps, so a
    # step that delegates to them does not report again.
    report_update: Callable[[], None] = NO_UPDATE_REPORTER

    def __post_init__(self) -> None:
        # NNModel.train builds contexts from a validated NNOptimParams; a
        # hand-built one (default_train_step, finalize_step, _train_step)
        # gets the same domain here, before any step runs (#545).
        _validate_step_knobs(self, "TrainStepContext")


TrainStepFn = Callable[[TrainStepContext], NNEvaluationDataPoint]


@dataclass(frozen=True, slots=True)
class EvalStepContext:
    """Frozen bundle of state passed into a validation-step function.

    Mirrors :class:`TrainStepContext` for the per-epoch VALIDATION pass: users
    can pass ``eval_step_fn: Callable[[EvalStepContext], NNEvaluationDataPoint]``
    to ``NNModel.train()`` to replace the built-in classification ``evaluate()``
    for non-classification paradigms (next-token LM perplexity, DPO margins,
    regression MAE, ...). The step runs under ``torch.no_grad()`` with the
    net in eval mode (every submodule's mode is restored after it), and its
    returned EDP becomes ``val_edp`` — recorded on the epoch's last idp and
    persisted through the incremental run save like any built-in val metric.
    """

    model: NNModel
    val_loader: Iterable[Any]
    extra_metrics: Optional[Mapping[str, Callable]]
    epoch_idx: int
    # The run's declared metrics (FEAT-003), for a step that reports them
    # (e.g. nnx.streaming.streaming_eval_step); () when none are declared.
    metrics: tuple[MetricSpec, ...] = ()


EvalStepFn = Callable[[EvalStepContext], NNEvaluationDataPoint]


def _finite_training_loss_value(train_loss: torch.Tensor) -> float:
    loss_value = float(train_loss.detach())
    # NaN/Inf guard: silent divergence leaves checkpoints full of garbage
    # weights. Raise before backward/step so non-finite gradients cannot
    # mutate model parameters.
    if not np.isfinite(loss_value):
        raise FloatingPointError(
            f"non-finite training loss ({loss_value!r}) — training diverged. "
            "Check learning rate, gradient clipping (NNOptimParams.grad_clip_norm), "
            "or input normalization."
        )
    return loss_value


_ELEMENTWISE_MEAN_LOSS_TYPES = (
    torch.nn.BCELoss,
    torch.nn.BCEWithLogitsLoss,
    torch.nn.GaussianNLLLoss,
    torch.nn.HuberLoss,
    torch.nn.KLDivLoss,
    torch.nn.L1Loss,
    torch.nn.MSELoss,
    torch.nn.PoissonNLLLoss,
    torch.nn.SmoothL1Loss,
    torch.nn.SoftMarginLoss,
)


def _is_native_nll(loss_fn: torch.nn.Module) -> bool:
    """True for a `torch.nn.NLLLoss` whose forward is the stock one.

    A subclass that overrides `forward` keeps its own supplied-input
    contract (it may already expect raw logits), so it is deliberately
    *not* treated as native here — see `_loss_input`.
    """
    return isinstance(loss_fn, torch.nn.NLLLoss) and type(loss_fn).forward is torch.nn.NLLLoss.forward


def _loss_input(loss_fn: torch.nn.Module, logits: torch.Tensor) -> torch.Tensor:
    """Adapt the network's raw output to what `loss_fn` expects (FIX-001).

    Built-in nets emit unrestricted logits, but native `torch.nn.NLLLoss`
    requires *log probabilities*: feeding it raw logits optimizes an
    unnormalized objective (loss can go negative, the gradient lacks the
    competing-class term). For the exact native type this returns
    `log_softmax(logits, dim=1)` — callers pass logits already reshaped
    to `(rows, classes)` by `_fwd_pass`, so dim 1 is always the class
    axis. Every other loss (CE, BCE, MSE, custom modules and NLLLoss
    subclasses with their own forward) receives the raw output unchanged.
    Prediction paths never call this: `predict().logits` stays raw.
    """
    if _is_native_nll(loss_fn):
        return torch.nn.functional.log_softmax(logits, dim=1)
    return logits


def _loss_normalization_weight(
    loss_fn: torch.nn.Module,
    logits: torch.Tensor,
    target: torch.Tensor,
) -> Optional[float]:
    """Return the native mean denominator, or None for additive sums."""
    reduction = getattr(loss_fn, "reduction", None)
    if reduction == "sum":
        return None
    if reduction != "mean":
        return float(target.size(0))

    native_ce = (
        isinstance(loss_fn, torch.nn.CrossEntropyLoss) and type(loss_fn).forward is torch.nn.CrossEntropyLoss.forward
    )
    native_nll = _is_native_nll(loss_fn)
    if native_ce or native_nll:
        classification_loss = cast(Union[torch.nn.CrossEntropyLoss, torch.nn.NLLLoss], loss_fn)
        if native_ce and target.is_floating_point():
            return float(target.numel() // target.size(1))

        # int64 targets: a narrow one wraps ignore_index, and a uint8 one
        # would index the class weights as a boolean mask (FIX-044).
        valid_target = target[_not_ignored(target, classification_loss.ignore_index)].long()
        if classification_loss.weight is None:
            return float(valid_target.numel())
        if valid_target.numel() == 0:
            return 0.0
        return float(classification_loss.weight[valid_target].sum().detach())

    if type(loss_fn) in _ELEMENTWISE_MEAN_LOSS_TYPES:
        return float(math.prod(torch.broadcast_shapes(logits.shape, target.shape)))

    return float(target.size(0))


def _loss_terms(
    loss_fn: torch.nn.Module,
    logits: torch.Tensor,
    target: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, Optional[float]]:
    """Return display loss, additive numerator, and its normalization weight."""
    loss = loss_fn(_loss_input(loss_fn, logits), target)
    normalization_weight = _loss_normalization_weight(loss_fn, logits, target)
    if normalization_weight is None:
        return loss, loss, None
    if normalization_weight == 0:
        # Native mean CE/NLL returns NaN when every target is ignored (or has
        # zero class weight). Preserve that display value for the finite-loss
        # guard, but contribute a differentiable zero to a larger valid cycle.
        return loss, logits.reshape(-1)[:0].sum(), 0.0  # exact zero, even for +-inf logits
    return loss, loss * normalization_weight, normalization_weight


def _record_accumulation_loss(
    train_loss: torch.Tensor,
    normalization_weight: Optional[float],
    accumulation_state: Optional[GradientAccumulationState],
    *,
    should_step: bool,
) -> float:
    """Record a batch denominator and enforce finiteness at the right scope."""
    if accumulation_state is None:
        return _finite_training_loss_value(train_loss)

    if normalization_weight is None:
        accumulation_state.normalization_required = False
        return _finite_training_loss_value(train_loss)

    if normalization_weight != 0:
        loss_value = _finite_training_loss_value(train_loss)
        accumulation_state.loss_numerator += loss_value * normalization_weight
        accumulation_state.normalization_weight += normalization_weight
        return loss_value

    if should_step and accumulation_state.normalization_required and accumulation_state.normalization_weight == 0:
        return _finite_training_loss_value(train_loss)
    if accumulation_state.normalization_weight:
        return accumulation_state.loss_numerator / accumulation_state.normalization_weight
    return 0.0


def _classification_metric_tensors(
    loss_fn: torch.nn.Module,
    target: torch.Tensor,
    prediction: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Remove exact CE/NLL ignore targets before classification metrics."""
    if isinstance(loss_fn, torch.nn.BCEWithLogitsLoss):
        return (target >= 0.5).to(dtype=torch.long), prediction
    if isinstance(loss_fn, torch.nn.CrossEntropyLoss) and target.is_floating_point():
        return target.argmax(dim=1).reshape(-1), prediction.reshape(-1)
    if isinstance(loss_fn, (torch.nn.CrossEntropyLoss, torch.nn.NLLLoss)) and not target.is_floating_point():
        classification_loss = cast(Union[torch.nn.CrossEntropyLoss, torch.nn.NLLLoss], loss_fn)
        valid = _not_ignored(target, classification_loss.ignore_index)
        return target[valid], prediction[valid]
    return target, prediction


class _Scoring(NamedTuple):
    """Who scores a task-free batch as classification, and the remedy that
    works for that caller (#565); ``remedy`` is ``None`` for a step that no
    task declaration makes score regression."""

    scores: str
    remedy: Optional[str]


_DECLARE_TASK = "declare the task, e.g. NNModelParams(task=TaskSpec.regression(...))"
_DEFAULT_STEP_SCORING = _Scoring("the default steps score", f"{_DECLARE_TASK}, or pass train_step_fn / objective")
# distributed= runs the default train and validation steps only: a task is the one remedy there.
_DISTRIBUTED_STEP_SCORING = _Scoring("the default steps score", _DECLARE_TASK)
_DISTRIBUTED_VALIDATION_SCORING = _Scoring("distributed validation without a task scores", _DECLARE_TASK)
_EVALUATE_SCORING = _Scoring("evaluate() without a task scores", _DECLARE_TASK)
_TRAIN_VALIDATION_SCORING = _Scoring("validation without a task scores", f"{_DECLARE_TASK}, or pass eval_step_fn")
_TRAINER_VALIDATION_SCORING = _TRAIN_VALIDATION_SCORING  # Trainer.train takes eval_step_fn too (FEAT-159)
_STREAMING_EVAL_SCORING = _Scoring(
    "streaming_eval_step() without a task scores", f"{_DECLARE_TASK}, or pass your own eval_step_fn"
)
_SUPERVISED_OBJECTIVE_SCORING = _Scoring("supervised_objective() without a task scores", _DECLARE_TASK)
# Distillation scores classification: a categorical or multilabel task cannot make it score regression.
_KD_OBJECTIVE_SCORING = _Scoring("kd_objective scores", None)

# The scoring of the default validation step's evaluate() call (#565), set
# around it by NNModel.train and Trainer.train: an evaluate() override's
# signature cannot carry it.
_VALIDATION_SCORING: contextvars.ContextVar[Optional[_Scoring]] = contextvars.ContextVar(
    "nnx_validation_scoring", default=None
)


def _check_scorable_target(
    loss_fn: torch.nn.Module,
    target: torch.Tensor,
    paradigm: Optional[str] = None,
    *,
    scoring: _Scoring = _DEFAULT_STEP_SCORING,
) -> None:
    """Without a task the default steps score classification (accuracy / F1
    of the predictions), which continuous targets of a regression loss
    cannot be: refuse them with the fix that works for the caller
    (``scoring``). The default training step checks before its backward, so
    a refused batch updates nothing."""
    regression_loss = isinstance(
        loss_fn, (torch.nn.MSELoss, torch.nn.L1Loss, torch.nn.SmoothL1Loss, torch.nn.HuberLoss)
    )
    if regression_loss and target.is_floating_point() and not torch.equal(target, target.round()):
        if paradigm is not None:  # a paradigm step: no task or other step makes it score regression
            scoring = _Scoring(f"the {paradigm} step scores", None)
        if scoring.remedy is None:
            raise ValueError(f"{scoring.scores} classification only and cannot score {type(loss_fn).__name__} targets")
        raise ValueError(
            f"{scoring.scores} classification and cannot score {type(loss_fn).__name__} targets: {scoring.remedy}"
        )


def _default_validation(model: Any, params: Any, scoring: _Scoring) -> NNEvaluationDataPoint:
    """The default validation step: the model's ``evaluate()`` (an override
    included), refusing an unscorable task-free batch with ``scoring``'s
    remedy. ``metrics=`` only when declared: evaluate() overrides written
    before FEAT-003 keep their (loader, extra_metrics) call."""
    token = _VALIDATION_SCORING.set(scoring)
    try:
        if params.metrics:
            return model.evaluate(loader=params.val_loader, extra_metrics=params.extra_metrics, metrics=params.metrics)
        return model.evaluate(loader=params.val_loader, extra_metrics=params.extra_metrics)
    finally:
        _VALIDATION_SCORING.reset(token)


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


def _classification_edp_for_loss(
    *,
    loss_fn: torch.nn.Module,
    target: torch.Tensor,
    prediction: torch.Tensor,
    loss: Optional[float],
    extra_metrics: Optional[Mapping[str, Callable]],
    scoring: _Scoring = _DEFAULT_STEP_SCORING,
) -> NNEvaluationDataPoint:
    """The classification record of one batch; ``loss`` may be ``None``
    (an objective's all-masked microbatch has no loss of its own). A batch
    whose every target is ignored has nothing to score: its ``f1``,
    ``recall``, ``accuracy`` and ``precision`` stay ``None``, never ``0.0``."""
    _check_scorable_target(loss_fn, target, scoring=scoring)
    metric_target, metric_prediction = _classification_metric_tensors(loss_fn, target, prediction)
    if metric_target.numel() == 0:
        return NNEvaluationDataPoint(loss=loss)
    edp = classification_edp(
        Y=metric_target,
        Y_hat=metric_prediction,
        loss=0.0 if loss is None else loss,
        extra_metrics=extra_metrics,
    )
    return edp if loss is not None else replace(edp, loss=None)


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


def _precision_key(params: Any, device: Any) -> tuple[Any, bool, str, Optional[int]]:
    """What a cached resolution depends on: the whole policy, the legacy
    flag and the device (type and index: bf16 support is per CUDA device)."""
    torch_device = torch.device(device)
    return (
        getattr(params, "precision", None),
        bool(getattr(params, "mixed_precision", False)),
        torch_device.type,
        torch_device.index,
    )


def _inference_precision(model: Any) -> ResolvedPrecision:
    """The precision evaluation and prediction run in (FEAT-028): an
    explicit policy's; full precision for the legacy ``mixed_precision``
    flag (a training-only setting) and for stand-ins borrowing these
    methods."""
    resolved = model.resolved_precision if isinstance(model, NNModel) else None
    if resolved is not None and _PRECISION_EVALUATE in resolved.applies_to:
        return resolved
    return _FULL_PRECISION  # needs no record, so TF32 is not read on this hot path


def _check_finite_gradients(module: torch.nn.Module) -> None:
    """Raise before a scaler-free reduced-precision update applies a
    non-finite gradient (FEAT-028) — one host sync for the whole model."""
    if gradients_finite(module.parameters()):
        return
    name = next((n for n, p in module.named_parameters() if p.grad is not None and not gradients_finite([p])), "?")
    raise FloatingPointError(
        f"non-finite gradient for {name!r} in a reduced-precision update; nothing was stepped. Check the learning "
        "rate and loss scale, or train in fp32"
    )


def _scale_gradients(module: torch.nn.Module, factor: float) -> None:
    """Multiply every gradient of ``module`` by ``factor`` in place (one
    multi-tensor multiply per device and dtype; nothing when ``factor`` is
    exactly 1, FEAT-147)."""
    scale_in_place([parameter.grad for parameter in module.parameters() if parameter.grad is not None], factor)


@dataclass(frozen=True, slots=True)
class _StepLossTerms:
    """One batch's forward outputs and loss terms for `default_train_step`."""

    output: torch.Tensor
    target: torch.Tensor
    prediction: Optional[torch.Tensor]
    valid: Optional[torch.Tensor]
    train_loss: torch.Tensor
    backward_loss: torch.Tensor
    normalization_weight: Optional[float]


def _step_loss_terms(
    model: NNModel,
    batch: Any,
    accumulation_state: Optional[GradientAccumulationState],
    accumulate_grad_batches: int,
    precision: Optional[ResolvedPrecision] = None,
) -> _StepLossTerms:
    """Forward one batch and compute its loss terms.

    Legacy models decode by loss (`_fwd_pass`). A model with a task
    (FEAT-002) validates the batch through its adapter first — before any
    backward pass or optimizer update — and scores only the valid targets.
    Under a reduced ``precision`` (FEAT-028) the forward's output is taken
    in full precision before the task, the loss and the records see it
    (bf16 has no NumPy dtype; a task casts its targets to the output's).
    """
    adapter = getattr(model, "task_adapter", None)
    full = precision.output if precision is not None else _unchanged
    if adapter is None:
        _, Y, Y_hat_logits, Y_hat = model._fwd_pass(batch)
        output, target, prediction, valid = full(Y_hat_logits), Y, Y_hat, None
        if accumulation_state is None:
            train_loss = model.loss_fn(_loss_input(model.loss_fn, output), target)
            return _StepLossTerms(
                output, target, prediction, valid, train_loss, train_loss / accumulate_grad_batches, None
            )
        train_loss, backward_loss, weight = _loss_terms(model.loss_fn, output, target)
        return _StepLossTerms(output, target, prediction, valid, train_loss, backward_loss, weight)

    _, Y, logits = model._fwd_outputs(batch)
    output, target, valid = adapter.prepare(full(logits), Y)
    train_loss, backward_loss, weight = adapter.loss_terms(model.loss_fn, output, target, valid)
    if accumulation_state is None and weight != 0:
        backward_loss = train_loss / accumulate_grad_batches
    return _StepLossTerms(output, target, None, valid, train_loss, backward_loss, weight)


# The legacy rule for a step context without a precision (FEAT-028): FP16
# for a scaler on CUDA, full precision otherwise. TF32 is never read here.
_LEGACY_FP16 = ResolvedPrecision(requested="fp16", effective="fp16", device_type="cuda", source="legacy", tf32={})
_FULL_PRECISION = ResolvedPrecision(requested="fp32", effective="fp32", device_type="cpu", tf32={})


def _check_scaler_hook(precision: ResolvedPrecision, scaler: Any, device_type: str) -> None:
    """The policy, not ``_build_grad_scaler``, decides AMP (FEAT-028): an fp16
    run needs the hook's scaler, and a CUDA run that is not fp16 refuses one
    (a scaler there used to switch AMP on; it would now be ignored). Off CUDA
    a scaler never switched anything on, so it is left to the steps (the
    paradigm steps refuse it)."""
    if precision.uses_scaler and scaler is None:
        raise ValueError("fp16 trains through a GradScaler, and _build_grad_scaler returned none")
    if precision.uses_scaler and not getattr(scaler, "is_enabled", lambda: True)():
        # A disabled scaler scales nothing: the float16 backward would underflow.
        raise ValueError("fp16 trains through an enabled GradScaler, and _build_grad_scaler returned a disabled one")
    if scaler is not None and not precision.uses_scaler and device_type == "cuda":
        raise ValueError(
            f"_build_grad_scaler returned a GradScaler, but this run resolves to {precision.effective}: AMP is "
            "decided by NNModelParams.precision (PrecisionPolicy('fp16')), which builds the scaler itself"
        )


def _check_step_precision(train_step_fn: Optional[Callable[..., Any]], precision: ResolvedPrecision) -> None:
    """Refuse a step function marked full-precision-only (the built-in
    imperative paradigm steps) under a reduced precision (FEAT-028) —
    ``NNModel.train``'s rule, shared with plan validation."""
    if precision.reduced and getattr(train_step_fn, _FULL_PRECISION_ONLY, False):
        name = getattr(train_step_fn, "__qualname__", type(train_step_fn).__name__)
        raise PrecisionUnsupportedError(
            f"{name} runs in full precision only (an imperative paradigm step built on finalize_step does not "
            f"apply the {precision.effective} policy); train it in fp32, or express the loss as an objective"
        )


def _unchanged(tensor: torch.Tensor) -> torch.Tensor:
    return tensor


def _record_step_loss(
    terms: _StepLossTerms,
    accumulation_state: Optional[GradientAccumulationState],
    *,
    should_step: bool,
) -> Optional[float]:
    """The batch's display loss, with the finite-loss guard. An all-masked
    task batch (weight 0) has no loss of its own."""
    if terms.valid is not None and terms.normalization_weight == 0:
        return None
    return _record_accumulation_loss(
        terms.train_loss,
        terms.normalization_weight,
        accumulation_state,
        should_step=should_step,
    )


def _agreed_step_checks(
    ddp: Any,
    terms: _StepLossTerms,
    accumulation_state: Optional[GradientAccumulationState],
    *,
    should_step: bool,
    loss_fn: Optional[torch.nn.Module] = None,
) -> Optional[float]:
    """``_record_step_loss`` and, for a task-free model (``loss_fn``),
    ``_check_scorable_target`` decided on every rank together in one gather
    (FEAT-030, #576), before any gradient collective could leave the others
    waiting. A non-finite loss on any rank raises ``FloatingPointError`` on
    all of them; otherwise an unscorable batch on any rank raises
    ``ValueError`` on all of them. A rank that failed raises its own error."""
    error: Optional[FloatingPointError] = None
    refusal: Optional[ValueError] = None
    value: Optional[float] = None
    try:
        if terms.valid is None and terms.normalization_weight == 0:
            # This rank holds no valid target in the batch (all ignored): its
            # NaN display loss is not a divergence — whether the *global*
            # window has any is decided at the update (_global_window_check).
            value = None
        else:
            value = _record_step_loss(terms, accumulation_state, should_step=should_step)
    except FloatingPointError as caught:
        error = caught
    if loss_fn is not None and error is None:
        # Checked once this rank's loss passed: a non-finite loss on any
        # rank is raised first, as when a second gather followed the first.
        try:
            _check_scorable_target(loss_fn, terms.target, scoring=_DISTRIBUTED_STEP_SCORING)
        except ValueError as caught:
            refusal = caught
    verdicts = ddp.gather((error is not None, refusal is not None))
    failed = [rank for rank, (bad, _) in enumerate(verdicts) if bad]
    if error is not None:
        raise error
    if failed:
        raise FloatingPointError(f"non-finite training loss on rank(s) {failed}: every rank stops before the update")
    refused = [rank for rank, (_, bad) in enumerate(verdicts) if bad]
    if refusal is not None:
        raise refusal
    if refused:
        raise ValueError(f"rank(s) {refused} cannot score their batch's targets: every rank stops before the update")
    return value


def _global_window_check(
    terms: _StepLossTerms, accumulation_state: Optional[GradientAccumulationState], global_weight: Optional[float]
) -> None:
    """A legacy (task-free) model whose whole *global* window holds no valid
    target has a NaN loss, which one process training on the union batch
    refuses: refuse it on every rank alike (FEAT-030)."""
    if (
        terms.valid is None
        and accumulation_state is not None
        and accumulation_state.normalization_required
        and global_weight == 0
    ):
        raise FloatingPointError(
            "non-finite training loss (nan): no rank's batch in this optimizer window has a valid target"
        )


def _cpu(value: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    return None if value is None else value.detach().cpu()


def _global_records(
    ddp: Any, terms: _StepLossTerms, accumulation_state: Optional[GradientAccumulationState]
) -> tuple[_StepLossTerms, Optional[float], tuple[float, int]]:
    """The global batch's record terms and display loss (FEAT-030): every
    rank's outputs, targets, predictions and validity concatenated in rank
    order, with the loss recomputed from every rank's numerator and
    denominator — identical on every rank, so the records, summaries and
    monitors agree. A global batch without a valid target shows what one
    process would: the window's running mean so far (or 0.0), or no loss
    for a task model.

    The same gather carries each rank's window so far, so it also returns
    the global window: ``W``, the ranks' loss denominators summed in rank
    order, and how many ranks' loss is additive (#503). Every rank sums the
    same values in the same order, so ``W`` is identical on every rank
    (#576)."""
    parts = ddp.gather(
        (
            _cpu(terms.output),
            _cpu(terms.target),
            _cpu(terms.prediction),
            _cpu(terms.valid),
            _rank_scalars(terms, accumulation_state),
        )
    )
    display, total, window = _global_loss([part[4] for part in parts], terms)

    def joined(index: int) -> Optional[torch.Tensor]:
        tensors = [part[index] for part in parts]
        return None if tensors[0] is None else torch.cat(tensors)

    output, target = joined(0), joined(1)
    assert output is not None and target is not None
    loss_tensor = torch.tensor(float("nan") if display is None else display, dtype=torch.float64)
    record_terms = _StepLossTerms(output, target, joined(2), joined(3), loss_tensor, loss_tensor, total)
    return record_terms, display, window


def _rank_scalars(
    terms: _StepLossTerms, accumulation_state: Optional[GradientAccumulationState]
) -> tuple[float, Optional[float], tuple[float, float, bool]]:
    """This rank's scalars in a records gather (FEAT-030, #503, #576): its
    display loss, its loss normalization weight, and its window so far — the
    loss numerator, the normalization weight and whether the loss is additive."""
    loss = float(terms.train_loss.detach())
    window = (
        (
            accumulation_state.loss_numerator,
            accumulation_state.normalization_weight,
            not accumulation_state.normalization_required,
        )
        if accumulation_state is not None
        else (0.0, 0.0, False)
    )
    return loss, terms.normalization_weight, window


def _global_loss(
    parts: Sequence[tuple[Any, ...]], terms: _StepLossTerms
) -> tuple[Optional[float], Optional[float], tuple[float, int]]:
    """The global display loss, total loss weight and window ``(W, additive
    ranks)`` from every rank's ``(loss, normalization_weight, window)``
    triple — the scalar half of the records gather (#503, #576)."""
    weights = [part[1] for part in parts]
    window_weight = float(sum(float(part[2][1]) for part in parts))
    additive_ranks = sum(1 for part in parts if part[2][2])
    display: Optional[float]
    if any(weight is None for weight in weights):  # an additive (sum) loss
        # A rank whose task batch is all-masked (weight 0, a NaN loss) adds
        # nothing to the global batch's sum (#503).
        total: Optional[float] = None
        display = float(sum(part[0] for part in parts if part[1] is None))
    else:
        total = float(sum(weight or 0.0 for weight in weights))
        if total:
            display = sum(part[0] * part[1] for part in parts if part[1]) / total
        elif terms.valid is not None:
            display = None  # an all-masked task batch has no loss of its own
        else:
            display = sum(part[2][0] for part in parts) / window_weight if window_weight else 0.0
    return display, total, (window_weight, additive_ranks)


def _counted_records(model: Any, adapter: Any, ctx: TrainStepContext) -> bool:
    """Whether the default step's global record can come from gathered
    confusion counts instead of gathered outputs (FEAT-206): a categorical
    task driven by NNx's ``_CategoricalAdapter``, or a task-free
    CrossEntropyLoss / NLLLoss model, with no extra_metrics and no training
    metric that reads outputs. Every rank decides alike: the inputs are the
    same on every rank."""
    if ctx.extra_metrics or (ctx.epoch_summary is not None and ctx.epoch_summary.observes_outputs):
        return False
    if adapter is not None:
        return isinstance(adapter, _CategoricalAdapter)
    return isinstance(model.loss_fn, (torch.nn.CrossEntropyLoss, torch.nn.NLLLoss))


def _rank_counts(model: Any, adapter: Any, terms: _StepLossTerms) -> ConfusionCounts:
    """This rank's confusion counts of one default-step batch (FEAT-206)."""
    counts = ConfusionCounts()
    if adapter is not None:
        assert terms.valid is not None
        valid = terms.valid
        if bool(valid.any()):
            counts.update(
                terms.target[valid].detach().cpu().numpy(), terms.output[valid].argmax(dim=1).detach().cpu().numpy()
            )
        return counts
    assert terms.prediction is not None
    target, prediction = _classification_metric_tensors(model.loss_fn, terms.target, terms.prediction)
    counts.update(target.detach().cpu().numpy(), prediction.detach().cpu().numpy())
    return counts


def _global_counts(
    ddp: Any, model: Any, adapter: Any, terms: _StepLossTerms, accumulation_state: Optional[GradientAccumulationState]
) -> tuple[ConfusionCounts, Optional[float], Optional[float], tuple[float, int]]:
    """The records gather with each rank's confusion counts in place of its
    outputs (FEAT-206): the merged counts (rank order), the display loss,
    the total loss weight and the global window — every value identical on
    every rank."""
    parts = ddp.gather((_rank_counts(model, adapter, terms), _rank_scalars(terms, accumulation_state)))
    merged = ConfusionCounts()
    for counts, _ in parts:
        merged.merge(counts)
    display, total, window = _global_loss([scalars for _, scalars in parts], terms)
    return merged, display, total, window


def _counted_record(
    counts: ConfusionCounts, adapter: Any, loss: Optional[float], loss_weight: Optional[float]
) -> NNEvaluationDataPoint:
    """The global batch's record from merged confusion counts (FEAT-206),
    equal to the record built from the gathered outputs."""
    if adapter is not None:
        accumulator = adapter.accumulator(bounded=True)
        accumulator._counts, accumulator.count = counts, counts.count
        return accumulator.result(loss=loss if loss_weight != 0 else None)
    if not counts.count:
        return NNEvaluationDataPoint(loss=loss)
    accuracy, precision, recall, f1 = record_scores(counts)
    edp = NNEvaluationDataPoint(accuracy=accuracy, f1=f1, recall=recall, precision=precision, extra={})
    return edp.with_loss(value=cast(float, loss)).with_error(value=float(1 - accuracy))


def _window_is_masked(
    terms: _StepLossTerms,
    accumulation_state: Optional[GradientAccumulationState],
    *,
    window_is_this_batch: bool,
) -> bool:
    """True when a task model's whole optimizer window had no valid target.

    Without accumulation state (direct legacy callers) only a one-batch
    window can be judged; a longer window may hold valid gradients from
    earlier batches, so it is never discarded."""
    if terms.valid is None:
        return False
    if accumulation_state is None:
        return window_is_this_batch and terms.normalization_weight == 0
    return accumulation_state.normalization_required and accumulation_state.normalization_weight == 0


def _reset_accumulation(accumulation_state: Optional[GradientAccumulationState]) -> None:
    if accumulation_state is not None:
        accumulation_state.normalization_weight = 0.0
        accumulation_state.loss_numerator = 0.0
        accumulation_state.normalization_required = True


def _single_input_batch(model: Any, batch: Any, *, who: str) -> tuple[torch.Tensor, torch.Tensor]:
    """The old home of :func:`nnx._step_helpers.supervised_input`, kept importable."""
    from .._step_helpers import supervised_input  # _step_helpers imports nn_model at module level

    return supervised_input(model, batch, who=who)


_GRAPH_NETS = frozenset({Nets.GRAPH_ATT, Nets.GRAPH_CONV, Nets.GRAPH_SAGE})
# The effective precisions a train(compile=...) fit accepts (FEAT-152). scripts/docs/check_code_facts.py reads
# this, so the pages and docstrings that state compile='s scope cannot drift from it (FIX-236).
_COMPILE_PRECISIONS = ("fp32", "bf16")


def _compile_session(
    model: Any,
    spec: Optional[CompileSpec],
    train_step_fn: Any,
    callbacks: Optional[list[Any]],
    precision: ResolvedPrecision,
) -> Optional[_CompileSession]:
    """A fit's compile session (FEAT-029), or ``None`` — the scope is
    checked here, before any run is reserved: built-in non-graph nets, the default step or an objective, FP32 or BF16, and no topology-changing callback."""
    if spec is None:
        return None
    if not isinstance(spec, CompileSpec):
        raise TypeError(f"compile must be an nnx.compilation.CompileSpec or None, got {type(spec).__name__}")
    if train_step_fn not in (None, default_train_step):
        raise ValueError(
            "compile= covers the built-in train step and objectives only; drop train_step_fn, or compile inside your own step"
        )
    net = model.params.net
    if not isinstance(net, Nets) or net in _GRAPH_NETS:
        raise ValueError(f"compile= covers the built-in non-graph nets only, got {net!r}")
    if precision.effective not in _COMPILE_PRECISIONS:
        raise ValueError(
            f"compile= covers fp32 and bf16 forwards only; this run trains in {precision.effective}: train in "
            "bf16 or fp32, or without compile="
        )
    from .callbacks import _changes_topology

    changing = [type(cb).__name__ for cb in callbacks or () if _changes_topology(cb)]
    if changing:
        raise ValueError(
            f"callbacks {changing} change model.net's topology mid-run (e.g. QAT), which a compiled forward would "
            "not see; train without compile=, or without them"
        )
    return _CompileSession(model.net, spec)


def _warn_uncompiled(session: _CompileSession) -> None:
    """Warn when a compiled fit's first epoch ran no forward through the
    compile session (FEAT-152): an objective that calls ``model.net``
    directly trains eager while the run records ``compile=``."""
    if session.record.effective != "pending":
        return
    _warn_at_user_frame(
        "compile= compiled no forward in the first epoch: the objective calls model.net directly, so the run "
        "trains eager; call ctx.forward(...) in the objective instead"
    )


def _record_of(session: Optional[_CompileSession]) -> Any:
    return None if session is None else session.record


def _state_of(session: Optional[_CompileSession]) -> Optional[dict[str, Any]]:
    return None if session is None else session.record.record()


def _collectively(what: str) -> Any:
    """``nnx.distributed.collectively`` (FEAT-030). Rule: never nest one in
    another, and keep any collective inside such a block reached by every
    rank alike — a rank failing before it would skip that gather and leave
    the ranks one collective apart."""
    from ..distributed import collectively

    return collectively(what)


def _writer_owned_callbacks(callbacks: Optional[list[Any]]) -> Optional[list[Any]]:
    """Without DDP, ``nnx.distributed.writer_only`` callbacks are simply built."""
    if not callbacks:
        return callbacks
    from .callbacks import _WriterOwned

    return [callback.build() if isinstance(callback, _WriterOwned) else callback for callback in callbacks]


def _distributed_scope(
    model: Any,
    params: Any,
    callbacks: Optional[list[Any]],
    *,
    train_step_fn: Any,
    eval_step_fn: Any,
    objective: Any,
    precision: ResolvedPrecision,
    history: Any,
    compile: Any,
    writer: bool,
) -> list[Any]:
    """What DDP covers (FEAT-030), checked on each rank: the callbacks this
    rank runs, or a ValueError."""
    from ..distributed import ShardedLoader, classify_callbacks
    from .callbacks import _changes_topology

    if objective is not None or train_step_fn not in (None, default_train_step) or eval_step_fn is not None:
        raise ValueError(
            "distributed= covers the default train and validation steps only (no custom steps or objective)"
        )
    if compile is not None:
        raise ValueError("distributed= and compile= cannot be combined")
    if history is not None:
        raise ValueError("distributed= keeps the eager history; a HistoryJournal is not supported")
    if precision.effective != "fp32":
        raise ValueError(
            f"distributed= trains in full precision (fp32) only; this run resolves to {precision.effective}"
        )
    batch_norms = [
        type(m).__name__ for m in model.net.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)
    ]
    if batch_norms:
        raise ValueError(
            f"distributed= does not cover batch normalization ({sorted(set(batch_norms))}): its running statistics "
            "would differ per rank, so no update would equal the union batch's"
        )
    if model.device.type == "cuda":
        local = int(os.environ.get("LOCAL_RANK", "0"))
        index = model.device.index if model.device.index is not None else torch.cuda.current_device()
        if index != local:
            backend = torch.distributed.get_backend()
            # #540: init_process_group() selects cuda:LOCAL_RANK under nccl only.
            advice = (
                "build the model after nnx.distributed.init_process_group(), which selects cuda:LOCAL_RANK under nccl"
                if backend == "nccl"
                else f"init_process_group() selects no device under {backend}: call torch.cuda.set_device({local}) "
                "(this rank's LOCAL_RANK) before building the model"
            )
            raise ValueError(f"this rank (LOCAL_RANK={local}) holds its model on cuda:{index}: {advice}")
    if isinstance(model.params.net, Nets) and model.params.net in _GRAPH_NETS:
        raise ValueError("distributed= does not cover graph nets (graph neighbour sampling is out of scope)")
    train_loader = params.train_loader
    if not isinstance(train_loader, ShardedLoader) or train_loader.partition.kind != "train":
        raise ValueError(
            "distributed= needs params.train_loader = nnx.distributed.train_loader(dataset, batch_size, ...) — "
            "a partition that declares its padding/drop policy and epoch seeding"
        )
    if params.val_loader is not None and (
        not isinstance(params.val_loader, ShardedLoader) or params.val_loader.partition.kind != "validation"
    ):
        raise ValueError(
            "distributed= needs params.val_loader = nnx.distributed.validation_loader(dataset, batch_size) — an "
            "unpadded shard that scores every row exactly once"
        )
    changing = [type(cb).__name__ for cb in callbacks or () if _changes_topology(cb)]
    if changing:
        raise ValueError(f"callbacks {changing} change model.net's topology, which distributed= does not cover")
    return classify_callbacks(model._normalize_callbacks(callbacks), writer=writer)


def _distributed_session(
    model: Any,
    spec: Any,
    *,
    params: Any,
    callbacks: Optional[list[Any]],
    train_step_fn: Any,
    eval_step_fn: Any,
    objective: Any,
    precision: ResolvedPrecision,
    history: Any,
    compile: Any,
) -> tuple[Optional[Any], Optional[list[Any]]]:
    """``(session, this rank's callbacks)`` for ``distributed=`` (FEAT-030),
    decided collectively: every rank checks the scope and the partitions
    agree, then every rank builds the DDP wrapper (itself a collective)."""
    if spec is None:
        return None, callbacks  # writer_only(...) wrappers were built at the top of train()
    from ..distributed import DDP, _DDPSession, _world, agree

    if not isinstance(spec, DDP):
        raise TypeError(f"distributed must be an nnx.distributed.DDP or None, got {type(spec).__name__}")
    rank, world_size = _world()
    error: Optional[BaseException] = None
    kept: list[Any] = []
    descriptors: Any = None
    try:
        if spec.writer_rank >= world_size:
            raise ValueError(f"writer_rank {spec.writer_rank} is outside a world of {world_size}")
        kept = _distributed_scope(
            model,
            params,
            callbacks,
            train_step_fn=train_step_fn,
            eval_step_fn=eval_step_fn,
            objective=objective,
            precision=precision,
            history=history,
            compile=compile,
            writer=rank == spec.writer_rank,
        )
        partition = params.train_loader.partition
        if (partition.rank, partition.world_size) != (rank, world_size):
            raise ValueError(
                f"the train partition was built for rank {partition.rank} of {partition.world_size}, "
                f"this process is rank {rank} of {world_size}"
            )
        descriptors = (
            params.train_loader.descriptor(),
            None if params.val_loader is None else params.val_loader.descriptor(),
        )
    except Exception as caught:
        error = caught
    agree(error, "the distributed preflight")
    from ..distributed import _send

    if len({repr(item) for item in _send(descriptors)}) != 1:
        raise ValueError("the ranks' train / validation partitions differ (dataset size, policy, seed or batch size)")
    error = None
    session = None
    try:
        session = _DDPSession(model.net, spec, model.device)
    except Exception as caught:
        error = caught
    try:
        agree(error, "building the DDP wrapper")
    except BaseException:
        if session is not None:
            session.release()  # a peer's build failed: this rank's wrapper goes too (#539)
        raise
    return session, kept


@contextlib.contextmanager
def _distributing(model: Any, session: Optional[Any]) -> Iterator[None]:
    """Route the train step through ``session``'s DDP wrapper for one fit."""
    previous = model._ddp_session
    model._ddp_session = session
    try:
        yield
    finally:
        model._ddp_session = previous


class _Replay:
    """A stand-in model for evaluating gathered outputs (FEAT-030): its
    forward returns the precomputed ``(X, Y, logits)`` a rank produced;
    everything else is the real model's."""

    def __init__(self, model: Any) -> None:
        self._model = model
        self.net = torch.nn.Module()  # no parameters, no modes to restore
        # A CPU copy: _evaluate moves the loss to the stand-in's device in
        # place, which must never move the real model's loss (buffers included).
        self.loss_fn = copy.deepcopy(model.loss_fn).to("cpu")
        self.device = torch.device("cpu")

    def __getattr__(self, name: str) -> Any:
        return getattr(self._model, name)

    def _fwd_outputs(self, batch: Any) -> Any:
        return batch

    def _fwd_pass(self, batch: Any) -> Any:
        X, Y, logits = batch
        class_axis = -1 if self._model.params.net is Nets.TRANSFORMER else 1
        Y_hat = (
            (logits >= 0).to(dtype=torch.long)
            if isinstance(self.loss_fn, torch.nn.BCEWithLogitsLoss)
            else logits.argmax(dim=class_axis)
        )
        return X, Y, logits, Y_hat


def _distributed_validation(model: Any, ddp: Any, params: Any) -> NNEvaluationDataPoint:
    """Validation under DDP (FEAT-030): each rank scores its unpadded shard
    with the canonical module — no collective inside the loop, so a rank
    with no rows simply has nothing to score — then one gather gives every
    rank the same global record. Every row id is scored exactly once."""
    loader = params.val_loader
    precision = _inference_precision(model)
    training_modes = _capture_training_modes(model.net)
    model.net.eval()
    produced: list[tuple[Any, Any, Any]] = []
    try:
        with torch.no_grad():
            for batch in loader:
                with precision.autocast():
                    X, Y, logits = model._fwd_outputs(batch)
                produced.append(((), Y.detach().cpu(), precision.output(logits).detach().cpu()))
    finally:
        _restore_training_modes(training_modes)
    gathered = ddp.gather((produced, loader.ids()))
    ids = [row for _, rows in gathered for row in rows]
    if len(ids) != len(set(ids)) or sorted(ids) != list(range(loader.partition.n)):
        raise RuntimeError("distributed validation did not score every row exactly once")  # pragma: no cover
    batches = [batch for part, _ in gathered for batch in part]
    replay = _Replay(model)
    return _evaluate(
        replay,
        batches,
        params.extra_metrics,
        tuple(params.metrics or ()),
        bounded=False,
        who="validation",
        scoring=_DISTRIBUTED_VALIDATION_SCORING,
    )


def _distributed_state(ddp: Any, train_loader: Any, val_loader: Any, rank_rng: list[Any]) -> dict[str, Any]:
    return {
        "world_size": ddp.world_size,
        "writer_rank": ddp.spec.writer_rank,
        "train": train_loader.descriptor(),
        "validation": None if val_loader is None else val_loader.descriptor(),
        "rng_by_rank": rank_rng,
    }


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


@contextlib.contextmanager
def _compiling(model: Any, session: Optional[_CompileSession]) -> Iterator[None]:
    """Route the model's forward through ``session`` for one fit; the
    wrapper is dropped whatever the outcome (later calls are eager)."""
    previous = model._compile_session
    model._compile_session = session
    try:
        yield
    finally:
        # A nested train() (say, from a callback) restores the outer fit's session.
        model._compile_session = previous


def _check_provenance(provenance: Any) -> None:
    """Reject anything but an ExperimentManifest before a run is reserved."""
    if provenance is not None and not isinstance(provenance, ExperimentManifest):
        raise TypeError(f"provenance must be an nnx.provenance.ExperimentManifest, got {type(provenance).__name__}")


def _with_attempt(
    run: Any,
    provenance: Optional[ExperimentManifest],
    params: Any,
    fit: Callable[[], Any],
    execution: Optional[Callable[[], Optional[dict[str, Any]]]] = None,
    *,
    starting: Callable[[], contextlib.AbstractContextManager[Any]] = contextlib.nullcontext,
) -> Any:
    """Run ``fit`` as one recorded attempt (FEAT-019) when a manifest is
    given — shared by ``NNModel.train`` and ``Trainer.train``. The attempt's
    final status (``completed``, ``failed``, or ``cancelled`` on
    ``KeyboardInterrupt``) and last committed checkpoint are recorded; a
    failure to record a failed attempt never masks the training error.
    ``execution`` returns the fit's compile record (FEAT-029) when it ends,
    whatever its outcome. The record's parent is the checkpoint the resume
    reads (#537), which the source may have published again since the
    record started. The attempt starts inside ``starting()``, entered with
    or without a manifest: under DDP an agreed block (#540), so a writer
    that cannot write ``provenance.json`` stops every rank."""
    recorder = None
    with starting():
        if provenance is not None:
            from ..provenance import _AttemptRecorder

            recorder = _AttemptRecorder(
                run,
                provenance,
                parent_run_id=getattr(params, "resume_from_run_id", None),
                parent_checkpoint=getattr(params, "resume_from_checkpoint", None),
                execution=execution,
            )
            recorder.start()
    if recorder is None:
        token = _RESUME_SOURCE_LISTENER.set(None)  # an enclosing fit's attempt is not this one's
        try:
            return fit()
        finally:
            _RESUME_SOURCE_LISTENER.reset(token)
    token = _RESUME_SOURCE_LISTENER.set(recorder.resumed_from)
    try:
        result = fit()
    except BaseException as error:
        recorder.fail(error)
        raise
    finally:
        _RESUME_SOURCE_LISTENER.reset(token)
    try:
        recorder.complete()
    except Exception as record_error:  # the fit succeeded and is saved; do not lose it
        # an error filter (-W error) must not lose the saved run either
        _warn_while_failing(
            f"run {run.id} trained and saved, but its attempt could not be recorded as completed "
            f"({record_error}); attempt.json still reads 'running'",
        )
    return result.with_provenance(recorder.record)


def _tensor_keys(state: Mapping[str, Any]) -> set[str]:
    return {key for key, value in state.items() if isinstance(value, torch.Tensor)}


def _unread_state_keys(net: torch.nn.Module, example_input: tuple[torch.Tensor, ...]) -> list[str]:
    """The keys of ``net``'s state whose tensors one forward pass on
    ``example_input`` never reads, so an exported graph of that forward does
    not carry them. Every tensor a torch function or tensor method receives
    during the pass counts as read (``state_dict(keep_vars=True)`` gives the
    module's own parameter and buffer objects, matched by identity), so a
    tensor an exporter folds into new initializers (an eval-mode BatchNorm
    into its convolution) or renames is never reported, and the check is the
    same for every exporter. ``num_batches_tracked`` is left out: an
    eval-mode forward never reads it. The caller puts ``net`` in eval mode;
    the pass runs without gradients. A TorchScript module (the output of
    ``torch.jit.script`` or ``torch.jit.trace``: ``TracedModule`` subclasses
    ``ScriptModule``) runs its forward in the TorchScript interpreter, where
    no Python function mode sees a read, so the tensors it holds count as
    read: a scripted or traced net reports nothing, and an eager net around
    a scripted submodule still reports its own unread state."""
    from torch.overrides import TorchFunctionMode

    seen: set[int] = set()

    def visit(value: Any) -> None:
        if isinstance(value, torch.Tensor):
            seen.add(id(value))
        elif isinstance(value, (list, tuple)):
            for item in value:
                visit(item)
        elif isinstance(value, Mapping):
            for item in value.values():
                visit(item)

    class _Reads(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            visit(args)
            visit(kwargs)
            return func(*args, **kwargs)

    state = net.state_dict(keep_vars=True)
    for module in net.modules():
        if isinstance(module, torch.jit.ScriptModule):
            visit(module.state_dict(keep_vars=True))
    with torch.no_grad(), _Reads():
        net(*example_input)
    return [
        key
        for key, tensor in state.items()
        if torch.is_tensor(tensor) and id(tensor) not in seen and not key.endswith("num_batches_tracked")
    ]


# The metadata entry to_pt2 writes into a .pt2 package (FIX-177): a JSON list with one {"dtype", "shape"} per input,
# where a null size is the dynamic batch, one size shared by every input (FIX-214). NNModel.load_pt2 checks each
# call against it.
_PT2_INPUTS_KEY = "nnx.inputs"


def _pt2_input_record(example: tuple[torch.Tensor, ...], dynamic_batch: bool) -> str:
    """The ``_PT2_INPUTS_KEY`` value for ``example``: each input's dtype
    (``"float32"``) and shape, dimension 0 as ``null`` when ``dynamic_batch``."""
    return json.dumps(
        [
            {
                "dtype": str(tensor.dtype).removeprefix("torch."),
                "shape": [None if dynamic_batch and dim == 0 else size for dim, size in enumerate(tensor.shape)],
            }
            for tensor in example
        ]
    )


def _copies_async(value: Any, device: torch.device) -> bool:
    """Whether ``value``'s copy to ``device`` may run without blocking the
    host: a pinned CPU tensor going to an accelerator (FEAT-148). The copy
    is queued on the current stream, before the kernels that read it."""
    return device.type != "cpu" and isinstance(value, torch.Tensor) and value.device.type == "cpu" and value.is_pinned()


def _to_device(value: Any, device: torch.device) -> Any:
    """Move a tensor (or anything with ``.to``, e.g. a graph batch) to the
    device; other values pass through. A pinned CPU tensor is copied with
    ``non_blocking=True`` (FEAT-148)."""
    to = getattr(value, "to", None)
    if not callable(to):
        return value
    return to(device, non_blocking=True) if _copies_async(value, device) else to(device)


def _set_loader_epoch(loader: Any, epoch: int) -> None:
    """Tell a training loader which epoch it is about to serve, when it
    defines ``set_epoch(epoch)`` (PyTorch's ``DistributedSampler``
    convention): a loader that draws per-epoch randomness from the epoch
    index — ``nnx.link_tasks`` training negatives — then draws the same
    batches in an uninterrupted run and in one resumed at that epoch."""
    set_epoch = getattr(loader, "set_epoch", None)
    if callable(set_epoch):
        set_epoch(epoch)


def _enumerate_with_last(iterable: Iterable[Any]) -> Iterator[tuple[int, Any, bool]]:
    iterator = iter(iterable)
    try:
        current = next(iterator)
    except StopIteration:
        return
    index = 0
    while True:
        try:
            following = next(iterator)
        except StopIteration:
            yield index, current, True
            return
        yield index, current, False
        current = following
        index += 1


def _observe_epoch_summary(
    summary: _TrainEpochSummary, model: NNModel, terms: _StepLossTerms, adapter: Optional[TaskAdapter]
) -> None:
    """Report one default-step batch to the whole-epoch summary (FEAT-003):
    its outputs for the declared metrics, its loss denominator and the
    number of targets its error scores."""
    if adapter is not None:
        summary.observe(terms.target, terms.output, terms.valid, terms.normalization_weight)
        return
    assert terms.prediction is not None
    scored, _ = _classification_metric_tensors(model.loss_fn, terms.target, terms.prediction)
    summary.observe(terms.target, terms.output, None, terms.normalization_weight, float(scored.numel()))


def _training_bar(n_iter: Optional[int], *, verbose: bool = True) -> tqdm:
    """The progress bar both training loops show: ``n_iter`` steps, blue,
    titled "Training", hidden when ``NNX_TQDM_DISABLE`` is ``1``, ``true`` or
    ``yes`` (any case), as in tests, CI and non-TTY runs, or when the run's
    params set ``verbose=False`` (FEAT-150). Use it as a context manager."""
    disabled = not verbose or os.environ.get("NNX_TQDM_DISABLE", "").lower() in {"1", "true", "yes"}
    return tqdm(colour="blue", total=n_iter, desc="Training", disable=disabled)


def _require_epoch_batches(records: Any, idx_epoch: int) -> None:
    """Refuse an epoch whose train loader yielded no batch (both loops): the
    first epoch would crash on ``records.last``, a later one would attach its
    validation record to the previous epoch's last record. The caller then
    settles the learning rates (#541) before validating."""
    if records.epoch_is_empty():
        raise ValueError(
            f"train_loader yielded no batches in epoch {idx_epoch} — check batch_size vs "
            "dataset size with drop_last=True, or whether the loader is a one-shot iterable."
        )


def _close_epoch_records(
    records: Any,
    val_edp: Optional[NNEvaluationDataPoint],
    train_edp: Any,
    epoch_summary: Optional[_TrainEpochSummary],
    tracker: Optional[MonitorTracker],
    monitor: Optional[MonitorSpec],
    idx_epoch: int,
) -> Optional[MonitorRecord]:
    """Close an epoch's records after validation (both loops): attach
    ``val_edp`` to the epoch's last iteration record and, when the loop keeps
    an epoch summary, that summary and the monitored value ``tracker``
    observed (from the summary, else ``train_edp`` — the last batch's record —
    and ``val_edp``). Returns the monitor record, or ``None`` when nothing was
    monitored."""
    records.replace_last(records.last.with_val_edp(val_edp))
    record: Optional[MonitorRecord] = None
    if epoch_summary is not None:
        train_summary = epoch_summary.result()
        if tracker is not None:
            assert monitor is not None
            value = monitor.value(train=train_summary or train_edp, val=val_edp)
            record = tracker.observe(value, epoch=idx_epoch)
        records.replace_last(records.last.with_epoch_summary(train_summary, record))
    return record


def _batch_sample_count(net: Any, batch: Any) -> int:
    """Samples in a batch, for weighting custom-step records in the epoch
    summary: graph seed rows, else the leading size of the first tensor."""
    seed_count = getattr(net, "seed_count", None)
    if callable(seed_count):
        n_seed = seed_count(batch)
        if n_seed is not None:
            return int(cast(int, n_seed))
    sample_ids = getattr(net, "sample_ids", None)
    if callable(sample_ids):  # rows with their own identity (graph ids, FEAT-026): one sample per row
        return int(torch.as_tensor(sample_ids(batch)).numel())
    first = batch
    while (isinstance(first, (tuple, list)) and first) or (isinstance(first, Mapping) and first):
        # Mapping batches (keyword-input modules, FEAT-006): the first value.
        first = first[0] if isinstance(first, (tuple, list)) else next(iter(first.values()))
    if isinstance(first, torch.Tensor) and first.ndim:
        return int(first.shape[0])
    return 1


def _metric_context(model: Any) -> tuple[Optional[str], Optional[int], float, Optional[int]]:
    """How this model's outputs become metric inputs (FEAT-003): the output
    domain, the ignored class index, the multilabel decision threshold (in
    logit space, as the task decodes) and the class count."""
    return _metric_context_of(model.loss_fn, getattr(model, "task_adapter", None), getattr(model, "net_params", None))


def _metric_context_of(
    loss_fn: Any, adapter: Optional[TaskAdapter], net_params: Any
) -> tuple[Optional[str], Optional[int], float, Optional[int]]:
    """:func:`_metric_context` from the model's parts — the loss, the task
    adapter and the network parameters — so a plan can check metric inputs
    with no model built."""
    spec = adapter.spec if adapter is not None else None
    domain = _metric_domain(loss_fn, spec)
    threshold = float(getattr(adapter, "_logit_threshold", 0.0))
    n_classes = getattr(spec, "num_outputs", None) if spec is not None else None
    if n_classes is None:
        n_classes = getattr(net_params, "output_dim", None)
    return domain, _ignore_index(loss_fn), threshold, n_classes


def _named_metric_set(
    model: Any, metrics: tuple[MetricSpec, ...], *, where: str, bounded: bool = False
) -> Optional[_MetricSet]:
    """Accumulators for declared metrics (``None`` when there are none),
    after checking that the model can provide every metric's input.
    ``bounded=True`` builds mergeable, bounded accumulators (FEAT-020) and
    rejects a metric that needs every stored score."""
    if not metrics:
        return None
    domain, ignore_index, threshold, n_classes = _metric_context(model)
    _check_metric_inputs(metrics, domain, where=where, n_classes=n_classes)
    if not bounded:
        return _MetricSet(metrics, domain, ignore_index, threshold)
    from ..streaming import _bounded_accumulator

    return _MetricSet(metrics, domain, ignore_index, threshold, accumulator=_bounded_accumulator)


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


def _monitoring_preflight(
    model: Any,
    *,
    metrics: tuple[MetricSpec, ...],
    monitor: Optional[MonitorSpec],
    callbacks: Optional[list[Any]],
    default_train_step: bool,
    default_eval_step: bool,
    has_val_loader: bool,
    owner: str,
) -> Optional[MonitorSpec]:
    """FEAT-003: resolve declared metrics and monitors before any run is
    reserved or loader read. Unknown registrations fail here without any
    metric code running; so does a metric input the model cannot provide on
    a path NNx computes, and a monitor that can never have a value."""
    for spec in metrics:
        spec.check()
    if metrics and (default_train_step or default_eval_step):
        domain, _, _, n_classes = _metric_context(model)
        where = "the default training step" if default_train_step else "evaluate()"
        _check_metric_inputs(metrics, domain, where=where, n_classes=n_classes)
    resolved = monitor.resolve(metrics, owner=f"{owner}.monitor") if monitor is not None else None
    monitors = [resolved] if resolved is not None else []
    for callback in callbacks or ():
        bind = getattr(callback, "_bind_metrics", None)
        if callable(bind):
            bound = bind(metrics)
            if isinstance(bound, MonitorSpec):
                monitors.append(bound)
    for spec in monitors:
        problem = _monitor_problem(spec, has_val_loader=has_val_loader, default_train_step=default_train_step)
        if problem is not None:
            raise ValueError(problem)
    return resolved


def _monitor_problem(spec: MonitorSpec, *, has_val_loader: bool, default_train_step: bool) -> Optional[str]:
    """Why a resolved monitor can never have a value in this run, or
    ``None`` — shared by ``train()`` and ``ExperimentPlan.validate()``."""
    if spec.split == "val" and not has_val_loader:
        return f"monitor {spec.key!r} tracks the validation split, but no val_loader is configured"
    if spec.split == "train" and spec.metric not in ("loss", "error") and not default_train_step:
        return (
            f"monitor {spec.key!r} needs {spec.metric!r} over the full training epoch, which only the default "
            f"training step records; monitor 'val.{spec.metric}' or 'train.loss' instead"
        )
    return None


def _monitored_plateau(scheduler: Any, optimizer: torch.optim.Optimizer, monitor: Optional[MonitorSpec]) -> Any:
    """With a monitor, a ReduceLROnPlateau decides improvement exactly as the
    monitor does: its direction, and an absolute ``min_delta`` threshold
    (``a < best - min_delta`` / ``a > best + min_delta``, first finite value
    improves, ties never do). Other settings are kept."""
    if monitor is None or not isinstance(scheduler, lr_scheduler.ReduceLROnPlateau):
        return scheduler
    return lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode=cast(Any, monitor.mode),
        factor=scheduler.factor,
        patience=scheduler.patience,
        threshold=monitor.min_delta,
        threshold_mode="abs",
        cooldown=scheduler.cooldown,
        min_lr=list(scheduler.min_lrs),
        eps=scheduler.eps,
    )


def _step_monitored_plateau(scheduler: Any, record: MonitorRecord) -> None:
    """Step a monitor-aligned plateau scheduler on the epoch's decision: a
    missing value makes no decision; a non-finite one is an epoch without
    improvement."""
    if record.status == "missing":
        return
    if record.status == "nonfinite":
        scheduler.step(math.inf if record.monitor.mode == "min" else -math.inf)
        return
    scheduler.step(record.value)


def _objective_microbatch(
    engine: Any,
    objective: Callable[[Any], Any],
    *,
    model: Any,
    batch: Any,
    epoch_idx: int,
    batch_idx: int,
    extra_metrics: Optional[Mapping[str, Callable]],
    close_window: bool,
    epoch_summary: Optional[_TrainEpochSummary] = None,
) -> NNEvaluationDataPoint:
    """The shared objective primitive (FEAT-004), used by ``NNModel.train``
    and ``Trainer.train`` alike: run the objective under the engine's
    autocast, accumulate its loss terms and — at the window's end — commit
    one update. The terms also feed the whole-epoch summary (FEAT-003), so
    the epoch's training loss uses the objective's own denominators.
    Returns the microbatch's record."""
    from ..objectives import ObjectiveContext, ObjectiveResult

    with engine.autocast():
        result = objective(
            ObjectiveContext(
                model=model,
                batch=batch,
                epoch_idx=epoch_idx,
                batch_idx=batch_idx,
                extra_metrics=extra_metrics,
                precision=engine.precision,
            )
        )
    if not isinstance(result, ObjectiveResult):
        raise TypeError(f"an objective must return an ObjectiveResult, got {type(result).__name__}")
    # FEAT-152: a compiled fit's backward may compile on first use; its
    # failure is recorded honestly (never retried), as in the default step.
    session = getattr(model, "_compile_session", None)
    with contextlib.nullcontext() if session is None else session.backward():
        engine.accumulate(result.terms, closes_window=close_window)
    record = result.record
    loss = result.loss()
    if (
        loss is None
        and (record is None or (record.kind is None and record.loss is None))
        and getattr(model, "task_adapter", None) is None
    ):
        # No loss of its own (every target ignored, or only weight-0 terms):
        # the window's running loss so far, as the default step records it
        # (None before any trainable term). A task record (a TaskSpec, LM,
        # ranking or link task) keeps its empty record's None loss.
        loss = engine.running_loss()
    if epoch_summary is not None:
        # Staged per window: a window the engine drops as non-finite
        # ("skip") never reaches the whole-epoch loss, as it never reaches
        # an update.
        epoch_summary.stage_terms(result.terms)
    if close_window:
        engine.commit(epoch_idx=epoch_idx, batch_idx=batch_idx)
        if epoch_summary is not None:
            # Dropped for a non-finite term or non-finite gradients.
            epoch_summary.close_window(dropped=engine.dropped_nonfinite)
    if record is None:
        return NNEvaluationDataPoint(loss=loss)
    return record if record.loss is not None or loss is None else record.with_loss(loss)


class _ObjectiveStep:
    """``NNModel.train``'s step for an objective: windows follow
    ``accumulate_grad_batches`` (cut short at the epoch's end), and the
    shared engine owns every update."""

    def __init__(self, objective: Callable[[Any], Any], engine: Any) -> None:
        self.objective = objective
        self.engine = engine

    def __call__(self, ctx: TrainStepContext) -> NNEvaluationDataPoint:
        window = ctx.accumulate_grad_batches
        return _objective_microbatch(
            self.engine,
            self.objective,
            model=ctx.model,
            batch=ctx.batch,
            epoch_idx=ctx.epoch_idx,
            batch_idx=ctx.batch_idx,
            extra_metrics=ctx.extra_metrics,
            close_window=ctx.batch_idx % window == window - 1 or ctx.is_last_batch,
            epoch_summary=ctx.epoch_summary,
        )


class _UpdateAnnouncer:
    """Counts each committed update on ``ctx`` and calls its update listeners
    (FEAT-033), and delivers an update event to the callbacks that override
    ``on_optimizer_update`` (FEAT-153). Under DDP, ``ddp_listening`` is agreed
    at each epoch's start (#768); while it is set, a listener's or a hook's
    error is held in ``errors`` until the batch's stop gather, which every
    rank reaches (#540)."""

    def __init__(self, ctx: Any, callbacks: Sequence[Any]) -> None:
        self.ctx = ctx
        self.callbacks = callbacks
        self.ddp_listening = False
        self.errors: list[BaseException] = []

    def __call__(self) -> None:
        # FEAT-033: count the committed update and tell the listeners.
        ctx = self.ctx
        ctx.committed_updates += 1
        for listener in list(ctx.update_listeners):
            if not self.ddp_listening:
                listener(ctx)
                continue
            try:
                listener(ctx)
            except Exception as error:
                self.errors.append(error)
                break

    def deliver(self, event: UpdateEvent) -> None:
        """Hand ``event`` to every callback's ``on_optimizer_update`` (FEAT-153)."""
        if not self.ddp_listening:
            _dispatch_update(self.callbacks, self.ctx, event)
            return
        try:  # #540: held until the batch's stop gather, as a listener's error
            _dispatch_update(self.callbacks, self.ctx, event)
        except Exception as error:
            self.errors.append(error)


class _ReportUpdate:
    """The step's ``report_update``: the hooked callbacks' update event
    (FEAT-153), the clock's report (refusing an optimizer name, as ever), then
    the update listeners. ``listening`` says whether anything needs a judged
    step (``listens``), and ``skip_window()`` counts a built-in step's window
    with nothing to learn from, which reports no update (#513)."""

    def __init__(
        self,
        clock_report: Callable[..., None],
        resume_window: Any,
        ctx: Any,
        announcer: _UpdateAnnouncer,
        *,
        hooked: bool,
    ) -> None:
        self.clock_report = clock_report
        self.resume_window = resume_window
        self.ctx = ctx
        self.announcer = announcer
        self.hooked = hooked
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
        self.resume_window.close()  # an update NNx sees: a resume's rollback window ends (#507)
        if self.hooked:
            # Before the clock steps the schedule: the callbacks see
            # the learning rate the update was taken with, as in an
            # objective run.
            self.announcer.deliver(
                UpdateEvent(
                    optimizer="default",
                    update_idx=self.ctx.committed_updates + 1,
                    epoch_idx=self.epoch_idx,
                    batch_idx=self.batch_idx,
                    microbatches=self.batch_idx - self.window_start + 1,
                    losses={},
                    loss=None,
                )
            )
        self.window_start = self.batch_idx + 1
        self.clock_report(*names)
        self.announcer()

    @property
    def listening(self) -> bool:
        return listens(self.clock_report) or bool(self.ctx.update_listeners) or self.hooked


def _stop_at_update(ctx: Any, ddp: Any, announcer: _UpdateAnnouncer, *, idx_epoch: int, is_last_batch: bool) -> bool:
    """After each batch: agree a stop requested at an update on every rank
    (gathered only when some rank listens; a held listener error is agreed
    too, #540). A stop on the epoch's last batch sets ``ctx.should_stop`` (the
    epoch is committed, then the fit stops); a stop before it returns
    ``True``: the caller discards the epoch in progress and stops (FEAT-033).
    Under DDP with no rank listening, the epoch-end gather decides instead."""
    if ddp is not None and announcer.ddp_listening:
        held = announcer.errors.pop() if announcer.errors else None
        ctx.stop_at_update = any(
            ddp.gather_agreed(bool(ctx.stop_at_update), held, f"epoch {idx_epoch}'s update listeners")
        )
    if ctx.stop_at_update and (ddp is None or announcer.ddp_listening):
        if is_last_batch:
            ctx.should_stop = True  # the epoch is complete: commit it, then stop
        else:
            return True
    return False


def _objective_engine(
    objective: Callable[[Any], Any],
    *,
    optimizers: Mapping[str, torch.optim.Optimizer],
    clip_norms: Mapping[str, Optional[float]],
    scaler: Optional[torch.amp.GradScaler],
    precision: ResolvedPrecision,
) -> Any:
    """The update engine for an objective run, in the run's precision
    (FEAT-028): autocast around the objective, the scaler for an fp16
    update."""
    from .._update_engine import UpdateEngine
    from ..objectives import Objective

    if precision.uses_scaler and scaler is None:
        # As in default_train_step: an unscaled float16 backward underflows.
        raise ValueError("fp16 trains through a GradScaler, and this objective run has none")
    after_update = getattr(objective, "after_update", None)
    if isinstance(objective, Objective) and type(objective).after_update is Objective.after_update:
        after_update = None  # the base class's no-op: no per-commit work to schedule

    return UpdateEngine(
        optimizers=optimizers,
        scaler=scaler if precision.uses_scaler else None,
        clip_norms=clip_norms,
        nonfinite=getattr(objective, "nonfinite", "fail"),
        autocast=precision.autocast if precision.reduced else None,
        precision=precision,
        # FEAT-040: the objective's own once-per-commit work (a JEPA EMA).
        commit_hooks=(cast(Callable[[tuple[Any, ...]], None], after_update),) if callable(after_update) else (),
    )


def default_train_step(ctx: TrainStepContext) -> NNEvaluationDataPoint:
    """Standard supervised training step: forward → loss → backward → step.

    This is the body that `NNModel.train()` runs when no custom
    `train_step_fn` is supplied. It honors:
      - gradient accumulation (zero_grad at cycle start, step at cycle
        end). A trailing partial cycle is stepped at the epoch boundary;
        gradients use each loss's effective normalization weight.
      - the run's precision: autocast around the forward only,
        the backward outside it; fp16 unscales before grad clip and steps
        through the scaler, scaler-free bf16 checks its gradients are
        finite before clipping
      - grad clipping by L2 norm
      - the NaN/Inf guard (raises FloatingPointError on divergent loss)
      - extra_metrics injection on the returned NNEvaluationDataPoint

    Custom training-step functions can call this directly to layer on
    behavior (e.g., extra logging) without reimplementing the standard
    forward/backward dance.
    """
    model = ctx.model
    model.net.train()

    # Gradient accumulation: only zero grads at the start of a fresh cycle,
    # and only step the optimizer at the end. NNModel.train supplies explicit
    # shared state so uneven batches use the loss's effective denominator.
    # Direct legacy callers without that optional state retain prior weighting.
    accumulate_grad_batches = ctx.accumulate_grad_batches
    is_cycle_start = (ctx.batch_idx % accumulate_grad_batches) == 0
    cycle_size = (ctx.batch_idx % accumulate_grad_batches) + 1
    is_cycle_end = cycle_size == accumulate_grad_batches
    should_step = is_cycle_end or ctx.is_last_batch
    accumulation_state = ctx.accumulation_state
    if is_cycle_start:
        model.net.zero_grad()
        _reset_accumulation(accumulation_state)

    # FEAT-028: the run's resolved precision decides autocast and the
    # scaler. A context without one keeps the legacy rule: FP16 only for a
    # scaler on CUDA.
    precision = ctx.precision
    if precision is None:
        precision = _LEGACY_FP16 if ctx.scaler is not None and model.device.type == "cuda" else _FULL_PRECISION
    if precision.uses_scaler and ctx.scaler is None:
        # An unscaled float16 backward underflows small gradients to zero
        # silently (the finite check sees nothing wrong): refuse it.
        raise ValueError(
            "fp16 trains through a GradScaler, and this step context has none: pass "
            "scaler=model._build_grad_scaler() (NNModel.train always does)"
        )
    scaler = ctx.scaler if precision.uses_scaler else None
    reduced = precision.reduced
    autocast = precision.autocast()

    adapter = getattr(model, "task_adapter", None)
    # FEAT-030: under DDP the forward and backward run through the DDP
    # wrapper, which synchronizes gradients only at a committed update.
    ddp = getattr(model, "_ddp_session", None)
    with contextlib.nullcontext() if ddp is None else ddp.step(sync=should_step):
        with autocast:  # the forward and loss only; the backward runs outside autocast
            terms = _step_loss_terms(model, ctx.batch, accumulation_state, accumulate_grad_batches, precision)
        if ddp is None:
            loss_value = _record_step_loss(terms, accumulation_state, should_step=should_step)
            if adapter is None:
                _check_scorable_target(model.loss_fn, terms.target)  # before any backward or update
        else:
            # Every rank decides together, in one gather — before any
            # gradient collective.
            loss_value = _agreed_step_checks(
                ddp,
                terms,
                accumulation_state,
                should_step=should_step,
                loss_fn=model.loss_fn if adapter is None else None,
            )
        # FEAT-029: a compiled fit's backward may compile on first use; its
        # failure is recorded honestly (never retried).
        session = getattr(model, "_compile_session", None)
        with contextlib.nullcontext() if session is None else session.backward():
            if scaler is not None:
                scaler.scale(terms.backward_loss).backward()
            else:
                terms.backward_loss.backward()

    # The batch's records: this rank's, or under DDP the global batch's.
    counted: Optional[ConfusionCounts] = None
    global_window = (0.0, 0)
    if ddp is None:
        record_terms = terms
    elif _counted_records(model, adapter, ctx):
        counted, loss_value, total, global_window = _global_counts(ddp, model, adapter, terms, accumulation_state)
        record_terms = replace(terms, normalization_weight=total)
    else:
        record_terms, loss_value, global_window = _global_records(ddp, terms, accumulation_state)

    if ctx.epoch_summary is not None:
        if counted is not None:
            ctx.epoch_summary.observe_weights(
                record_terms.normalization_weight, None if adapter is not None else float(counted.count)
            )
        else:
            _observe_epoch_summary(ctx.epoch_summary, model, record_terms, adapter)

    # FEAT-030: the window's global loss denominator W and the number of
    # ranks whose loss is additive (read from the records gather, #576)
    # normalize the averaged gradient and decide a masked window on every
    # rank alike: a sum-reduction window is masked only when no rank has a
    # valid target (#503), whatever one rank's own window held.
    global_weight: Optional[float] = None
    additive_ranks = 0
    if ddp is not None and should_step and accumulation_state is not None:
        global_weight, additive_ranks = global_window
    if ddp is not None and should_step:
        _global_window_check(terms, accumulation_state, global_weight)
    masked = (
        _window_is_masked(terms, accumulation_state, window_is_this_batch=cycle_size == 1)
        if ddp is None
        else terms.valid is not None and accumulation_state is not None and not additive_ranks and global_weight == 0
    )
    if should_step and masked:
        # FEAT-002: every target in this optimizer window is masked — there
        # is nothing to learn from, so no update is taken.
        model.net.zero_grad()
        _reset_accumulation(accumulation_state)
    elif should_step:
        if scaler is not None:
            scaler.unscale_(ctx.optimizer)
        if ddp is not None:
            # DDP averaged the ranks' numerator gradients: world / W turns the
            # average into the global batch's (an additive loss on any rank:
            # its sum, × world even where this rank's window was all-masked).
            assert accumulation_state is not None and global_weight is not None
            if additive_ranks:
                _scale_gradients(model.net, float(ddp.world_size))
            elif global_weight:
                _scale_gradients(model.net, ddp.world_size / global_weight)
        elif (
            accumulation_state is not None
            and accumulation_state.normalization_required
            and accumulation_state.normalization_weight
        ):
            _scale_gradients(model.net, 1.0 / accumulation_state.normalization_weight)
        elif accumulation_state is None and cycle_size < accumulate_grad_batches:
            _scale_gradients(model.net, accumulate_grad_batches / cycle_size)
        if reduced and scaler is None:
            # No scaler skips a non-finite reduced-precision update (bf16),
            # so the step checks its gradients itself: nothing non-finite is
            # ever applied.
            _check_finite_gradients(model.net)
        if ctx.grad_clip_norm is not None:
            # Under AMP the gradients were unscaled above, so the clip
            # threshold applies in the original gradient space.
            torch.nn.utils.clip_grad_norm_(model.net.parameters(), ctx.grad_clip_norm)
        if scaler is not None:
            # Report only a step the scaler did not skip (a lowered scale,
            # fused optimizers included); judged only when a clock listens,
            # sparing the comparison's host syncs otherwise.
            committed = scaler_step(scaler, (ctx.optimizer,), judge=listens(ctx.report_update))
        else:
            ctx.optimizer.step()
            committed = True
        _reset_accumulation(accumulation_state)
        if committed:
            ctx.report_update()

    if counted is not None:
        return _counted_record(counted, adapter, loss_value, record_terms.normalization_weight)
    if adapter is not None:
        assert record_terms.valid is not None
        accumulator = adapter.accumulator(keep_arrays=bool(ctx.extra_metrics))
        accumulator.update(record_terms.output, record_terms.target, record_terms.valid)
        return accumulator.result(
            loss=loss_value if record_terms.normalization_weight != 0 else None,
            extra_metrics=ctx.extra_metrics,
        )
    assert record_terms.prediction is not None
    return _classification_edp_for_loss(
        loss_fn=model.loss_fn,
        target=record_terms.target,
        prediction=record_terms.prediction,
        loss=cast(float, loss_value),
        extra_metrics=ctx.extra_metrics,
    )


def _evaluate(
    model: Any,
    loader: Iterable[Any],
    extra_metrics: Optional[Mapping[str, Callable]],
    metrics: tuple[MetricSpec, ...],
    *,
    bounded: bool,
    who: str,
    scoring: Optional[_Scoring] = None,
) -> NNEvaluationDataPoint:
    """``NNModel.evaluate()``'s loop, shared with the streaming validation
    step (FEAT-020). ``bounded=True`` keeps counts and sums instead of every
    target and prediction, so memory does not grow with the loader; it
    rejects ``extra_metrics`` and metrics that need every stored score before
    any batch is read. Module-level: legacy stand-ins borrow ``evaluate()``.

    A declared task re-checks the live ``loss_fn`` before any batch is read,
    as ``train()`` does (#565). Without a task, ``scoring`` (else the default
    validation step's, else ``evaluate()``'s) names the remedy for targets
    classification cannot score."""
    # getattr: legacy stand-ins borrow evaluate() without the property.
    adapter = getattr(model, "task_adapter", None)
    if adapter is not None:
        adapter.check_loss_fn(model.loss_fn)
    if bounded and extra_metrics:
        raise _bounded_extra_metrics_error(who)
    # Ensure loss_fn lives on the same device as the model — guards
    # against callers reassigning model.device after construction.
    model.loss_fn = model.loss_fn.to(model.device)
    named = _named_metric_set(model, metrics, where=who, bounded=bounded)
    if adapter is not None:
        return _evaluate_task(model, loader, extra_metrics, named, bounded=bounded, who=who)
    scoring = scoring or _VALIDATION_SCORING.get() or _EVALUATE_SCORING
    # Snapshot training-mode for non-destructive restore (matches the
    # convention already used by `nnx.viz.activation_map` and
    # `nnx.lr_finder`). Without this, a caller doing the common
    # train → evaluate → train-more pattern silently leaves the net
    # in `.eval()` mode after evaluate(); BatchNorm / Dropout layers
    # would behave incorrectly on the next batch unless the caller
    # remembered to call `model.net.train()` themselves.
    precision = _inference_precision(model)  # before eval(): a failure leaves the modes alone
    training_modes = _capture_training_modes(model.net)
    model.net.eval()

    counts: Optional[LabelCounts] = None  # bounded: chosen by the first batch's label shape
    kind = ""
    all_Y: list[np.ndarray] = []
    all_Y_hat: list[np.ndarray] = []
    loss_numerator = 0.0
    loss_normalization_weight = 0.0
    loss_uses_sum_reduction = False
    n_samples = 0
    n_metric_samples = 0

    try:
        with torch.no_grad():
            for batch in loader:
                with precision.autocast():
                    _, Y, Y_hat_logits, Y_hat = model._fwd_pass(batch)
                Y_hat_logits = precision.output(Y_hat_logits)  # scored in full precision
                if named is not None:
                    named.update(Y, Y_hat_logits)
                batch_n = int(Y.size(0))
                # Aggregate predictions / labels across the entire loader so
                # metrics are computed on the full eval set, not per-batch.
                _check_scorable_target(model.loss_fn, Y, scoring=scoring)
                metric_Y, metric_Y_hat = _classification_metric_tensors(model.loss_fn, Y, Y_hat)
                if metric_Y.numel():
                    if bounded:
                        labels = metric_Y.cpu().numpy()
                        if counts is None:
                            counts, kind = label_counts(labels), label_kind(labels)
                        elif label_kind(labels) != kind:  # the eager path's concatenate refuses it too
                            raise ValueError(
                                f"{who}: label batches changed shape between class labels and indicator rows"
                            )
                        counts.update(labels, metric_Y_hat.cpu().numpy())
                    else:
                        all_Y.append(metric_Y.cpu().numpy())
                        all_Y_hat.append(metric_Y_hat.cpu().numpy())
                    n_metric_samples += int(metric_Y.numel())
                _, batch_loss_numerator, batch_normalization_weight = _loss_terms(model.loss_fn, Y_hat_logits, Y)
                loss_numerator += float(batch_loss_numerator.detach())
                if batch_normalization_weight is None:
                    loss_uses_sum_reduction = True
                else:
                    loss_normalization_weight += batch_normalization_weight
                n_samples += batch_n
    finally:
        _restore_training_modes(training_modes)

    if n_samples == 0:
        raise ValueError(f"{who} loader produced zero samples")
    if n_metric_samples == 0:
        raise ValueError(f"{who} loader produced zero non-ignored samples")

    if counts is not None:
        accuracy, precision, recall, f1 = record_scores(counts)
        edp = NNEvaluationDataPoint(accuracy=accuracy, f1=f1, recall=recall, precision=precision)
    else:
        edp = NNEvaluationDataPoint.of(
            Y=np.concatenate(all_Y), Y_hat=np.concatenate(all_Y_hat), extra_metrics=extra_metrics
        )
    accuracy = edp.accuracy
    assert accuracy is not None  # both paths compute the classification fields
    if named is not None:
        edp = replace(edp, metrics={**edp.metrics, **named.results()})
    return edp.with_loss(
        value=(
            loss_numerator
            if loss_uses_sum_reduction
            else loss_numerator / loss_normalization_weight
            if loss_normalization_weight
            else float("nan")
        )
    ).with_error(value=float(1 - accuracy))


_BY_KEYWORD = (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)


def _bounded_task_accumulator(adapter: TaskAdapter, who: str) -> Any:
    """``adapter.accumulator(bounded=True)``, refusing an adapter that cannot
    build one (a ``TaskAdapter`` subclass written before FEAT-020) or returns
    one that keeps arrays — before any batch is read."""
    needs = f"{who} needs the model's task adapter ({type(adapter).__name__}) to build a bounded accumulator"
    try:
        parameters: Any = inspect.signature(adapter.accumulator).parameters
    except (TypeError, ValueError):
        parameters = None  # not introspectable: the call decides
    keyword = parameters is not None and getattr(parameters.get("bounded"), "kind", None) in _BY_KEYWORD
    if parameters is not None and not (keyword or any(p.kind is p.VAR_KEYWORD for p in parameters.values())):
        raise ValueError(f"{needs} with accumulator(bounded=True); its accumulator() takes no bounded keyword")
    try:
        accumulator = adapter.accumulator(bounded=True)
    except TypeError as exc:
        if keyword:
            raise  # it names bounded: an error of the adapter's own is its own
        # Opaque or **kwargs (perhaps forwarded to a pre-FEAT-020 base): a missing
        # keyword and the adapter's own error look alike, so say both.
        raise ValueError(f"{needs}, but accumulator(bounded=True) raised TypeError: {exc}") from exc
    if not getattr(accumulator, "bounded", False):
        raise ValueError(
            f"the model's task adapter ({type(adapter).__name__}) returned an accumulator that is not bounded from "
            f"accumulator(bounded=True); {who} would keep every target"
        )
    return accumulator


def _evaluate_task(
    model: Any,
    loader: Iterable[Any],
    extra_metrics: Optional[Mapping[str, Callable]],
    named: Optional[_MetricSet],
    *,
    bounded: bool,
    who: str,
) -> NNEvaluationDataPoint:
    """``evaluate()`` for a model with a task (FEAT-002): the adapter
    validates every batch, and loss and metrics are accumulated over
    the valid targets of the whole loader. Every target masked yields
    an ``"empty"`` record (no loss, no metrics) instead of raising."""
    adapter = model.task_adapter
    assert adapter is not None
    precision = _inference_precision(model)  # before eval(): a failure leaves the modes alone
    # `bounded=` only when asked: a TaskAdapter subclass written before FEAT-020 keeps working.
    # Built before eval(), so a refusal here leaves the training modes alone too.
    accumulator = (
        _bounded_task_accumulator(adapter, who)  # extra_metrics were refused above
        if bounded
        else adapter.accumulator(keep_arrays=bool(extra_metrics))
    )
    training_modes = _capture_training_modes(model.net)
    model.net.eval()
    loss_numerator = 0.0
    loss_normalization_weight = 0.0
    loss_uses_sum_reduction = False
    n_batches = 0
    try:
        with torch.no_grad():
            for batch in loader:
                with precision.autocast():
                    _, Y, logits = model._fwd_outputs(batch)
                output, target, valid = adapter.prepare(precision.output(logits), Y)
                accumulator.update(output, target, valid)
                if named is not None:
                    named.update(target, output, valid)
                _, numerator, weight = adapter.loss_terms(model.loss_fn, output, target, valid)
                loss_numerator += float(numerator.detach())
                if weight is None:
                    loss_uses_sum_reduction = True
                else:
                    loss_normalization_weight += weight
                n_batches += 1
    finally:
        _restore_training_modes(training_modes)
    if n_batches == 0:
        raise ValueError(f"{who} loader produced zero samples")
    if not accumulator.count:
        loss: Optional[float] = None
    elif loss_uses_sum_reduction:
        loss = loss_numerator
    else:
        loss = loss_numerator / loss_normalization_weight if loss_normalization_weight else float("nan")
    edp = accumulator.result(loss=loss, extra_metrics=extra_metrics)
    if named is not None and edp.count:
        edp = replace(edp, metrics={**edp.metrics, **named.results()})
    return edp


def _is_streaming_eval_step(eval_step_fn: Any) -> bool:
    """Whether ``eval_step_fn`` is ``nnx.streaming.streaming_eval_step``
    itself, directly or through ``functools.partial`` — the step whose
    limits ``train()`` and ``ExperimentPlan.validate()`` check up front. Any
    other wrapper is a step of its own; the streaming step then still
    refuses what it cannot compute at its first call, before reading a
    validation batch."""
    if eval_step_fn is None:
        return False
    from ..streaming import streaming_eval_step

    while isinstance(eval_step_fn, functools.partial):
        eval_step_fn = eval_step_fn.func
    return eval_step_fn is streaming_eval_step


def _shuffles(X: Any) -> bool:
    """Whether ``X`` is a shuffling DataLoader, whose positional sample ids
    cannot be joined back to the dataset."""
    return isinstance(X, DataLoader) and isinstance(X.sampler, torch.utils.data.RandomSampler)


def _warn_positional_ids(caller: str) -> None:
    _warn_at_user_frame(
        f"{caller} over a shuffling DataLoader: sample_ids are iteration positions, not "
        "dataset indices, so they cannot be joined back to the dataset; use a non-shuffled "
        "loader (graph seed rows are exempt: their ids are global node indices)",
        UserWarning,
        once_per_location=True,  # like warnings.warn: a loop over one call site warns once
    )


# The attributes a pickle stores for _LazyTracker: its fields before it existed as one (#562).
_LAZY_LEGACY_ATTRIBUTES = ("_lazy_wrap_keys", "_lazy_layers", "_lazy_places", "_lazy_stamp", "_lazy_wrapped")


class _LazyTracker:
    """How ``NNModel`` follows a wrapped lazy module until it materializes
    (#562): ``keys``, its tensor keys at the wrap; ``layers``, the lazy
    layers seen pending at the wrap and at each walk since; ``places``,
    those layers by the names a walk found them at; ``stamp``, the
    registration stamp after that walk (:func:`nnx.models._module_registrations`);
    ``wrapped``, the module the keys describe (``None``: not recorded, as in
    a pickle written before it was, so any net is the wrapped one)."""

    __slots__ = ("keys", "layers", "places", "stamp", "wrapped")

    def __init__(
        self,
        *,
        keys: set[str],
        layers: list[torch.nn.Module],
        places: dict[str, torch.nn.Module],
        stamp: Optional[tuple[object, int]],
        wrapped: Optional[torch.nn.Module],
    ) -> None:
        self.keys = keys
        self.layers = layers
        self.places = places
        self.stamp = stamp
        self.wrapped = wrapped

    @classmethod
    def of(cls, module: torch.nn.Module) -> Optional[_LazyTracker]:
        """The tracker of a module wrapped with ``module=``; ``None`` when there
        is nothing to follow: no pending lazy layer, or one torch does not ship
        (nothing could check a fresh instance against a later descriptor)."""
        if not (_has_pending_lazy(module) and _lazy_layers_emulable(module)):
            return None
        pending = _pending_lazy_modules(module)
        return cls(
            keys=_tensor_keys(module.state_dict()),
            layers=[layer for _, layer in pending],
            places=dict(pending),
            stamp=_module_registrations() if pending else None,
            wrapped=module,
        )

    @classmethod
    def from_legacy(cls, state: Mapping[str, Any]) -> Optional[_LazyTracker]:
        """The tracker a pickle's ``_lazy_*`` attributes describe; ``None``
        when it holds no wrap keys (nothing tracked)."""
        keys = state.get("_lazy_wrap_keys")
        if keys is None:
            return None
        return cls(
            keys=keys,
            layers=state.get("_lazy_layers", []),
            places=state.get("_lazy_places", {}),
            stamp=state.get("_lazy_stamp"),
            wrapped=state.get("_lazy_wrapped"),
        )

    def legacy_state(self) -> dict[str, Any]:
        """The ``_lazy_*`` attributes a pickle stores for this tracker."""
        return {
            "_lazy_wrap_keys": self.keys,
            "_lazy_layers": self.layers,
            "_lazy_places": self.places,
            "_lazy_stamp": self.stamp,
            "_lazy_wrapped": self.wrapped,
        }

    def refresh(self, model: NNModel) -> None:
        """One ``params`` read of ``model``: see :meth:`NNModel._refresh_lazy_descriptor`.
        Tracking ends with ``model._lazy = None``."""
        module = getattr(model, "net", None)
        if module is None:
            return
        if (self.wrapped is not None and module is not self.wrapped) or "params" not in model.__dict__:
            # Another net, or a subclass keeping params elsewhere: nothing to
            # take afresh here.
            model._lazy = None
            return
        stamp = _module_registrations()
        if (
            self.stamp == stamp
            and any(_is_pending_lazy(layer) for layer in self.places.values())
            and all(_submodule_at(module, name) is layer for name, layer in self.places.items())
        ):
            return
        pending = _pending_lazy_modules(module)
        if pending:
            self.layers.extend(layer for _, layer in pending if all(layer is not other for other in self.layers))
            # The places still holding their layer, materialized ones
            # included, so a layer put in place of one is seen; then the
            # pending ones found now.
            kept = {name: layer for name, layer in self.places.items() if _submodule_at(module, name) is layer}
            self.places = {**kept, **dict(pending)}
            self.stamp = stamp
            return
        model._lazy = None
        net = model.__dict__["params"].net
        if isinstance(net, RuntimeModule) and _tensor_keys(module.state_dict()) == self.keys:
            reachable = {id(sub) for sub in module.modules()}
            _settle_loaded_lazy_layers(layer for layer in self.layers if id(layer) in reachable)
            descriptor = RuntimeModule.of(module)
            if _same_class_once_materialized(descriptor.module, net.module):
                model.__dict__["params"] = replace(model.__dict__["params"], net=descriptor)


def _lazy_legacy_state(lazy: Optional[_LazyTracker]) -> dict[str, Any]:
    """The five ``_lazy_*`` attributes a pickle stores for ``lazy``; an absent
    or ended tracker stores the values NNx always wrote for it."""
    if lazy is not None:
        return lazy.legacy_state()
    return {"_lazy_wrap_keys": None, "_lazy_layers": [], "_lazy_places": {}, "_lazy_stamp": None, "_lazy_wrapped": None}


class NNModel(_HubMixinBase):
    """Top-level training/eval/predict wrapper around an ``nn.Module``.

    Inherits from :class:`huggingface_hub.PyTorchModelHubMixin` (when the
    ``thekaveh-nnx[hub]`` extra is installed) to gain ``save_pretrained`` /
    ``push_to_hub`` / ``from_pretrained``. Without the extra installed,
    those three methods raise a clear ImportError pointing at the extra;
    no other NNModel functionality is affected.
    """

    net: torch.nn.Module
    # FEAT-029: the current fit's compiled forward, beside (never replacing)
    # ``net``; set only while ``train(compile=...)`` runs.
    _compile_session: Optional[_CompileSession] = None
    # FEAT-030: the current fit's DDP session (wrapper and collectives),
    # beside ``net``; set only while ``train(distributed=...)`` runs.
    _ddp_session: Optional[Any] = None

    def __init__(
        self,
        net_params: Optional[NNParams] = None,
        params: Optional[NNModelParams] = None,
        *,
        module: Optional[torch.nn.Module] = None,
        batch_adapter: Optional[BatchAdapter] = None,
    ):
        """Build the network from ``params.net``:

        - a built-in ``Nets`` member builds from ``net_params`` (the default);
        - a registered :class:`~nnx.models.ModelSpec` builds through its
          factory (``net_params`` must be ``None``);
        - ``module=`` wraps a caller-owned ``nn.Module`` as is — never cloned
          or re-initialized — and fills ``params.net`` with its
          :class:`~nnx.models.RuntimeModule` descriptor.

        ``batch_adapter`` (runtime-only) says how a non-built-in module sees
        a batch; the default uses the module's ``unpack_batch`` when it has
        one, else one positional input (:mod:`nnx.models`).
        """
        # NOTE: we deliberately do NOT call super().__init__() — the
        # PyTorchModelHubMixin base has no __init__ of its own (it's a
        # mixin that only contributes class-level methods), and even if
        # it grew one in a future hub release, the only side effect we'd
        # want is config-attribute initialization which we handle below.
        if params is None:
            raise ValueError("params must not be None")
        # #562: from_checkpoint's saved weights check the module= of every
        # constructor it runs that is given its descriptor (a subclass may
        # build a shadow of the model), never that of another model.
        reload = _LAZY_RELOAD.get()
        if reload is None or module is None or params.net != reload.net:
            reload = None
        # A pending lazy module accepted for a descriptor it does not match
        # exactly is materialized to that descriptor once every check passed.
        # The wrapped module is fingerprinted once, here, and handed to _resolve_net_descriptor.
        descriptor = (
            RuntimeModule.of(module)
            if module is not None and isinstance(params.net, RuntimeModule) and isinstance(module, torch.nn.Module)
            else None
        )
        inexact = descriptor is not None and descriptor != params.net
        params = _resolve_net_descriptor(
            net_params,
            params,
            module,
            state=None if reload is None else reload.weights,
            reloading=reload is not None,
            explain_state=None if reload is None else reload.explain_state,
            descriptor=descriptor,
        )
        if batch_adapter is not None and not isinstance(batch_adapter, BatchAdapter):
            raise TypeError(f"batch_adapter must be an nnx.models.BatchAdapter, got {type(batch_adapter).__name__}")

        # FEAT-002: a declared task is checked against the loss, net type and
        # output width before any module is built.
        self._task_adapter: Optional[TaskAdapter] = None
        if params.task is not None:
            self._task_adapter = task_adapter(params.task)
            self._task_adapter.check_model(
                net=params.net, loss=params.loss, output_dim=getattr(net_params, "output_dim", None)
            )

        self.net_params = net_params
        self.params = params
        self._topology_transforms: tuple[NNCheckpointTransform, ...] = ()

        self.device = self.params.device()
        # FEAT-028: the precision policy is resolved against this device
        # before anything is built, so an unsupported request fails here.
        self._precision = (_precision_key(self.params, self.device), resolve_precision(self.params, self.device))
        self.loss_fn = self.params.loss().to(self.device)
        net = self.params.net
        if module is not None:
            # #562: a lazy module's descriptor is taken afresh once it has
            # materialized (_refresh_lazy_descriptor), while its state keys
            # are still these: materialization, never surgery.
            # Lazy layers torch does not ship keep the wrap-time descriptor:
            # nothing could check a fresh instance against a later one.
            self._lazy: Optional[_LazyTracker] = _LazyTracker.of(module)
            if inexact and reload is None and self._lazy is not None:
                # The module's own loaded weights checked out against a
                # descriptor taken after materialization (_match_lazy_module):
                # materialize it as that dry run did. from_checkpoint finishes
                # its own load after its checks.
                plan = _dry_run_materialization(module)
                if plan is not None:
                    _finish_materialization(plan)
            # Module.to moves in place and returns the same object.
            self.net = module.to(self.device)
            self._refresh_lazy_descriptor()
        elif isinstance(net, ModelSpec):
            self.net = build_module(net).to(self.device)
        else:
            assert isinstance(net, Nets) and net_params is not None
            self.net = net(params=net_params).to(self.device)
        if module is None:
            # The tensors the descriptor rebuilds, recorded once from the
            # module just built — never a second construction (FEAT-006) —
            # for the reconstructibility checks (FEAT-016); a shape is None
            # where a rebuild leaves the tensor uninitialized (a lazy layer).
            self._reference_state = _state_shapes(self.net.state_dict())
            # The class at every module path, for the module-type check (FIX-159).
            self._reference_types = _module_types(self.net)
            # The hooks the descriptor's own build registers (FIX-160): a rebuild registers them again.
            self._reference_hooks = _hook_ids(self.net)
        # Built-in nets keep their own unpack_batch (the legacy path); other
        # modules see batches through an adapter (FEAT-006).
        self._batch_adapter: Optional[BatchAdapter] = (
            batch_adapter
            if batch_adapter is not None
            else (None if isinstance(net, Nets) else default_batch_adapter(self.net))
        )

    @property
    def params(self) -> NNModelParams:
        """The model's :class:`NNModelParams`. A wrapped lazy module is
        described as materialized from the first read after it materialized:
        at its first forward, wherever that ran (``train``, ``predict``,
        ``evaluate`` or a direct call of ``net``), or at
        ``from_checkpoint``'s load of its saved weights — unless a
        lazy layer stays unreached or its state keys changed after the wrap."""
        # Kept in the instance dict under its own name, as before it was a
        # property, so pickles load across nnx versions in both directions.
        if getattr(self, "_lazy", None) is not None:
            self._refresh_lazy_descriptor()
        try:
            return self.__dict__["params"]
        except KeyError:
            raise AttributeError(f"{type(self).__name__!r} object has no attribute 'params'") from None

    @params.setter
    def params(self, value: NNModelParams) -> None:
        self.__dict__["params"] = value

    @params.deleter
    def params(self) -> None:
        # unittest.mock.patch.object restores an attribute by deleting it.
        try:
            del self.__dict__["params"]
        except KeyError:
            raise AttributeError("params") from None

    def __getstate__(self) -> dict[str, Any]:
        """The instance dict, with the lazy-module tracker stored as the five
        ``_lazy_*`` attributes it replaced (#562): a pickle loads in older and
        newer nnx alike."""
        state = dict(self.__dict__)
        if "_lazy" in state:
            state.update(_lazy_legacy_state(state.pop("_lazy")))
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        state = dict(state)
        legacy = {name: state.pop(name) for name in _LAZY_LEGACY_ATTRIBUTES if name in state}
        if legacy:
            state["_lazy"] = _LazyTracker.from_legacy(legacy)
        self.__dict__.update(state)

    def _refresh_lazy_descriptor(self) -> None:
        """Take a wrapped lazy module's :class:`RuntimeModule` descriptor
        afresh once it has materialized (its first forward, or
        ``from_checkpoint``'s load of its weights), so ``params``, checkpoints
        and later runs describe the module as it now is (#562). A run already
        reserved keeps its id; nothing changes for any other module, or when
        anything but materialization changed the module's state keys.

        While a lazy layer stays pending (one the forward never reaches), a
        read checks only the lazy layers a walk of the module found, at the
        names it found them at: one still pending there means the walk would
        find it too. The module is walked again once none is pending, once
        another module sits at one of those names (a layer re-created after
        the wrap), or once a module holding a pending lazy layer was
        registered anywhere since that walk (a lazy layer swapped in at
        another name: _module_registrations)."""
        lazy = getattr(self, "_lazy", None)  # getattr: stand-ins and subclasses that bypass __init__
        if lazy is not None:
            lazy.refresh(self)

    @property
    def task_adapter(self) -> Optional[TaskAdapter]:
        """The adapter for ``params.task``, or ``None`` for a
        legacy classification model. Custom steps can call
        ``task_adapter.record(output, target, loss=...)`` to write the same
        task record the default step writes."""
        # getattr: subclasses and stand-ins that bypass __init__ are legacy models.
        return getattr(self, "_task_adapter", None)

    @property
    def resolved_precision(self) -> ResolvedPrecision:
        """The precision this model runs in on its current device:
        ``params.precision`` resolved against ``device`` — re-
        resolved, never read from saved metadata, whenever the device or the
        policy changes (a loaded model resolves on its destination device)."""
        key = _precision_key(self.params, self.device)
        cached = getattr(self, "_precision", None)
        if cached is None or cached[0] != key:
            cached = (key, resolve_precision(self.params, self.device))
            self._precision = cached
        return cached[1]

    def _check_task_preflight(self, step: Any = None, *, hint: Optional[str] = None) -> None:
        """Reject a runtime ``loss_fn`` the declared task cannot score, and a
        built-in paradigm step or objective (``step``) that does not train
        the task's kind (#513) — before any loader is iterated or run is
        reserved (NNModel.train and Trainer.train, which passes its own
        ``hint``)."""
        adapter = getattr(self, "task_adapter", None)
        if adapter is not None:
            adapter.check_loss_fn(self.loss_fn)
            _check_step_task(step, adapter.spec, hint=hint)

    def _base_state(self) -> Optional[Mapping[str, Optional[tuple[int, ...]]]]:
        """``{key: shape}`` of the tensors the descriptor rebuilds, recorded
        when the model built its module (a shape is ``None`` for an
        uninitialized lazy parameter); ``None`` for a runtime module, which
        nothing rebuilds."""
        recorded = getattr(self, "_reference_state", None)
        if recorded is None:
            # An object that never ran this __init__ (a stand-in, an older
            # pickle) gets the reference develop used: a factory's recorded
            # names, or a rebuild of a built-in net off the global random
            # streams — computed once.
            net, net_params = self.params.net, getattr(self, "net_params", None)
            legacy_keys = getattr(self, "_reference_state_keys", None)
            if isinstance(net, ModelSpec) and legacy_keys is not None:
                recorded = dict.fromkeys(legacy_keys)
                self._reference_names_only = True  # shapes, lazy layers included, are unknown
            elif isinstance(net, Nets) and net_params is not None:
                from ..seeding import _global_rng_kept

                with _global_rng_kept():
                    recorded = _state_shapes(net(params=net_params).state_dict())
            else:
                return None
            self._reference_state = recorded
        return MappingProxyType(recorded)

    def _lazy_base_keys(self) -> frozenset[str]:
        """The base tensors a rebuild leaves uninitialized (lazy layers):
        those recorded without a shape — unknown for an older factory
        model whose reference holds names only."""
        base = self._base_state()
        if base is None or getattr(self, "_reference_names_only", False):
            return frozenset()
        return frozenset(key for key, shape in base.items() if shape is None)

    def _topology_drift(self) -> Optional[str]:
        """How the live topology differs from the descriptor plus the
        recorded recipe (FEAT-016) — names, shapes, each target's module and
        configuration — as one message; ``None`` when it matches, or when
        nothing could tell (a runtime module, a train-end transform that
        rebuilds its own topology)."""
        base_state = self._base_state()
        if base_state is None:
            return None
        from ..transforms import _topology_problems

        problems = _topology_problems(self.net, base_state, tuple(self._topology_transforms))
        if not problems:
            return None
        return (
            "the model's topology differs from its descriptor plus its recorded transformation recipe (unrecorded "
            "surgery?): " + "; ".join(problems[:5])
        )

    def _base_types(self) -> Optional[Mapping[str, type]]:
        """``{registration path: class}`` of the modules the descriptor
        builds, recorded when the model built its module; ``None`` for a
        runtime module, and for an older factory model that recorded none."""
        recorded = getattr(self, "_reference_types", None)
        if recorded is None:
            # An object that never ran this __init__ (an older pickle): a
            # built-in net is rebuilt off the global random streams, once; a
            # factory is never run twice (FEAT-006).
            net, net_params = self.params.net, getattr(self, "net_params", None)
            if not isinstance(net, Nets) or net_params is None:
                return None
            from ..seeding import _global_rng_kept

            with _global_rng_kept():
                recorded = _module_types(net(params=net_params))
            self._reference_types = recorded
        return MappingProxyType(recorded)

    def _module_type_drift(self, *, untracked_peft: bool = False) -> Optional[str]:
        """How the live module classes differ from a fresh build of the
        descriptor plus its recorded recipe (FIX-159), as one message;
        ``None`` when they match, or when nothing could tell: a runtime
        module, a train-end transform that rebuilds its own topology, or a
        whole-net replacement whose tensor names differ (loading refuses it
        by name)."""
        transforms = tuple(self._topology_transforms)
        if not all(_replayable(t) for t in transforms):
            return None
        base_types, base_state = self._base_types(), self._base_state()
        if base_types is None or base_state is None:
            return None
        from ..transforms import TransformOp, _expected_state, _expected_types, _module_type_problems

        operations = [TransformOp.from_checkpoint_transform(t) for t in transforms]
        expected = _expected_types(base_types, operations)
        live = _module_types(self.net)
        if live.get("") is not expected.get(""):
            # model.net = OtherNet(...) (the GAN composite idiom): a different
            # model, refused here only when its tensor names are the
            # descriptor's, so that a reload would accept its weights.
            expected_keys = set(_expected_state(base_state, operations)[0])
            if _tensor_keys(self.net.state_dict()) != expected_keys:
                return None
        problems = _module_type_problems(live, expected, untracked_peft=untracked_peft)
        if not problems:
            return None
        return (
            "the model's module classes differ from a fresh build of its descriptor plus its recorded "
            "transformation recipe, so a reload would load these weights into different code (an unrecorded "
            "layer swap?): " + "; ".join(problems[:5])
        )

    def _live_hook_problems(self) -> Optional[str]:
        """Forward hooks, pre-hooks and patched forwards a reload would drop
        (FIX-160), as one message; ``None`` when there are none, or for a
        runtime module, which nothing rebuilds."""
        if self._base_state() is None:
            return None
        reference = getattr(self, "_reference_hooks", None)
        if reference is None:
            if not isinstance(self.params.net, Nets):
                return None  # an older factory model: which hooks its factory registers is unknown
            reference = frozenset()  # built-in nets register none
        found = _live_hooks(self.net, reference)
        if not found:
            return None
        return (
            "the model's net carries forward hooks or patched forwards that no checkpoint or Hub artifact stores, "
            "so a reload would run without them: " + "; ".join(found[:5])
        )

    def _warn_live_hooks(self) -> None:
        problems = self._live_hook_problems()
        if problems is not None:
            _warn_at_user_frame(
                problems + "; this run's checkpoints do not store them, so register them again after from_checkpoint "
                "or a resume (save_pretrained and push_to_hub refuse such a net)",
                RuntimeWarning,
            )

    def _refuse_module_type_drift(self) -> None:
        # Untracked NNx PEFT wrappers keep training (examples/07): loading their checkpoints is refused by name.
        drift = self._module_type_drift(untracked_peft=True)
        if drift is not None:
            raise ValueError(
                drift
                + "; apply topology changes through nnx.transforms.TransformRecipe so checkpoints can rebuild them, "
                "or train the modified net as NNModel(module=...)"
            )

    def _assert_reconstructible_topology(self) -> None:
        transforms = tuple(self._topology_transforms)
        if transforms and not all(_replayable(t) for t in transforms):
            return  # train-end transforms (QAT) rebuild their own topology
        base_state = self._base_state()
        if base_state is None:
            return  # a runtime module is marked reconstructible=False instead
        if transforms:
            # FEAT-016: the live topology must be exactly the base plus its
            # recorded recipe; surgery outside the recipe stays unrecorded.
            drift = self._topology_drift()
            if drift is not None:
                raise ValueError(
                    drift
                    + "; apply topology changes through nnx.transforms.TransformRecipe so checkpoints can rebuild "
                    "them"
                )
            self._refuse_module_type_drift()
            return
        expected_keys = set(base_state)
        actual_keys = _tensor_keys(self.net.state_dict())
        # Masks and legacy norms below a PEFT wrapper (X.base.weight_orig) are
        # not under a descriptor key, so they are found by their hooks (FIX-056).
        # The state-key clauses below are kept on purpose as a backstop: they
        # read the state layout, so they also catch a hook with no recorded name.
        masked, normed = _reparameterizing_hooks(self.net, expected_keys)
        reparameterized = sorted(
            {
                key[: -len("_orig")]
                for key in actual_keys - expected_keys
                if key.endswith("_orig")
                and key[: -len("_orig")] in expected_keys
                and f"{key[: -len('_orig')]}_mask" in actual_keys  # a legacy spectral_norm has _u / _v instead
            }
            | masked
        )
        if reparameterized:
            raise ValueError(
                f"{', '.join(reparameterized[:5])} carry a pruning reparameterization (weight_orig + weight_mask, "
                "e.g. magnitude_prune(bake=False)) that the checkpoints could not rebuild; bake the masks first "
                "(torch.nn.utils.prune.remove) and keep the zeros with nnx.prune.keep_masks(model, ...), or train the "
                "pruned net as NNModel(module=...)"
            )
        low_rank_layers = _replaced_layers(actual_keys, expected_keys)[1]
        if low_rank_layers:
            raise ValueError(
                "low-rank surgery topology has no reconstruction recipe; train before surgery, "
                "or use export_state_dict() for the modified module"
            )
        # A parametrization (weight_norm, spectral_norm, register_parametrization)
        # replaces X.name by X.parametrizations.name.original* or X.name_g / X.name_v.
        parametrized = sorted(
            {
                key
                for key in expected_keys - actual_keys
                if any(other.startswith(_parametrized_prefix(key)) for other in actual_keys)
                or {f"{key}_g", f"{key}_v"} <= actual_keys  # legacy weight_norm
                or {f"{key}_orig", f"{key}_u"} <= actual_keys  # legacy spectral_norm
            }
            | normed
        )
        if parametrized:
            raise ValueError(
                f"{', '.join(parametrized[:5])} are reparameterized (a parametrization such as weight_norm or "
                "spectral_norm), so no checkpoint could reload them; remove it before training "
                "(torch.nn.utils.parametrize.remove_parametrizations, or remove_weight_norm / remove_spectral_norm "
                "for the legacy hooks), or train the net as NNModel(module=...)"
            )
        self._refuse_module_type_drift()

    def to_onnx(
        self,
        path: str,
        example_input: Union[torch.Tensor, tuple, np.ndarray],
        input_names: Optional[list[str]] = None,
        output_names: Optional[list[str]] = None,
        dynamic_batch: bool = True,
        opset_version: Optional[int] = None,
        dynamo: Optional[bool] = None,
    ) -> str:
        """Export the underlying network to ONNX format.

        Args:
            path: output filename (e.g., "model.onnx").
            example_input: a tensor (or tuple of tensors for multi-input
                nets) with realistic shape/dtype used to trace the network.
            input_names: optional list of human-readable input port names.
            output_names: optional list of human-readable output port names.
            dynamic_batch: when True (default), marks dim 0 as dynamic so
                the exported model accepts any batch size at inference.
                ``torch.export`` fixes a batch of 1 as a constant, so the
                `torch.export`-based exporter traces a 1-row example as two
                copies of that row.
            opset_version: ONNX opset to target. None (default) asks the
                TorchScript exporter for 17, which current runtimes broadly
                support, and the `torch.export`-based exporter for 18, the
                lowest opset it writes without converting the graph down.
            dynamo: None (default) follows `torch.onnx.export`'s own
                default: the `torch.export`-based exporter on torch>=2.9 and
                the legacy TorchScript-based exporter on earlier torch. A
                TorchScript net (``torch.jit.ScriptModule``) takes the
                TorchScript-based exporter on every torch, because
                ``torch.export`` cannot trace it.
                True selects the `torch.export`-based exporter (torch>=2.5;
                supports >2 GB models via external data, written to
                ``<path>.data`` beside the file); False selects the
                TorchScript-based one, which torch deprecates from 2.8 (it
                emits a ``DeprecationWarning``). `pip install
                thekaveh-nnx[onnx]` installs what both need (`onnx`, and
                `onnxscript` for the `torch.export`-based exporter).
                Executed ONNX Runtime parity is tested for a 4-8-2
                ``FeedFwdNN`` and one small ``TransformerNN`` and ``ConvNN``
                configuration under each exporter (``nnx.export_conformance``);
                other configurations have no executed-parity test.

        Returns the path written. Network is put in eval mode for tracing.
        A network that declares ``onnx_export_unsupported`` (a graph
        classifier) is refused before anything is written, and so is a
        mapping example: the export passes positional inputs only, so a
        keyword-input module (``KeywordInputs``) needs a positional wrapper.

        After the export, one more forward pass on ``example_input`` (eval
        mode, no gradients) records which state tensors the network reads;
        a ``UserWarning`` names those it never reads, which the exported
        graph does not carry. The warning is raised after the file is in
        place, so a warnings-as-errors filter does not discard the export.

        The export is staged in a new hidden directory beside ``path`` and
        moved in only once complete, so an export that fails while torch
        writes it leaves an existing file and its external data untouched
        and nothing behind. External data the exporter writes beside the
        file (``dynamo=True`` writes ``<name>.data``, for example
        ``model.onnx.data``) then moves first, under the name the exporter
        gave it, and the file itself last. Each file is flushed to stable
        storage before its rename, and the directory after the last one.
        These moves are not one atomic step: an interruption between them
        can leave the previous file next to the new external data, so export
        again after an interrupted move. External data an earlier export
        wrote under another name is not removed.

        A symlink at ``path`` is replaced, never written through; any other
        non-regular file there (a directory, FIFO, socket or device, or a
        symlink to one) is refused with ``OSError`` before anything is
        written.

        Raises:
            ImportError: no ``onnx`` package, or the `torch.export`-based
                exporter (``dynamo=True``, or the default on torch>=2.9)
                without ``onnxscript``; the message names the extra and
                nothing is written.
            NotImplementedError: the network declares
                ``onnx_export_unsupported`` (a graph classifier); nothing is
                written.
            TypeError: ``example_input`` is a mapping or holds one; nothing
                is written.
        """
        unsupported = getattr(self.net, "onnx_export_unsupported", None)
        if unsupported:
            raise NotImplementedError(f"to_onnx(): {unsupported}")
        if isinstance(example_input, Mapping) or (
            isinstance(example_input, (tuple, list)) and any(isinstance(e, Mapping) for e in example_input)
        ):
            raise TypeError(
                "to_onnx() passes positional tensor inputs only; export a keyword-input module through a wrapper "
                "module whose forward takes them positionally"
            )
        follows_torch = dynamo is None
        if dynamo is None:
            # Follow torch.onnx.export's own default: the torch.export-based exporter from torch 2.9, the
            # TorchScript one before it (torch 2.4 has no `dynamo` argument). torch.export cannot trace a
            # TorchScript net (a ScriptModule), so one always takes the TorchScript exporter (FIX-174).
            dynamo = export_default_is_dynamo() and not isinstance(self.net, torch.jit.ScriptModule)
        if opset_version is None:
            # The torch.export-based exporter writes opset 18 or later; asked for 17 it converts the graph down,
            # and a graph the converter cannot convert (a TransformerNN) silently stays at 18.
            opset_version = 18 if dynamo else 17
        # Without `onnx` torch raises an error naming no extra: refuse first, with an ImportError that does.
        require_onnx(f"to_onnx(dynamo={dynamo})")
        if dynamo:
            # `onnxscript` stays out of NNx's required deps: a missing one names the onnx extra
            # instead of letting torch surface a less actionable failure.
            require_onnxscript(
                "to_onnx() (torch.onnx.export's default exporter on torch>=2.9 is the torch.export-based one; "
                "pass dynamo=False for the TorchScript one)"
                if follows_torch
                else "to_onnx(dynamo=True)"
            )

        example_input = example_inputs(example_input, net=self.net, device=self.device)

        in_names = input_names or [f"input_{i}" for i in range(len(example_input))]
        out_names = output_names or ["output"]

        # Dynamic-shape spec is exporter-specific: the legacy TorchScript path
        # takes `dynamic_axes` (string-keyed dict of dim -> name); the dynamo
        # path takes `dynamic_shapes` (a pytree mirroring `example_input` whose
        # leaves are `{dim: torch.export.Dim(...)}`). Passing dynamic_axes with
        # dynamo=True triggers a UserWarning and on newer torch/onnxscript can
        # surface a hard `ConversionError` because dynamo emits `aten.sym_size`
        # ops that onnxscript can't always dispatch.
        dynamic_axes = None
        dynamic_shapes: Optional[tuple[dict[int, Any], ...]] = None
        if dynamic_batch:
            if dynamo:
                from torch.export import Dim

                if all(tensor.dim() > 0 and tensor.shape[0] == 1 for tensor in example_input):
                    # torch.export fixes a batch of 1 as a constant, which contradicts the dynamic batch
                    # declared below (a TransformerNN fails with "Invalid ranges [2:1]"); to_pt2 refuses such
                    # an example, and this path traces two copies of the row instead (FIX-174).
                    example_input = tuple(torch.cat((tensor, tensor)) for tensor in example_input)
                batch = Dim("batch", min=1)
                dynamic_shapes = tuple({0: batch} for _ in example_input)
            else:
                dynamic_axes = {n: {0: "batch"} for n in in_names + out_names}

        # The export is staged in a new hidden directory beside ``path`` and moved onto it only once complete:
        # torch's legacy writer opens its target with "wb", so a failed export would otherwise truncate an
        # existing model.onnx, and the exporter names external data after the file it writes (``<name>.data``),
        # so it must write under the final name.
        staging, staged = _reserve_export_dir(path)
        # Snapshot training mode so the train → to_onnx → train-more pattern
        # doesn't silently strand the caller in .eval() (BatchNorm running-
        # stats / Dropout masking would then stay disabled on the next train
        # step). Matches the non-destructive contract every sibling inference
        # helper enforces (predict / evaluate / generate / diffusion.sample /
        # embed_texts / lr_finder / viz.activation_map / viz.attribute /
        # viz.netron_export). The bare `self.net.eval()` here was the lone
        # exception.
        training_modes = _capture_training_modes(self.net)
        self.net.eval()
        unread: list[str] = []
        # `dynamo` is resolved above and passed explicitly (except on torch 2.4, which has no such argument),
        # so the exporter chosen above is the one torch runs.
        try:
            try:
                if dynamo and not export_accepts_dynamo():
                    raise RuntimeError(
                        "to_onnx(dynamo=True) requires torch>=2.5 (the dynamo-based "
                        "ONNX exporter wasn't available before then). Upgrade torch or "
                        "call with dynamo=False."
                    )
                # The TorchScript exporter and the unread-state check call state_dict(), which a merged LoRA
                # layer refuses; inside this block its state is its base layer's merged weight and bias (FIX-175).
                with _merged_state_as_base(self.net):
                    torch.onnx.export(
                        self.net,
                        example_input,
                        staged,
                        **export_kwargs(
                            input_names=in_names,
                            output_names=out_names,
                            opset_version=opset_version,
                            dynamic_axes=dynamic_axes,
                            dynamic_shapes=dynamic_shapes,
                            dynamo=dynamo,
                        ),
                    )
                    # Read while the net is still in eval mode, as the exporter traced it.
                    unread = _unread_state_keys(self.net, example_input)
            finally:
                _restore_training_modes(training_modes)
            _commit_export_dir(staging, path)
        except BaseException:
            _discard_export_dir(staging)
            raise
        if unread:
            # After the commit: a warnings-as-errors filter raises here, but the correct export is already in place.
            shown = ", ".join(unread[:5]) + (", ..." if len(unread) > 5 else "")
            _warn_at_user_frame(
                f"to_onnx(): the network's state holds {len(unread)} tensor(s) the forward pass never reads "
                f"({shown}); the exported graph does not carry them",
                UserWarning,
            )
        return path

    def to_pt2(
        self,
        path: Union[str, os.PathLike[str]],
        example_input: Union[torch.Tensor, tuple, np.ndarray],
        *,
        dynamic_batch: bool = True,
    ) -> str:
        """Compile the network ahead of time into a ``torch.export`` / AOTInductor ``.pt2`` package.

        The package runs without NNx or Python model code: load it with
        :meth:`load_pt2` (which checks every call's inputs) or
        ``torch._inductor.aoti_load_package(path)`` in Python, or with
        ``torch::inductor::AOTIModelPackageLoader`` in C++, and call it with
        the same positional tensors as the network.

        Args:
            path: output file; must end in ``.pt2``. Missing parent
                directories are created.
            example_input: a tensor (or tuple of tensors for multi-input
                nets) with realistic shape and dtype, as for :meth:`to_onnx`.
                Floating inputs take the network's dtype; tensors move to
                the model's device, which the package is compiled for.
            dynamic_batch: when True (default), dimension 0 of every input
                is dynamic, so the package accepts any batch size, the same
                for every input (the inputs share one batch dimension); the
                example then needs a batch of 2 or more (``torch.export``
                fixes a batch of 1 as a constant). When False, the package
                accepts only the example's shapes.

        Returns the path written. The network is put in eval mode for the
        capture and every module's mode is restored afterwards. The package
        is written beside ``path`` and renamed onto it only once complete,
        so a failed compile leaves an existing file untouched. A symlink at
        ``path`` is replaced, never written through; any other non-regular
        file there (a directory, FIFO, socket or device, or a symlink to
        one) is refused with ``OSError`` before anything is written.

        Compiling needs a C++ compiler (AOTInductor builds a shared library)
        and takes tens of seconds even for a small network. The package
        records each input's dtype and shape (``"nnx.inputs"`` in its
        metadata), and :meth:`load_pt2` checks every call against them.
        AOTInductor's own loaders read each input with the compiled shape
        and layout and check neither unless the loading process sets
        ``AOTI_RUNTIME_CHECK_INPUTS=1`` (torch>=2.7): a wrong feature width
        or a transposed view can return wrong values without an error.

        Raises:
            RuntimeError: torch older than 2.6 (no
                ``torch._inductor.aoti_compile_and_package``).
            TypeError: a mapping example (keyword inputs).
            ValueError: a ``path`` not ending in ``.pt2``, or
                ``dynamic_batch=True`` with an example batch smaller than 2.
            Nothing is written on any of these refusals.
        """
        import torch._inductor  # not loaded by `import torch` on every version

        compile_and_package = getattr(torch._inductor, "aoti_compile_and_package", None)
        if compile_and_package is None:
            raise RuntimeError(
                f"to_pt2() requires torch>=2.6 (torch._inductor.aoti_compile_and_package); this is torch "
                f"{torch.__version__}. Upgrade torch, or export with to_onnx()."
            )
        if isinstance(example_input, Mapping) or (
            isinstance(example_input, (tuple, list)) and any(isinstance(e, Mapping) for e in example_input)
        ):
            raise TypeError(
                "to_pt2() passes positional tensor inputs only; export a keyword-input module through a wrapper "
                "module whose forward takes them positionally"
            )
        target = os.fspath(path)
        if not target.endswith(".pt2"):
            raise ValueError(f"to_pt2() writes a .pt2 package; got path {target!r}")
        # Compiled for contiguous inputs, the layout load_pt2 passes (FIX-177).
        example = tuple(t.contiguous() for t in example_inputs(example_input, net=self.net, device=self.device))
        dynamic_shapes = None
        if dynamic_batch:
            if any(tensor.dim() == 0 or tensor.shape[0] < 2 for tensor in example):
                raise ValueError(
                    "to_pt2(dynamic_batch=True) needs an example batch of 2 or more rows: torch.export "
                    "specializes a batch of 1 to a constant. Pass a larger example, or dynamic_batch=False."
                )
            from torch.export import Dim

            batch = Dim("batch", min=1)
            dynamic_shapes = tuple({0: batch} for _ in example)
        Path(target).parent.mkdir(parents=True, exist_ok=True)
        partial = _atomic_io.reserve_partial(target)
        training_modes = _capture_training_modes(self.net)
        self.net.eval()
        try:
            try:
                program = torch.export.export(self.net, example, dynamic_shapes=dynamic_shapes)
            finally:
                _restore_training_modes(training_modes)
            staged = partial + ".pt2"  # AOTInductor writes the package itself, to a path ending in .pt2
            # Each input's dtype and shape go into the package's metadata, for load_pt2 to check (FIX-177).
            record = {"aot_inductor.metadata": {_PT2_INPUTS_KEY: _pt2_input_record(example, dynamic_batch)}}
            try:
                compile_and_package(program, package_path=staged, inductor_configs=record)
                os.replace(staged, partial)
            except BaseException:
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(staged)
                raise
            _atomic_io.commit_partial(partial, target)
        except BaseException:
            _atomic_io.discard_partial(partial)
            raise
        return target

    @staticmethod
    def load_pt2(path: Union[str, os.PathLike[str]]) -> Callable[..., Any]:
        """Load a ``.pt2`` package :meth:`to_pt2` wrote, as a callable that checks every call's inputs.

        Each call must pass as many tensors as the network takes, each with
        the dtype and shape of :meth:`to_pt2`'s example; dimension 0 takes
        any size, the same for every input, when the package was compiled
        with ``dynamic_batch=True``.
        The callable passes each tensor in contiguous layout, which the
        package was compiled for, and returns the package's output. A
        package loaded with ``torch._inductor.aoti_load_package`` reads each
        input with the compiled shape and layout and checks neither unless
        the process sets ``AOTI_RUNTIME_CHECK_INPUTS=1`` (torch>=2.7).

        Raises:
            RuntimeError: torch older than 2.6 (no
                ``torch._inductor.aoti_load_package``).
            FileNotFoundError: ``path`` is not an existing file.
            ValueError: ``path`` is a file AOTInductor cannot load as a
                package (the message carries its reason); or the package
                has no input record (:meth:`to_pt2` did not write it, or
                wrote it before the record existed).
                The returned callable raises ``ValueError`` when a call's
                input count, dtype or shape differs from the record, or
                when the inputs of a ``dynamic_batch=True`` package differ
                in batch size.
        """
        import torch._inductor  # not loaded by `import torch` on every version

        load_package = getattr(torch._inductor, "aoti_load_package", None)
        if load_package is None:
            raise RuntimeError(
                f"load_pt2() requires torch>=2.6 (torch._inductor.aoti_load_package); this is torch {torch.__version__}"
            )
        target = os.fspath(path)
        # torch's own errors for these name no path: "Failed to initialize zip archive: file open failed" (FIX-214).
        if not os.path.isfile(target):
            raise FileNotFoundError(f"load_pt2(): no .pt2 package at {target}")
        try:
            runner = load_package(target)
        except RuntimeError as error:
            raise ValueError(f"{target} is not a .pt2 package that AOTInductor can load: {error}") from error
        record = runner.get_metadata().get(_PT2_INPUTS_KEY)
        if record is None:
            raise ValueError(
                f"{target} has no input record from NNModel.to_pt2, so load_pt2() cannot check its inputs; export it "
                "again with to_pt2(), or load it with torch._inductor.aoti_load_package, which checks none"
            )
        expected = [(getattr(torch, entry["dtype"]), tuple(entry["shape"])) for entry in json.loads(record)]

        def run(*inputs: torch.Tensor) -> Any:
            if len(inputs) != len(expected):
                raise ValueError(f"{target} takes {len(expected)} input tensor(s), got {len(inputs)}")
            for index, (tensor, (dtype, shape)) in enumerate(zip(inputs, expected, strict=True)):
                if not (
                    isinstance(tensor, torch.Tensor)
                    and tensor.dtype == dtype
                    and tensor.dim() == len(shape)
                    and all(size is None or got == size for got, size in zip(tensor.shape, shape, strict=True))
                ):
                    wanted = "(" + ", ".join("batch" if size is None else str(size) for size in shape) + ")"
                    got = (
                        f"{tensor.dtype} {tuple(tensor.shape)}"
                        if isinstance(tensor, torch.Tensor)
                        else type(tensor).__name__
                    )
                    raise ValueError(f"input {index} of {target} must be a {dtype} tensor of shape {wanted}; got {got}")
            # to_pt2 gives every input the same Dim("batch"): the package reads each with input 0's batch size (FIX-214).
            batches = [t.shape[0] for t, (_, shape) in zip(inputs, expected, strict=True) if shape and shape[0] is None]
            if len(set(batches)) > 1:
                sizes = ", ".join(str(size) for size in batches)
                raise ValueError(f"the inputs of {target} share one batch dimension; got batch sizes {sizes}")
            return runner(*(tensor.contiguous() for tensor in inputs))

        return run

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: NNCheckpoint,
        device: Optional[Devices] = None,
        *,
        module: Optional[torch.nn.Module] = None,
        batch_adapter: Optional[BatchAdapter] = None,
        precision: Optional[PrecisionPolicy] = None,
        exclude_submodules: Sequence[str] = (),
        **model_kwargs: Any,
    ) -> Self:
        """Rebuild a model, replay topology transforms, and load its weights.

        ``exclude_submodules`` names top-level submodules or tensors the
        training run attached to the net that are not part of the rebuilt
        architecture — a JEPA predictor registered as
        ``model.net._jepa_predictor``, or a ``logit_scale`` parameter
        registered on ``model.net``, say — whose weights are left out; every
        other weight still loads strictly. A name the checkpoint does not
        hold raises ``ValueError``; without the option, a strict failure
        names the attached ones and this option.

        Ordinary and legacy FP32 checkpoints have no transforms. Converted
        QAT checkpoints replay their persisted torchao recipe before state
        loading; unsupported recipes fail explicitly rather than constructing
        a model with the wrong topology.

        A registered :class:`~nnx.models.ModelSpec` is rebuilt
        through its factory — an unregistered one raises
        :class:`~nnx.models.MissingModelFactoryError`, and a rebuilt topology
        that differs from the saved weights raises ``ValueError``, both
        before any weight is loaded. A runtime-only module
        (``reconstructible=False``) needs ``module=`` — a module of the same
        topology, into which the weights are loaded. A module with lazy
        layers still to materialize (``nn.LazyLinear`` before its first
        forward) also matches a descriptor taken after materialization: its
        parameter names and shapes are checked against the saved weights,
        and the topology they materialize against the descriptor, before
        any weight loads; the weights then materialize it, as a dry-run
        forward would have. A checkpoint with
        recorded transforms (a QAT
        run, say) holds the transformed module's weights, which give no
        shapes to check: pass a dry-run (materialized) instance for it.

        The precision policy is re-resolved on the destination
        device (the constructor resolves it) — never read from the
        checkpoint's recorded precision — so a policy that device cannot
        run fails here; ``precision=`` replaces the saved policy (and the
        legacy ``mixed_precision`` flag) for this model.
        """
        return cls._rebuild_from_checkpoint(
            checkpoint,
            device,
            module=module,
            batch_adapter=batch_adapter,
            precision=precision,
            exclude_submodules=exclude_submodules,
            rebuild_call="NNModel.from_checkpoint(checkpoint, exclude_submodules={names!r})",
            **model_kwargs,
        )

    @classmethod
    def _rebuild_from_checkpoint(
        cls,
        checkpoint: NNCheckpoint,
        device: Optional[Devices],
        *,
        module: Optional[torch.nn.Module],
        batch_adapter: Optional[BatchAdapter],
        precision: Optional[PrecisionPolicy],
        exclude_submodules: Sequence[str],
        rebuild_call: str,
        **model_kwargs: Any,
    ) -> Self:
        """:meth:`from_checkpoint`, whose attached-submodules hint names
        ``rebuild_call`` — the caller's own entry point (``reconstruct_bundle``
        rebuilds through here)."""
        excluded = _excluded_names(exclude_submodules)
        model_params = checkpoint.model_params if device is None else replace(checkpoint.model_params, device=device)
        if precision is not None:
            model_params = replace(model_params, precision=precision, mixed_precision=False)
        net = model_params.net
        transforms = tuple(getattr(checkpoint, "transforms", ()))
        if isinstance(net, RuntimeModule) and _recipe_transforms(transforms):
            # A recipe is refused on a runtime-only module (FEAT-016); refused
            # before module= is wrapped (or moved), so the caller's module is
            # left exactly as given.
            raise ValueError(
                f"this checkpoint of the runtime-only module {net} records a transformation recipe, which nothing can "
                "replay on a caller-owned module"
            )
        if batch_adapter is not None:
            # Only passed when set: subclasses keep their own constructors.
            model_kwargs["batch_adapter"] = batch_adapter
        if module is not None or isinstance(net, RuntimeModule):
            if not isinstance(net, RuntimeModule):
                raise ValueError(f"module= only applies to runtime-module checkpoints; this one is built from {net}")
            if module is None:
                raise MissingModelFactoryError(
                    f"the checkpoint holds weights of the runtime-only module {net} (reconstructible=False): no "
                    f"factory can rebuild it — pass module= (a {net.module} with the same topology)"
                )
            # #562: the module= rule of NNModel(...), given the saved weights:
            # the constructor checks a lazy module still to materialize
            # against them (a recorded transform's weights fit only the
            # transformed topology), and they materialize it once they load.
            reload = _LAZY_RELOAD.set(
                _LazyReload(
                    net=net,
                    # Read only when a lazy module needs them: the constructor's
                    # own module= refusals come first, as without them.
                    weights=None if transforms else (lambda: _without_submodules(checkpoint.net_state, excluded)),
                    explain_state=lambda error, checked: _attached_submodules_error(
                        error, checked, _without_submodules(checkpoint.net_state, excluded), rebuild_call, excluded
                    ),
                )
            )
            try:
                model = cls(params=model_params, module=module, **model_kwargs)
            finally:
                _LAZY_RELOAD.reset(reload)
        elif isinstance(net, ModelSpec):
            model = cls(params=model_params, **model_kwargs)
        else:
            model = cls(params=model_params, net_params=checkpoint.net_params, **model_kwargs)

        _replay_transforms(model, transforms)
        model._topology_transforms = _canonical_transforms(transforms)
        net_state = _without_submodules(checkpoint.net_state, excluded)
        if not transforms:
            _refuse_unrecorded_recipe_state(net_state, model.net.state_dict())
        if not isinstance(net, Nets):
            try:
                check_state_schema(model.net, net_state, what=f"checkpoint of {net}")
            except ValueError as error:
                explained = _attached_submodules_error(error, model.net, net_state, rebuild_call, excluded)
                if explained is not None:
                    raise explained from error
                raise

        try:
            model.net.load_state_dict(net_state)
        except RuntimeError as error:
            if not transforms and _looks_like_converted_qat_state(net_state):
                raise ValueError(
                    "converted QAT checkpoint lacks reconstruction metadata; "
                    "recreate its torchao topology with the original qat_config and groupsize"
                ) from error
            explained = _attached_submodules_error(error, model.net, net_state, rebuild_call, excluded)
            if explained is not None:
                raise explained from error
            raise
        # #562: the loaded weights finish a lazy module's materialization as a
        # dry run would: the form _match_lazy_module checked it in. For a
        # descriptor taken before materialization (an older checkpoint) the
        # module is then described as it now is. A lazy layer the saved
        # weights leave uninitialized stays.
        if getattr(model, "_lazy", None) is not None:
            plan = _dry_run_materialization(model.net)
            if plan is not None:
                _finish_materialization(plan)
                model._refresh_lazy_descriptor()

        return model

    # ------------------------------------------------------------------
    # HuggingFace Hub integration (inherited save_pretrained / push_to_hub /
    # from_pretrained from PyTorchModelHubMixin dispatch into these two
    # overrides).
    #
    # We override both because NNModel is NOT itself an nn.Module — its
    # weights live on `self.net`, and the default PyTorchModelHubMixin
    # implementation would call `self.state_dict()` and miss them. We
    # also need full control over config.json since the default mixin
    # auto-encoder hits the is_dataclass branch and emits asdict(NNParams)
    # which leaks the internal `_dims` cache and emits raw enums that
    # break JSON. Using the public NNParams.state() / NNModelParams.state()
    # round-trip keeps the on-Hub config compatible with NNRun's
    # hash-grouping form.
    # ------------------------------------------------------------------

    def save_pretrained(self, save_directory, *args: Any, **kwargs: Any) -> Any:
        """Hub save (``huggingface_hub.PyTorchModelHubMixin.save_pretrained``).

        Everything ``from_pretrained`` could not rebuild is refused before
        any file or directory is written: a runtime-only module, which has no
        factory to rebuild it from (:class:`~nnx.models.MissingModelFactoryError`),
        and, with ``ValueError``, quantized tensor subclasses, unrecorded
        surgery (a topology other than the descriptor plus its recorded
        ``nnx.transforms`` recipe), and a recorded topology transform NNx
        cannot replay from data — anything but a recipe operation of a known
        version or a torchao QAT conversion, such as a callback's own
        train-end transform (the error names its index and id), as
        ``nnx.bundles.export_bundle`` refuses. Top-level submodules or
        tensors attached to the net beside an unchanged base (a JEPA
        predictor, a ``logit_scale``) are saved; ``from_pretrained`` leaves
        them out through ``exclude_submodules``.

        A symlink where one of the saved files goes is replaced, never
        written through; any other non-regular file there (a directory,
        FIFO, socket or device, or a symlink to one) is refused with
        ``OSError`` before any file moves in. An existing ``README.md`` is
        kept, whatever it is. Each file is flushed to stable storage before
        it moves in, and the directory after the last move.

        The save is staged in a hidden ``.nnx-hub-*`` directory inside
        ``save_directory`` (inside the directory a symlink names) and its
        files move in only once it has succeeded: the weights (with
        ``tokenizer.json`` and a new ``README.md``) first, then
        ``config.json``, then ``nnx_hub_manifest.json``; a ``tokenizer.json``
        an earlier NNx save wrote and this save does not produce is removed
        last, and only if it is unchanged. Staging inside the directory keeps
        every move on one filesystem, so ``save_directory`` can be a mount
        point, and only that directory needs to be writable. A refused save,
        or one that fails before files move, leaves the previous artifact
        intact, and no directory when this call created ``save_directory``.
        One interrupted while moving leaves files of both saves beside the
        previous manifest, which ``from_pretrained`` refuses to load; save
        again to repair the directory. The moves are not one atomic step. A
        save killed part-way can leave the hidden ``.nnx-hub-*`` directory
        inside ``save_directory``; remove it before uploading the directory."""
        self._refuse_unloadable_hub_artifact("save_pretrained refused before writing anything")
        target = Path(save_directory)
        if kwargs.get("push_to_hub") and kwargs.get("repo_id") is None:
            # huggingface_hub names the repository after the directory it saves into: the staging one is not that.
            kwargs["repo_id"] = target.name
        created = not target.exists()
        target.mkdir(parents=True, exist_ok=True)
        # Every file below is staged in, and moved into, the directory the path resolves to: a symlink to a
        # directory on another filesystem is followed first (FIX-213).
        final = target.resolve()
        # The whole save is staged inside the target and moved in only once it has succeeded: huggingface_hub
        # unlinks config.json before it writes the files, so a save refused or failed in place would leave the
        # previous artifact without its config. Staged inside, not beside: every move stays on one filesystem (the
        # target can be a mount point) and only the target needs to be writable (FIX-213).
        staging = tempfile.mkdtemp(prefix=".nnx-hub-", dir=str(final))
        complete = False
        try:
            result = super().save_pretrained(staging, *args, **kwargs)
            produced = os.listdir(staging)
            for name in produced:  # every destination before the first move, and before the manifest is read (FIX-225)
                if name != "README.md":  # an existing model card is kept, whatever it is
                    _atomic_io.refuse_non_regular(final / name)
            # A tokenizer.json an earlier NNx save wrote goes when this save writes none, but only once the new manifest
            # is in place (removed earlier, a failed move would leave the previous artifact without a file its manifest
            # lists), and only while the file still has the digest that manifest lists: otherwise it is the user's.
            previous = _previous_hub_files(final)
            stale_tokenizer = (
                previous.get(_HUB_TOKENIZER_FILENAME)
                if previous is not None and _HUB_TOKENIZER_FILENAME not in produced
                else None
            )
            # config.json, then the manifest, move last: an interrupted move leaves the previous manifest beside files
            # it no longer matches, which a load refuses rather than reading a mix of two saves. Each file is flushed
            # and keeps the bits of the file it replaces; the directory is flushed after the last move (FIX-226).
            # huggingface_hub does not overwrite an existing model card.
            kept = {"README.md"} if (final / "README.md").exists() else set()
            _atomic_io.publish_staged(staging, str(final), order=_HUB_MOVE_ORDER, skip=kept)
            if stale_tokenizer is not None:
                _remove_if_unchanged(final / _HUB_TOKENIZER_FILENAME, stale_tokenizer)
            complete = True
            return result
        finally:
            shutil.rmtree(staging, ignore_errors=True)
            if created and not complete:
                # A failed first save leaves no directory behind. rmdir removes only an empty one, so files that
                # had already moved in stay.
                with contextlib.suppress(OSError):
                    final.rmdir()

    def push_to_hub(self, repo_id: str, *args: Any, **kwargs: Any) -> Any:
        """Hub upload (``huggingface_hub.PyTorchModelHubMixin.push_to_hub``):
        :meth:`save_pretrained` into a temporary directory, uploaded to
        ``repo_id``. Whatever :meth:`save_pretrained` refuses is refused
        before the repository is created or anything is uploaded."""
        self._refuse_unloadable_hub_artifact(
            "push_to_hub refused before creating the repository or uploading anything", operation="push_to_hub"
        )
        return super().push_to_hub(repo_id, *args, **kwargs)

    def _refuse_unloadable_hub_artifact(self, refused: str, operation: str = "save_pretrained") -> None:
        """Refuse a model whose Hub artifact ``from_pretrained`` could not
        rebuild, before anything is written (``refused`` prefixes the
        ``ValueError``s)."""
        self._require_portable(operation)
        state = self.net.state_dict()  # one snapshot for every check below
        # First: the checks below read every tensor's shape, which a nested tensor does not have, and a meta
        # tensor passes them all and fails only once the repository or the staging directory exists (FIX-223).
        _refuse_non_dense_state(state, operation="Hugging Face Hub export")
        # A quantized tensor subclass (torchao int8 weights) has no plain
        # storage for safetensors: refuse before the directory exists.
        quantized = sorted(
            name
            for name, tensor in state.items()
            if isinstance(tensor, torch.Tensor) and type(tensor) not in (torch.Tensor, torch.nn.Parameter)
        )
        if quantized:
            raise ValueError(
                f"{refused}: {quantized[:3]} hold quantized tensor subclasses, which a safetensors artifact cannot "
                "store; save the float model instead"
            )
        transforms = tuple(self._topology_transforms)
        unportable = _unportable_transform(transforms)
        if unportable is not None:
            # #509: from_pretrained would replay it before loading any tensor
            # and fail — strict or not.
            raise ValueError(
                f"{refused}: {unportable}; from_pretrained replays only operations NNx rebuilds from data "
                "(nnx.transforms recipe operations, a torchao QAT conversion) — keep this model in its run's "
                "pickle checkpoints"
            )
        if not transforms or all(_replayable(t) for t in transforms):
            # The artifact rebuilds the descriptor plus its recorded recipe:
            # one whose topology differs (unrecorded surgery: a LoRA / IA3
            # wrap, a widen) would fail only when someone loads it. A
            # train-end transform (QAT) rebuilds its own topology. A wholly
            # new top-level submodule or tensor (a JEPA predictor, a
            # logit_scale) is not drift: loading names exclude_submodules
            # for it.
            drift = None if not transforms and self._only_attached_submodules(state) else self._topology_drift()
            if drift is not None:
                raise ValueError(f"{refused}: {drift}")
        # Last, as it was when _save_pretrained ran after these: a non-tensor entry must be refused before
        # create_repo (push_to_hub) or any file is written, and checking it copies no tensor.
        _refuse_non_tensor_state(state, operation="Hugging Face Hub export")
        # FIX-159: the same tensor names in different code (a parameter-free layer swap) would reload silently.
        types = self._module_type_drift()
        if types is not None:
            raise ValueError(f"{refused}: {types}")
        hooks = self._live_hook_problems()
        if hooks is not None:
            raise ValueError(f"{refused}: {hooks}")

    def _only_attached_submodules(self, state: Optional[Mapping[str, Any]] = None) -> bool:
        """The live state is the base exactly, plus tensors under top-level
        submodules the base does not have, or top-level tensors it does not
        have (attached auxiliaries: ``exclude_submodules`` names either).
        ``state`` is the net's state dict when the caller has read it already."""
        base = self._base_state()
        if base is None:
            return False
        live = {
            name: tuple(tensor.shape)
            for name, tensor in (self.net.state_dict() if state is None else state).items()
            if torch.is_tensor(tensor)
        }
        extra = set(live) - set(base)
        base_tops = {name.split(".", 1)[0] for name in base}
        return (
            bool(extra)
            and set(base) <= set(live)
            and all(name.split(".", 1)[0] not in base_tops for name in extra)
            and all(shape is None or live[name] == tuple(shape) for name, shape in base.items())
        )

    def _require_portable(self, operation: str) -> None:
        net = self.params.net
        if isinstance(net, RuntimeModule):
            raise MissingModelFactoryError(
                f"{operation} needs a rebuildable module, but {net} is runtime-only (reconstructible=False); "
                "register a model factory (nnx.models.register_model_factory) and build the model from a "
                "ModelSpec to save it portably"
            )

    def _save_pretrained(self, save_directory) -> None:
        """Write the network weights + params config under ``save_directory``.

        Dispatched-to by :meth:`PyTorchModelHubMixin.save_pretrained`. The
        on-disk layout is the canonical Hub layout:

          - ``model.safetensors`` — ``self.net.state_dict()`` as safetensors.
          - ``config.json`` — ``{"net_params": <state>, "params": <state>}``,
            using the same ``.state()`` form NNRun uses for hashing.
          - ``nnx_hub_manifest.json`` — the SHA-256 and byte size of the files
            above (and ``tokenizer.json`` when one is written), written last.

        :meth:`PyTorchModelHubMixin.save_pretrained` additionally writes a
        ``README.md`` model card via ``generate_model_card()``; that's
        emitted on top of these files by the base implementation, and the
        manifest does not list it.
        """
        # Repeated from save_pretrained on purpose: huggingface_hub calls this hook, and a caller can call it
        # directly, without save_pretrained's refusals.
        self._require_portable("save_pretrained")
        save_file = require("safetensors.torch", "save_pretrained").save_file

        save_dir = Path(save_directory)
        save_dir.mkdir(parents=True, exist_ok=True)

        # Detach + contiguous + clone matches the hygiene NNCheckpoint
        # applies on its safetensors path: drop autograd hooks, ensure
        # C-contiguous storage, and BREAK STORAGE SHARING — safetensors
        # rejects tied tensors (tok_embed/lm_head share storage on every
        # default TransformerNN), and .contiguous() is a no-op on an
        # already-contiguous shared view. load_state_dict reassembles the
        # tie on reload by copying both identical keys into the shared
        # parameter.
        tensors = _tensor_state_dict(self.net.state_dict(), operation="Hugging Face Hub export")
        # The weights are written to a partial file and renamed into place, so an
        # interrupted export never leaves a truncated weights file under the final name.
        weights_path = save_dir / _HUB_MODEL_FILENAME
        with _atomic_io.partial_file(weights_path) as partial:
            # safetensors renames its own 0600 temporary file over the partial: the weights get the partial's mode
            # back, the one config.json and the manifest get (FIX-182)
            _atomic_io.save_safetensors(save_file, tensors, partial)

        config: dict[str, Any] = {
            "params": self.params.state(),
            "transforms": [transform.state() for transform in self._topology_transforms],
        }
        if self.net_params is not None:
            # A registered ModelSpec is fully described by `params.net`.
            config["net_params"] = self.net_params.state()
        config.update(self._hub_reconstruction_config(save_dir))
        # Explicit utf-8 — Hub config files round-trip through HuggingFace's
        # repo download path and can be read on any platform; relying on
        # the host locale's default encoding could mis-encode unicode
        # paths or non-ASCII tokenizer names round-tripped via
        # `params.state()`.
        _atomic_io.atomic_write_text(
            str(save_dir / _HUB_CONFIG_FILENAME),
            json.dumps(config, sort_keys=True, indent=2),
            plain_mode=True,  # the mode a plain write gives
            full_flush=True,
        )
        # Last: the files it lists (weights, config, tokenizer) are all written.
        _write_hub_manifest(save_dir)

    def _hub_reconstruction_config(self, save_directory) -> dict[str, Any]:
        """Persist subclass-owned artifacts and return their config fragment."""
        return {}

    @classmethod
    def _hub_reconstruction_kwargs(cls, config: Mapping[str, Any], config_directory) -> dict[str, Any]:
        """Rebuild subclass constructor arguments from a Hub artifact."""
        return {}

    @classmethod
    def _from_pretrained(
        cls,
        *,
        model_id: str,
        revision=None,
        cache_dir=None,
        force_download: bool = False,
        local_files_only: bool = False,
        token=None,
        map_location: str = "cpu",
        strict: bool = True,
        precision: Optional[PrecisionPolicy] = None,
        exclude_submodules: Sequence[str] = (),
        **model_kwargs,
    ) -> NNModel:
        """Rebuild an NNModel from a save_pretrained directory or Hub repo.

        Dispatched-to by :meth:`PyTorchModelHubMixin.from_pretrained`,
        which handles the remote-download path before calling this. Local
        paths skip the download. Either way, we verify
        ``nnx_hub_manifest.json`` (a directory without one loads with a
        ``UserWarning``), rebuild the net params with
        ``NNParams.resolve_from_state`` and ``NNModelParams`` with
        ``from_state``, check the declared shapes against the weights'
        header on the meta device (for a built-in net whose constructor
        runs there), then build ``self.net`` and load ``model.safetensors``
        into it.

        ``map_location`` (default CPU) is forwarded as the safetensors
        ``device=`` and becomes the model's ``NNModelParams.device``, so a
        model saved on a GPU or MPS reloads on the CPU unless asked. ``strict`` is forwarded to ``load_state_dict``; it
        defaults to True because the net is instantiated from the same
        config the weights were saved with, so any key mismatch indicates
        a corrupted or hand-edited artifact. Unrecognized ``model_kwargs``
        raise instead of being silently dropped — NNModel reconstructs
        entirely from ``config.json``.

        FEAT-028: the saved precision policy is re-resolved on the
        ``map_location`` device, never taken from saved metadata;
        ``precision=`` replaces it (and the legacy ``mixed_precision`` flag).

        FEAT-047: ``exclude_submodules`` names top-level submodules or
        tensors saved with the net that are not part of the rebuilt
        architecture — a JEPA predictor registered as
        ``model.net._jepa_predictor``, or a ``logit_scale`` parameter
        registered on ``model.net`` (#509), say — whose weights are left out;
        every other key still loads under ``strict`` (unlike
        ``strict=False``, a missing weight is still refused). A name the
        saved weights do not hold raises ``ValueError``; without the option,
        a strict failure names the attached ones and this option.
        """
        # The mixin inspects NNModel.__init__'s signature and auto-injects
        # matching config.json entries ("net_params"/"params") as kwargs.
        # Both are rebuilt from config.json below via from_state — the
        # raw dicts are dropped knowingly. Anything else is a caller
        # error (a typo'd knob would otherwise vanish silently).
        # The mixin injects only absent keys, so another value came from the
        # caller and would be dropped silently: refuse it (here by type, and
        # once config.json is read, by value).
        passed: dict[str, Any] = {}
        for key, injected in (
            ("net_params", Mapping),
            ("params", Mapping),
            ("tokenizer", Mapping),
            ("transforms", list),
        ):
            value = model_kwargs.pop(key, None)
            if value is not None:
                passed[key] = value
            if value is not None and not isinstance(value, injected):
                raise TypeError(
                    f"from_pretrained got {key}={type(value).__name__}: the model is rebuilt from the repo's "
                    "config.json, so it cannot be overridden here"
                )
        # FEAT-006: a runtime-only adapter for a registered module's batches.
        batch_adapter = model_kwargs.pop("batch_adapter", None)
        if (
            os.path.isdir(model_id)
            and not os.path.exists(os.path.join(model_id, _HUB_CONFIG_FILENAME))
            and os.path.exists(os.path.join(model_id, "bundle.json"))
        ):
            raise ValueError(
                f"{model_id!r} is an NNx run bundle, not a Hugging Face Hub distribution; rebuild it with "
                "nnx.bundles.reconstruct_bundle"
            )
        if model_kwargs:
            raise TypeError(
                f"from_pretrained got unexpected model kwargs {sorted(model_kwargs)!r} — "
                "NNModel reconstructs entirely from the repo's config.json."
            )
        load_file = require("safetensors.torch", "from_pretrained").load_file

        if os.path.isdir(model_id):
            config_path = os.path.join(model_id, _HUB_CONFIG_FILENAME)
            weights_path = os.path.join(model_id, _HUB_MODEL_FILENAME)
        else:
            from huggingface_hub import snapshot_download

            snapshot_path = snapshot_download(
                repo_id=model_id,
                revision=revision,
                cache_dir=cache_dir,
                force_download=force_download,
                token=token,
                local_files_only=local_files_only,
            )
            config_path = os.path.join(snapshot_path, _HUB_CONFIG_FILENAME)
            weights_path = os.path.join(snapshot_path, _HUB_MODEL_FILENAME)

        # Every file the manifest lists is verified before anything is read from it or built.
        listed = _verify_hub_manifest(os.path.dirname(config_path), model_id)
        with open(config_path, encoding="utf-8") as f:
            # The strict parse: a duplicate key or NaN would otherwise load silently (last key wins).
            config = parse_json(f.read(), "config.json", ValueError, max_depth=MAX_JSON_DEPTH)
        overridden = sorted(key for key, value in passed.items() if value != config.get(key))
        if overridden:
            raise TypeError(
                f"from_pretrained got {', '.join(overridden)} that differ from the repo's config.json: the model is "
                "rebuilt from config.json, so they cannot be overridden here"
            )
        if listed is not None:
            declared = config.get("tokenizer")
            tokenizer_name = declared.get("filename") if isinstance(declared, Mapping) else None
            if isinstance(tokenizer_name, str) and tokenizer_name not in listed:
                raise ValueError(
                    f"{model_id!r}: the config declares the tokenizer {tokenizer_name!r}, which "
                    f"{_HUB_MANIFEST_FILENAME} does not list; refusing to load it"
                )
        # We accept either form for back-compat with any future config
        # writer: nested under {"net_params": ..., "params": ...} (what
        # _save_pretrained writes today) or flat at the top level. The
        # nested form takes precedence.
        net_params_state = config.get("net_params", config)
        model_params_state = config.get("params", config)

        params = NNModelParams.from_state(model_params_state)
        net_params: Optional[NNParams] = None
        if isinstance(params.net, RuntimeModule):
            raise MissingModelFactoryError(
                f"{model_id!r} describes the runtime-only module {params.net} (reconstructible=False); "
                "it cannot be rebuilt"
            )
        if isinstance(params.net, ModelSpec):
            # Fail before anything is built when the factory is unknown.
            from ..models import resolve_model_factory

            resolve_model_factory(params.net)
        else:
            # resolve_from_state dispatches transformer configs to
            # NNTransformerParams so LM models round-trip through the Hub.
            net_params = NNParams.resolve_from_state(net_params_state)
        try:
            torch_load_device = torch.device(map_location)
            load_device = Devices(torch_load_device.type)
        except (TypeError, ValueError) as e:
            raise ValueError(f"unsupported Hub map_location {map_location!r}") from e
        if torch_load_device.index is not None:
            raise ValueError(f"indexed Hub map_location is unsupported: {map_location!r}")
        params = replace(params, device=load_device)
        if precision is not None:
            params = replace(params, precision=precision, mixed_precision=False)

        transforms = tuple(NNCheckpointTransform.from_state(item) for item in config.get("transforms", []))
        excluded = _excluded_names(exclude_submodules)
        call = "NNModel.from_pretrained(model_id, exclude_submodules={names!r})"
        # The declared shapes are checked against the weights' header before the network is allocated.
        _refuse_shapes_before_build(weights_path, net_params, params, transforms, excluded, strict, call)
        reconstruction_kwargs = cls._hub_reconstruction_kwargs(config, os.path.dirname(config_path))
        if batch_adapter is not None:
            reconstruction_kwargs["batch_adapter"] = batch_adapter
        model = cls(net_params=net_params, params=params, **reconstruction_kwargs)
        _replay_transforms(model, transforms)
        model._topology_transforms = _canonical_transforms(transforms)
        state_dict = _without_submodules(load_file(weights_path, device=str(torch_load_device)), excluded)
        _load_hub_state(
            model.net,
            state_dict,
            net_params=net_params,
            params=params,
            transforms=transforms,
            excluded=excluded,
            strict=strict,
            call=call,
            before_build=False,
        )
        return model

    def freeze(self, *patterns: str) -> int:
        """Freeze parameters under ``self.net`` matching any of ``patterns``
        (fnmatch globs against the dotted parameter name). Returns the
        number of parameters newly frozen.

        Convenience wrapper around :func:`nnx.finetune.freezing.freeze`
        — use the standalone function when freezing a module that isn't
        ``self.net`` (e.g., a custom decoder hanging off this model).
        """
        from ..finetune.freezing import freeze as _freeze

        return _freeze(self.net, *patterns)

    def unfreeze(self, *patterns: str) -> int:
        """Mirror of :meth:`freeze` — set ``requires_grad=True`` on
        matching parameters."""
        from ..finetune.freezing import unfreeze as _unfreeze

        return _unfreeze(self.net, *patterns)

    def export_state_dict(self, path: str) -> str:
        """Save just ``self.net.state_dict()`` to ``path``.

        The file is a plain ``torch.save`` of a state-dict — loadable by
        any torch consumer without nnx installed, and by
        :func:`nnx.finetune.load_pretrained` for the fine-tuning round-trip.
        Companion to the NNCheckpoint format, which carries the params +
        idp wrapper alongside the weights; ``export_state_dict`` strips
        all of that and leaves just the weights. It records no
        transformation recipe (``nnx.transforms``): it cannot
        rebuild a recipe's topology alone — materialize the recipe on a
        fresh model before loading it, or keep a checkpoint or
        ``save_pretrained`` artifact, which carry the recipe.

        Returns ``path`` so calls can be chained.
        """
        # Written beside ``path`` and renamed onto it only once complete: torch.save opens its target with "wb",
        # so a failed export would otherwise truncate an earlier export at the same path.
        with _atomic_io.partial_file(path) as partial:
            torch.save(self.net.state_dict(), partial)
        return path

    def train(
        self,
        params: NNTrainParams,
        callbacks: Optional[list[CallbackLike]] = None,
        train_step_fn: Optional[TrainStepFn] = None,
        eval_step_fn: Optional[EvalStepFn] = None,
        salt: Optional[str] = None,
        components: Optional[list[Any]] = None,
        objective: Optional[Callable[[Any], Any]] = None,
        provenance: Optional[ExperimentManifest] = None,
        history: Optional[HistoryJournal] = None,
        compile: Optional[CompileSpec] = None,
        distributed: Optional[Any] = None,
    ) -> NNRun:
        """Train the model and return its persisted run history.

        Args:
            params: Required loaders, optimizer/scheduler configuration,
                epoch count, persistence controls, and optional resume source.
            callbacks: Lifecycle callbacks invoked around training and epochs.
            train_step_fn: Optional per-batch override; the default performs
                supervised forward, loss, backward, and optimizer stepping.
            eval_step_fn: Optional once-per-epoch validation override that
                receives the complete validation loader.
            salt: Optional string folded into the run.id hash so identical
                (model, net, train) configs run as distinct experiments
                without altering modeled params. ``None`` (the default)
                preserves existing run.id hashes exactly.
            components: Extra checkpointable components
                (:class:`~nnx.StatefulComponent`) whose state is saved with
                every checkpoint and restored on a stateful warm resume.
                Callbacks and step functions that implement the protocol
                (``EarlyStopping``, the JEPA step) are registered
                automatically; names must be unique.
            objective: Optional objective (``nnx.objectives``) —
                a callable returning loss terms with explicit denominators.
                NNx's shared update engine then owns backward,
                accumulation (``accumulate_grad_batches``, exact for uneven
                microbatches and masks), mixed precision, clipping and the
                optimizer step, firing ``Callback.on_optimizer_update`` once
                per committed update. Mutually exclusive with
                ``train_step_fn``.
            provenance: Optional :class:`~nnx.provenance.ExperimentManifest`
                — the declared intent. The fit records it
                (``runs/<id>/provenance.json``, with its fingerprint) and a
                fresh attempt (``attempt.json``: parent attempt and
                checkpoint generation on resume; final status and last
                committed checkpoint). Never part of the run id.
            history: Optional :class:`~nnx.history.HistoryJournal`:
                keep only its ``retention`` most recent records
                in memory (``ctx.idps``, the returned ``NNRun.idps``) and
                append every record once to ``runs/<id>/history/`` instead
                of rewriting ``idps.csv`` each epoch. ``None`` (the default)
                keeps the eager in-memory list and CSV. Never part of the
                run id.
            compile: Optional :class:`~nnx.compilation.CompileSpec`:
                run the FP32 or BF16 forward of the built-in step or an
                objective (and the fit's validation) through
                ``torch.compile``. The wrapper is built per call beside
                ``model.net``, never assigned to it, so checkpoints, export
                and optimizers see the eager module. Refused, before any run
                is reserved, with a custom ``train_step_fn``, a graph or
                custom net, FP16, or a topology-changing callback (QAT).
                ``NNRun.compile`` records the request and what took effect.
                ``None`` (the default) trains eagerly. Never part of the run
                id.
            distributed: Optional :class:`nnx.distributed.DDP`:
                train data-parallel over the process group ``torchrun``
                started (``nnx.distributed.init_process_group()``), with
                ``nnx.distributed.train_loader`` / ``validation_loader``
                partitions. Each update equals a single process training on
                the ranks' union batch; records are global and identical on
                every rank; only the writer rank holds the lease and writes
                artifacts, and every rank returns the same run. FP32, the
                default steps and one node only — refused, on every rank
                together, before any run is reserved otherwise. Never part
                of the run id.

        Returns:
            The completed :class:`NNRun`, persisted with run metadata,
            iteration history, and configured checkpoints under
            ``<cwd>/runs/<run.id>/``. The printed completion line names
            ``runs/<id>`` relative to the working directory: a display path
            with no absolute prefix, so captured notebook output stays
            portable; it is not artifact provenance.

        Raises:
            ValueError: If required training inputs are missing or invalid,
                the model is fully frozen, or resume state is incompatible.
                A misconfigured link-task validation raises ``LinkTaskError``
                before any run is reserved: a link ``val_loader`` that is not
                ``'val'`` or is built on another split, a val split beyond the
                evaluator's ``max_candidates``, or a link predictor with a
                ``val_loader`` but without ``eval_step_fn=task.eval_step()``.
            RunExistsError: If the content-addressed run already exists and
                ``overwrite_existing`` is false (a ``FileExistsError``).
            FloatingPointError: If the default step encounters non-finite loss.

        The run lease prevents another process using ``overwrite_existing``
        from deleting or interleaving artifacts until final persistence ends.
        """
        from ..objectives import _check_objective_run, _check_update_owner, _objective_identity

        # Checked before anything else: one owner per optimizer update.
        _check_update_owner(train_step_fn, objective)
        if distributed is None:
            from ..distributed import _refuse_multi_rank

            # Under torchrun without DDP() every rank would train its own copy
            # into the same run directory.
            _refuse_multi_rank("NNModel.train() without distributed=DDP()")
            # nnx.distributed.writer_only(...) without DDP: simply built, so
            # every later check sees the real callback (FEAT-030).
            callbacks = _writer_owned_callbacks(callbacks)
        _check_provenance(provenance)
        _check_history(history, callbacks)
        # NNx owns the update with the default step or an objective.
        _topology_preflight(self, nnx_updates=train_step_fn in (None, default_train_step))
        if params is None:
            raise ValueError("train params must be non-None")
        self._check_task_preflight(objective if objective is not None else train_step_fn)
        # FEAT-028: the precision policy is resolved once, before any run is
        # reserved; the loop, validation and prediction reuse it.
        precision = self._precision_for_training(train_step_fn)
        _monitoring_preflight(
            self,
            metrics=params.metrics,
            monitor=params.monitor,
            callbacks=callbacks,
            default_train_step=objective is None and train_step_fn in (None, default_train_step),
            default_eval_step=eval_step_fn is None,
            has_val_loader=params.val_loader is not None,
            owner="NNTrainParams",
        )
        # NNx's own eval steps (nnx.streaming.streaming_eval_step) check what
        # they can compute before any run is reserved or loader read.
        if params.val_loader is not None and _is_streaming_eval_step(eval_step_fn):
            from ..streaming import _streaming_preflight

            _streaming_preflight(self, params)
        if params.val_loader is not None:
            from ..link_tasks import _link_eval_preflight

            # ... as does a link task's evaluator (task.eval_step()): its role,
            # split and max_candidates refusals, and a link predictor's
            # default evaluate path, which refuses every batch (#548).
            _link_eval_preflight(
                self,
                params.val_loader,
                eval_step_fn,
                default_train_step=objective is None and train_step_fn in (None, default_train_step),
            )
        if params.train_loader is None:
            raise ValueError(
                "params.train_loader is required — set it directly or via with_train_loader(...) before train()."
            )
        if params.optim is None or not params.optim.is_valid():
            raise ValueError(f"train params has an invalid optim config: {params.optim!r}")
        if not any(p.requires_grad for p in self.net.parameters()):
            raise ValueError(
                "model has no trainable parameters — did you freeze('*')? Unfreeze something before train()."
            )

        if params.resume_epochs == "planned" and params.resume_from_run_id is None:
            raise ValueError(
                "resume_epochs='planned' continues a run's plan: set resume_from_run_id (it does nothing on a "
                "fresh run)"
            )
        if params.seed is not None:
            from ..seeding import _set_seed

            _set_seed(params.seed, determinism=params.determinism)

        from ..optimizers import build_optimizer

        # Build the optimizer before any run directory exists: a registered
        # factory that is unknown, or that returns something other than an
        # optimizer over exactly the resolved parameters, fails here with no
        # run reserved (nnx.optimizers.build_optimizer is the shared hook).
        optimizer = build_optimizer(self.net, params.optim)
        if objective is not None:
            # FEAT-040: an objective refuses what it cannot train (say, a JEPA
            # predictor the optimizer does not own) before any run exists.
            _check_objective_run(
                objective,
                self,
                optimizers={"default": optimizer},
                callbacks=callbacks,
                accumulate_grad_batches=params.optim.accumulate_grad_batches,
            )
        # The fp16 scaler, through the override hook and checked against the
        # policy (FEAT-028) before any run is reserved.
        scaler = self._build_grad_scaler()
        _check_scaler_hook(precision, scaler, self.device.type)
        # FEAT-029: a compile request is checked (scope, backend) before any
        # run is reserved; the wrapper itself compiles lazily, on first use.
        compile_holder = _CompileHolder(_compile_session(self, compile, train_step_fn, callbacks, precision))
        # FEAT-030: a DDP request is checked on every rank together (scope,
        # partitions, callbacks), then the DDP wrapper is built collectively.
        ddp_session, callbacks = _distributed_session(
            self,
            distributed,
            params=params,
            callbacks=callbacks,
            train_step_fn=train_step_fn,
            eval_step_fn=eval_step_fn,
            objective=objective,
            precision=precision,
            history=history,
            compile=compile,
        )
        with contextlib.ExitStack() as stack:
            if ddp_session is not None:
                # The wrapper does not outlive train(), however it ends: the
                # fit, or a failure before it (#478, #539).
                stack.callback(ddp_session.release)
            run = NNRun(
                train=params,
                model=self.params,
                net=self.net_params,
                salt=salt,
                transforms=_recipe_transforms(self._topology_transforms),  # FEAT-016: part of the run id when present
                objective=None if objective is None else _objective_identity(objective),  # FIX-161
            )
            if ddp_session is None:
                stack.enter_context(run.writable_lease(overwrite=params.overwrite_existing))
            else:
                from ..distributed import collectively

                # Only the writer rank holds the lease; every rank learns
                # whether it got it.
                with collectively("reserving the run"):
                    if ddp_session.writer:
                        stack.enter_context(run.writable_lease(overwrite=params.overwrite_existing))
            stack.enter_context(_compiling(self, compile_holder.session))
            stack.enter_context(_distributing(self, ddp_session))
            replica = ddp_session is not None and not ddp_session.writer
            fitted = _with_attempt(
                run,
                None if replica else provenance,  # the writer records the attempt
                params,
                execution=compile_holder.record,
                # #540: the writer's attempt start is agreed; a failed write stops every rank.
                starting=(
                    contextlib.nullcontext
                    if ddp_session is None
                    else functools.partial(_collectively, "starting the provenance attempt")
                ),
                fit=lambda: self._train_impl(
                    params=params,
                    run=run,
                    optimizer=optimizer,
                    callbacks=callbacks,
                    train_step_fn=train_step_fn,
                    eval_step_fn=eval_step_fn,
                    components=components,
                    objective=objective,
                    history=history,
                    precision=precision,
                    scaler=scaler,
                ),
            )
            if ddp_session is not None:
                # Every rank returns the same run: the writer's provenance too.
                records = ddp_session.gather(fitted.provenance if ddp_session.writer else None)
                fitted = fitted.with_provenance(records[ddp_session.spec.writer_rank])
            return fitted

    def _precision_for_training(self, train_step_fn: Optional[TrainStepFn]) -> ResolvedPrecision:
        """Resolve the run's precision (FEAT-028) — afresh, so the record
        carries TF32 as it is now — and refuse a step function that cannot
        apply a reduced precision (the built-in imperative paradigm steps,
        which run in full precision) before any work is done."""
        # A custom step receives the precision (ctx.precision) but applies it
        # itself: the record claims training only where NNx applies it.
        trained = (_PRECISION_TRAIN,) if train_step_fn is None or train_step_fn is default_train_step else ()
        precision = self._resolve_run_precision((*trained, _PRECISION_EVALUATE, _PRECISION_PREDICT))
        _check_step_precision(train_step_fn, precision)
        return precision

    def _resolve_run_precision(self, covers: tuple[str, ...]) -> ResolvedPrecision:
        """Resolve the policy afresh for a run (TF32 as it is now), scoped to
        the surfaces the run applies it to — the legacy flag keeps its
        training-only scope — and cache it for evaluation and prediction
        (shared by ``NNModel.train`` and ``Trainer.train``)."""
        precision = resolve_precision(self.params, self.device)
        if precision.source != "legacy":
            precision = precision.scoped(covers)
        self._precision = (_precision_key(self.params, self.device), precision)
        return precision

    def _train_impl(
        self,
        params: NNTrainParams,
        run: NNRun,
        optimizer: torch.optim.Optimizer,
        callbacks: Optional[list[CallbackLike]] = None,
        train_step_fn: Optional[TrainStepFn] = None,
        eval_step_fn: Optional[EvalStepFn] = None,
        components: Optional[list[Any]] = None,
        objective: Optional[Callable[[Any], Any]] = None,
        history: Optional[HistoryJournal] = None,
        *,
        precision: ResolvedPrecision,
        scaler: Optional[Any],
    ) -> NNRun:
        """Run the training loop and return the resulting NNRun.

        Args:
            params: dataloaders + optim + scheduler + epochs + seed. The
                train_loader is required; val_loader is optional (skips the
                per-epoch evaluation when absent).
            callbacks: optional list of `Callback` instances (or legacy
                `Callable[[List[IDP]], None]` for back-compat). Each hook
                runs at the documented lifecycle point (on_train_begin,
                on_epoch_begin/end, on_train_end).
            train_step_fn: optional override for the per-batch training
                step. When None (default), runs `default_train_step` —
                supervised forward → loss_fn(net(X), Y) → backward → step.
            eval_step_fn: optional override for the per-epoch VALIDATION
                pass (#86), symmetric with train_step_fn. When set (and a
                val_loader is present), each epoch calls
                ``eval_step_fn(EvalStepContext(...))`` under no-grad in eval mode and
                records its EDP as val_edp — instead of the built-in
                classification ``evaluate()`` (which argmaxes logits and is
                meaningless for LM/DPO/regression val). When None (default),
                behavior is unchanged. Ignored when val_loader is None.
                The hook owns iteration and aggregation across the complete
                validation loader carried by `EvalStepContext`. See
                `docs/concepts.md` and `examples/26_custom_eval_step.py`.

        Returns:
            An `NNRun` with per-iteration `idps`, persisted under
            `runs/<run.id>/` along with per-tag checkpoints. The same
            object is returned with the in-memory idps list attached.

        Raises:
            ValueError: if `params` is None, `params.train_loader` is
                None, or `params.optim` is invalid.
            FloatingPointError: from `default_train_step` if training
                loss becomes non-finite (custom `train_step_fn` hooks are
                responsible for their own divergence checks).
        """
        assert params.train_loader is not None
        train_loader = params.train_loader
        validate: bool = params.val_loader is not None
        compile_session = self._compile_session  # FEAT-029: None for an eager fit
        ddp = self._ddp_session  # FEAT-030: None for a single-process fit
        writes = ddp is None or ddp.writer  # only the writer rank persists anything
        from ..optimizers import optimizer_factory_state

        # FEAT-005: checkpointable components — callbacks, the step functions
        # and explicit ones — are registered (names checked for uniqueness)
        # before anything is restored or trained.
        normalized_callbacks = self._normalize_callbacks(callbacks)
        registry = ComponentRegistry.discover(
            normalized_callbacks, train_step_fn, eval_step_fn, objective, explicit=list(components or [])
        )
        # FEAT-003: declared metrics and the run's monitor (validated in
        # train()); the whole-epoch summary is kept when anything monitors.
        monitor = params.monitor.resolve(params.metrics) if params.monitor is not None else None
        tracker = MonitorTracker(monitor, warn_missing=True) if monitor is not None else None
        if tracker is not None:
            # Its best continues across a stateful resume (component state).
            registry.register(tracker)
        summarize = (
            bool(params.metrics)
            or monitor is not None
            or any(isinstance(getattr(cb, "monitor", None), MonitorSpec) for cb in normalized_callbacks)
        )
        metric_domain, metric_ignore_index, metric_threshold, _ = _metric_context(self)
        # Declared metrics over the training epoch need the default step's
        # outputs; step functions and objectives record them on validation.
        # The default step, passed explicitly (qat_train_step_factory returns it) or not.
        uses_default_step = objective is None and train_step_fn in (None, default_train_step)
        train_metrics = params.metrics if uses_default_step else ()
        _check_resume_horizons(params, {"": params.scheduler})
        # FEAT-014: an optimizer_update clock steps on committed updates; its
        # default horizon is the planned updates when NNx owns the windows
        # (the default step or an objective) and the loader has a length.
        update_clock = uses_update_clock(params.scheduler)
        owns_windows = train_step_fn is None or train_step_fn is default_train_step
        n_updates = (
            planned_updates(params.train_loader, params.optim.accumulate_grad_batches, params.n_epochs)
            if update_clock and owns_windows
            else None
        )
        # The plan reaches _build_scheduler without a new argument, so a
        # subclass override of _build_scheduler(optimizer, params) that
        # calls super() still gets the default horizon.
        self._planned_scheduler_updates = n_updates
        try:
            built = self._build_scheduler(optimizer, params)
        finally:
            del self._planned_scheduler_updates
        scheduler = _monitored_plateau(built, optimizer, monitor)
        clock: Optional[SchedulerClock] = None
        if update_clock:
            clock = SchedulerClock.for_schedule("default", scheduler, params.scheduler, planned=n_updates)
            registry.register(clock)
        # FEAT-004: an objective's updates belong to the shared engine; its
        # committed-update counters are component state (nnx.update_engine),
        # so they continue across a stateful resume.
        engine = None
        if objective is not None:
            engine = _objective_engine(
                objective,
                optimizers={"default": optimizer},
                clip_norms={"default": params.optim.grad_clip_norm},
                scaler=scaler,
                precision=precision,
            )
            registry.register(engine)

        def _plan_clock(session_epochs: int) -> None:
            # A planned resume (#394): the scheduler's horizon is the whole
            # plan; the clock's budget check needs the updates still to run.
            if clock is not None:
                clock.planned = (
                    planned_updates(train_loader, params.optim.accumulate_grad_batches, session_epochs)
                    if owns_windows
                    else None
                )

        # The one optimizer and its scheduler, as the shared resume and the
        # checkpoint saves see them (#536).
        optimization = _Optimization(
            optimizers={"": optimizer},
            schedulers={"": scheduler},
            factories={"": optimizer_factory_state(params.optim)},
            hyperparameters={"": _resume_hyperparameters(params.optim, params.scheduler, scheduler)},  # #502
        )

        # Warm resume restores every stateful training component when the
        # source checkpoint has a versioned sidecar. Legacy optimizer-only
        # sidecars remain supported.
        # #507/#536: from the restore until the first committed update a
        # failure hands the caller's model and RNG back, once (the resume's
        # rollback transaction, armed by _resume_fit).
        resume_window = _ResumeWindow()
        with resume_window:
            # FEAT-030: under DDP every rank resumes — or fails — together: a
            # failure on any rank (a missing component, a mismatch) raises on
            # all, and each rank that restored rolls back.
            with contextlib.nullcontext() if ddp is None else _collectively("resuming the run"):
                resumed = _resume_fit(
                    self,
                    params,
                    window=resume_window,
                    optimization=optimization,
                    scheduler_params={"": params.scheduler},
                    registry=registry,
                    train_loader=train_loader,
                    precision=precision,
                    scaler=scaler,
                    monitor=monitor,
                    ddp=ddp,
                    planned_session=_plan_clock,
                )
            start_epoch, session_epochs = resumed.start_epoch, resumed.session_epochs
            resume_status = resumed.status
            # Every record in a list (idps.csv), or a bounded window plus the run's
            # history journal (FEAT-036); either way saved before LAST each epoch.
            records = _training_history(run, history) if writes else _ReplicaHistory()
            # `len()` is not defined on iterable-style DataLoaders (IterableDataset).
            # Fall back to None so tqdm renders without a total instead of crashing.
            try:
                n_iter: Optional[int] = int(session_epochs * len(cast(Sized, train_loader)))
            except TypeError:
                n_iter = None
            best_checkpoint: Optional[NNCheckpoint] = NNCheckpoint.load(run=run.id, type=Checkpoints.BEST)

            if writes and params.verbose:
                Utils.print_table(header=False, title="Run Details...", data=Utils.flatten_dict(data=run.state()))

            ctx = _CallbackContext(model=self, run=run, optimizer=optimizer)
            ctx.scheduler = scheduler  # read-only view for callbacks (#394)
            from ..optimizers import _OptimizerModes

            optimizer_modes = _OptimizerModes([optimizer])
            ctx.history_retention = history.retention if history is not None else None
            ctx.history_records = records
            # Default to the standard supervised step when the caller doesn't
            # override. Custom step gets dispatched from inside the batch loop
            # below so the rest of train() (scheduler, callbacks, checkpoint
            # cadence, val loop, incremental save) is identical either way.
            # Explicit None check (not `or`) so a hypothetical callable that
            # happens to be falsy by __bool__ doesn't silently fall back.
            step_fn: TrainStepFn = default_train_step if train_step_fn is None else train_step_fn
            # FEAT-014: a step's committed updates drive an optimizer_update
            # clock (an objective's engine reports to the clock directly).
            clock_report: Callable[[], None] = (
                clock.report_update if clock is not None and engine is None else NO_UPDATE_REPORTER
            )

            # #540: under DDP, an update listener's error (a writer-only
            # callback's, say) is held until the batch's stop gather, which
            # every rank reaches, and agreed there.
            announcer = _UpdateAnnouncer(ctx, normalized_callbacks)

            # FEAT-153: the callbacks that override on_optimizer_update hear
            # every committed update, not only an objective's.
            from .callbacks import _hooks_updates

            hooked = any(_hooks_updates(cb) for cb in normalized_callbacks)
            from .callbacks import _hooks_batches

            batch_hooked = any(_hooks_batches(cb) for cb in normalized_callbacks)

            update_reporter = _ReportUpdate(clock_report, resume_window, ctx, announcer, hooked=hooked)
            report_update: Callable[..., None] = update_reporter

            if engine is not None:
                assert objective is not None
                # Committed updates are announced to every callback.
                engine.listeners.append(lambda event: _dispatch_update(normalized_callbacks, ctx, event))
                engine.listeners.append(lambda event: announcer())
                if clock is not None:
                    # After the callbacks: they see the learning rate the update
                    # was taken with; the clock then steps the schedule.
                    engine.listeners.append(lambda event: clock.committed())
                step_fn = _ObjectiveStep(objective, engine)
                ctx.update_count = engine.commits
            # #507: the default step and an objective tell NNx of every update
            # (report_update, the engine's commits), so their window closes only
            # at one; a micro-step under gradient accumulation commits nothing.
            # A custom step may never report one: its first return closes it.
            updates_seen = step_fn is default_train_step or engine is not None

            # #394: a planned resume continues the logical step and update counters.
            idx_iter = int(resumed.counters.get("global_step") or 0)
            ctx.committed_updates = int(resumed.counters.get("committed_updates") or 0)
            stopped_mid_epoch = False
            pre_transform_net_state: Optional[dict[str, Any]] = None
            final_topologies: Optional[dict[str, Any]] = None
            pre_transform_rng_state: Optional[dict[str, Any]] = None

        with (
            torch.set_grad_enabled(True),
            _training_bar(n_iter, verbose=params.verbose) as tqdm_bar,
            _CallbackFinalizer(
                normalized_callbacks, ctx, keep_error=ddp is not None, window=resume_window
            ) as callback_lifecycle,
            # Innermost: a failure before the first committed update (a refused
            # on_train_begin, the component restore, the first epoch's start,
            # fetch or step) is rolled back before on_train_end runs (#507).
            resume_window,
        ):
            # #540: a writer-only on_train_begin failing stops every rank (a
            # resume is then rolled back on each, by resume_window).
            with contextlib.nullcontext() if ddp is None else _collectively("the callbacks' on_train_begin"):
                callback_lifecycle.start()
            # FEAT-005: reset hooks (on_train_begin) have run once; now the
            # validated component states are restored, all-or-nothing, before
            # the first resumed epoch.
            if resumed.component_plan is not None:
                with contextlib.nullcontext() if ddp is None else _collectively("restoring components"):
                    restored = registry.restore(resumed.component_plan)
                resume_status = replace(resume_status, restored_components=restored)
            if engine is not None:
                ctx.update_count = engine.commits  # continues after a stateful resume
                resume_window.watch(engine)
            run = (
                run.with_resume_status(resume_status)
                .with_precision(precision)
                .with_compile(_record_of(compile_session))
                .with_fused_optimizers({"default": uses_fused(optimizer)})  # after a resume restored its state
                .with_determinism(None if params.seed is None else params.determinism)
            )
            ctx.run = run
            if resumed.rng_state is not None:
                # #538: the resumed session's hooks have run; its first epoch
                # starts from the restored streams, as the uninterrupted fit's
                # next epoch would (a failure here is rolled back as well).
                _restore_rng_state(resumed.rng_state, train_loader)
            unowned_warned: set[str] = set()
            for local_epoch in range(session_epochs):
                idx_epoch = start_epoch + local_epoch
                ctx.epoch = idx_epoch
                # Before the first committed update nothing has trained: a
                # failure here hands a resume's loaded state back through
                # resume_window (every rank, after the agreement; a warning
                # raised as an error included).
                _set_loader_epoch(train_loader, idx_epoch)
                if ddp is not None:
                    # Unequal step counts fail on every rank, never hang.
                    ddp.check_steps(len(cast(Sized, train_loader)), idx_epoch)
                if ddp is None:
                    for cb in normalized_callbacks:
                        cb.on_epoch_begin(ctx)
                else:
                    # #768: the epoch's start is agreed, and rides the same
                    # gather as its verdict: whether any rank listens for
                    # updates (and may request a stop at one) is agreed here,
                    # so a listener registered in on_epoch_begin counts too.
                    # Not per batch (FEAT-033).
                    start_error: Optional[BaseException] = None
                    try:
                        for cb in normalized_callbacks:
                            cb.on_epoch_begin(ctx)
                    except Exception as caught:
                        start_error = caught
                    announcer.ddp_listening = any(
                        ddp.gather_agreed(
                            bool(ctx.update_listeners) or hooked or batch_hooked,
                            start_error,
                            f"epoch {idx_epoch}'s start",
                        )
                    )
                warn_unowned_trainables(self.net, [optimizer], unowned_warned)  # unfrozen but never trained

                records.begin_epoch()
                accumulation_state = GradientAccumulationState()
                if clock is not None:
                    clock.trace.clear()
                    updates_before_epoch = clock.count
                    skips_before_epoch = update_reporter.skipped_windows
                epoch_summary = (
                    _TrainEpochSummary(train_metrics, metric_domain, metric_ignore_index, metric_threshold)
                    if summarize
                    else None
                )
                optimizer_modes.train()  # FEAT-156: train at the training weights
                for idx_batch, batch, is_last_batch in _enumerate_with_last(train_loader):
                    step_ctx = TrainStepContext(
                        model=self,
                        batch=batch,
                        optimizer=optimizer,
                        scaler=scaler,
                        grad_clip_norm=params.optim.grad_clip_norm,
                        extra_metrics=params.extra_metrics,
                        accumulate_grad_batches=params.optim.accumulate_grad_batches,
                        batch_idx=idx_batch,
                        precision=precision,
                        epoch_idx=idx_epoch,
                        is_last_batch=is_last_batch,
                        accumulation_state=accumulation_state,
                        epoch_summary=epoch_summary,
                        report_update=report_update,
                    )
                    # The rate this batch trains with, for an update clock
                    # (its scheduler may step inside the step function).
                    lr_used = float(optimizer.param_groups[0]["lr"]) if clock is not None else None
                    if compile_session is not None:
                        compile_session.where = {"phase": "train", "epoch": idx_epoch, "batch": idx_batch}
                    update_reporter.at(idx_epoch, idx_batch)
                    train_edp = step_fn(step_ctx)
                    if not updates_seen:
                        resume_window.close()  # a custom step returned: a later failure keeps its training
                    if epoch_summary is not None:
                        epoch_summary.add(train_edp, _batch_sample_count(self.net, batch))

                    records.append(
                        NNIterationDataPoint(
                            iter_idx=idx_iter,
                            epoch_idx=idx_epoch,
                            batch_idx=idx_batch,
                            train_edp=train_edp,
                            lr=lr_used if lr_used is not None else recorded_lr(optimizer),
                            update_count=engine.commits if engine is not None else None,
                        )
                    )

                    idx_iter += 1
                    tqdm_bar.update(1)

                    if batch_hooked:
                        _dispatch_batch_end(
                            normalized_callbacks,
                            ctx,
                            idx_batch,
                            train_edp,
                            announcer.errors if announcer.ddp_listening else None,
                        )

                    if _stop_at_update(ctx, ddp, announcer, idx_epoch=idx_epoch, is_last_batch=is_last_batch):
                        # FEAT-033: stop at this update boundary; the epoch in
                        # progress is discarded, never committed.
                        stopped_mid_epoch = True
                        records.discard_epoch()
                        break

                # FEAT-156: validate, call back, checkpoint and finish at the evaluation weights (a mid-epoch stop included).
                optimizer_modes.eval()
                if stopped_mid_epoch:
                    break

                _require_epoch_batches(records, idx_epoch)
                if compile_session is not None and idx_epoch == start_epoch:
                    _warn_uncompiled(compile_session)
                # #541: a tensor learning rate's per-batch copies, read back as
                # floats once, before validation, the callbacks and the commit.
                records.settle_lrs()

                val_edp = self._validate_epoch(
                    params,
                    validate=validate,
                    ddp=ddp,
                    eval_step_fn=eval_step_fn,
                    compile_session=compile_session,
                    idx_epoch=idx_epoch,
                )
                record = _close_epoch_records(records, val_edp, train_edp, epoch_summary, tracker, monitor, idx_epoch)

                if clock is not None:
                    # FEAT-014: stepped on committed updates, not here.
                    # A built-in step's skipped window (#513) is a reason for no update, as the default step's.
                    skipped = update_reporter.skipped_windows != skips_before_epoch
                    if clock.count == updates_before_epoch and not owns_windows and engine is None and not skipped:
                        _warn_at_user_frame(  # at the first caller outside nnx, whoever called predict
                            f"epoch {idx_epoch}: the step function reported no optimizer update, so the "
                            "optimizer_update-clock scheduler did not step; call ctx.report_update() after each "
                            "optimizer.step() the step function takes itself (default_train_step and finalize_step "
                            "report theirs, and no report is due for an epoch whose updates were all skipped)",
                            UserWarning,
                        )
                elif record is not None and isinstance(scheduler, lr_scheduler.ReduceLROnPlateau):
                    _step_monitored_plateau(scheduler, record)
                else:
                    self._step_scheduler(scheduler, val_edp, train_edp, epoch_idx=idx_epoch)
                # The epoch's per-update learning rates (empty on the epoch clock).
                ctx.update_lrs = list(clock.trace) if clock is not None else []

                ctx.idp = records.last
                ctx.deferred_checkpoint_writes.clear()
                # ctx.idps: the running list, or the journal's window (the whole
                # history, read back, for a callback declaring history_access="full").
                if ddp is None:
                    _dispatch_epoch_end(normalized_callbacks, ctx, records)
                else:
                    # FEAT-030: a writer-only callback failing (a full disk,
                    # say) stops every rank; and every rank stops together.
                    with _collectively(f"epoch {idx_epoch}'s callbacks"):
                        _dispatch_epoch_end(normalized_callbacks, ctx, records)
                    ctx.should_stop = any(ddp.gather(bool(ctx.should_stop or ctx.stop_at_update)))

                # Prepare run history first (idps.csv, or the journal's chunks
                # and manifest); the checkpoint is the epoch's commit marker and
                # is never allowed to get ahead of the history.
                # FEAT-029: the run and the checkpoint carry the compile
                # record as it stands now (an eager restart included).
                # Phase tags follow the plan's logical epochs on a
                # planned resume (#394), the session's otherwise.
                run, best_checkpoint = self._commit_epoch_everywhere(
                    run=run,
                    ctx=ctx,
                    records=records,
                    idx_epoch=idx_epoch,
                    local_epoch=idx_epoch if params.resume_epochs == "planned" else local_epoch,
                    params=params,
                    counters={
                        "global_step": idx_iter,
                        "committed_updates": ctx.committed_updates,
                        "planned_n_epochs": start_epoch + session_epochs,
                    },
                    best_checkpoint=best_checkpoint,
                    optimization=optimization,
                    scaler=scaler,
                    precision=precision,
                    compile_session=compile_session,
                    train_loader=train_loader,
                    registry=registry,
                    record=record,
                    writes=writes,
                    ddp=ddp,
                )

                self._update_tqdm_postfix(tqdm_bar, optimizer, val_edp, train_edp, record)

                if ctx.should_stop or ctx.stop_at_update:
                    # A stop requested at the epoch boundary (on_epoch_end)
                    # stops here: the epoch is committed already.
                    break

            pre_transform_net_state = _snapshot_state_dict(self.net.state_dict())
            pre_transform_rng_state = _capture_rng_state(train_loader)
            # Lazy layers materialized during the fit: the shapes at its start are stale.
            final_topologies = optimization.topologies(self.net)

        # #87: on_train_end callbacks (fired in _CallbackFinalizer.__exit__ as
        # the with-block closed above) may mutate self.net — QAT's convert()
        # swaps Linear modules for quantized ones. Every in-loop LAST save
        # predates that, so re-save LAST from the live net so the on-disk
        # artifact matches the post-on_train_end model. Unconditional rather
        # than diffed: state_dict() returns live tensor references, so an
        # in-place value mutation would compare equal against the stale
        # in-memory checkpoint even though the disk copy is pre-mutation.
        # Costs one extra checkpoint write per training run. BEST is
        # deliberately untouched — it tracks the best *training-time* state.
        final_error: Optional[BaseException] = None
        # FEAT-030: every rank's RNG for the final LAST, gathered outside the
        # agreed block so a rank failing inside it can never skip the gather.
        # #538: each rank's streams before on_train_end, whose draws the
        # uninterrupted fit's next epoch would never see.
        # FEAT-033: after a mid-epoch stop the live tensors belong to no
        # committed epoch: LAST is left as the last commit wrote it.
        refresh_last = bool(records) and not stopped_mid_epoch
        if ddp is not None:
            from ..distributed import agree

            # #540: an on_train_end error the finalizer kept (a writer-only
            # callback's, say) stops every rank, before the final-RNG gather.
            agree(callback_lifecycle.error, "the callbacks' on_train_end")
        final_rng = ddp.gather(pre_transform_rng_state) if ddp is not None and refresh_last else None
        try:
            if refresh_last:
                self._save_final_last(
                    records=records,
                    run=run,
                    normalized_callbacks=normalized_callbacks,
                    optimization=optimization,
                    topologies=final_topologies,
                    scaler=scaler,
                    precision=precision,
                    compile_session=compile_session,
                    distributed_state=(
                        None
                        if ddp is None
                        else _distributed_state(ddp, train_loader, params.val_loader, final_rng or [])
                    ),
                    writes=writes,
                    pre_transform_net_state=pre_transform_net_state,
                    pre_transform_rng_state=pre_transform_rng_state,
                    registry=registry,
                    # No batch runs after the last commit, so its counters hold.
                    counters={
                        "global_step": idx_iter,
                        "committed_updates": ctx.committed_updates,
                        "planned_n_epochs": start_epoch + session_epochs,
                    },
                )
            saved = records.finish(run.with_compile(_record_of(compile_session)))
        except Exception as caught:
            if ddp is None:
                raise
            final_error = caught
        if ddp is not None:
            from ..distributed import agree

            agree(final_error, "the final commit")
        if writes and params.verbose:
            _print_run_saved(run.id)
        return saved

    def _save_final_last(
        self,
        *,
        records: Any,
        run: NNRun,
        normalized_callbacks: list[Callback],
        optimization: _Optimization,
        topologies: Optional[Mapping[str, Any]],
        scaler: Any,
        precision: ResolvedPrecision,
        registry: ComponentRegistry,
        pre_transform_net_state: Optional[dict[str, Any]],
        pre_transform_rng_state: Optional[dict[str, Any]],
        compile_session: Optional[_CompileSession] = None,
        distributed_state: Optional[dict[str, Any]] = None,
        writes: bool = True,
        counters: Optional[dict[str, Any]] = None,
    ) -> None:
        """Re-save LAST from the live net after ``on_train_end`` (see #87),
        with the RNG streams from before it (#538): a hook's draw (a final
        ``evaluate()`` on a loader without a generator) is not part of the
        training a resume continues. ``topologies`` are the optimizers'
        parameter names from before ``on_train_end``, which a train-end
        conversion may rename. Shared by ``NNModel.train`` and
        ``Trainer.train`` (#536)."""
        final_transforms, keeps_pre_transform = _final_transforms(self, normalized_callbacks, run.transforms)
        self._topology_transforms = final_transforms
        assert pre_transform_rng_state is not None  # captured whenever an epoch committed
        if not writes:
            return
        registry.write_files(run.id, _runs_root())
        NNCheckpoint(
            idp=records.last,
            model_params=self.params,
            net_params=self.net_params,
            net_state=self.net.state_dict(),
            transforms=final_transforms,
        ).save(
            run=run.id,
            type=Checkpoints.LAST,
            **optimization.save_state(self.net, topologies).save_keywords(),
            scaler_state=scaler.state_dict() if scaler is not None else None,
            precision=precision.record(),
            compile=_state_of(compile_session),
            distributed=distributed_state,
            rng_state=pre_transform_rng_state,
            completed_epoch=records.last.epoch_idx,
            resume_net_state=pre_transform_net_state if keeps_pre_transform else None,
            components=registry.collect(),
            counters=counters,
        )

    def evaluate(
        self, loader: Iterable[Any], extra_metrics=None, metrics: Sequence[MetricSpec] = ()
    ) -> NNEvaluationDataPoint:
        """Aggregate predictions across all batches in `loader` and compute
        a single NNEvaluationDataPoint. Aggregating (rather than averaging
        per-batch metrics) gives correct sample-weighted f1/precision/recall
        when the final batch is short.

        `extra_metrics` ({name -> callable(y_true, y_pred) -> float}) are
        called once on the aggregate truth / decoded predictions.

        `metrics` are declared :class:`~nnx.MetricSpec`s,
        accumulated over every valid sample of the loader from the input
        each declares (decoded labels, probabilities or continuous outputs)
        and reported in the record's ``metrics`` under each spec's name. A
        metric whose input this model cannot provide raises before any
        batch is read.

        A model that declares a task re-checks the live ``loss_fn`` before
        any batch is read, as ``train()`` does: one the task cannot score
        raises :class:`~nnx.TaskValidationError`. Without a task the record
        is classification's, and continuous targets of a regression loss
        raise ValueError advising the task declaration.

        Raises ValueError if the loader yields zero batches (there would be
        nothing to average).
        """
        return _evaluate(self, loader, extra_metrics, tuple(metrics), bounded=False, who="evaluate()")

    def predict(self, X) -> PredictResult:
        """Run the network in eval mode and return raw logits and decoded predictions
        (argmax classes; continuous values for a regression task; 0/1
        indicators for a bernoulli / BCE output).

        Accepts any of:

        - ``np.ndarray`` (single input tensor) — historical API.
        - ``tuple[np.ndarray, ...]`` — for multi-input networks.
        - ``torch.Tensor`` / ``tuple[torch.Tensor, ...]`` — skips the numpy
          conversion when callers already have tensors.
        - ``DataLoader`` — iterates the loader, runs predictions per batch,
          concatenates and returns the full result. Y labels in the batch
          (if present) are ignored.
        - a list or tuple of graph batches (``NNGraphDataset(sampler="full")``'s
          loaders) — read like a loader, graph seed rows only.

        Returns a ``PredictResult`` (a ``NamedTuple`` of (logits, classes))
        that unpacks like the original 2-tuple. For probabilities, decoded
        labels and per-row sample ids, use :meth:`predict_proba`.

        A model with a task checks the output before decoding it, as
        :meth:`predict_proba` does: the whole output of an in-memory input,
        or a loader's first batch. An output without axis 1 or of a width
        other than the declared one raises :class:`~nnx.TaskValidationError`
        (a wrapped, registered or swapped net's width is unknown until it
        runs), and a categorical output with fewer than 2 classes raises
        :class:`~nnx.prediction.PredictionValidationError`.

        Non-destructive: ``self.net.training`` is snapshotted before
        switching to ``eval()`` and restored on exit (matches
        ``NNModel.evaluate``, ``nnx.viz.activation_map``, and
        ``nnx.lr_finder``). Without this, a caller doing the common
        train → predict → train-more pattern silently leaves the net
        in ``.eval()`` mode.
        """
        adapter = getattr(self, "task_adapter", None)
        logits, _ = self._predict_logits(
            X, caller="predict()", check_first=adapter.check_logits if adapter is not None else None
        )
        return PredictResult(logits=logits, classes=self._decode_classes(logits))

    def _decode_classes(self, logits: np.ndarray) -> np.ndarray:
        """``predict().classes`` for raw logits: the task's decoding, else
        ``logit >= 0`` for ``BCEWithLogitsLoss`` and the argmax over the class
        axis (class-last for a transformer's token logits). Row-wise, so a
        batch decodes like the rows of the whole."""
        adapter = getattr(self, "task_adapter", None)
        if adapter is not None:
            return adapter.decode_array(logits)
        class_axis = -1 if self.params.net is Nets.TRANSFORMER and logits.ndim > 2 else 1
        return (
            (logits >= 0).astype(np.int64)
            if isinstance(self.loss_fn, torch.nn.BCEWithLogitsLoss)
            else logits.argmax(axis=class_axis)
        )

    def iter_predict(
        self, X: Iterable[Any], spec: Optional[ProbabilitySpec] = None, *, rich: bool = False
    ) -> PredictionStream:
        """Stream predictions one loader batch at a time.

        Returns a :class:`~nnx.streaming.PredictionStream` — use it as a
        context manager — over ``X``, a ``DataLoader`` or another iterable of
        batches (in-memory arrays and tensors go to :meth:`predict`). Each
        item is a :class:`~nnx.streaming.PredictionBatch` of ``logits``,
        ``classes`` and ``sample_ids``, or, with a ``spec`` (or ``rich=True``
        for a model with a task), a :class:`~nnx.prediction.PredictionResult`
        as :meth:`predict_proba` builds it. The batches follow loader order,
        and concatenated they are exactly the eager result for the same
        ``DataLoader`` (the eager calls read other iterables, except a list of
        graph batches, as one in-memory input): ``predict(X)``'s logits and classes and ``predict_proba(X)``'s
        sample ids, graph seed-row slicing included.

        Each batch runs in eval mode under ``no_grad``, and every submodule's
        training mode is restored before the batch is yielded or its error
        raised. The stream holds only the batch in flight; closing it drops
        its references to the loader's iterator and the model and ends the
        iteration, and a closed or consumed stream cannot be iterated again.
        An empty loader yields no batches (the eager calls raise instead).
        Over a shuffling ``DataLoader``, the first batch whose sample ids are
        iteration positions warns (graph seed rows carry global node indices,
        graph-level rows their own graph ids). Without a spec, a model with a
        task checks the first batch's output against it, as :meth:`predict`
        does, before yielding any batch: :class:`~nnx.TaskValidationError`
        for an output without axis 1 or of another width,
        :class:`~nnx.prediction.PredictionValidationError` for a categorical
        output with fewer than 2 classes.
        """
        from ..prediction import _check_spec_fits, prediction_from_logits
        from ..streaming import PredictionBatch, PredictionStream, _as_probability_spec, _check_stream_source

        _check_stream_source(X)
        explicit = _as_probability_spec(spec)
        adapter = getattr(self, "task_adapter", None)
        if explicit is None and rich and adapter is None:
            raise TypeError(
                "iter_predict(rich=True) needs a ProbabilitySpec for a model without a task "
                "(or declare NNModelParams(task=TaskSpec...))"
            )

        warn_as = "iter_predict()" if _shuffles(X) else None  # every batch carries sample_ids

        def batches() -> Iterator[Any]:
            if explicit is not None:
                declared = explicit
                for logits, ids in self._logit_batches(
                    X,
                    check_first=lambda first: _check_spec_fits(first, declared),
                    positional_warning=warn_as,
                    caller="iter_predict()",
                ):
                    yield prediction_from_logits(logits, declared, sample_ids=ids)
            elif rich:
                assert adapter is not None
                for logits, ids in self._logit_batches(
                    X, check_first=adapter.check_logits, positional_warning=warn_as, caller="iter_predict()"
                ):
                    yield adapter.prediction(logits, ids)
            else:
                for logits, ids in self._logit_batches(
                    X,
                    check_first=adapter.check_logits if adapter is not None else None,
                    positional_warning=warn_as,
                    caller="iter_predict()",
                ):
                    yield PredictionBatch(logits=logits, classes=self._decode_classes(logits), sample_ids=ids)

        return PredictionStream(batches())

    def predict_proba(self, X, spec: Optional[ProbabilitySpec] = None) -> PredictionResult:
        """Probability-aware prediction declared by an explicit ``spec``.

        ``spec`` may be omitted for a model with a task: the task
        supplies it — softmax over axis 1 for ``categorical``, sigmoid
        decoded at the task's ``threshold`` for ``multilabel`` — and a
        ``regression`` task returns its continuous values with
        ``probabilities=None`` and ``spec=None`` (``decoded`` holds the
        values). An explicit ``spec`` always wins.

        Accepts the same inputs as :meth:`predict` (arrays, tensors, tuples
        and ``DataLoader``s, including graph loaders whose rows are sliced
        to seed nodes) with the same non-destructive eval-mode contract,
        and returns a :class:`~nnx.prediction.PredictionResult`: the same
        raw logits ``predict()`` returns, probabilities (softmax over
        ``spec.class_axis`` for ``"categorical"``, element-wise sigmoid for
        ``"bernoulli"``), decoded values and ``sample_ids``: the row index
        for arrays, tensors and tuples; the position in iteration order for
        an ordinary ``DataLoader`` (the dataset index only when the loader
        does not shuffle — a shuffling loader warns); and the global node
        index for graph seed rows. A spec that does not fit the logits is
        rejected on the first loader batch. Without a spec, the task checks
        the output as :meth:`predict` does, an in-memory input's whole output
        as a loader's first batch, and raises
        :class:`~nnx.TaskValidationError` for an output without axis 1 or of
        a width other than the declared one.

        The task kind is never inferred from the loss or the output shape.
        For the default decoding rules, a categorical spec's ``decoded``
        equals ``predict().classes`` when the class axes agree, and a
        bernoulli spec's equals the ``BCEWithLogitsLoss`` threshold.
        Raises :class:`~nnx.prediction.PredictionValidationError` for an
        explicit spec's class axis or label count that does not fit the
        logits (a task's ``labels`` set its width, so a mismatch raises the
        :class:`~nnx.TaskValidationError` above), for a categorical output
        with fewer than 2 classes, or for non-finite logits. Parameters and
        gradients are never touched.
        """
        from ..prediction import _check_spec_fits, prediction_from_logits

        if spec is None:
            adapter = getattr(self, "task_adapter", None)
            if adapter is None:
                raise TypeError(
                    "predict_proba() needs a ProbabilitySpec for a model without a task "
                    "(or declare NNModelParams(task=TaskSpec...))"
                )
            logits, sample_ids = self._predict_logits(
                X, caller="predict_proba()", check_first=adapter.check_logits, warn_positional=True
            )
            return adapter.prediction(logits, sample_ids)
        explicit = spec
        logits, sample_ids = self._predict_logits(
            X,
            caller="predict_proba()",
            check_first=lambda first: _check_spec_fits(first, explicit),
            warn_positional=True,
        )
        return prediction_from_logits(logits, explicit, sample_ids=sample_ids)

    def _predict_logits(
        self,
        X,
        *,
        caller: str,
        check_first: Optional[Callable[[np.ndarray], object]] = None,
        batches: bool = False,
        warn_positional: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Shared inference path of :meth:`predict` / :meth:`predict_proba`:
        raw logits (numpy) plus an ``int64`` sample id per row, computed in
        eval mode under ``no_grad`` with every submodule's training mode
        restored on exit (success or failure). ``check_first`` sees the
        first loader batch's logits (so a caller can reject them before the
        rest of the loader is run) or an in-memory input's whole logits.
        ``batches=True`` treats any iterable of batches like a
        ``DataLoader``."""
        precision = _inference_precision(self)  # before eval(): a failure leaves the modes alone
        training_modes = _capture_training_modes(self.net)
        self.net.eval()
        try:
            if batches or isinstance(X, DataLoader) or _is_batch_list(X):
                logits_chunks: list[np.ndarray] = []
                id_chunks: list[np.ndarray] = []
                # Eval mode once for the whole call; a stream restores it per batch.
                warn_as = caller if warn_positional and _shuffles(X) else None
                for logits, ids in self._logit_batches(
                    X, check_first=check_first, restore_each_batch=False, positional_warning=warn_as, caller=caller
                ):
                    logits_chunks.append(logits)
                    id_chunks.append(ids)
                if not logits_chunks:
                    raise ValueError(f"{caller} loader produced zero batches")
                return np.concatenate(logits_chunks), np.concatenate(id_chunks)

            # Floating inputs take the net's parameter dtype: NumPy's default
            # float64 (an ndarray, a DataFrame's .to_numpy()) would otherwise
            # fail in the first Linear as "Double and Float".
            net_dtype = next((param.dtype for param in self.net.parameters() if param.is_floating_point()), None)

            def _to_tensor(x):
                tensor = x if isinstance(x, torch.Tensor) else torch.from_numpy(_writable(np.asarray(x)))
                if net_dtype is not None and tensor.is_floating_point() and tensor.dtype != net_dtype:
                    tensor = tensor.to(net_dtype)
                return tensor.to(self.device)

            # FEAT-006: a mapping holds a keyword-input module's inputs.
            if isinstance(X, Mapping):
                args_t: tuple[Any, ...] = ()
                kwargs_t = {name: _to_tensor(value) for name, value in X.items()}
            else:
                # Single input (any of: ndarray, Tensor, or a tuple thereof).
                if not isinstance(X, tuple):
                    X = (X,)
                args_t, kwargs_t = tuple(_to_tensor(x) for x in X), {}

            with torch.no_grad(), precision.autocast():
                output = self._net_forward(args_t, kwargs_t)
            Y_hat_logits = precision.output(output).cpu().numpy()
            if check_first is not None:  # the whole output, as a loader's first batch (#533)
                check_first(Y_hat_logits)
            return Y_hat_logits, np.arange(Y_hat_logits.shape[0], dtype=np.int64)
        finally:
            _restore_training_modes(training_modes)

    def _logit_batches(
        self,
        X: Iterable[Any],
        *,
        check_first: Optional[Callable[[np.ndarray], object]] = None,
        restore_each_batch: bool = True,
        positional_warning: Optional[str] = None,
        caller: str = "predict()",
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """``(logits, sample_ids)`` for each batch of ``X``, in order — the
        one batch path of :meth:`predict`, :meth:`predict_proba` and
        :meth:`iter_predict`. Each forward pass runs under ``no_grad``; with
        ``restore_each_batch`` it also runs in eval mode with every
        submodule's training mode restored right after it, success or failure
        (a stream), otherwise the caller holds eval mode for the whole loop.
        ``check_first`` sees the first batch's logits, so a caller can reject
        them before the rest of the loader runs. The forward runs in the
        model's inference precision (FEAT-028), and the logits are returned in
        full precision."""
        precision = _inference_precision(self)  # before eval(): a failure leaves the modes alone
        offset = 0
        checked = check_first is None
        for batch in X:
            training_modes = _capture_training_modes(self.net) if restore_each_batch else None
            if training_modes is not None:
                self.net.eval()
            try:
                with torch.no_grad():
                    with precision.autocast():
                        output = self._inference_forward(batch)[0]  # predict discards labels
                    logits = precision.output(output).cpu().numpy()
            finally:
                if training_modes is not None:
                    _restore_training_modes(training_modes)
            ids: Optional[np.ndarray] = None
            # NeighborLoader subgraphs: only the leading seed rows are this
            # batch's nodes (see GraphNNBase.seed_count) — without the slice,
            # predictions for sampled neighbors pollute the output and the row
            # count exceeds the loader's node set. Their identity is the
            # global node index.
            seed_count = getattr(self.net, "seed_count", None)
            if seed_count is not None:
                n_seed = seed_count(batch)
                if n_seed is not None:
                    logits = logits[:n_seed]
                    # NeighborLoader's `n_id` holds the global ids of the
                    # subgraph's nodes, seeds first; its `input_id` is only
                    # global when input_nodes was a mask. NNGraphDataset's
                    # full-graph batches carry the global ids in `input_id`.
                    node_ids = getattr(batch, "n_id", None)
                    if node_ids is None:
                        node_ids = getattr(batch, "input_id", None)
                    if node_ids is not None:
                        ids = np.asarray(node_ids[:n_seed].cpu(), dtype=np.int64)
            ids_of = getattr(self.net, "sample_ids", None)
            if ids is None and callable(ids_of):
                # Rows with their own identity (graph ids, FEAT-026): stable
                # through shuffling and concatenation.
                ids = np.asarray(torch.as_tensor(ids_of(batch)).cpu(), dtype=np.int64).reshape(-1)
                if ids.shape[0] != logits.shape[0]:
                    raise ValueError(f"{caller}: the network gave {ids.shape[0]} sample ids for {logits.shape[0]} rows")
            if ids is None:
                ids = np.arange(offset, offset + logits.shape[0], dtype=np.int64)
                if positional_warning is not None:  # a shuffling loader: these positions cannot be joined back
                    _warn_positional_ids(positional_warning)
                    positional_warning = None
            offset += logits.shape[0]
            if not checked:
                assert check_first is not None
                check_first(logits)
                checked = True
            yield logits, ids

    def _inference_forward(self, batch: Any) -> tuple[torch.Tensor, Any]:
        """``(output, target)`` for a batch that may hold inputs only: split
        as :meth:`_split_inference_batch` does, moved to the model's device
        and run through the network — ``predict()``'s per-batch forward, and
        ``ExperimentPlan.probe``'s. The caller sets the mode and grad
        context."""
        args, kwargs, target = self._split_inference_batch(batch)
        inputs = tuple(_to_device(value, self.device) for value in args)
        keywords = {name: _to_device(value, self.device) for name, value in kwargs.items()}
        return self._net_forward(inputs, keywords), target

    def _split_inference_batch(self, batch: Any) -> tuple[tuple[Any, ...], dict[str, Any], Any]:
        """``(args, kwargs, target)`` of a batch that may hold inputs only —
        how ``predict()`` reads a loader batch and ``ExperimentPlan.probe``
        an example batch. A positional / keyword adapter (FEAT-006) splits
        it; a bare tensor or a 1-tuple is inputs only (target ``None``);
        supervised tuples and graph batches keep their model-specific
        unpacking (:meth:`_split_batch`)."""
        adapter = getattr(self, "_batch_adapter", None)
        if adapter is not None and not isinstance(adapter, _UnpackBatch):
            return adapter.split(batch)
        if isinstance(batch, torch.Tensor):
            return (batch,), {}, None
        if isinstance(batch, (tuple, list)) and len(batch) == 1:
            return (batch[0],), {}, None
        return self._split_batch(batch)

    def _split_batch(self, batch: Any) -> tuple[tuple[Any, ...], dict[str, Any], Any]:
        """``(args, kwargs, target)`` of a batch: a built-in net's own
        ``unpack_batch``, else the model's batch adapter (FEAT-006)."""
        if getattr(batch, "_nnx_teacher_records", False) is True:
            raise TypeError(
                "this batch holds stored teacher probabilities (a TeacherBatch), not (inputs, labels): "
                "train it with TeacherDataset.objective() (nnx.paradigms.offline_distillation) and score it with "
                "evaluate_offline; the supervised and live-teacher steps cannot use it"
            )
        adapter = getattr(self, "_batch_adapter", None)
        if adapter is None:
            inputs, target = cast(Any, self.net).unpack_batch(batch)
            return _as_inputs(inputs), {}, target
        return adapter.split(batch)

    def _net_forward(self, args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> torch.Tensor:
        """Call the net on device-placed inputs; an adapter turns the raw
        return value into the output tensor."""
        session = getattr(self, "_compile_session", None) or getattr(self, "_ddp_session", None)
        raw = self.net(*args, **kwargs) if session is None else session.forward(*args, **kwargs)
        adapter = getattr(self, "_batch_adapter", None)
        return raw if adapter is None else adapter.output(raw)

    def _fwd_pass(self, batch):
        """Standard supervised forward pass: unpack batch, move to device,
        run net, take argmax over class logits. Used by `default_train_step`
        and `evaluate()`; custom train_step_fn's may call this directly
        or roll their own forward pass."""
        X, Y, Y_hat_logits = self._fwd_outputs(batch)
        class_axis = -1 if self.params.net is Nets.TRANSFORMER else 1
        Y_hat = (
            (Y_hat_logits >= 0).to(dtype=torch.long)
            if isinstance(self.loss_fn, torch.nn.BCEWithLogitsLoss)
            else Y_hat_logits.argmax(dim=class_axis)
        )

        return X, Y, Y_hat_logits, Y_hat

    def _fwd_outputs(self, batch):
        """Unpack a supervised batch, move it to the device and run the net:
        ``(X, Y, logits)`` with transformer outputs flattened to rows and
        graph outputs sliced to their seed rows — no decoding. Shared by
        `_fwd_pass` and the task-adapter path (FEAT-002)."""
        args, kwargs, Y = self._split_batch(batch)
        if Y is None:
            raise ValueError("the batch has no target to train or evaluate against (see the model's batch adapter)")

        X = tuple(_to_device(x, self.device) for x in args)
        inputs = {name: _to_device(value, self.device) for name, value in kwargs.items()}
        Y = Y.to(self.device, non_blocking=_copies_async(Y, self.device))

        Y_hat_logits = self._net_forward(X, inputs)
        X = (*X, *inputs.values())
        if self.params.net is Nets.TRANSFORMER and Y_hat_logits.ndim > 2:
            if tuple(Y_hat_logits.shape) == tuple(Y.shape):
                Y_hat_logits = Y_hat_logits.reshape(-1, Y_hat_logits.size(-1))
                Y = Y.reshape(-1, Y.size(-1))
            elif tuple(Y_hat_logits.shape[:-1]) == tuple(Y.shape):
                Y_hat_logits = Y_hat_logits.reshape(-1, Y_hat_logits.size(-1))
                Y = Y.reshape(-1)
        # Graph nets score every node in the sampled subgraph, but only
        # the leading seed rows belong to this batch's split — see
        # GraphNNBase.seed_count for the leakage this prevents.
        seed_count = getattr(self.net, "seed_count", None)
        if seed_count is not None:
            n_seed = seed_count(batch)
            if n_seed is not None:
                Y_hat_logits = Y_hat_logits[:n_seed]
                Y = Y[:n_seed]
        return X, Y, Y_hat_logits

    def _train_step(
        self,
        batch,
        optimizer: torch.optim.Optimizer,
        scaler: Optional[torch.amp.GradScaler],
        grad_clip_norm: Optional[float] = None,
        extra_metrics=None,
        accumulate_grad_batches: int = 1,
        batch_idx: int = 0,
    ) -> NNEvaluationDataPoint:
        """Thin wrapper around :func:`default_train_step` kept for back-compat
        with any code that calls ``model._train_step(batch, ...)`` directly
        (e.g., a notebook that pre-dates the ``train_step_fn`` hook).

        **The :meth:`train` loop does NOT call this method.** It builds a
        :class:`TrainStepContext` and dispatches to
        ``train_step_fn or default_train_step`` directly. A subclass that
        overrides ``_train_step`` will therefore be ignored by ``train()`` —
        if you want a custom training step for ``train()``, pass it as the
        ``train_step_fn=`` kwarg instead.
        """
        return default_train_step(
            TrainStepContext(
                model=self,
                batch=batch,
                optimizer=optimizer,
                scaler=scaler,
                grad_clip_norm=grad_clip_norm,
                extra_metrics=extra_metrics,
                accumulate_grad_batches=accumulate_grad_batches,
                batch_idx=batch_idx,
                epoch_idx=0,
                # An explicit policy (FEAT-028) applies here as in train();
                # the legacy flag keeps its scaler-on-CUDA rule.
                precision=self.resolved_precision if self.resolved_precision.source == "policy" else None,
            )
        )

    # The planned committed updates while train() builds an
    # optimizer_update-clock scheduler (FEAT-014); None otherwise.
    _planned_scheduler_updates: Optional[int] = None

    def _build_scheduler(
        self,
        optimizer: torch.optim.Optimizer,
        params: NNTrainParams,
    ):
        # If params.scheduler has a `kind` attribute (set by the Schedulers
        # enum), dispatch on it; otherwise fall back to ReduceLROnPlateau
        # for backwards compatibility with existing notebook code.
        sched_params = params.scheduler
        kind = getattr(sched_params, "kind", None)

        if kind is None:
            return lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode="min",
                min_lr=sched_params.min_lr,
                factor=sched_params.factor,
                cooldown=sched_params.cooldown,
                patience=sched_params.patience,
                threshold=sched_params.threshold,
            )

        # When a `kind` is supplied, the params dataclass carries kind-specific
        # config. The enum's __call__ knows how to construct.
        # The run's planned committed updates (the default horizon of an
        # optimizer_update clock, FEAT-014) come from train() through
        # ``_planned_scheduler_updates``, keeping this signature unchanged.
        return kind(
            optimizer=optimizer,
            params=sched_params,
            n_epochs=params.n_epochs,
            n_updates=self._planned_scheduler_updates,
        )

    def _build_grad_scaler(self) -> Optional[torch.amp.GradScaler]:
        """The AMP loss scaler for this model, or ``None``.

        Built only when the model's precision resolves to fp16 on its device
        (FEAT-028): ``PrecisionPolicy("fp16")``, or the legacy
        ``mixed_precision=True``, on CUDA — CPU / MPS runs and bf16 never
        instantiate one. ``torch.amp.GradScaler(device)`` is the PyTorch >=
        2.3 factory; NNx's declared floor (``torch>=2.4``, the oldest release
        the full test suite passes on) guarantees it exists, so no legacy
        ``torch.cuda.amp`` fallback is needed (FIX-011). The returned object
        is used through the standard ``scale`` / ``unscale_`` / ``step`` /
        ``update`` / ``state_dict`` protocol.
        """
        resolved = self.resolved_precision if isinstance(self, NNModel) else resolve_precision(self.params, self.device)
        return resolved.build_scaler()

    def _validate_epoch(
        self,
        params: NNTrainParams,
        *,
        validate: bool,
        ddp: Any,
        eval_step_fn: Any,
        compile_session: Optional[_CompileSession],
        idx_epoch: int,
    ) -> Optional[NNEvaluationDataPoint]:
        """The epoch's validation record, or ``None`` when the fit does not
        validate: each rank's shard gathered under DDP (FEAT-030), the caller's
        ``eval_step_fn`` in eval mode (#86), or the default validation."""
        if validate and compile_session is not None:
            compile_session.where = {"phase": "validation", "epoch": idx_epoch}
        if validate and ddp is not None:
            # FEAT-030: each rank scores its own shard; one gather
            # gives every rank the same global record.
            val_edp = _distributed_validation(self, ddp, params)
        elif validate and eval_step_fn is not None:
            val_edp = _eval_step_validation(self, params, eval_step_fn, idx_epoch)
        elif validate:
            assert params.val_loader is not None
            val_edp = _default_validation(self, params, _TRAIN_VALIDATION_SCORING)
        else:
            val_edp = None

        return val_edp

    def _commit_epoch_everywhere(
        self,
        *,
        run: NNRun,
        ctx: Any,
        records: Any,
        idx_epoch: int,
        local_epoch: int,
        params: Any,
        counters: Optional[dict[str, Any]],
        best_checkpoint: Optional[NNCheckpoint],
        optimization: _Optimization,
        scaler: Any,
        precision: ResolvedPrecision,
        compile_session: Optional[_CompileSession],
        train_loader: Any,
        registry: ComponentRegistry,
        record: Any,
        writes: bool,
        ddp: Any,
    ) -> tuple[NNRun, Optional[NNCheckpoint]]:
        """Commit the epoch: stamp the run with the compile record as it stands
        (FEAT-029), gather every rank's RNG streams under DDP (FEAT-030), let
        the writer commit (history first, then the checkpoint, the commit
        marker; #536), and agree the writer's outcome on every rank. Returns
        the stamped run and the best checkpoint (unchanged on a replica)."""
        run = run.with_compile(_record_of(compile_session))
        ctx.run = run
        # FEAT-030: every rank's RNG streams go into the writer's
        # checkpoint (a collective, so every rank takes part).
        distributed_state = (
            None
            if ddp is None
            else _distributed_state(ddp, train_loader, params.val_loader, ddp.gather(_capture_rng_state(train_loader)))
        )
        commit_error: Optional[BaseException] = None
        try:
            if writes:
                # The in-memory best is the one the save reports it
                # published as BEST (#536); a DDP replica writes no
                # checkpoint and tracks none.
                best_checkpoint = self._commit_epoch(
                    records=records,
                    run=run,
                    ctx=ctx,
                    idx_epoch=idx_epoch,
                    # Phase tags follow the plan's logical epochs on a
                    # planned resume (#394), the session's otherwise.
                    local_epoch=idx_epoch if params.resume_epochs == "planned" else local_epoch,
                    params=params,
                    counters=counters,
                    best_checkpoint=best_checkpoint,
                    optimization=optimization,
                    scaler=scaler,
                    precision=precision,
                    compile_session=compile_session,
                    train_loader=train_loader,
                    registry=registry,
                    record=record,
                    distributed_state=distributed_state,
                )
        except Exception as caught:
            if ddp is None:
                raise
            commit_error = caught
        if ddp is not None:
            from ..distributed import agree

            # The writer's commit, agreed: a failure stops every rank,
            # and replicas never run ahead of what is on disk.
            agree(commit_error, f"committing epoch {idx_epoch}")

        return run, best_checkpoint

    def _commit_epoch(
        self,
        *,
        records: Any,
        run: NNRun,
        ctx: Any,
        idx_epoch: int,
        local_epoch: int,
        params: Any,
        best_checkpoint: Optional[NNCheckpoint],
        optimization: _Optimization,
        scaler: Any,
        precision: ResolvedPrecision,
        train_loader: Any,
        registry: ComponentRegistry,
        record: Any,
        compile_session: Optional[_CompileSession] = None,
        distributed_state: Optional[dict[str, Any]] = None,
        counters: Optional[dict[str, Any]] = None,
    ) -> Optional[NNCheckpoint]:
        """Commit one epoch: history first, then LAST (the commit marker),
        phase / BEST checkpoints and the callbacks' deferred writes. Shared
        by ``NNModel.train`` and ``Trainer.train`` (#536). Returns the
        in-memory best: this epoch's checkpoint when the save published it
        as BEST, ``best_checkpoint`` otherwise — one decision, the one the
        on-disk BEST follows."""
        # Prepare run history first (idps.csv, or the journal's chunks and
        # manifest); the checkpoint is the epoch's commit marker and is never
        # allowed to get ahead of the history.
        records.save_epoch(run)
        try:
            # Files a component keeps beside the checkpoints (a frozen
            # reference model's weights) exist before any sidecar names them.
            registry.write_files(run.id, _runs_root())
            saved = self._save_checkpoints(
                idp=records.last,
                run_id=run.id,
                idx_epoch=local_epoch,
                n_epochs=params.n_epochs,
                best_checkpoint=best_checkpoint,
                save_phase_checkpoints=params.save_phase_checkpoints,
                optimization=optimization,
                scaler=scaler,
                precision=precision.record(),
                compile=_state_of(compile_session),
                distributed=distributed_state,
                completed_epoch=idx_epoch,
                train_loader=train_loader,
                components=registry.collect(),
                is_best=record.improved if record is not None else None,
                trained_recipe=run.transforms,
                counters=counters,
            )
        except BaseException:
            # LAST is the epoch commit marker. If it cannot be published,
            # restore history to the preceding epoch.
            committed = NNCheckpoint.load(run=run.id, type=Checkpoints.LAST)
            if committed is None or committed.idp.epoch_idx != idx_epoch:
                records.rollback_epoch(run)
            raise
        for deferred_checkpoint in ctx.deferred_checkpoint_writes:
            deferred_checkpoint()
        return saved.checkpoint if saved.best else best_checkpoint

    def _save_checkpoints(
        self,
        idp: NNIterationDataPoint,
        run_id: str,
        idx_epoch: int,
        n_epochs: int,
        best_checkpoint: Optional[NNCheckpoint],
        save_phase_checkpoints: bool = True,
        optimization: Optional[_Optimization] = None,
        scaler: Optional[torch.amp.GradScaler] = None,
        completed_epoch: Optional[int] = None,
        train_loader: Optional[Iterable[Any]] = None,
        components: Optional[dict[str, Any]] = None,
        precision: Optional[dict[str, Any]] = None,
        compile: Optional[dict[str, Any]] = None,
        distributed: Optional[dict[str, Any]] = None,
        is_best: Optional[bool] = None,
        trained_recipe: Optional[Sequence[NNCheckpointTransform]] = None,
        counters: Optional[dict[str, Any]] = None,
    ) -> _SavedCheckpoints:
        """Publish LAST, the due phase tag and — when this epoch is the best
        so far — BEST, and report whether BEST was published (#536: the
        loops track their in-memory best from this report, never by
        re-evaluating the rule). ``is_best`` is the monitor's decision
        (FEAT-003); ``None`` keeps the legacy comparison. ``trained_recipe``
        (the recipe the run id records, FEAT-016) refuses, before anything
        is written, a topology no checkpoint of the run could rebuild."""
        if trained_recipe is not None:
            _check_trained_recipe(self, trained_recipe)
        checkpoint = NNCheckpoint(
            idp=idp,
            model_params=self.params,
            net_params=self.net_params,
            net_state=self.net.state_dict(),
            # FEAT-016: a recipe recorded before training rebuilds every tag's
            # topology (none for a model without one, as before).
            transforms=_snapshot_transforms(self._topology_transforms),
        )
        # Every checkpoint tag is a valid resume point, so each carries the
        # same stateful training bundle as LAST/BEST: the optimizers and
        # schedulers (a Trainer's named ones, FEAT-005), the scaler, the RNG
        # and every component, in the same generation sidecar.
        # FEAT-028: the run's resolved precision record rides along, so a
        # stateful resume can refuse a different one.
        # FEAT-029: and so does the compile record (None for an eager run).
        # FEAT-030: a DDP run's world, partitions and every rank's RNG.
        training_state: dict[str, Any] = {
            **(optimization.save_state(self.net).save_keywords() if optimization is not None else {}),
            "scaler_state": scaler.state_dict() if scaler is not None else None,
            "rng_state": _capture_rng_state(train_loader),
            "completed_epoch": completed_epoch,
            "components": components,
            "precision": precision,
            "compile": compile,
            "distributed": distributed,
            "counters": counters,
        }

        # LAST is the epoch commit marker, so publish it before ancillary
        # phase/BEST checkpoints.
        checkpoint.save(run=run_id, type=Checkpoints.LAST, **training_state)

        # Phase markers at epoch boundaries — fractions are nominal (1/4, 2/4,
        # 3/4 of the planned epoch count); off-by-one allowed when n_epochs
        # isn't divisible by 4. See `phase_tag` for the small-`n_epochs`
        # caveat. Opt-out via NNTrainParams.save_phase_checkpoints.
        if save_phase_checkpoints:
            tag = phase_tag(idx_epoch, n_epochs)
            if tag is not None:
                checkpoint.save(run=run_id, type=tag, **training_state)

        # BEST tracking goes through the same _best_err helper used by
        # NNRun.save's cross-run comparison — single source of truth for
        # "what's the comparable error here" (val→train, error→loss, +inf
        # fall-through, tolerating None EDP or None .error from custom
        # train_step_fn paradigms). Evaluated here only (#536).
        if is_best is None:
            is_best = best_checkpoint is None or _best_err(checkpoint) < _best_err(best_checkpoint)
        if is_best:
            checkpoint.save(run=run_id, type=Checkpoints.BEST, **training_state)

        return _SavedCheckpoints(checkpoint, bool(is_best))

    def _step_scheduler(
        self,
        scheduler,
        val_edp: Optional[NNEvaluationDataPoint],
        train_edp: NNEvaluationDataPoint,
        *,
        epoch_idx: int,
    ) -> None:
        # ReduceLROnPlateau wants a metric; other schedulers step on epoch index.
        if isinstance(scheduler, lr_scheduler.ReduceLROnPlateau):
            # Custom train_step_fn hooks may leave .error unset, and a
            # diverged epoch may report NaN/inf; ReduceLROnPlateau.step(None)
            # crashes inside float() and a non-finite value poisons its
            # running best. The shared finite-only val→train, error→loss
            # resolver picks the signal (and warns about rejected
            # candidates with epoch context); None means "skip this step".
            metric = _resolve_scheduler_metric(val_edp, train_edp, epoch_idx=epoch_idx)
            if metric is None:
                return
            scheduler.step(metric)
        else:
            from .._scheduler_clock import step_scheduler

            step_scheduler(scheduler)

    def _update_tqdm_postfix(
        self,
        tqdm_bar,
        optimizer,
        val_edp: Optional[NNEvaluationDataPoint],
        train_edp: NNEvaluationDataPoint,
        record: Optional[MonitorRecord] = None,
    ) -> None:
        lr = optimizer.param_groups[0]["lr"]
        if record is not None:
            # FEAT-003: show what selection tracks, from the epoch summary.
            shown = f"{record.value:.4f}" if record.value is not None else "n/a"
            tqdm_bar.set_postfix_str(f"{record.monitor.key}={shown}, lr={lr:.4f}")
            return
        # Custom train_step_fn hooks may leave .error unset — fall back to
        # .loss for display so the progress bar doesn't crash mid-train on
        # an `f"{None:.4f}"` format error. Same shared fallback resolver
        # used by _step_scheduler above.
        err, key, _ = _resolve_metric_with_provenance(val_edp, train_edp)
        err_str = f"{err:.4f}" if err is not None else "n/a"
        # Name what is shown: a loss fallback is not an error rate.
        shown_key = "error" if key is None else key.replace("_edp", "")
        tqdm_bar.set_postfix_str(f"{shown_key}={err_str}, lr={lr:.4f}")

    @staticmethod
    def _normalize_callbacks(
        callbacks: Optional[list[CallbackLike]],
    ) -> list[Callback]:
        # Lazy import to keep nn_model.py importable before callbacks module exists.
        from .callbacks import Callback, _LegacyCallback

        if callbacks is None:
            return []
        out: list[Callback] = []
        for cb in callbacks:
            if isinstance(cb, Callback):
                out.append(cb)
            else:
                out.append(_LegacyCallback(cb))
        return out


def _dispatch_batch_end(
    callbacks: Sequence[Any], ctx: Any, batch_idx: int, record: Any, held: Optional[list[BaseException]]
) -> None:
    """Deliver one training batch's record to every ``on_batch_end``
    (FEAT-154). With ``held`` (under DDP), the first error is appended
    there for the batch's stop gather (#540) and the rest are skipped."""
    for callback in callbacks:
        hook = getattr(callback, "on_batch_end", None)
        if not callable(hook):
            continue
        if held is None:
            hook(ctx, batch_idx, record)
            continue
        try:
            hook(ctx, batch_idx, record)
        except Exception as error:
            held.append(error)
            return


def _dispatch_update(callbacks: Sequence[Any], ctx: Any, event: Any) -> None:
    """Deliver one committed-update event (FEAT-004) to every callback."""
    ctx.update_count = event.update_idx
    for callback in callbacks:
        hook = getattr(callback, "on_optimizer_update", None)
        if callable(hook):
            hook(ctx, event)


class _CallbackContext:
    """Mutable state carried across callback invocations.

    Exposes the model, the run-in-progress, the optimizer, and per-epoch state
    (current idp, the running list of idps, an early-stop flag). Lives only for
    the duration of `train()`.
    """

    def __init__(self, model: NNModel, run: NNRun, optimizer):
        self.model = model
        self.run = run
        self.optimizer = optimizer
        self.epoch: int = 0
        self.idp: Optional[NNIterationDataPoint] = None
        self.idps: list[NNIterationDataPoint] = []
        # FEAT-036: the history journal's retention when the run keeps a
        # bounded window (built-in callbacks bound their own logs by it).
        self.history_retention: Optional[int] = None
        self.history_records: Any = None  # the loop's history (nnx.history), for on_train_end
        self.should_stop: bool = False
        self.optimizers: Any = None
        self.trainer: Any = None
        self.deferred_checkpoint_writes: list[Callable[[], None]] = []
        # FEAT-004: committed optimizer updates so far (objective runs only).
        self.update_count: Optional[int] = None
        # FEAT-014: the epoch's ``(update index, LR after its scheduler step)``
        # for the primary optimizer's optimizer_update clock (empty otherwise).
        self.update_lrs: list[tuple[int, float]] = []
        # FEAT-033: called with this context after every committed optimizer
        # update (default step and objective runs alike); a listener — or any
        # hook — may set ``stop_at_update`` to stop at that update boundary.
        # Mid-epoch, the epoch in progress is then discarded, never
        # committed: LAST, its tensors and the history keep the previous
        # epoch (no LAST at all before a first completed epoch).
        self.update_listeners: list[Callable[[Any], None]] = []
        self.stop_at_update: bool = False
        self.committed_updates: int = 0
        # #394: the training scheduler, read-only for callbacks (None outside
        # NNModel.train, e.g. a Trainer's named schedulers).
        self.scheduler: Any = None
        # #526: set before on_train_end when the fit is failing before its
        # first update (a custom step's first return counts), so nothing
        # trained: a callback that changed the net in on_train_begin (QAT's
        # prepare) can hand it back instead of finishing its transform.
        self.failed_before_update: bool = False
        # FEAT-161: how the fit ended, set before on_train_end: "completed",
        # "failed", or "cancelled" (a KeyboardInterrupt). None until then.
        self.train_status: Optional[str] = None
