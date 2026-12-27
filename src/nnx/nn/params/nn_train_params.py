from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Optional, Union

from ..._validation import plain_str, require_count
from ...monitors import MetricSpec, MonitorSpec, _unique_metrics
from ..enum.optims import Optims
from ..params.nn_optim_params import NNOptimParams
from ..params.nn_scheduler_params import NNSchedulerParams
from ._pickling import pickle_with_trailing_defaults

if TYPE_CHECKING:
    from ...optimizers import NNOptimFactoryParams


RESUME_MODES = ("auto", "stateful", "weights_only")
RESUME_EPOCHS = ("additional", "planned")


def _validate_resume_mode(mode: object, owner: str) -> None:
    if mode not in RESUME_MODES:
        raise ValueError(f"{owner}.resume_mode must be one of {', '.join(repr(m) for m in RESUME_MODES)}, got {mode!r}")


def _validate_determinism(mode: object, owner: str) -> None:
    from ...seeding import DETERMINISM_MODES

    if mode not in DETERMINISM_MODES:
        raise ValueError(
            f"{owner}.determinism must be one of {', '.join(repr(m) for m in DETERMINISM_MODES)}, got {mode!r}"
        )


def _checkpoint_tag(value: object, owner: str, *, resuming: bool) -> Any:
    """``resume_from_checkpoint`` as the plain tag string it serializes as:
    a :class:`Checkpoints` member becomes its value (so the enum and the
    string name one run identity and dump as YAML). When a resume will read
    it (``resuming``), anything that is not a ``Checkpoints`` tag or a
    ``ModelCheckpoint`` stem ``"<tag>_e<epoch>"`` fails here instead of after
    training starts. Otherwise it is lineage metadata: a tag string or None
    (``run.yaml`` stores one or null), and any string is kept as given, so
    runs saved with any tag still load."""
    import re

    from ..enum.checkpoints import Checkpoints
    from .nn_checkpoint import _MODEL_CHECKPOINT_TAG

    if isinstance(value, Checkpoints):
        return value.value
    # A str subclass (numpy.str_) is kept as the plain str it equals (#515).
    if not resuming:
        if value is not None and not isinstance(value, str):  # run.yaml stores a tag string or null
            raise ValueError(f"{owner}.resume_from_checkpoint must be a tag string, got {value!r}")
        return plain_str(value)
    if isinstance(value, str) and (
        value in {c.value for c in Checkpoints} or re.fullmatch(rf"{_MODEL_CHECKPOINT_TAG}_e[0-9]+", value)
    ):
        return plain_str(value)
    raise ValueError(
        f"{owner}.resume_from_checkpoint must be a Checkpoints tag "
        f"({', '.join(c.value for c in Checkpoints)}) or a ModelCheckpoint file stem '<tag>_e<epoch>', got {value!r}"
    )


def _is_run_id_text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _parent_run_id(value: object, owner: str) -> Optional[str]:
    """``parent_run_id`` as the plain lineage string ``state()`` records.

    ``None`` (no lineage) passes; anything but a non-empty string fails at
    construction, before an epoch trains: an ``int`` was recorded as the
    lineage, an :class:`NNRun` (a forgotten ``.id``) failed the first
    ``run.yaml`` write, and ``""`` was dropped from ``state()`` silently. A
    ``numpy.str_`` becomes the plain ``str`` (#515)."""
    if value is None or _is_run_id_text(value):
        return plain_str(value)
    from .nn_run import NNRun

    if isinstance(value, NNRun):
        got = f"an NNRun; pass its .id ({value.id!r})"
    elif isinstance(value, str) and not value:
        got = f"{value!r}"  # state() drops "", so no saved run can hold it
    else:
        got = (
            f"{value!r} of type {type(value).__name__}; params loaded from a run saved with such a "
            "lineage keep it, but a copy of them must set parent_run_id to a run id string or None"
        )
    raise ValueError(f"{owner}.parent_run_id must be a non-empty run id string when provided, got {got}")


def _restore_saved_lineage(params: Any, lineage: object) -> Any:
    """Put a saved ``parent_run_id`` that the constructor now refuses back
    on ``params`` (built without it): ``run.yaml`` files written before #515
    may hold one (``parent_run_id: 12345``), and the run must still load
    with its id.

    Only this restore admits such a value: a copy of the loaded params
    (``with_train_loader`` / ``with_val_loader``, ``dataclasses.replace``,
    ``NNTrainerParamsBuilder.from_params(...).build()``, an
    ``ExperimentPlan``) goes back through the constructor and raises
    ``ValueError`` until ``parent_run_id`` is replaced by a run id string
    or ``None``."""
    if lineage is not None and not _is_run_id_text(lineage):
        object.__setattr__(params, "parent_run_id", lineage)
    return params


def _validate_resume_epochs(epochs: object, owner: str) -> None:
    if epochs not in RESUME_EPOCHS:
        raise ValueError(
            f"{owner}.resume_epochs must be one of {', '.join(repr(m) for m in RESUME_EPOCHS)}, got {epochs!r}"
        )


def _validate_monitoring(params: Any, owner: str) -> None:
    """Normalize ``metrics`` to a tuple of uniquely named specs and check
    that ``monitor`` names ``loss`` / ``error`` or a declared metric (no
    registry lookup: that happens when training starts)."""
    metrics = params.metrics
    if metrics is None or isinstance(metrics, (str, bytes, MetricSpec)) or not isinstance(metrics, Iterable):
        raise TypeError(f"{owner}.metrics must be a sequence of MetricSpec, got {type(metrics).__name__}")
    object.__setattr__(params, "metrics", _unique_metrics(metrics, owner))
    if params.monitor is not None:
        if not isinstance(params.monitor, MonitorSpec):
            raise TypeError(f"{owner}.monitor must be a MonitorSpec, got {type(params.monitor).__name__}")
        params.monitor.check_names(params.metrics, owner=f"{owner}.monitor")


def _validate_common(params: Any, owner: str, flags: tuple[str, ...]) -> None:
    """The checks NNTrainParams and NNTrainerParams share, in this order:
    ``n_epochs``, ``seed``, ``data_id``, plain-str lineage (#515), the bool
    ``flags``, the checkpoint tag, parent/resume exclusivity and the resume
    mode. Normalized values are written back on the frozen ``params``;
    messages name ``owner``."""
    object.__setattr__(
        params,
        "n_epochs",
        require_count(
            params.n_epochs,
            "n_epochs",
            owner=owner,
            minimum=1,
            domain_message=f"{owner} requires n_epochs >= 1, got {params.n_epochs}",
        ),
    )
    if params.seed is not None:
        object.__setattr__(
            params, "seed", require_count(params.seed, "seed", owner=owner, minimum=0, maximum=2**32 - 1)
        )
    if params.data_id is not None and (not isinstance(params.data_id, str) or not params.data_id.strip()):
        raise ValueError(f"{owner}.data_id must be a non-empty string when provided, got {params.data_id!r}")
    # Identity and lineage strings are stored as plain str: a numpy.str_
    # failed the first run.yaml write after an epoch trained (#515).
    object.__setattr__(params, "data_id", plain_str(params.data_id))
    object.__setattr__(params, "resume_from_run_id", plain_str(params.resume_from_run_id))
    object.__setattr__(params, "parent_run_id", _parent_run_id(params.parent_run_id, owner))
    # Flags are real bools: a truthy string would act as True while
    # run.yaml recorded the string (and shifted the run id).
    for flag in flags:
        if not isinstance(getattr(params, flag), bool):
            raise ValueError(f"{owner}.{flag} must be a bool, got {getattr(params, flag)!r}")
    object.__setattr__(
        params,
        "resume_from_checkpoint",
        _checkpoint_tag(params.resume_from_checkpoint, owner, resuming=params.resume_from_run_id is not None),
    )
    if params.parent_run_id is not None and params.resume_from_run_id is not None:
        raise ValueError("set resume_from_run_id or parent_run_id, not both")
    _validate_resume_mode(params.resume_mode, owner)
    _validate_determinism(params.determinism, owner)


def _common_state(params: Any, d: dict[str, object]) -> None:
    """Add to ``d``, in this order, the omit-when-default keys both params
    classes emit: ``seed``, ``data_id``, the lineage pair and
    ``save_phase_checkpoints``. A key appears only when its value differs
    from the default, so existing run ids never shift."""
    if params.seed is not None:
        d["seed"] = params.seed
    if params.data_id is not None:
        d["data_id"] = params.data_id
    lineage = params.parent_run_id or params.resume_from_run_id
    if lineage is not None:
        d["parent_run_id"] = lineage
        d["parent_checkpoint"] = params.resume_from_checkpoint
    if params.save_phase_checkpoints is not True:
        d["save_phase_checkpoints"] = params.save_phase_checkpoints


def _monitoring_state(params: Any, d: dict[str, object]) -> None:
    """Add ``metrics`` and ``monitor`` to ``d`` when declared (both classes, last)."""
    if params.metrics:
        d["metrics"] = [spec.state() for spec in params.metrics]
    if params.monitor is not None:
        d["monitor"] = params.monitor.state()


def _common_from_state_kwargs(state: Mapping[str, Any]) -> dict[str, Any]:
    """The constructor keywords both classes rebuild from ``state()`` alike.
    A saved lineage the constructor now refuses is passed as ``None``; the
    caller restores it with ``_restore_saved_lineage(params, state.get("parent_run_id"))``."""
    lineage = state.get("parent_run_id")
    return dict(
        seed=state.get("seed"),
        data_id=state.get("data_id"),
        parent_run_id=lineage if lineage is None or _is_run_id_text(lineage) else None,
        resume_from_checkpoint=state.get("parent_checkpoint", "last"),
        save_phase_checkpoints=state.get("save_phase_checkpoints", True),
        metrics=tuple(MetricSpec.from_state(m) for m in state.get("metrics") or ()),
        monitor=MonitorSpec.from_state(state["monitor"]) if state.get("monitor") is not None else None,
    )


@dataclass(frozen=True, kw_only=True, slots=True)
class NNTrainParams:
    """Training configuration.

    `seed` reseeds the global RNG streams (Python random, NumPy, torch
    CPU+CUDA, cuDNN) when NNModel.train() runs. None disables seeding
    (default). `determinism` chooses what a seed does to cuDNN's flags (see
    `docs/concepts.md` §13). A loader or sampler with its own `torch.Generator` is not
    reseeded: rebuild it (or reseed its generator) before each fit for
    the same shuffle order.

    To preserve back-compat with previously-saved runs, `seed` is included
    in state() ONLY when set — so existing runs with no seed continue to
    hash to the same `run.id`.

    `extra_metrics` maps a name to ``callable(y_true, y_pred) -> float``
    (truth first, decoded class predictions second). The default
    classification training step calls each per batch, and `evaluate()`
    (the default validation pass) calls each once on the aggregate
    predictions; a custom `train_step_fn` / `eval_step_fn` decides whether
    and how to call them. The built-in objectives that score no labels
    (self-supervised, diffusion, preference and offline distillation) call
    them on the validation split only. Runtime-only: not part of `state()`.

    `metrics` declares named, registered metrics (:class:`~nnx.MetricSpec`)
    computed over the full sample of each epoch — on the validation set by
    `evaluate()` and on the training epoch by the default step — and
    reported in the records' `metrics` under each spec's name. `monitor`
    (:class:`~nnx.MonitorSpec`) names the split and metric that BEST
    selection and a `ReduceLROnPlateau` scheduler track, with one shared
    improvement rule. Both are serialized only when set, so a
    configuration without them keeps its `state()` and run id.
    """

    n_epochs: int
    scheduler: NNSchedulerParams = NNSchedulerParams(patience=8, cooldown=2, factor=95e-2, threshold=1e-3, min_lr=1e-7)
    # A built-in NNOptimParams or a registered NNOptimFactoryParams
    # (nnx.optimizers); state() carries a `factory` entry for the latter.
    optim: Union[NNOptimParams, NNOptimFactoryParams] = NNOptimParams(
        name=Optims.ADAM, max_lr=1e-2, momentum=(0.9, 0.999), weight_decay=5e-5
    )

    seed: Optional[int] = None
    # Stable caller-supplied identity for the dataset or split. DataLoader
    # objects are runtime-only and cannot be serialized safely.
    data_id: Optional[str] = None

    # When True (default, back-compat), train() saves FIRST + Q1 + Q2 + Q3
    # phase checkpoints in addition to LAST + BEST. Set False to skip the
    # FIRST/Q* writes — useful for tiny experiments or huge models where
    # per-epoch checkpoint I/O dominates wall-clock time.
    save_phase_checkpoints: bool = True

    # Any re-iterable of batches is accepted (a DataLoader, a list of
    # (X, Y) tuples, NNGraphDataset's one-element full-batch list, ...).
    # Runtime-only: never serialized. Warm resume restores generator state
    # for real DataLoaders; a consumed one-shot iterator cannot be replayed.
    train_loader: Optional[Iterable[Any]] = field(repr=False, default=None)
    val_loader: Optional[Iterable[Any]] = field(repr=False, default=None)

    # FEAT-003: declared (registered, serializable) metrics and the monitor
    # BEST / plateau scheduling track. Omitted from state() when unset.
    metrics: tuple[MetricSpec, ...] = ()
    monitor: Optional[MonitorSpec] = None

    # Custom metrics: name -> callable(y_true, y_pred) -> float. Runtime-only
    # (functions don't round-trip through YAML), so this lives outside
    # state() / from_state() — like train_loader/val_loader. Each is invoked
    # on every batch of the default classification step and on every
    # evaluate() aggregate.
    extra_metrics: Optional[Mapping[str, Callable]] = field(repr=False, default=None)

    # Resume control. When `resume_from_run_id` is set, train() loads that
    # run's checkpoint of the named type and warm-restarts training from
    # its model weights and complete stateful training bundle when available.
    # The source run and checkpoint are serialized as parent lineage, so a
    # resumed session receives a distinct run id and cannot silently replace
    # the source run's history. `parent_run_id`, when set, is a non-empty run
    # id string (`run.id`, not the NNRun).
    resume_from_run_id: Optional[str] = field(repr=False, default=None)
    resume_from_checkpoint: Optional[str] = field(repr=False, default="last")
    parent_run_id: Optional[str] = field(repr=False, default=None)
    overwrite_existing: bool = field(repr=False, default=False)
    # FEAT-005 — how a resume restores state (runtime-only, never serialized):
    # "auto" (default) restores the complete training state when the
    # checkpoint has it and falls back to its weights with a warning;
    # "stateful" requires the training state and fails before restoring
    # anything when the checkpoint is weights-only; "weights_only" restores
    # only the model weights and starts every component fresh. A stateful
    # resume ("auto" with training state, or "stateful") also refuses,
    # before restoring anything, optimizer or scheduler hyperparameters that
    # differ from the checkpoint's (#502): its restored param groups and
    # scheduler state would train on with the saved values. "weights_only"
    # trains the new ones.
    resume_mode: str = field(repr=False, default="auto")
    # #394 — what `n_epochs` means on a resume: "additional" (default) trains
    # n_epochs more after the checkpoint's epoch; "planned" continues the
    # run's own plan up to n_epochs in total, with the logical step and
    # update counters carried on. Part of the run identity (it changes what
    # trains), emitted only when not the default.
    resume_epochs: str = field(repr=False, default="additional")
    # Fields added after 0.5.0 go here, at the end: pickles restore fields by
    # position (FIX-181).
    # DEC-028 — what `seed` does to the cuDNN flags: "strict" (default)
    # deterministic kernels, no autotuning; "seeded" leaves both flags as the
    # process has them; "fast" turns autotuning on. Runtime-only: recorded in
    # metadata.yaml, never in state() or the run id.
    determinism: str = field(repr=False, default="strict")
    # FEAT-150 — False silences what train() prints: the "Run Details..."
    # table, the progress bar and the "Run saved to" line. Runtime-only:
    # never part of state() or the run id. The environment switch that hides
    # the progress bar (read in _training_bar) still works on its own.
    verbose: bool = field(repr=False, default=True)

    def __post_init__(self):
        # Fail-fast: `n_epochs` drives `range(params.n_epochs)` in the train
        # loop, so a value < 1 silently makes training a no-op (empty idps, a
        # degenerate saved run, no BEST checkpoint) rather than erroring.
        # `n_epochs` is always emitted into state(), so this never shifts a
        # run.id for any valid config.
        # `n_epochs` is an integer count (FIX-021): a fractional value would
        # otherwise reach `range()` only when training starts.
        _validate_common(self, "NNTrainParams", ("save_phase_checkpoints", "overwrite_existing", "verbose"))
        # Refused here, not as an AttributeError from state() once the run is built.
        if not isinstance(self.optim, NNOptimParams):
            from ...optimizers import NNOptimFactoryParams  # nnx.optimizers imports this package's params

            if not isinstance(self.optim, NNOptimFactoryParams):
                raise TypeError(
                    "NNTrainParams.optim must be an NNOptimParams or an NNOptimFactoryParams, "
                    f"got {type(self.optim).__name__}"
                )
        if not isinstance(self.scheduler, NNSchedulerParams):
            raise TypeError(
                f"NNTrainParams.scheduler must be an NNSchedulerParams, got {type(self.scheduler).__name__}"
            )
        _validate_resume_epochs(self.resume_epochs, "NNTrainParams")
        object.__setattr__(self, "resume_epochs", plain_str(self.resume_epochs))
        _validate_monitoring(self, "NNTrainParams")

    def with_train_loader(self, value: Iterable[Any]) -> NNTrainParams:
        return replace(self, train_loader=value)

    def with_val_loader(self, value: Iterable[Any]) -> NNTrainParams:
        return replace(self, val_loader=value)

    def __str__(self):
        return f"Train={{n_epochs={self.n_epochs}, seed={self.seed}, Optim={self.optim}, Scheduler={self.scheduler}}}"

    def state(self):
        d: dict[str, object] = dict(
            n_epochs=self.n_epochs,
            optim=self.optim.state(),
            scheduler=self.scheduler.state(),
        )
        # Only emit `seed` / `save_phase_checkpoints` into state() when they
        # diverge from their defaults so a NNTrainParams created without
        # them hashes to the same run.id as before these fields existed.
        # Existing on-disk runs without these keys are loadable via .get()
        # defaults in from_state below.
        _common_state(self, d)
        if self.resume_epochs != "additional":
            d["resume_epochs"] = self.resume_epochs
        _monitoring_state(self, d)
        return d

    @staticmethod
    def from_state(state: dict) -> NNTrainParams:
        # Lazy import: nnx.optimizers imports this package's params.
        from ...optimizers import optim_params_from_state

        params = NNTrainParams(
            n_epochs=state["n_epochs"],
            optim=optim_params_from_state(state["optim"]),
            scheduler=NNSchedulerParams.from_state(state["scheduler"]),
            resume_epochs=state.get("resume_epochs", "additional"),
            **_common_from_state_kwargs(state),
        )
        return _restore_saved_lineage(params, state.get("parent_run_id"))


# A pickle written before a trailing field existed restores it with its default (FIX-181).
pickle_with_trailing_defaults(NNTrainParams)
