from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Optional

from ..._validation import plain_real, plain_str, require_count, require_finite_real
from ..enum.schedulers import WSD_DECAY_SHAPES, Schedulers, _wsd_problem
from ._pickling import pickle_with_trailing_defaults

if TYPE_CHECKING:
    from .nn_scheduler_params_builder import NNSchedulerParamsBuilder

SchedulerClockUnit = Literal["epoch", "optimizer_update"]
SCHEDULER_CLOCKS: tuple[str, ...] = ("epoch", "optimizer_update")


@dataclass(frozen=True, kw_only=True, slots=True)
class NNSchedulerParams:
    """A learning-rate scheduler: its kind (``ReduceLROnPlateau`` when
    ``kind`` is ``None``), the plateau fields, the kind-specific horizons and
    the clock that one step counts (an epoch or an optimizer update)."""

    min_lr: float
    factor: float
    patience: int
    cooldown: int
    threshold: float

    # Optional. Default None preserves ReduceLROnPlateau behavior (the only
    # scheduler before the Schedulers enum was added).
    kind: Optional[Schedulers] = None

    # Kind-specific config. Each variant uses a subset; unused fields stay None.
    step_size: Optional[int] = None  # STEP
    T_max: Optional[int] = None  # COSINE_ANNEALING
    max_lr: Optional[float] = None  # ONE_CYCLE (which also cycles momentum / beta1 between 0.85 and 0.95)
    total_steps: Optional[int] = None  # ONE_CYCLE, LINEAR_WARMUP_DECAY
    warmup_steps: Optional[int] = None  # LINEAR_WARMUP_DECAY

    # FEAT-014: what one scheduler step counts. "epoch" (the default) steps
    # once per completed epoch, as always; "optimizer_update" steps once per
    # committed update of the optimizer the scheduler belongs to (never per
    # microbatch, masked window or skipped AMP step), so its horizons —
    # step_size, T_max, total_steps, warmup_steps — count updates.
    clock: SchedulerClockUnit = "epoch"
    # Fields added after 0.5.0 go here, at the end: pickles restore fields by
    # position (FIX-181).
    decay_fraction: Optional[float] = None  # WSD: the share of total_steps spent decaying, in (0, 1]
    decay_shape: Optional[str] = None  # WSD: "linear", "cosine" or "1-sqrt"

    def __post_init__(self):
        if self.kind is not None and not isinstance(self.kind, Schedulers):  # a string failed only in state()
            raise TypeError(f"NNSchedulerParams kind must be a Schedulers member or None, got {self.kind!r}")
        if self.clock not in SCHEDULER_CLOCKS:
            raise ValueError(f"NNSchedulerParams clock must be 'epoch' or 'optimizer_update', got {self.clock!r}")
        object.__setattr__(self, "clock", plain_str(self.clock))  # a numpy.str_ is not YAML-safe (#515)
        if self.clock == "optimizer_update" and self.kind in (None, Schedulers.REDUCE_LR_ON_PLATEAU):
            raise ValueError(
                "a plateau scheduler reads a monitored metric at the epoch boundary, not an optimizer-update "
                "clock; use clock='epoch' (the default; builder: .clock('epoch')) for ReduceLROnPlateau"
            )
        # Fail-fast on out-of-range numeric fields. None of these are emitted
        # into state() when at their defaults, so validation never shifts a
        # run.id — same [[params-boundary-validation]] contract as the other
        # params dataclasses. `factor` is the LR multiplier (a plateau
        # scheduler reduces the LR, so it also needs factor < 1, checked here
        # rather than by torch at the first fit); `patience`/`cooldown` are epoch
        # counts; `min_lr`/`threshold` are non-negative bounds. Present
        # (non-None) variant knobs are positive step/length counts.
        # Real-valued fields: finite first, then the domain (FIX-020).
        require_finite_real(self.factor, "factor", owner="NNSchedulerParams", minimum=0.0, exclusive_min=True)
        if self.kind in (None, Schedulers.REDUCE_LR_ON_PLATEAU) and not self.factor < 1:
            raise ValueError(f"NNSchedulerParams requires factor < 1 for a plateau scheduler, got {self.factor!r}")
        require_finite_real(self.min_lr, "min_lr", owner="NNSchedulerParams", minimum=0.0)
        require_finite_real(self.threshold, "threshold", owner="NNSchedulerParams", minimum=0.0)
        if self.max_lr is not None:
            require_finite_real(
                self.max_lr,
                "max_lr",
                owner="NNSchedulerParams",
                minimum=0.0,
                exclusive_min=True,
                domain_message=f"NNSchedulerParams requires max_lr > 0 when set, got {self.max_lr}",
            )
        if self.decay_fraction is not None:
            require_finite_real(
                self.decay_fraction,
                "decay_fraction",
                owner="NNSchedulerParams",
                minimum=0.0,
                maximum=1.0,
                exclusive_min=True,
                domain_message=f"NNSchedulerParams requires 0 < decay_fraction <= 1 when set, got {self.decay_fraction}",
            )
        if self.decay_shape is not None:
            if self.decay_shape not in WSD_DECAY_SHAPES:
                raise ValueError(
                    f"NNSchedulerParams decay_shape must be one of {sorted(WSD_DECAY_SHAPES)}, got {self.decay_shape!r}"
                )
            object.__setattr__(self, "decay_shape", plain_str(self.decay_shape))
        if self.kind == Schedulers.WSD and (self.decay_fraction is None or self.decay_shape is None):
            raise ValueError(
                "NNSchedulerParams kind=wsd requires decay_fraction and decay_shape "
                f"(builder: .wsd(...)); got decay_fraction={self.decay_fraction!r}, decay_shape={self.decay_shape!r}"
            )
        # NumPy scalars become plain floats, so state() serializes (run.yaml).
        for name in ("factor", "min_lr", "threshold", "max_lr", "decay_fraction"):
            if getattr(self, name) is not None:
                object.__setattr__(self, name, plain_real(getattr(self, name)))
        # Epoch counts: nonnegative integers, normalized to plain `int`
        # (FIX-021); zero is a valid "react immediately" setting for both.
        for name in ("patience", "cooldown"):
            object.__setattr__(
                self, name, require_count(getattr(self, name), name, owner="NNSchedulerParams", minimum=0)
            )
        # Positive step/length counts when supplied; `None` stays the
        # "not this variant" sentinel and is never coerced (FIX-021).
        for name in ("step_size", "T_max", "total_steps", "warmup_steps"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(
                    self,
                    name,
                    require_count(
                        value,
                        name,
                        owner="NNSchedulerParams",
                        minimum=0,
                        exclusive_min=True,
                        domain_message=f"NNSchedulerParams requires {name} > 0 when set, got {value}",
                    ),
                )
        # A LINEAR_WARMUP_DECAY warm-up longer than the schedule never
        # reaches the optimizer's LR and never decays (total_steps -
        # warmup_steps is negative). A default total_steps is checked when
        # the scheduler is built. The other kinds never read warmup_steps, so
        # an unused one (left over from a kind switch) stays valid and their
        # saved runs keep loading (#546).
        if (
            self.kind == Schedulers.LINEAR_WARMUP_DECAY
            and self.warmup_steps is not None
            and self.total_steps is not None
            and self.warmup_steps > self.total_steps
        ):
            raise ValueError(
                f"NNSchedulerParams requires warmup_steps <= total_steps, got {self.warmup_steps} > {self.total_steps}"
            )
        # A WSD schedule needs a decay step, and its warm-up may not run into
        # the decay. A default total_steps / warm-up is checked at the build.
        if self.kind == Schedulers.WSD and self.warmup_steps is not None and self.total_steps is not None:
            assert self.decay_fraction is not None
            problem = _wsd_problem(self.warmup_steps, self.total_steps, self.decay_fraction)
            if problem is not None:
                raise ValueError(f"NNSchedulerParams: {problem}")

    def __str__(self) -> str:
        if self.kind is None or self.kind == Schedulers.REDUCE_LR_ON_PLATEAU:
            return (
                f"[plateau, patience={self.patience}, cooldown={self.cooldown}, "
                f"factor={self.factor:1.0e}, threshold={self.threshold:1.0e}, "
                f"min_lr={self.min_lr:1.0e}]"
            )
        clock = "" if self.clock == "epoch" else f", clock={self.clock}"
        return f"[{self.kind}, factor={self.factor:1.0e}, min_lr={self.min_lr:1.0e}{clock}]"

    def state(self) -> dict:
        d: dict[str, object] = dict(
            min_lr=self.min_lr,
            factor=self.factor,
            cooldown=self.cooldown,
            patience=self.patience,
            threshold=self.threshold,
        )
        # `kind` and its variant-specific knobs (step_size, T_max, max_lr,
        # total_steps, warmup_steps) are omitted from state() when at
        # their defaults so a plain ReduceLROnPlateau NNSchedulerParams
        # hashes to the same run.id as before the Schedulers enum
        # existed. Same omit-when-default invariant as NNTrainParams.seed
        # / NNModelParams.mixed_precision / NNOptimParams.param_groups.
        if self.kind is not None:
            d["kind"] = self.kind.value
        if self.step_size is not None:
            d["step_size"] = self.step_size
        if self.T_max is not None:
            d["T_max"] = self.T_max
        if self.max_lr is not None:
            d["max_lr"] = self.max_lr
        if self.total_steps is not None:
            d["total_steps"] = self.total_steps
        if self.warmup_steps is not None:
            d["warmup_steps"] = self.warmup_steps
        # FEAT-014: omitted at the "epoch" default, so every existing
        # configuration keeps its state() and run id.
        if self.clock != "epoch":
            d["clock"] = self.clock
        # FEAT-157: omitted when unset, like the other variant knobs.
        if self.decay_fraction is not None:
            d["decay_fraction"] = self.decay_fraction
        if self.decay_shape is not None:
            d["decay_shape"] = self.decay_shape
        return d

    @staticmethod
    def from_state(state: dict) -> NNSchedulerParams:
        kind_str = state.get("kind")
        return NNSchedulerParams(
            min_lr=state["min_lr"],
            factor=state["factor"],
            patience=state["patience"],
            cooldown=state["cooldown"],
            threshold=state["threshold"],
            kind=Schedulers(kind_str) if kind_str else None,
            step_size=state.get("step_size"),
            T_max=state.get("T_max"),
            max_lr=state.get("max_lr"),
            total_steps=state.get("total_steps"),
            warmup_steps=state.get("warmup_steps"),
            decay_fraction=state.get("decay_fraction"),
            decay_shape=state.get("decay_shape"),
            clock=state.get("clock", "epoch"),
        )

    @classmethod
    def builder(cls) -> NNSchedulerParamsBuilder:
        """Return a variant-aware builder. See `NNSchedulerParamsBuilder`."""
        from .nn_scheduler_params_builder import NNSchedulerParamsBuilder

        return NNSchedulerParamsBuilder()


# A pickle written before a trailing field existed restores it with its default (FIX-181).
pickle_with_trailing_defaults(NNSchedulerParams)
