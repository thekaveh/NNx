"""Builder for NNSchedulerParams — variant-gated construction.

The classic-GoF Builder pattern applied to a tagged-union dataclass.
Each `<variant>(...)` method sets the variant's `kind` plus the
fields the variant uses; the user can't construct an invalid
combination (e.g., `kind=STEP` without `step_size`). The Builder is
purely additive — `NNSchedulerParams(**kwargs)` still works for callers
who prefer the direct-kwarg form.

The Builder holds `self._fields: dict[str, Any]` and forwards only the
user-touched fields to the dataclass at `.build()` time. This is the
mechanism that preserves the omit-when-default state() invariant: any
field the user doesn't touch stays at the dataclass default and is
absent from `self._fields`, so `state()` continues to omit it.
"""

from __future__ import annotations

from typing import Any, ClassVar

from ..._builders import params_init_values
from ..enum.schedulers import Schedulers
from .nn_scheduler_params import NNSchedulerParams


class NNSchedulerParamsBuilder:
    """Variant-aware builder for `NNSchedulerParams`.

    Reach this via `NNSchedulerParams.builder()`. Each variant method
    is self-contained — the user calls exactly one of them per builder
    instance. Calling a second variant overwrites the first (last
    write wins); `.build()` produces the dataclass.

    `copy()` branches a (possibly empty) builder and `from_params()`
    rebuilds one from an existing `NNSchedulerParams`.
    """

    # Every `NNSchedulerParams` init field `from_params` can carry.
    _PARAMS_FIELDS: ClassVar[tuple[str, ...]] = (
        "min_lr",
        "factor",
        "patience",
        "cooldown",
        "threshold",
        "kind",
        "step_size",
        "T_max",
        "max_lr",
        "total_steps",
        "warmup_steps",
        "decay_fraction",
        "decay_shape",
        "clock",
    )

    def __init__(self) -> None:
        self._fields: dict[str, Any] = {}

    def copy(self) -> NNSchedulerParamsBuilder:
        """Return an independent branch of this builder.

        The branch starts with the same fields; a later variant call on
        either builder replaces only that builder's fields. Nothing is
        built or validated here — `build()` validates each branch.
        """
        branch = type(self)()
        branch._fields = dict(self._fields)  # every field is an immutable scalar or enum
        return branch

    @classmethod
    def from_params(cls, params: NNSchedulerParams) -> NNSchedulerParamsBuilder:
        """Return a builder pre-loaded with every field of `params`.

        `from_params(params).build()` equals `params`, with the same
        `state()` (key order and omitted defaults included). A variant
        call afterwards replaces the whole configuration, as usual,
        except the clock, which it keeps.

        Raises:
            TypeError: if `params` is not exactly an `NNSchedulerParams`.
            ValueError: if `params` carries a field this builder cannot
                reproduce.
        """
        builder = cls()
        builder._fields = params_init_values("NNSchedulerParamsBuilder", params, NNSchedulerParams, cls._PARAMS_FIELDS)
        return builder

    def _set_variant(self, fields: dict[str, Any]) -> None:
        # A variant replaces the configuration; the clock (FEAT-014) is
        # orthogonal to it and survives in either call order — a loaded
        # clock too, so a variant never silently changes what a horizon
        # counts.
        clock = self._fields.get("clock")
        self._fields = fields
        if clock is not None:
            self._fields["clock"] = clock

    def clock(self, clock: str) -> NNSchedulerParamsBuilder:
        """What one scheduler step counts: ``"epoch"`` (the
        default) or ``"optimizer_update"`` — once per committed update of
        the scheduler's optimizer, with horizons counted in updates. Call
        before or after the variant method; a variant call keeps the clock
        (a loaded one too)."""
        self._fields["clock"] = clock
        return self

    def reduce_on_plateau(
        self,
        *,
        min_lr: float,
        factor: float,
        patience: int,
        cooldown: int,
        threshold: float,
    ) -> NNSchedulerParamsBuilder:
        """ReduceLROnPlateau — the default scheduler.

        Sets the five plateau fields (``factor`` in ``(0, 1)``: it reduces
        the LR). `kind` is left at None (the
        dataclass default), which preserves the omit-when-default
        state() invariant for callers who used the original pre-enum
        config.
        """
        self._set_variant(
            {
                "min_lr": min_lr,
                "factor": factor,
                "patience": patience,
                "cooldown": cooldown,
                "threshold": threshold,
            }
        )
        return self

    def step(
        self,
        *,
        step_size: int,
        min_lr: float,
        factor: float,
        patience: int,
        cooldown: int,
        threshold: float,
    ) -> NNSchedulerParamsBuilder:
        """torch.optim.lr_scheduler.StepLR — decay LR by `factor` every
        `step_size` epochs. The plateau-shape fields (`min_lr`,
        `patience`, `cooldown`, `threshold`) are not consumed by
        StepLR but are required by the underlying NNSchedulerParams
        dataclass and serialised for back-compat.
        """
        self._set_variant(
            {
                "kind": Schedulers.STEP,
                "step_size": step_size,
                "min_lr": min_lr,
                "factor": factor,
                "patience": patience,
                "cooldown": cooldown,
                "threshold": threshold,
            }
        )
        return self

    def cosine_annealing(
        self,
        *,
        T_max: int,
        min_lr: float,
        factor: float,
        patience: int,
        cooldown: int,
        threshold: float,
    ) -> NNSchedulerParamsBuilder:
        """torch.optim.lr_scheduler.CosineAnnealingLR — anneal LR over
        `T_max` steps.
        """
        self._set_variant(
            {
                "kind": Schedulers.COSINE_ANNEALING,
                "T_max": T_max,
                "min_lr": min_lr,
                "factor": factor,
                "patience": patience,
                "cooldown": cooldown,
                "threshold": threshold,
            }
        )
        return self

    def one_cycle(
        self,
        *,
        max_lr: float,
        total_steps: int,
        min_lr: float,
        factor: float,
        patience: int,
        cooldown: int,
        threshold: float,
    ) -> NNSchedulerParamsBuilder:
        """torch.optim.lr_scheduler.OneCycleLR — Smith one-cycle schedule
        with peak LR `max_lr` over `total_steps` steps. Training refuses
        fewer than 2 steps: a one-step cycle would train at about zero LR.

        As in torch, the cycle also moves the SGD momentum or Adam beta1:
        from 0.95 down to 0.85 at the peak LR and back. It replaces the
        configured `NNOptimParams.momentum`, which `run.yaml` still records.
        An optimizer with neither setting keeps only the LR cycle.
        """
        self._set_variant(
            {
                "kind": Schedulers.ONE_CYCLE,
                "max_lr": max_lr,
                "total_steps": total_steps,
                "min_lr": min_lr,
                "factor": factor,
                "patience": patience,
                "cooldown": cooldown,
                "threshold": threshold,
            }
        )
        return self

    def linear_warmup_decay(
        self,
        *,
        warmup_steps: int,
        total_steps: int,
        min_lr: float,
        factor: float,
        patience: int,
        cooldown: int,
        threshold: float,
    ) -> NNSchedulerParamsBuilder:
        """Linear warm-up to the optimizer's LR over `warmup_steps`, linear decay
        to 0 over the remaining `total_steps - warmup_steps`. Used by
        most transformer training recipes.
        """
        self._set_variant(
            {
                "kind": Schedulers.LINEAR_WARMUP_DECAY,
                "warmup_steps": warmup_steps,
                "total_steps": total_steps,
                "min_lr": min_lr,
                "factor": factor,
                "patience": patience,
                "cooldown": cooldown,
                "threshold": threshold,
            }
        )
        return self

    def wsd(
        self,
        *,
        warmup_steps: int,
        total_steps: int,
        decay_fraction: float,
        decay_shape: str,
        min_lr: float,
        factor: float,
        patience: int,
        cooldown: int,
        threshold: float,
    ) -> NNSchedulerParamsBuilder:
        """Warmup-stable-decay: linear warm-up over `warmup_steps`, the
        optimizer's LR until the last `int(decay_fraction * total_steps)`
        steps, then a `decay_shape` ("linear", "cosine" or "1-sqrt") decay
        to 0 at `total_steps`.
        """
        self._set_variant(
            {
                "kind": Schedulers.WSD,
                "warmup_steps": warmup_steps,
                "total_steps": total_steps,
                "decay_fraction": decay_fraction,
                "decay_shape": decay_shape,
                "min_lr": min_lr,
                "factor": factor,
                "patience": patience,
                "cooldown": cooldown,
                "threshold": threshold,
            }
        )
        return self

    def constant(
        self,
        *,
        min_lr: float,
        factor: float,
        patience: int,
        cooldown: int,
        threshold: float,
    ) -> NNSchedulerParamsBuilder:
        """The optimizer's LR at every step (an explicit no-op schedule)."""
        self._set_variant(
            {
                "kind": Schedulers.CONSTANT,
                "min_lr": min_lr,
                "factor": factor,
                "patience": patience,
                "cooldown": cooldown,
                "threshold": threshold,
            }
        )
        return self

    def build(self) -> NNSchedulerParams:
        """Construct the dataclass from the fields the user touched.

        Checks for the required fields first: when no variant method was
        called, it raises a ValueError that names the variant methods,
        rather than the dataclass's missing-argument TypeError. Every
        params Builder's ``build()`` behaves this way.

        Only the fields the caller set are passed to the dataclass, so
        every untouched field keeps its default. ``state()`` omits fields
        at their default, so the built value has the same ``state()`` and
        run id as one constructed directly.

        Raises:
            ValueError: if no variant method (`.reduce_on_plateau`,
                `.step`, `.cosine_annealing`, `.one_cycle`,
                `.linear_warmup_decay`, `.wsd`, `.constant`) was called
                before `.build()`. The message names the seven methods so
                the user can fix the chain without consulting the
                dataclass schema.
        """
        # Every variant fills the 5 plateau-shape fields. An empty
        # _fields means no variant was called.
        if "min_lr" not in self._fields:
            raise ValueError(
                "NNSchedulerParamsBuilder: call one of .reduce_on_plateau(...), "
                ".step(...), .cosine_annealing(...), .one_cycle(...), "
                ".linear_warmup_decay(...), .wsd(...), or .constant(...) before .build() — a variant selects "
                "the scheduler kind and sets the required plateau-shape fields."
            )
        return NNSchedulerParams(**self._fields)
