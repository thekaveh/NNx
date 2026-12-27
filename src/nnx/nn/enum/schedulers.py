"""Schedulers enum — wraps common torch.optim.lr_scheduler classes.

The enum's __call__ is invoked from NNModel.train() via NNSchedulerParams.kind.
Each variant takes the optimizer plus the scheduler params dataclass (which
carries variant-specific config like T_max, step_size, max_lr).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from enum import Enum
from typing import TYPE_CHECKING, Any, Optional

from torch.optim import Optimizer, lr_scheduler

from ..._scheduler_clock import uses_update_clock

if TYPE_CHECKING:
    from ..params.nn_scheduler_params import NNSchedulerParams


class Schedulers(Enum):
    REDUCE_LR_ON_PLATEAU = "reduce_lr_on_plateau"
    STEP = "step"
    COSINE_ANNEALING = "cosine_annealing"
    ONE_CYCLE = "one_cycle"
    WSD = "wsd"
    CONSTANT = "constant"
    LINEAR_WARMUP_DECAY = "linear_warmup_decay"

    def __str__(self) -> str:
        return self.value

    def __repr__(self) -> str:
        return str(self)

    def __call__(
        self,
        optimizer: Optimizer,
        params: NNSchedulerParams,
        n_epochs: int,
        *,
        n_updates: Optional[int] = None,
    ):
        # FEAT-014: an "optimizer_update" clock counts committed updates, so
        # its default horizon is the run's planned updates (``n_updates``,
        # None when the loader has no length — then an explicit budget is
        # required); the "epoch" clock keeps counting epochs.
        updates = uses_update_clock(params)
        horizon = n_updates if updates else n_epochs

        def budget(value: Optional[int], field: str) -> int:
            if value is not None:
                return value
            if horizon is None:
                raise ValueError(
                    f"an optimizer_update-clock {self.value} scheduler needs an explicit {field} (its budget in "
                    "optimizer updates): NNx plans the updates only when it owns the update windows (the default "
                    "step or an objective) over a loader with a length"
                )
            return horizon

        match self:
            case Schedulers.REDUCE_LR_ON_PLATEAU:
                return lr_scheduler.ReduceLROnPlateau(
                    optimizer,
                    mode="min",
                    min_lr=params.min_lr,
                    factor=params.factor,
                    cooldown=params.cooldown,
                    patience=params.patience,
                    threshold=params.threshold,
                )
            case Schedulers.STEP:
                step_size = params.step_size if params.step_size is not None else max(1, budget(None, "step_size") // 3)
                gamma = params.factor
                return lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)
            case Schedulers.COSINE_ANNEALING:
                T_max = budget(params.T_max, "T_max")
                return lr_scheduler.CosineAnnealingLR(
                    optimizer,
                    T_max=T_max,
                    eta_min=params.min_lr,
                )
            case Schedulers.ONE_CYCLE:
                # One peak per param group: each group's own LR, or an
                # explicit max_lr scaled by the group's LR relative to the
                # optimizer's base LR (the default group, which NNParamGroupSpec
                # multipliers are relative to), so the default group peaks at
                # exactly max_lr and spec order never changes a peak.
                group_lrs = [float(group["lr"]) for group in optimizer.param_groups]
                # build_optimizer records the config's max_lr; a hand-built
                # optimizer falls back to its own default LR.
                base_lr = float(getattr(optimizer, "_nnx_base_lr", optimizer.defaults.get("lr", group_lrs[0])))
                if params.max_lr is None:
                    max_lr: Any = group_lrs if len(group_lrs) > 1 else group_lrs[0]
                elif base_lr > 0:
                    # Also for one group: a Trainer's strict G.* x0.1 group
                    # peaks at 0.1 * max_lr whether or not a sibling exists.
                    # The ratio comes first: the default group's is exactly
                    # 1.0, where max_lr * lr / base_lr can round 1 ulp off.
                    scaled = [params.max_lr * (lr / base_lr) for lr in group_lrs]
                    max_lr = scaled if len(scaled) > 1 else scaled[0]
                else:
                    max_lr = params.max_lr
                total_steps = budget(params.total_steps, "total_steps")
                _refuse(_horizon_problem(self, params, n_epochs=n_epochs, n_updates=n_updates))
                return lr_scheduler.OneCycleLR(
                    optimizer,
                    max_lr=max_lr,
                    total_steps=total_steps,
                    # torch cycles the momentum (or beta1) by default, and
                    # refuses to for an optimizer that has neither.
                    cycle_momentum="momentum" in optimizer.defaults or "betas" in optimizer.defaults,
                )
            case Schedulers.LINEAR_WARMUP_DECAY:
                total_steps = budget(params.total_steps, "total_steps")
                _refuse(_horizon_problem(self, params, n_epochs=n_epochs, n_updates=n_updates))
                warmup_steps = _warmup_steps(params, total_steps, n_epochs=n_epochs)

                def _lr_lambda(step: int) -> float:
                    if step < warmup_steps:
                        # step+1: the first step already trains (on the
                        # epoch clock, a 0.0 factor at step 0 would train
                        # the entire first epoch at LR=0).
                        return float(step + 1) / float(max(1, warmup_steps))
                    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
                    return max(0.0, 1.0 - progress)

                return lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
            case Schedulers.WSD:
                total_steps = budget(params.total_steps, "total_steps")
                _refuse(_horizon_problem(self, params, n_epochs=n_epochs, n_updates=n_updates))
                warmup_steps = _warmup_steps(params, total_steps, n_epochs=n_epochs)
                assert params.decay_fraction is not None and params.decay_shape is not None
                decay_steps = _decay_steps(params.decay_fraction, total_steps)
                decay_shape = params.decay_shape

                def _wsd_lambda(step: int) -> float:
                    return wsd_factor(
                        step,
                        warmup_steps=warmup_steps,
                        total_steps=total_steps,
                        decay_steps=decay_steps,
                        decay_shape=decay_shape,
                    )

                return lr_scheduler.LambdaLR(optimizer, lr_lambda=_wsd_lambda)
            case Schedulers.CONSTANT:
                return lr_scheduler.LambdaLR(optimizer, lr_lambda=_constant_factor)


# WSD cooldown shapes (Hägele et al. 2024, arXiv:2405.18392): the LR factor
# at decay progress p in [0, 1], from 1 at p = 0 to 0 at p = 1.
WSD_DECAY_SHAPES: dict[str, Callable[[float], float]] = {
    "linear": lambda p: 1.0 - p,
    "cosine": lambda p: 0.5 * (1.0 + math.cos(math.pi * p)),
    "1-sqrt": lambda p: 1.0 - math.sqrt(p),
}


def wsd_factor(step: int, *, warmup_steps: int, total_steps: int, decay_steps: int, decay_shape: str) -> float:
    """The warmup-stable-decay LR multiplier at scheduler step ``step``.

    ``(step + 1) / warmup_steps`` during the warm-up (``step < warmup_steps``);
    ``1.0`` while ``step < total_steps - decay_steps``; then
    ``WSD_DECAY_SHAPES[decay_shape](p)`` with
    ``p = min(1, (step - (total_steps - decay_steps)) / decay_steps)``.
    """
    if step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    stable_end = total_steps - decay_steps
    if step < stable_end:
        return 1.0
    return WSD_DECAY_SHAPES[decay_shape](min(1.0, (step - stable_end) / decay_steps))


def _constant_factor(step: int) -> float:
    """CONSTANT's LR multiplier: the optimizer's own LR at every step."""
    return 1.0


def _decay_steps(decay_fraction: float, total_steps: int) -> int:
    """A WSD schedule's decay length: ``int(decay_fraction * total_steps)``
    (floor), as in Hägele et al.'s reference ``wsd_schedule``."""
    return int(decay_fraction * total_steps)


def _wsd_problem(warmup_steps: int, total_steps: int, decay_fraction: float) -> Optional[str]:
    """Why a WSD schedule over ``total_steps`` has no decay step or a
    warm-up that runs into its decay, or ``None``."""
    decay_steps = _decay_steps(decay_fraction, total_steps)
    if decay_steps < 1:
        return (
            f"decay_fraction ({decay_fraction}) leaves the wsd schedule no decay step: "
            f"int({decay_fraction} * total_steps {total_steps}) = 0"
        )
    if warmup_steps + decay_steps > total_steps:
        return (
            f"warmup_steps ({warmup_steps}) + decay steps ({decay_steps}) must be <= the wsd schedule's "
            f"total_steps ({total_steps}): the warm-up would run into the decay"
        )
    return None


def _horizon_problem(
    kind: Any, params: NNSchedulerParams, *, n_epochs: int, n_updates: Optional[int] = None
) -> Optional[str]:
    """Why building a ``kind`` schedule from ``params`` refuses its horizon
    or warm-up, or ``None``. Pure: no optimizer or scheduler is built. One
    implementation for :meth:`Schedulers.__call__` and the configuration
    checks of ``ExperimentPlan.validate()`` / ``fit()`` (#506).

    ``n_updates`` is the run's planned optimizer updates (``None`` when they
    are unknown). A budget the run cannot resolve (an optimizer_update clock
    with no planned updates and no explicit budget) is not this check's: the
    build refuses it on its own.

    - An explicit ``total_steps`` shorter than the run: ``OneCycleLR`` raises
      mid-train once it is exhausted (losing that epoch's records), and
      LINEAR_WARMUP_DECAY's decay clamp silently trains the rest at LR=0. On
      the epoch clock NNx steps once per EPOCH (not per batch, the HF habit);
      on the optimizer_update clock once per committed update.
    - A ONE_CYCLE of one step (one epoch, on the epoch clock's default):
      ``OneCycleLR`` starts at the cycle's end, so the run would train at
      ``max_lr / 250000``.
    - A warm-up longer than the resolved ``total_steps`` (a default one
      too): the schedule would never reach the optimizer's LR, nor decay.
    """
    if kind not in (Schedulers.ONE_CYCLE, Schedulers.LINEAR_WARMUP_DECAY, Schedulers.WSD):
        return None
    updates = uses_update_clock(params)
    horizon = n_updates if updates else n_epochs
    total_steps = params.total_steps if params.total_steps is not None else horizon
    if total_steps is None:
        return None  # no budget to check: the build refuses the missing one
    if horizon is not None and total_steps < horizon:
        # An unknown length (horizon None) is not checked here: the
        # scheduler clock refuses an overrun when it happens.
        if updates:
            return (
                f"total_steps ({total_steps}) must be >= the run's planned optimizer updates ({horizon}) — an "
                "optimizer_update-clock scheduler steps once per committed update."
            )
        return (
            f"total_steps ({total_steps}) must be >= n_epochs ({horizon}) — "
            "NNx schedulers step once per epoch, not per batch."
        )
    if kind is Schedulers.ONE_CYCLE and total_steps < 2:
        unit = "optimizer updates" if updates else "epochs"
        remedy = "" if updates else ', or set clock="optimizer_update" to step once per update'
        return (
            f"one_cycle needs total_steps >= 2, got {total_steps}: a one-step cycle trains at its final learning "
            f"rate, about zero. Set total_steps to at least 2 {unit}{remedy}"
        )
    if kind is Schedulers.LINEAR_WARMUP_DECAY:
        warmup_steps = _warmup_steps(params, total_steps, n_epochs=n_epochs)
        if warmup_steps > total_steps:
            return f"warmup_steps ({warmup_steps}) must be <= the schedule's total_steps ({total_steps})"
    if kind is Schedulers.WSD and params.decay_fraction is not None:
        return _wsd_problem(_warmup_steps(params, total_steps, n_epochs=n_epochs), total_steps, params.decay_fraction)
    return None


def _warmup_steps(params: NNSchedulerParams, total_steps: int, *, n_epochs: int) -> int:
    """A warmup-decay schedule's warm-up: ``warmup_steps``, else a tenth of
    the schedule — of the run's epochs on the epoch clock (unchanged), and
    of its ``total_steps`` updates on the update clock, so a split
    update-clock run warms up exactly as the whole one."""
    if params.warmup_steps is not None:
        return params.warmup_steps
    return max(1, (total_steps if uses_update_clock(params) else n_epochs) // 10)


def _refuse(problem: Optional[str]) -> None:
    if problem is not None:
        raise ValueError(problem)
