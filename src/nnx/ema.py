"""Exponential moving averages of weights (FEAT-160).

:class:`MomentumSchedule` gives an EMA's momentum per update,
:class:`EMATeacher` keeps a frozen, eval-mode EMA copy of a module (the
target encoder of JEPA-style objectives), and :class:`EMACallback`
averages ``model.net``'s weights during training.

One EMA step is ``target <- momentum * target + (1 - momentum) * source``,
parameter by parameter, matched by name; buffers are not averaged.
"""

from __future__ import annotations

import copy
import math
import numbers
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Optional

import torch
from torch import nn

from ._step_helpers import freeze_module, placement_in
from ._validation import require_count
from ._warnings import _warn_at_user_frame
from .components import ComponentSpec
from .nn.callbacks import Callback, _changes_topology

__all__ = ["EMACallback", "EMATeacher", "MomentumSchedule"]

SCHEDULE_KINDS = ("constant", "linear", "cosine")


def _momentum(value: Any, what: str, owner: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real) or not 0.0 <= float(value) <= 1.0:
        raise ValueError(f"{owner} {what} must be a number in [0, 1], got {value!r}")
    return float(value)


@dataclass(frozen=True)
class MomentumSchedule:
    """An EMA momentum per update: constant, or from ``start`` to ``end`` linearly or along a half cosine."""

    kind: str
    start: float
    end: float

    def __post_init__(self) -> None:
        if self.kind not in SCHEDULE_KINDS:
            raise ValueError(f"MomentumSchedule kind must be one of {SCHEDULE_KINDS}, got {self.kind!r}")
        object.__setattr__(self, "start", _momentum(self.start, "start", "MomentumSchedule"))
        object.__setattr__(self, "end", _momentum(self.end, "end", "MomentumSchedule"))
        if self.kind == "constant" and self.end != self.start:
            raise ValueError(f"a constant MomentumSchedule has end == start, got {self.start} and {self.end}")

    @classmethod
    def constant(cls, momentum: float) -> MomentumSchedule:
        """The same momentum at every update."""
        return cls("constant", momentum, momentum)

    @classmethod
    def linear(cls, start: float, end: float) -> MomentumSchedule:
        """``start + (end - start) * k / K`` at update ``k`` of ``K``."""
        return cls("linear", start, end)

    @classmethod
    def cosine(cls, start: float, end: float) -> MomentumSchedule:
        """``end - (end - start) * (1 + cos(pi * k / K)) / 2`` at update ``k`` of ``K`` (BYOL / I-JEPA)."""
        return cls("cosine", start, end)

    def at(self, update: int, total: Optional[int]) -> float:
        """The momentum of update ``update`` (0-based) of ``total``; past ``total``, ``end``."""
        if self.kind == "constant":
            return self.start
        if total is None:
            raise ValueError(f"a {self.kind} MomentumSchedule needs the total number of updates")
        progress = min(1.0, update / total)
        if self.kind == "linear":
            return self.start + (self.end - self.start) * progress
        return self.end - (self.end - self.start) * (1.0 + math.cos(math.pi * progress)) / 2.0

    def state(self) -> dict[str, Any]:
        return {"kind": self.kind, "start": self.start, "end": self.end}

    @staticmethod
    def from_state(state: Mapping[str, Any]) -> MomentumSchedule:
        return MomentumSchedule(state["kind"], state["start"], state["end"])


def _ema_step(source: nn.Module, target: nn.Module, momentum: float) -> None:
    """One EMA step, by parameter name: ``target <- momentum * target + (1 - momentum) * source``.
    An entry equal to its source stays exactly equal: rounding would otherwise move frozen weights a little
    at every step. An integer parameter, which has no average, is copied.
    Raises ``KeyError`` when a target parameter has no same-named source parameter."""
    # Walk by named-parameter so the EMA continues to work when the
    # *source* has been augmented with extra submodules (typical
    # idiom: register the JEPA predictor under ``model.net`` so a
    # single optimizer picks it up). Any source param whose name is
    # absent from the target is something the EMA was never
    # responsible for and is skipped.
    src_by_name = dict(source.named_parameters())
    with torch.no_grad():
        for name, pt in target.named_parameters():
            ps = src_by_name.get(name)
            if ps is None:
                raise KeyError(
                    f"EMA target param {name!r} has no counterpart in the source; "
                    "did you swap the source network's structure after building "
                    "the target encoder?"
                )
            if not (pt.is_floating_point() or pt.is_complex()):
                pt.copy_(ps)
                continue
            equal = pt == ps
            pt.mul_(momentum).add_(ps, alpha=1.0 - momentum)
            pt.copy_(torch.where(equal, ps, pt))


@dataclass(frozen=True)
class _TargetWording:
    """How the shared EMA-target checks name the target in their messages."""

    the: str  # "the JEPA target encoder"
    params: str  # "JEPA target-encoder parameters"
    outside_fix: str  # what to do when the target is (part of) model.net
    shared_fix: str  # what to do when it shares model.net's parameters


def _check_ema_placement(net: nn.Module, target: nn.Module, wording: _TargetWording) -> None:
    """The EMA target sits outside ``net`` and shares none of its parameters."""
    path, shared = placement_in(net, target)
    if path is not None:
        if path == "":  # the online network itself, which the optimizer already trains
            where, cost = "model.net itself", "freezing it would freeze the online network"
        else:  # a copy registered under the net, so among the optimizer's parameters
            where, cost = f"model.net.{path}", "the optimizer would train it once unfrozen"
        raise ValueError(
            f"{wording.the} must not be part of model.net (it is {where}): model.net.train() would put "
            f"its dropout and BatchNorm in train mode, and {cost}; {wording.outside_fix}"
        )
    if shared is not None:
        raise ValueError(
            f"{wording.the} shares parameters with model.net (e.g. {shared}), so freezing it would "
            f"freeze the online network; {wording.shared_fix}"
        )


def _check_ema_target(
    net: nn.Module, target: nn.Module, optimizers: Mapping[str, torch.optim.Optimizer], wording: _TargetWording
) -> None:
    """Placement, then: no optimizer owns the target, and every target parameter has a
    same-named, same-shaped, same-device and same-dtype parameter in ``net``."""
    _check_ema_placement(net, target, wording)
    owned = {
        id(param) for optimizer in optimizers.values() for group in optimizer.param_groups for param in group["params"]
    }
    if any(id(p) in owned for p in target.parameters()):
        raise ValueError(f"an optimizer owns {wording.params}; the target is updated only by its EMA")
    sources = dict(net.named_parameters())
    unmatched = [n for n, p in target.named_parameters() if n not in sources or sources[n].shape != p.shape]
    if unmatched:
        raise ValueError(
            f"{wording.params} {unmatched} have no same-named, same-shaped counterpart in "
            "model.net, so the EMA cannot track them; rebuild the target from the current net"
        )
    moved = [n for n, p in target.named_parameters() if sources[n].device != p.device or sources[n].dtype != p.dtype]
    if moved:
        raise ValueError(
            f"{wording.params} {moved} are on another device or dtype than model.net's; move the "
            "target with the net (target.to(...)) or rebuild it from the current net"
        )


_TEACHER_WORDING = _TargetWording(
    the="the EMA teacher",
    params="EMA teacher parameters",
    outside_fix="keep EMATeacher.module outside model.net",
    shared_fix="build the teacher with EMATeacher(model.net)",
)


class EMATeacher:
    """A frozen, eval-mode EMA copy of a module, advanced by :meth:`update` once per optimizer update.

    Args:
        source: the module to copy (``model.net``, or the encoder inside it).
        schedule: the momentum per update; ``MomentumSchedule.constant(0.996)`` by default.
        total_updates: the run's number of updates, required by a linear or
            cosine schedule (past it, the schedule's ``end`` holds).

    Raises:
        TypeError: ``source`` is not an ``nn.Module``, or ``schedule`` not a ``MomentumSchedule``.
        ValueError: a linear or cosine schedule without ``total_updates``, or a
            ``source`` with uninitialized (lazy) parameters or buffers: run one
            forward pass first.

    Checkpointed as component ``"ema.teacher"`` (pass it in ``components=[...]``):
    the schedule, ``total_updates``, the copy's weights and the update count.
    """

    def __init__(
        self,
        source: nn.Module,
        *,
        schedule: Optional[MomentumSchedule] = None,
        total_updates: Optional[int] = None,
    ) -> None:
        if not isinstance(source, nn.Module):
            raise TypeError(f"EMATeacher needs an nn.Module source, got {type(source).__name__}")
        schedule = MomentumSchedule.constant(0.996) if schedule is None else schedule
        if not isinstance(schedule, MomentumSchedule):
            raise TypeError(f"EMATeacher schedule must be a MomentumSchedule, got {type(schedule).__name__}")
        if total_updates is not None:
            total_updates = require_count(total_updates, "total_updates", owner="EMATeacher", minimum=1)
        if schedule.kind != "constant" and total_updates is None:
            raise ValueError(f"EMATeacher with a {schedule.kind} momentum schedule needs total_updates")
        # The copy never runs a forward, so its lazy tensors would stay uninitialized.
        tensors = [*source.named_parameters(), *source.named_buffers()]
        pending = [name for name, tensor in tensors if nn.parameter.is_lazy(tensor)]
        if pending:
            raise ValueError(
                f"the EMA source has uninitialized (lazy) parameters or buffers {pending}, which a copy cannot "
                "average: run one forward pass through it first"
            )
        self.schedule = schedule
        self.total_updates = total_updates
        self.module = copy.deepcopy(source)
        freeze_module(self.module)
        self.updates = 0

    @property
    def momentum(self) -> float:
        """The momentum the next :meth:`update` applies."""
        return self.schedule.at(self.updates, self.total_updates)

    def update(self, source: nn.Module) -> None:
        """One EMA step from ``source``'s current parameters, then count it."""
        _ema_step(source, self.module, self.momentum)
        self.updates += 1

    def check(self, net: nn.Module, optimizers: Mapping[str, torch.optim.Optimizer]) -> None:
        """Refuse a teacher inside or sharing ``net``, owned by an optimizer, or out of step with ``net``'s
        parameter names, shapes, devices and dtypes."""
        _check_ema_target(net, self.module, optimizers, _TEACHER_WORDING)

    def component_spec(self) -> ComponentSpec:
        return ComponentSpec("ema.teacher", version=1)

    def component_state(self) -> dict[str, Any]:
        return {
            "schedule": self.schedule.state(),
            "total_updates": self.total_updates,
            "module": dict(self.module.state_dict()),
            "updates": self.updates,
        }

    def check_component_state(self, state: Mapping[str, Any], *, version: int) -> list[str]:
        problems = []
        if state.get("schedule") != self.schedule.state() or state.get("total_updates") != self.total_updates:
            problems.append(
                f"the checkpoint's EMA schedule {state.get('schedule')!r} over {state.get('total_updates')!r} updates "
                f"does not match this teacher's {self.schedule.state()!r} over {self.total_updates!r}"
            )
        saved = state.get("module")
        current = self.module.state_dict()
        if not isinstance(saved, Mapping) or set(saved) != set(current):
            problems.append("the checkpoint's EMA teacher does not match this teacher's parameters")
        count = state.get("updates")
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            problems.append(f"malformed EMA update counter {count!r}")
        return problems

    def load_component_state(self, state: Mapping[str, Any], *, version: int) -> None:
        self.module.load_state_dict(state["module"])
        freeze_module(self.module)
        self.updates = int(state["updates"])


class EMACallback(Callback):
    """Average ``model.net``'s parameters over training with an exponential moving average.

    Args:
        decay: the EMA momentum, in ``[0, 1)``.
        every: average after every ``every``-th committed optimizer update.
        eval_with_ema: when True, ``on_train_end`` copies the averaged
            parameters into ``model.net``, so evaluation, prediction, export
            and the run's final LAST checkpoint (re-saved after
            ``on_train_end``) hold them. The trained (online) parameters are
            kept in this callback's component state, and a stateful resume
            from that LAST puts them back before training continues. A fit
            that fails or is interrupted after an update leaves the averaged
            parameters too; one that breaks off before its first update
            leaves the parameters ``model.net`` had.

    The average moves only at an optimizer update NNx sees: a step function
    must call ``ctx.report_update()`` after each one. A session that reports
    no update, and a run that never reaches ``every`` updates, have nothing to
    install: they keep the trained parameters in ``model.net`` and warn. A
    resumed session shorter than ``every`` installs the average so far, as an
    uninterrupted run would.

    With ``eval_with_ema``, list this callback after one that changes the
    net's topology (``[QATLifecycleCallback(), EMACallback()]``).
    ``on_train_end`` runs in reverse order, so the average is installed first
    and then converted.

    Raises:
        ValueError: ``decay`` outside ``[0, 1)``; ``every`` < 1; before
            training, a topology-changing callback listed after this one with
            ``eval_with_ema``; at ``on_train_begin``, a run with more than one
            optimizer or a net with uninitialized (lazy) layers; at
            ``on_train_end``, a net that lost averaged parameters.

    Checkpointed as component ``"ema.weights"``: ``decay``, ``every``, the
    averaged parameters, the counts and, after ``eval_with_ema`` swapped
    them out, the online parameters, so a stateful resume continues both.
    """

    distributed = "all"  # identical on every rank, and it writes no files

    def __init__(self, decay: float = 0.999, *, every: int = 1, eval_with_ema: bool = True) -> None:
        if isinstance(decay, bool) or not isinstance(decay, numbers.Real) or not 0.0 <= float(decay) < 1.0:
            raise ValueError(f"EMACallback decay must be a number in [0, 1), got {decay!r}")
        self.decay = float(decay)
        self.every = require_count(every, "every", owner="EMACallback", minimum=1)
        self.eval_with_ema = bool(eval_with_ema)
        self.teacher: Optional[EMATeacher] = None
        self.seen = 0  # committed updates seen in this run
        self._resumed_seen = 0  # those of earlier sessions, which a stateful resume restored
        self._net: Optional[nn.Module] = None  # model.net of the current fit
        self._online: Optional[dict[str, torch.Tensor]] = None  # the online parameters eval_with_ema replaced

    def on_train_begin(self, ctx: Any) -> None:
        optimizers = ctx.optimizers or {}
        if len(optimizers) > 1:
            raise ValueError(
                f"EMACallback averages model.net once per optimizer update; this run steps {len(optimizers)} "
                f"optimizers ({sorted(optimizers)}), so each training step would count {len(optimizers)} times"
            )
        net: nn.Module = ctx.model.net
        self._net = net
        self.teacher = EMATeacher(net, schedule=MomentumSchedule.constant(self.decay))
        self.seen = self._resumed_seen = 0
        self._online = None

    def on_optimizer_update(self, ctx: Any, event: Any) -> None:
        assert self.teacher is not None
        self.seen += 1
        if self.seen % self.every == 0:
            self.teacher.update(ctx.model.net)

    def on_train_end(self, ctx: Any) -> None:
        if getattr(ctx, "failed_before_update", False):
            return  # nothing trained, and a failed resume has handed the caller's weights back
        if self.eval_with_ema and self.teacher is not None:
            if self.teacher.updates == 0 or self.seen == self._resumed_seen:
                # The teacher holds nothing of what this session trained.
                _warn_at_user_frame(
                    f"EMACallback averaged nothing: it saw {self.seen - self._resumed_seen} optimizer updates in "
                    f"this session and averages every {self.every}, so model.net keeps its trained weights; a step "
                    "function must call ctx.report_update() after each optimizer.step(), and every= must not "
                    "exceed the run's updates"
                )
                return
            averaged = dict(self.teacher.module.named_parameters())
            lost = sorted(averaged.keys() - dict(ctx.model.net.named_parameters()).keys())
            if lost:
                raise ValueError(
                    f"model.net no longer has the averaged parameters {lost}: a callback listed after EMACallback "
                    "changed the net as training ended; list EMACallback after it"
                )
            online: dict[str, torch.Tensor] = {}
            with torch.no_grad():
                for name, param in ctx.model.net.named_parameters():
                    if name in averaged:
                        online[name] = param.detach().clone()
                        param.copy_(averaged[name])
            self._online = online

    def _spec(self) -> dict[str, Any]:
        return {"decay": self.decay, "every": self.every}

    def component_spec(self) -> ComponentSpec:
        return ComponentSpec("ema.weights", version=1)

    def component_state(self) -> dict[str, Any]:
        assert self.teacher is not None
        return {
            "spec": self._spec(),
            "weights": dict(self.teacher.module.state_dict()),
            "updates": self.teacher.updates,
            "seen": self.seen,
            "online": self._online,
        }

    def check_component_state(self, state: Mapping[str, Any], *, version: int) -> list[str]:
        problems = []
        if state.get("spec") != self._spec():
            problems.append(
                f"the checkpoint's EMA {state.get('spec')!r} does not match this callback's {self._spec()!r}"
            )
        if not isinstance(state.get("weights"), Mapping):
            problems.append("the checkpoint's EMA weights are not a state dict")
        for key in ("updates", "seen"):
            count = state.get(key)
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                problems.append(f"malformed EMA counter {key}={count!r}")
        online = state.get("online")
        if online is not None and not isinstance(online, Mapping):
            problems.append("the checkpoint's online weights are not a state dict")
        return problems

    def load_component_state(self, state: Mapping[str, Any], *, version: int) -> None:
        assert self.teacher is not None  # on_train_begin built it from the resumed net
        self.teacher.module.load_state_dict(state["weights"])
        freeze_module(self.teacher.module)
        self.teacher.updates = int(state["updates"])
        self.seen = self._resumed_seen = int(state["seen"])
        online = state.get("online")
        if online is not None:  # a final LAST holds the averaged weights: train on from the online ones
            assert self._net is not None
            params = dict(self._net.named_parameters())
            if set(online) != set(params):
                raise ValueError(
                    "the checkpoint's online weights do not match model.net's parameters: "
                    f"{sorted(set(online) ^ set(params))}"
                )
            with torch.no_grad():
                for name, value in online.items():
                    params[name].copy_(value)


def _check_callback_order(callbacks: Optional[Sequence[Any]]) -> None:
    """Refuse, before any run is reserved, a topology-changing callback listed
    after an :class:`EMACallback` that installs its average: ``on_train_end``
    runs in reverse order, so the average would meet the changed net."""
    listed = list(callbacks or ())
    for index, callback in enumerate(listed):
        if not (isinstance(callback, EMACallback) and callback.eval_with_ema):
            continue
        changing = [type(later).__name__ for later in listed[index + 1 :] if _changes_topology(later)]
        if changing:
            raise ValueError(
                f"EMACallback is listed before {changing}, which change model.net's topology as training ends "
                "(on_train_end runs in reverse order), so the average could not be installed; list EMACallback "
                "after them, or pass eval_with_ema=False"
            )
