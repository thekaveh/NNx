---
id: FEAT-160
title: "[FEAT-160] Add an EMA weight-averaging callback and a shared EMA teacher"
labels: ["enhancement", "area: training", "priority: P2", "roadmap: 2026-12-03"]
sources: ["GA Q5 P-EMA (E1, E3)", "LT top-10 item 3", "LT §Callbacks (EMA / SWA row)"]
depends_on: ["FEAT-153"]
related_issues: [257, 531, 560, 782, 215, 87]
status: READY
---

**Category:** Training · **Priority:** P2 · **Size:** L · **Evidence:** read at `747ac31` (develop); re-checked at `a237f15`

## Summary

FEAT-160: NNx's only exponential moving average (EMA) of weights lives inside the JEPA paradigm (`update_ema` and the target checks in `JEPAObjective.check_run`), so a run that wants an averaged copy of its weights, or another self-distillation objective that needs an EMA teacher, has to rewrite both. Add `src/nnx/ema.py` with `MomentumSchedule`, `EMATeacher` (a frozen EMA copy with the JEPA target's checks, shared with JEPA) and `EMACallback(decay=0.999, *, every=1, eval_with_ema=True)`, checkpointed as a component. JEPA's results and messages stay the same.

## Context

**What happens today.** The EMA step is a JEPA function, `update_ema` (`src/nnx/paradigms/jepa.py`). It validates the momentum (L95–L97):

```python
    momentum = require_real_or_scalar_tensor(
        momentum, "momentum", owner="update_ema", minimum=0, maximum=1, exclusive_max=True
    )
```

and, after a comment block, runs the loop (L105–L115):

```python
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
            pt.mul_(momentum).add_(ps, alpha=1.0 - momentum)
```

and the checks that make an EMA target safe are written for JEPA only, inside `JEPAObjective.check_run` (`src/nnx/paradigms/jepa_objective.py` L193–L228): placement outside `model.net` (`_check_target_placement`, L72–L93), no optimizer owning it, and same-named, same-shaped, same-device, same-dtype parameters in the net. There is no callback that averages weights; the built-in callbacks are `EarlyStopping`, `LRMonitor`, `ModelCheckpoint`, `TensorBoardCallback` and `WandbCallback` (`src/nnx/__init__.py` L132–L139).

**Why it matters.** Weight averaging is a standard training feature: Lightning has `WeightAveraging` (2.6.0), Keras `use_ema` and `SwapEMAWeights`, Ignite `ema_handler` (the roadmap study (reports/NNx research and ecosystem roadmap.md, [report](https://github.com/thekaveh/NNx/blob/173f95b/reports/NNx%20research%20and%20ecosystem%20roadmap.md)), training-frameworks survey, top-10 item 3). The study's generative mapping (Q5, P-EMA) found that DINO-style and V-JEPA-style objectives need the same EMA teacher JEPA has, with the same safety checks; a shared `EMATeacher` is the base for them.

**History.**
- #257 (FEAT-040) added `jepa_objective` and moved the target checks into `check_run`.
- #531 (FIX-064) made a target inside or sharing `model.net` a refusal (`placement_in`, `_check_target_placement`).
- #560 (FIX-092) checkpointed `ema_momentum` so a resume with another momentum is refused; this ticket's components follow that rule (a resume with another decay or schedule is refused).
- #782 (FEAT-057) shares the placement check between the JEPA target and the KD teacher through `placement_in`; `EMATeacher` reuses the same helper.
- #215 (FEAT-005) is the component-state registry: `NNModel.train` and `Trainer.train` collect components from callbacks automatically, validate every saved state before anything changes, call `on_train_begin`, then load the states (`src/nnx/components.py` module docstring).
- #87 made `NNModel.train` and `Trainer.train` re-save LAST from the live net after `on_train_end` (the comment at `src/nnx/nn/nn_model.py` L6042–L6050 and `_save_final_last`, L6107–L6154), with `registry.collect()` component states. So when `eval_with_ema` copies the average into `model.net`, the final LAST holds the average; the callback keeps the online weights in its component so a stateful resume trains on from them.

**Background for the worker.**
- *EMA of weights*: after each optimizer update, `ema ← m × ema + (1 − m) × online`, parameter by parameter, with momentum `m` close to 1 (0.99–0.9999). The averaged weights are smoother than the online ones and often evaluate better (Polyak averaging).
- *EMA teacher*: a frozen EMA copy of the network that produces targets for the online network, as in BYOL (Grill et al., 2020, "Bootstrap Your Own Latent", arXiv:2006.07733) and I-JEPA (Assran et al., 2023, "Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture", arXiv:2301.08243). Both raise the momentum from `start` (0.996) to `end` (1.0) along a half cosine: `m_k = end − (end − start) × (1 + cos(π k / K)) / 2` at update `k` of `K`.
- *`on_optimizer_update(ctx, event)`* (`src/nnx/nn/callbacks.py` L60–L66): the callback hook called once per committed optimizer update. At `747ac31` it fires only in objective runs (`objective=...`, under `NNModel.train` and `Trainer.train`); FEAT-153 makes it fire on the default step, in step-function runs and under `Trainer`. With several optimizers, the hook fires once per optimizer per committed update.
- *Component*: an object with `component_spec()`, `component_state()`, `load_component_state(state, *, version)` and an optional `check_component_state(state, *, version) -> list[str]`; a non-empty list refuses the resume with `ComponentRestoreError` before anything is restored. `ComponentSpec(name, version=1, required=True)`: a required component missing from a stateful checkpoint refuses the resume. State must be `torch.load(weights_only=True)`-safe.
- *`placement_in(net, module)`* (`src/nnx/_step_helpers.py` L143–L154) returns where `module` sits under `net` and the first parameter it shares with `net`; *`freeze_module(module)`* (L157–L165) sets `requires_grad=False` and eval mode.
- *Run-id invariant*: callbacks are not part of `NNRun.state()`, so adding a callback does not change a run id; nothing in this ticket touches run identity.

**Proposal.**

1. New file `src/nnx/ema.py` with this content. The EMA loop and the check bodies are moved from the JEPA files unchanged; only the target's name in the messages becomes a parameter (`_TargetWording`).

```python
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
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Optional

import torch
from torch import nn

from ._step_helpers import freeze_module, placement_in
from ._validation import require_count
from .components import ComponentSpec
from .nn.callbacks import Callback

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
            pt.mul_(momentum).add_(ps, alpha=1.0 - momentum)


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
        ValueError: a linear or cosine schedule without ``total_updates``.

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
            from that LAST puts them back before training continues.

    Raises:
        ValueError: ``decay`` outside ``[0, 1)``; ``every`` < 1; at
            ``on_train_begin``, a run with more than one optimizer.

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
        self.seen = 0
        self._online = None

    def on_optimizer_update(self, ctx: Any, event: Any) -> None:
        assert self.teacher is not None
        self.seen += 1
        if self.seen % self.every == 0:
            self.teacher.update(ctx.model.net)

    def on_train_end(self, ctx: Any) -> None:
        if self.eval_with_ema and self.teacher is not None:
            averaged = dict(self.teacher.module.named_parameters())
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
        self.seen = int(state["seen"])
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
```

   Notes on behaviour the worker must keep:
   - `EMACallback` builds its teacher in `on_train_begin` from the net as it is then. On a stateful resume the registry calls `on_train_begin` first and `load_component_state` after, so the saved average replaces the fresh copy.
   - `ctx.optimizers` is `None` under `NNModel.train` (one optimizer) and a dict under `Trainer`. With two or more optimizers the hook fires once per optimizer per commit, which would count a step twice; that run is refused. Averaging per optimizer is out of scope.
   - `eval_with_ema=True` copies the average into `model.net` in `on_train_end` (also when the fit failed) and keeps the replaced online parameters in `_online`. The final LAST is re-saved after `on_train_end` (#87), so its `net_state` is the average and its `"ema.weights"` component carries `online`. A stateful resume from it calls `on_train_begin` (which records `model.net` in `_net`) and then `load_component_state`, which copies `online` back into the net, so training continues from the trained weights and the resume is bit-exact. LAST files written during training, and BEST, hold the online weights with `online: None`.
   - `load_component_state` raises `ValueError("the checkpoint's online weights do not match model.net's parameters: [...]")` when the saved names differ from the net's; the registry then rolls every restored component back.
   - `EMATeacher` does not register itself: a run that uses one passes it in `components=[teacher]`.

2. `src/nnx/paradigms/jepa.py`, `update_ema`: keep the signature, docstring and the `require_real_or_scalar_tensor` line; replace the comment block and the loop (L98–L115) with
   ```python
       from ..ema import _ema_step

       _ema_step(source, target, momentum)
   ```
   The import stays inside the function: `nnx.ema` imports `nnx.nn.callbacks`, and a module-level import here would load it while `nnx.paradigms` is still initializing. The arithmetic (`pt.mul_(momentum).add_(ps, alpha=1.0 - momentum)` in the same parameter order) is unchanged, so JEPA's weights are bit-identical.

3. `src/nnx/paradigms/jepa_objective.py`:
   - Imports (L35): drop `placement_in` from the `.._step_helpers` import and add `from ..ema import _check_ema_placement, _check_ema_target, _TargetWording`.
   - Before `_check_target_placement` add
     ```python
     _JEPA_WORDING = _TargetWording(
         the="the JEPA target encoder",
         params="JEPA target-encoder parameters",
         outside_fix="pass a build_target_encoder(model.net) copy kept outside the net",
         shared_fix="build it with build_target_encoder(model.net)",
     )
     ```
     These strings rebuild today's messages exactly.
   - `_check_target_placement` keeps its name and docstring (the imperative step in `jepa.py` L418 imports it) and its body becomes `_check_ema_placement(net, target_encoder, _JEPA_WORDING)`.
   - In `check_run`, replace `_check_target_placement(net, self.target_encoder)` with `_check_ema_target(net, self.target_encoder, optimizers, _JEPA_WORDING)`, and delete the three blocks it now covers: the `if any(id(p) in owned ...)` ownership refusal (L199–L200), the `sources`/`unmatched` block (L210–L218) and the `moved` block (L219–L228). The `owned` count, the predictor checks and the topology check stay. One visible change: a run with both a bad target and a bad predictor now reports the target first. No existing test has both (`uv run pytest tests/test_jepa_objective.py` passes unchanged).

4. Exports, `src/nnx/__init__.py`:
   - Add `ema,` to the `from . import (...)` list, after `distributed,`.
   - After the `from .diffusion import (...)` block (it ends at L75, before the `# Lower-level NNModel.train compatible factory` comment) add `from .ema import EMACallback, EMATeacher, MomentumSchedule`; this is where ruff's import sorting puts it.
   - In `__all__`, add `"EMACallback",` after `"WandbCallback",` under `# Callbacks`, and after the `"lm_tasks",` entry add
     ```python
         # Exponential moving averages of weights: EMA callback and teacher (FEAT-160)
         "ema",
         "EMATeacher",
         "MomentumSchedule",
     ```
   - `tests/test_public_api_exports.py`: add `"ema",` to the `facades` list after `"distributed",`.

5. Docs:
   - `scripts/docs/api_reference_catalog.txt` §7.1: after `@api nnx.nn.callbacks.WandbCallback` add `@api nnx.ema.EMACallback`, `@api nnx.ema.EMATeacher` and `@api nnx.ema.MomentumSchedule` (one per line, blank lines between, as the neighbours), then `uv run python -m scripts.docs.build_api_reference`.
   - `docs/concepts.md` §5: add `EMACallback` to the "Built-in callbacks:" list (L646) and to the listener list at L29, and add after the `LRMonitor` paragraph:
     ```markdown
     `EMACallback(decay=0.999, *, every=1, eval_with_ema=True)` (`nnx.ema`) keeps an exponential moving average of `model.net`'s parameters: after every `every`-th committed optimizer update, `ema ← decay · ema + (1 − decay) · online`. With `eval_with_ema=True` it copies the average into `model.net` when training ends, so `evaluate`, `predict`, export and the final LAST checkpoint use it; validation during training, BEST and the LAST files written during training use the online weights. The average (and, in the final LAST, the online weights) is component `ema.weights` (§14.1): a stateful resume continues the average from the online weights, and a resume with another `decay` or `every` is refused. A run with several optimizers is refused. `EMATeacher(source, *, schedule=MomentumSchedule.cosine(0.996, 1.0), total_updates=K)` is the same average as a frozen, eval-mode teacher module for self-distillation objectives; `teacher.check(model.net, optimizers)` refuses a teacher inside or sharing the net, owned by an optimizer, or out of step with the net's parameter names, shapes, devices and dtypes.
     ```
   - `docs/capabilities.md` Callbacks bullet (L53–L56): after "`WandbCallback` (`wandb` extra)" add ", and `EMACallback` (weight averaging, `nnx.ema`, with the shared `EMATeacher`)".
   - `README.md` L318: add `EMACallback` to the listener list. Then `uv run python -m scripts.docs.build_pypi_readme`: `PYPI_README.md` repeats that line, and `tests/test_pypi_publication.py` compares it with its render.
   - `docs/jepa.md` L20 (`nnx.update_ema` row): append "The same step backs `nnx.EMATeacher` and `nnx.EMACallback` ([Concepts §5](concepts.md#5-callbacks))."
   - If FEAT-161 has landed first, these lists already name its loggers; keep them.

6. `CHANGELOG.md`, `## [Unreleased]`, `### Added` (L65), as the last bullet of that list:
   ``- **EMA weight averaging and a shared EMA teacher.** `nnx.EMACallback(decay=0.999, every=1, eval_with_ema=True)` averages `model.net`'s weights once per committed update and is checkpointed, so a resume continues the average; `nnx.EMATeacher` with `MomentumSchedule.constant/linear/cosine` is a frozen EMA teacher with the JEPA target's safety checks, which JEPA now shares. JEPA results are unchanged.``

7. Tests, new file `tests/test_ema.py` (autouse fixture: `monkeypatch.chdir(tmp_path)` and `NNX_TQDM_DISABLE=1`; a 3-in, 1-out `Nets.FEED_FWD` regression model with `set_seed(0)`, `hidden_dims=[4]`, `dropout_prob=0.0`; `_params(n_epochs)` = 12 rows, `batch_size=4`, SGD `max_lr=0.05`, so 3 updates per epoch):
   - `test_momentum_schedules_at_start_middle_and_end`: constant 0.99 at 0 and 5; `linear(0.9, 1.0)` at 0, 5, 10, 20 of 10 is `[0.9, 0.95, 1.0, 1.0]`; `cosine(0.996, 1.0)` at 0, 5, 10 is `[0.996, 0.998, 1.0]` and at 3 equals `1 - 0.004 * (1 + cos(0.3π)) / 2`; `from_state(state())` round-trips; `linear(1.5, 1.0)` raises `MomentumSchedule start must be a number in \[0, 1\], got 1.5`; `cosine.at(0, None)` raises `a cosine MomentumSchedule needs the total number of updates`.
   - `test_the_teacher_is_a_frozen_copy_and_updates_by_the_formula`: a `Sequential(Linear(3, 4), ReLU(), Linear(4, 2))` source, `EMATeacher(source, schedule=MomentumSchedule.linear(0.5, 0.9), total_updates=4)`; the copy is frozen and in eval mode; four updates after adding `0.1 * (k + 1)` to every source parameter match the hand formula with `m = 0.5 + 0.4 * k / 4` (`atol=1e-6`); `EMATeacher(source, schedule=MomentumSchedule.cosine(0.9, 1.0))` raises `EMATeacher with a cosine momentum schedule needs total_updates`.
   - `test_the_teacher_refuses_a_misplaced_or_owned_copy`: registering `teacher.module` under the net raises `the EMA teacher must not be part of model.net \(it is model.net.teacher\)`; an SGD over `teacher.module.parameters()` raises `an optimizer owns EMA teacher parameters`.
   - `test_update_ema_is_bit_identical_to_the_old_loop`: two deep copies of a target; `update_ema(source, a, 0.9)` and the old loop (`pt.mul_(0.9).add_(ps, alpha=0.1)` by name, written in the test) give `torch.equal` parameters; `EMATeacher(source, schedule=MomentumSchedule.constant(0.9))` started from the same copy gives `torch.equal` after one `update`.
   - `test_the_callback_matches_a_hand_ema_loop`, parametrized `every` in `{1, 2}`: a `_Snapshots` callback stores the parameters at `on_train_begin` and after every `on_optimizer_update`; train 2 epochs with `objective=supervised_objective()` and `callbacks=[snapshots, EMACallback(0.9, every=every, eval_with_ema=False)]`; replay `expected = 0.9 * expected + 0.1 * online` on every `every`-th snapshot; assert 6 snapshots, `seen == 6`, `teacher.updates == 6 // every`, the teacher equals `expected` (`atol=1e-6`), and `model.net` still holds the last online weights.
   - `test_the_callback_averages_on_the_default_step`: the same as above with `every=1` and no `objective=` (the default step). It needs FEAT-153 and fails before it (the hook fires 0 times).
   - `test_eval_with_ema_leaves_the_averaged_weights_in_the_net`: after `train`, every `model.net` parameter `torch.equal`s the teacher's.
   - `test_eval_with_ema_saves_the_average_in_last_and_resumes_exactly`: a straight 2-epoch run with `EMACallback(0.9)`; separately, a 1-epoch run with `EMACallback(0.9)` whose `NNCheckpoint.load(run=run.id, type=Checkpoints.LAST).net_state` `torch.equal`s the teacher's parameters, then a stateful resume (`_params(1, resume_from_run_id=run.id)`, new `EMACallback(0.9)`) for one more epoch. The resumed teacher and the resumed `model.net` `torch.equal` the straight run's. (Without the `online` restore the net check fails.)
   - `test_a_resume_continues_the_average`: one epoch with `EMACallback(0.9, eval_with_ema=False)`, save the teacher's state dict, then `_params(1, resume_from_run_id=run.id)` with a new `EMACallback(0.9, eval_with_ema=False)` and `_Snapshots`; replaying the resumed snapshots from the saved average gives the resumed teacher (`atol=1e-6`), with `seen == 6` and `updates == 6`.
   - `test_a_resume_refuses_another_decay`: resuming with `EMACallback(0.99)` raises `ComponentRestoreError` matching `the checkpoint's EMA \{'decay': 0.9, 'every': 1\} does not match`.
   - `test_the_callback_validates_its_arguments`: `decay=1.0` raises `EMACallback decay must be a number in \[0, 1\), got 1.0`; `every=0` raises `ValueError` matching `every`.
   - `test_the_callback_refuses_several_optimizers`: `Trainer(_model()).train(params, objective=supervised_objective(), callbacks=[EMACallback()])` with two SGD optimizers, `"body"` over `NNParamGroupSpec(name_pattern="layers.0.*")` and `"head"` over `"layers.1.*"` (built with `NNTrainerParams.builder().n_epochs(1).train_loader(...).optimizer(...).optimizer(...).build()`), raises `ValueError` matching `EMACallback averages model.net once per optimizer update; this run steps 2 optimizers`.

**Worker setup.** Branch from `develop` after FEAT-153 has merged. `uv sync --frozen --all-extras` installs torch and every extra the tests need.

## Acceptance criteria

- [ ] Written first: the new tests fail on `develop` before the change (the module does not exist). Check: `uv run pytest tests/test_ema.py` on `develop` with only the test file added
- [ ] Momentum schedules and the teacher follow the formulas and refuse a misplaced or optimizer-owned teacher. Check: `uv run pytest tests/test_ema.py -k "momentum or teacher"`
- [ ] JEPA's EMA arithmetic is bit-identical, and every JEPA test passes without edits. Check: `uv run pytest tests/test_ema.py::test_update_ema_is_bit_identical_to_the_old_loop tests/test_jepa_objective.py tests/test_paradigms_jepa.py tests/test_paradigms_jepa_masks.py tests/test_jepa_encoder_rebuild.py`, and `git diff develop -- tests/test_jepa_objective.py tests/test_paradigms_jepa.py tests/test_paradigms_jepa_masks.py tests/test_jepa_encoder_rebuild.py` is empty.
- [ ] `EMACallback`'s weights match a hand EMA loop, on an objective run and on the default step. Check: `uv run pytest tests/test_ema.py -k "hand_ema_loop or default_step"`
- [ ] `eval_with_ema` leaves the average in `model.net` and the final LAST; a resume from it is bit-exact; another decay is refused; several optimizers are refused. Check: `uv run pytest tests/test_ema.py -k "eval_with_ema or resume or several_optimizers or validates"`
- [ ] The new names are exported. Check: `uv run pytest tests/test_public_api_exports.py`
- [ ] Docs describe the callback and the teacher; `docs/api.md` and `PYPI_README.md` are regenerated. Check: `uv run python -m scripts.docs.build_api_reference && uv run python -m scripts.docs.build_pypi_readme && git diff --exit-code docs/api.md PYPI_README.md && uv run python -m scripts.docs.build_docs --check`
- [ ] `uv run ruff check src/ tests/ examples/ scripts/` and `uv run ruff format --check src/ tests/ examples/ scripts/` pass. Check: `uv run ruff check src/ tests/ examples/ scripts/ && uv run ruff format --check src/ tests/ examples/ scripts/`
- [ ] `uv run pyright --warnings` passes. Check: `uv run pyright --warnings`
- [ ] The CHANGELOG `### Added` bullet from step 6 is present. Check: `grep -c "EMA weight averaging and a shared EMA teacher" CHANGELOG.md` prints `1`.

## Evidence

| Location | What it shows |
|---|---|
| [jepa.py L56-L115](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/paradigms/jepa.py#L56-L115) | `build_target_encoder`, `update_ema` |
| [jepa.py L410-L423](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/paradigms/jepa.py#L410-L423) | The imperative step imports `_check_target_placement` |
| [jepa_objective.py L26-L93](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/paradigms/jepa_objective.py#L26-L93) | Imports; `_check_target_placement` |
| [jepa_objective.py L172-L237](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/paradigms/jepa_objective.py#L172-L237) | `check_run`: the target checks this ticket moves |
| [_step_helpers.py L143-L165](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/_step_helpers.py#L143-L165) | `placement_in`, `freeze_module` |
| [callbacks.py L34-L70](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/callbacks.py#L34-L70) | `Callback`, `distributed`, `on_optimizer_update` |
| [components.py L1-L40](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/components.py#L1-L40) | Callbacks are collected as components; validate → `on_train_begin` → load |
| [components.py L81-L104](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/components.py#L81-L104) | `ComponentSpec(required=True)` |
| [__init__.py L132-L139](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/__init__.py#L132-L139) | The built-in callbacks exported today |
| [GA Q5](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_generative_a.md) | P-EMA E1–E3: `MomentumSchedule`, `EMATeacher`, `EMACallback` |
| [LT](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/libraries_training_frameworks.md) | EMA / SWA in Lightning, Keras, Ignite; NNx's is JEPA-internal (top-10 item 3) |
| [nn_model.py L6042-L6062](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L6042-L6062) | LAST is re-saved from the live net after `on_train_end` (#87) |
| #257, #531, #560, #782, #215, #87 | JEPA objective; placement refusals; checkpointed momentum; shared placement check; component registry; LAST after `on_train_end` |

## Scope

**In:** `src/nnx/ema.py` (`MomentumSchedule`, `EMATeacher`, `EMACallback`); JEPA's EMA step and target checks moved onto it; exports; docs; tests.

**Out:**
- Swapping the average in for validation during training (no hook runs before validation), and BEST on the averaged weights.
- `jepa_objective` accepting an `EMATeacher` or a momentum schedule, and its `loss="l1"` (P-EMA E2), and DINO / V-JEPA objectives (P-SSL-LOSSES).
- Averaging per optimizer in multi-optimizer runs, averaging buffers, SWA.

## Dependencies

**Blocked by:** FEAT-153 (on_optimizer_update on every path).
**Blocks:** —
**Related:** #257, #531, #560, #782, #215, #87. Assumes FEAT-153 provides `on_optimizer_update(ctx, event)` once per committed update and optimizer on the default step, in step-function runs and under `Trainer`, with `ctx.optimizers` set to the run's optimizer dict under `Trainer` and `None` under `NNModel.train`, as at `747ac31`.
