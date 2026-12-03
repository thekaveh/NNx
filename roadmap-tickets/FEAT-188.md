---
id: FEAT-188
title: "[FEAT-188] Add a StochasticObjective base with a checkpointed generator"
labels: ["enhancement", "area: training", "priority: P2", "roadmap: 2026-12-03"]
sources: ["GA Q5 P-OBJ-BASE", "GB P-SAMPLED-OBJ"]
depends_on: ["FIX-161"]
related_issues: [960, 257]
status: READY
---

**Category:** Training · **Priority:** P2 · **Size:** M · **Evidence:** read at `747ac31` (develop); re-checked at `a237f15`; measured in the roadmap study at `5235014`

## Summary

FEAT-188: Every objective that draws its own random numbers (noise, timesteps, collocation points, random projections) must hand-write the seeded generator, its reset at each run and its checkpointed component state, as `DiffusionObjective` does in about 50 lines. This ticket moves that code into a public base class, `nnx.StochasticObjective`, adds `ObjectiveContext.device`, and moves `DiffusionObjective` onto the base with bit-identical draws, the same component name and the same saved state, proved by tests committed before the refactor.

## Context

**What happens today.** `DiffusionObjective` owns its generator and resets it per run (`src/nnx/diffusion/objective.py` L119–L135):

```python
    def check_run(self, model: Any, *, optimizers: Mapping[str, torch.optim.Optimizer], callbacks: Any) -> None:
        """A new run starts the noise stream afresh — from ``seed``, or from
        one draw of the (just seeded) global RNG — whatever an earlier run of
        this instance drew; a stateful resume then restores the saved stream."""
        self._generator = None

    # ---------- the objective ----------

    @property
    def generator(self) -> torch.Generator:
        """The objective's own CPU generator (created at first use)."""
        if self._generator is None:
            seed = self.seed
            if seed is None:
                seed = int(torch.randint(0, 2**62, (1,)).item())  # one draw: reproducible under set_seed
            self._generator = torch.Generator().manual_seed(seed)
        return self._generator
```

and its checkpointed component state (L196–L207):

```python
    def _spec(self) -> dict[str, Any]:
        return {"objective": "diffusion", "loss": _TERM, "T": int(self.schedule.T), "schedule": self._fingerprint}

    def component_spec(self) -> ComponentSpec:
        return ComponentSpec("diffusion.objective", version=1)

    def component_state(self) -> dict[str, Any]:
        state = self._generator.get_state() if self._generator is not None else None
        return {"spec": self._spec(), "generator": state}
```

`check_component_state` (L208–L216) refuses another spec or a malformed generator state, and `load_component_state` (L218–L225) restores it. None of this is reusable: an objective written outside `nnx.diffusion` copies it. `ObjectiveContext` (`src/nnx/objectives.py` L155–L176) has no device field, so an objective that draws on a CPU generator must find the model's device itself.

**Why it matters.** The roadmap study's objective-form implementations of nine research methods repeated this boilerplate in each one ("generator property, `check_run` reset, component spec/state/check/load (about 17-25 lines per objective)", generative A Q1). Its PINN objective drew on the CPU and never moved the points to the model's device, so it "would fail on CUDA" (generative B §3, Gaps). The objective-library tickets FEAT-189 (flow matching) and FEAT-192 (LeJEPA) build on this base.

**History.**
- #257 (FEAT-040) added `DiffusionObjective` with its own generator: "the timesteps and noise come from the objective's **own** generator", checkpointed as component `"diffusion.objective"`. This ticket keeps that contract and that component name, so checkpoints written before it resume after it.
- #960 (FEAT-111, open) adds `NoiseSchedule.q_sample` and moves `_extract` from `diffusion/training.py` to `diffusion/schedules.py`; it rewrites `objective.py`'s noising lines (L178–L180 at `747ac31`) and deletes its `_extract` import (L53). This ticket lands first: its diff to `objective.py` keeps `from .training import _extract` as a context line, and FEAT-111 (#960), which comes later in the worker's order, rebases onto it.

**Background for the worker.**
- *Objective* (`nnx.objectives.Objective`): a callable `(ObjectiveContext) -> ObjectiveResult` passed as `NNModel.train(..., objective=...)`. The shared update engine owns backward, accumulation, clipping and the optimizer step. `check_run(model, *, optimizers, callbacks)` is called once before any run is reserved (`_check_objective_run`, `src/nnx/objectives.py` L269–L284).
- *Checkpointable component* (FEAT-005, `src/nnx/components.py`): an object with `component_spec() -> ComponentSpec(name, version)`, `component_state() -> dict`, `check_component_state(state, *, version) -> list[str]` (problems; non-empty refuses the resume with `ComponentRestoreError` before anything is restored) and `load_component_state(state, *, version)`. The training loop saves the objective's state in every checkpoint and restores it on a stateful resume.
- *The documented draw stream*: the generator is a CPU `torch.Generator` seeded with `seed`, or, when `seed is None`, with one `torch.randint(0, 2**62, (1,))` draw of the global RNG at first use. Per microbatch, `DiffusionObjective.draw` takes `torch.randint(0, T, (B,), generator=g)` then `torch.randn(x_0.shape, generator=g, dtype=x_0.dtype)`. "Bit-identical" below means exactly these tensors, in this order, before and after the refactor.
- `require_count(value, field, *, owner, minimum, maximum)` (`src/nnx/_validation.py` L140): returns an `int` or raises `ValueError("<owner> requires <field> >= 0 and <= 18446744073709551615, got ...")`.
- `ClassVar`: a class-level attribute a subclass overrides by assignment (`component_id = "my.objective"`).

**Proposal.**

1. **Commit the pinning tests first, on unchanged `develop`.** Append to `tests/test_diffusion_objective.py` the two tests in step 6 (`test_the_draws_are_the_documented_stream_bit_for_bit`, `test_a_seeded_run_trains_on_the_documented_stream`). Both pass on `develop`. They must still pass, unchanged, after steps 2–4: that is the proof that the refactor changes no draw.
2. **`src/nnx/objectives.py`.**
   - Imports: `from typing import TYPE_CHECKING, Any, ClassVar, Optional, Union`; `from ._validation import require_count, require_finite_real, shown`; `from .components import ComponentSpec` (no import cycle: `components.py` does not import `objectives.py`).
   - Add `"StochasticObjective"` to `__all__` (L68–L78), after `"ObjectiveResult"`.
   - Add the `device` property to `ObjectiveContext`, and the class `StochasticObjective` directly after `class Objective` (before `_check_update_owner`, L242). The exact code:

```diff
--- a/src/nnx/objectives.py
+++ b/src/nnx/objectives.py
@@ -52,12 +52,13 @@ import numbers
 from collections.abc import Callable, Iterator, Mapping, Sequence
 from dataclasses import dataclass
 from functools import cached_property
-from typing import TYPE_CHECKING, Any, Optional, Union
+from typing import TYPE_CHECKING, Any, ClassVar, Optional, Union
 
 import torch
 
 from ._update_engine import REDUCTIONS, UpdateEvent, check_nonfinite_policy
-from ._validation import require_finite_real, shown
+from ._validation import require_count, require_finite_real, shown
+from .components import ComponentSpec
 from .tasks import _StepTasks
 
 if TYPE_CHECKING:
@@ -71,6 +72,7 @@ __all__ = [
     "Objective",
     "ObjectiveContext",
     "ObjectiveResult",
+    "StochasticObjective",
     "SupervisedObjective",
     "UpdateEvent",
     "kd_objective",
@@ -174,6 +176,13 @@ class ObjectiveContext:
         output as float32 (differentiable), anything else unchanged."""
         return self.precision.output(tensor) if self.precision is not None else tensor
 
+    @property
+    def device(self) -> torch.device:
+        """The model's device (``model.device``): where an objective moves
+        what it draws on a CPU generator, e.g.
+        ``torch.rand(n, 1, generator=self.generator).to(ctx.device)``."""
+        return self.model.device
+
 
 @dataclass(frozen=True)
 class ObjectiveResult:
@@ -239,6 +248,119 @@ class Objective:
         does nothing."""
 
 
+class StochasticObjective(Objective):
+    """Base class for an objective that draws its own random numbers (noise,
+    timesteps, collocation points, random projections).
+
+    It owns a CPU :class:`torch.Generator`, :attr:`generator`, seeded from
+    ``seed`` or, when ``seed`` is ``None``, from one draw of the global RNG
+    at first use (reproducible under ``set_seed``). Each run starts the
+    stream afresh (:meth:`check_run`), and the generator's state is
+    checkpointed component state, so a stateful warm resume continues the
+    stream an uninterrupted run would have drawn, on any device. Draw on the
+    generator, then move the result with ``.to(ctx.device)``.
+
+    A subclass sets the class attribute ``component_id`` (its checkpoint
+    component name, a filename-safe slug unique within a run, e.g.
+    ``"my.pinn"``) and defines :meth:`spec`. It may set
+    ``component_version`` (default ``1``), and ``spec_label`` and
+    ``resume_hint``, the wording of a refused resume. A subclass that
+    overrides :meth:`check_run` calls ``super().check_run(...)`` first.
+
+    Args:
+        seed: seeds the generator: an integer in ``[0, 2**64 - 1]``; ``None``
+            draws one seed from the global RNG at first use.
+        nonfinite: the engine's non-finite policy (``"fail"`` / ``"skip"``).
+    """
+
+    component_id: ClassVar[str] = ""
+    component_version: ClassVar[int] = 1
+    spec_label: ClassVar[str] = "objective"
+    resume_hint: ClassVar[str] = "resume with the same objective settings"
+
+    def __init__(self, *, seed: Optional[int] = None, nonfinite: str = "fail") -> None:
+        super().__init__(nonfinite=nonfinite)
+        owner = type(self).__name__
+        if not self.component_id:
+            raise TypeError(
+                f"{owner} must set the class attribute component_id, its checkpoint component name "
+                "(e.g. 'my.objective')"
+            )
+        self.component_spec()  # a malformed name or version fails here, not at the first checkpoint
+        if seed is not None:
+            seed = require_count(seed, "seed", owner=owner, minimum=0, maximum=2**64 - 1)
+        self.seed: Optional[int] = seed
+        self._generator: Optional[torch.Generator] = None
+
+    def check_run(
+        self, model: NNModel, *, optimizers: Mapping[str, torch.optim.Optimizer], callbacks: Sequence[Any]
+    ) -> None:
+        """A new run starts the stream afresh — from ``seed``, or from one
+        draw of the (just seeded) global RNG — whatever an earlier run of
+        this instance drew; a stateful resume then restores the saved
+        stream. A :meth:`spec` that is not a dict is refused here, before
+        any run is reserved."""
+        spec = self.spec()
+        if not isinstance(spec, dict):
+            raise TypeError(f"{type(self).__name__}.spec() must return a dict, got {type(spec).__name__}")
+        self._generator = None
+
+    @property
+    def generator(self) -> torch.Generator:
+        """The objective's own CPU generator (created at first use)."""
+        if self._generator is None:
+            seed = self.seed
+            if seed is None:
+                seed = int(torch.randint(0, 2**62, (1,)).item())  # one draw: reproducible under set_seed
+            self._generator = torch.Generator().manual_seed(seed)
+        return self._generator
+
+    def spec(self) -> dict[str, Any]:
+        """The settings a resume must match, saved with the generator's state
+        (``{}`` when there are none). Its values must be
+        ``torch.load(weights_only=True)``-safe: numbers, strings, booleans,
+        ``None`` and lists or dicts of those."""
+        raise NotImplementedError(
+            f"{type(self).__name__} must define spec() -> dict, the settings a resume must match "
+            "(return {} when there are none)"
+        )
+
+    def resume_spec(self) -> dict[str, Any]:
+        """What a resume compares with the checkpoint: ``spec()`` unless a
+        subclass keeps an older resume identity (``DiffusionObjective`` does)."""
+        return self.spec()
+
+    # ---------- checkpointable component (FEAT-005) ----------
+
+    def component_spec(self) -> ComponentSpec:
+        return ComponentSpec(self.component_id, version=self.component_version)
+
+    def component_state(self) -> dict[str, Any]:
+        state = self._generator.get_state() if self._generator is not None else None
+        return {"spec": self.resume_spec(), "generator": state}
+
+    def check_component_state(self, state: Mapping[str, Any], *, version: int) -> list[str]:
+        spec = state.get("spec")
+        if spec != self.resume_spec():
+            return [
+                f"the checkpoint's {self.spec_label} {spec!r} does not match this one {self.resume_spec()!r}: "
+                f"{self.resume_hint}"
+            ]
+        generator = state.get("generator")
+        if generator is not None and not (isinstance(generator, torch.Tensor) and generator.dtype == torch.uint8):
+            return [f"malformed {self.spec_label} generator state {type(generator).__name__}"]
+        return []
+
+    def load_component_state(self, state: Mapping[str, Any], *, version: int) -> None:
+        generator = state["generator"]
+        if generator is None:
+            self._generator = None
+            return
+        restored = torch.Generator()
+        restored.set_state(generator)
+        self._generator = restored
+
+
 def _check_update_owner(train_step_fn: Any, objective: Any, *, step_name: str = "train_step_fn") -> None:
     """One owner per optimizer update (FEAT-004 / FEAT-040), checked before
     anything else: a step function or an objective, never both, and each
```

   Refusals, in the order they run:
   - `TypeError("<Class> must set the class attribute component_id, its checkpoint component name (e.g. 'my.objective')")` at construction when `component_id` is empty.
   - `ValueError` from `ComponentSpec` at construction for a malformed `component_id` or `component_version`.
   - `ValueError("<Class> requires seed >= 0 and <= 18446744073709551615, got ...")` at construction.
   - `NotImplementedError("<Class> must define spec() -> dict, the settings a resume must match (return {} when there are none)")` from `check_run` when the subclass did not define `spec()`.
   - `TypeError("<Class>.spec() must return a dict, got <type>")` from `check_run`, before any run is reserved.
   - On resume, `check_component_state` returns `"the checkpoint's <spec_label> <saved spec> does not match this one <spec>: <resume_hint>"` or `"malformed <spec_label> generator state <type>"`, which the loop raises as `ComponentRestoreError`.
3. **`src/nnx/diffusion/objective.py`.** Subclass `StochasticObjective`; set `component_id = "diffusion.objective"`, `spec_label = "diffusion objective"`, `resume_hint = "resume with the same schedule"` (so both refusal texts stay word for word what they are today); call `super().__init__(seed=seed, nonfinite=nonfinite)`; delete `check_run`, `generator`, `component_spec`, `component_state`, `check_component_state` and `load_component_state`; rename `_spec` to `resume_spec` with a docstring and keep `_spec = resume_spec` as an alias. Keep the public `spec()` that FIX-161 added just above `_spec` (it returns `{**self._spec(), "seed": …, "noise_fn": …}` and feeds the run id); it also satisfies the base class's abstract `spec()`. The diff below shows the file without FIX-161's method and without the `_callable_name` that FIX-161 adds to the `from ..objectives import ...` line; keep both exactly as FIX-161 wrote them. Leave `draw`, `__call__`, the noising lines and the `_extract` import as they are (#960 owns them). The exact change:

```diff
--- a/src/nnx/diffusion/objective.py
+++ b/src/nnx/diffusion/objective.py
@@ -39,16 +39,14 @@ timesteps must be int64 (or int32) values in ``[0, T)``.
 from __future__ import annotations
 
 import hashlib
-from collections.abc import Callable, Mapping
+from collections.abc import Callable
 from typing import Any, Optional
 
 import torch
 
 from .._step_helpers import first_input, full_precision
-from .._validation import require_count
-from ..components import ComponentSpec
 from ..nn.params.nn_evaluation_data_point import NNEvaluationDataPoint
-from ..objectives import LossTerm, Objective, ObjectiveContext, ObjectiveResult
+from ..objectives import LossTerm, ObjectiveContext, ObjectiveResult, StochasticObjective
 from .schedules import NoiseSchedule
 from .training import _extract
 
@@ -66,7 +64,7 @@ def _schedule_fingerprint(schedule: NoiseSchedule) -> str:
     return hashlib.sha256(betas.numpy().tobytes()).hexdigest()
 
 
-class DiffusionObjective(Objective):
+class DiffusionObjective(StochasticObjective):
     """DDPM noise prediction as an objective — see the module docstring.
 
     Callable as an objective and a checkpointable component
@@ -92,6 +90,10 @@ class DiffusionObjective(Objective):
         nonfinite: the engine's non-finite policy (``"fail"`` / ``"skip"``).
     """
 
+    component_id = "diffusion.objective"
+    spec_label = "diffusion objective"
+    resume_hint = "resume with the same schedule"
+
     def __init__(
         self,
         schedule: NoiseSchedule,
@@ -100,40 +102,18 @@ class DiffusionObjective(Objective):
         noise_fn: Optional[NoiseFn] = None,
         nonfinite: str = "fail",
     ) -> None:
-        super().__init__(nonfinite=nonfinite)
+        super().__init__(seed=seed, nonfinite=nonfinite)  # the seed and the generator (StochasticObjective)
         if not isinstance(schedule, NoiseSchedule):
             raise TypeError(f"schedule must be a NoiseSchedule, got {type(schedule).__name__}")
-        if seed is not None:
-            seed = require_count(seed, "seed", owner="DiffusionObjective", minimum=0, maximum=2**64 - 1)
         if noise_fn is not None and not callable(noise_fn):
             raise TypeError(f"noise_fn must be callable, got {type(noise_fn).__name__}")
         self.schedule = schedule
-        self.seed = None if seed is None else int(seed)
         self.noise_fn = noise_fn
-        self._generator: Optional[torch.Generator] = None
         self._fingerprint = _schedule_fingerprint(schedule)
         self._schedules: dict[torch.device, NoiseSchedule] = {}
 
-    # ---------- before each run ----------
-
-    def check_run(self, model: Any, *, optimizers: Mapping[str, torch.optim.Optimizer], callbacks: Any) -> None:
-        """A new run starts the noise stream afresh — from ``seed``, or from
-        one draw of the (just seeded) global RNG — whatever an earlier run of
-        this instance drew; a stateful resume then restores the saved stream."""
-        self._generator = None
-
     # ---------- the objective ----------
 
-    @property
-    def generator(self) -> torch.Generator:
-        """The objective's own CPU generator (created at first use)."""
-        if self._generator is None:
-            seed = self.seed
-            if seed is None:
-                seed = int(torch.randint(0, 2**62, (1,)).item())  # one draw: reproducible under set_seed
-            self._generator = torch.Generator().manual_seed(seed)
-        return self._generator
-
     def draw(self, x_0: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
         """This microbatch's timesteps and noise, on ``x_0``'s device."""
         if self.noise_fn is not None:
@@ -191,38 +171,14 @@ class DiffusionObjective(Objective):
         # Detached metrics only: no classification fields for a generative loss.
         return ObjectiveResult((term,), NNEvaluationDataPoint(loss=value, metrics={_TERM: value}))
 
-    # ---------- checkpointable component (FEAT-005) ----------
+    # ---------- checkpointable component (FEAT-005), through StochasticObjective ----------
 
-    def _spec(self) -> dict[str, Any]:
+    def resume_spec(self) -> dict[str, Any]:
+        """What a resume must match: the loss term and the schedule's length
+        and fingerprint (the identity saved since #257)."""
         return {"objective": "diffusion", "loss": _TERM, "T": int(self.schedule.T), "schedule": self._fingerprint}
 
-    def component_spec(self) -> ComponentSpec:
-        return ComponentSpec("diffusion.objective", version=1)
-
-    def component_state(self) -> dict[str, Any]:
-        state = self._generator.get_state() if self._generator is not None else None
-        return {"spec": self._spec(), "generator": state}
-
-    def check_component_state(self, state: Mapping[str, Any], *, version: int) -> list[str]:
-        spec = state.get("spec")
-        if spec != self._spec():
-            return [
-                f"the checkpoint's diffusion objective {spec!r} does not match this one {self._spec()!r}: resume "
-                "with the same schedule"
-            ]
-        generator = state.get("generator")
-        if generator is not None and not (isinstance(generator, torch.Tensor) and generator.dtype == torch.uint8):
-            return [f"malformed diffusion objective generator state {type(generator).__name__}"]
-        return []
-
-    def load_component_state(self, state: Mapping[str, Any], *, version: int) -> None:
-        generator = state["generator"]
-        if generator is None:
-            self._generator = None
-            return
-        restored = torch.Generator()
-        restored.set_state(generator)
-        self._generator = restored
+    _spec = resume_spec  # the old name, kept
 
 
 def diffusion_objective(
```

   One visible difference: when both `schedule` and `seed` are invalid, the seed's `ValueError` now comes first (the base validates it). No test asserts that order.
4. **Exports.** `src/nnx/__init__.py`: add `StochasticObjective` to the `from .objectives import (...)` block (L188–L198) and `"StochasticObjective"` to `__all__` after `"ObjectiveResult"` (L325). `scripts/docs/api_reference_catalog.txt` §2.9: add `@api nnx.objectives.StochasticObjective` (and a blank line) after `@api nnx.objectives.Objective` (L131). Regenerate `docs/api.md` with `uv run python -m scripts.docs.build_api_reference`; it gains `StochasticObjective` and `ObjectiveContext.device`, and `DiffusionObjective` lists `resume_spec` instead of `check_run`, `generator` and the component methods, which `StochasticObjective`'s entry documents.
5. **Docs: `docs/concepts.md` §6.5.** After the list that ends with the `"jepa.objective"` bullet (L1243–L1248, ending "the EMA target and its update counter."), insert this paragraph:

   > **Objectives that draw their own random numbers.** Subclass `StochasticObjective` for an objective that draws noise, timesteps, collocation points or random projections. It owns a CPU `torch.Generator`, `self.generator`, seeded from `seed=` or, when `seed` is `None`, from one draw of the global RNG at first use. Each run restarts the stream, and a stateful resume restores it. A subclass sets the class attribute `component_id` (its checkpoint component name) and defines `spec() -> dict`, the settings a resume must match; `spec_label` and `resume_hint` word the refusal. Draw on the generator, then move the result to the model's device with `.to(ctx.device)`. `DiffusionObjective` is one.

6. **Tests.** Append to `tests/test_diffusion_objective.py` (step 1):

```diff
--- a/tests/test_diffusion_objective.py
+++ b/tests/test_diffusion_objective.py
@@ -622,3 +622,88 @@ def test_a_swapped_net_with_a_bare_tensor_unpack_batch_trains_as_one_input(batch
     assert all(loss is not None and math.isfinite(loss) for loss in losses[0])
     assert losses[0] == losses[1]
     assert all(torch.equal(a, b) for a, b in zip(swapped.net.parameters(), wrapped.net.parameters(), strict=True))
+
+
+# --- FEAT-188: moving onto StochasticObjective changes no draw ---------------------------------------------
+
+
+def _documented_draws(generator: torch.Generator, x_0: torch.Tensor, n: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
+    """The stream DiffusionObjective draws for each microbatch: the
+    timesteps, then the noise, from its CPU generator."""
+    return [
+        (
+            torch.randint(0, SCHEDULE.T, (x_0.shape[0],), generator=generator),
+            torch.randn(x_0.shape, generator=generator, dtype=x_0.dtype),
+        )
+        for _ in range(n)
+    ]
+
+
+def test_the_draws_are_the_documented_stream_bit_for_bit():
+    """FEAT-188: committed before the refactor and passing on both sides of
+    it, so the refactor provably changes no timestep, noise or saved state."""
+    from nnx import ComponentSpec
+    from nnx.diffusion.objective import _schedule_fingerprint
+
+    x_0 = _points(5)
+    seeded = diffusion_objective(SCHEDULE, seed=123)
+    expected = _documented_draws(torch.Generator().manual_seed(123), x_0, 3)
+    for t_expected, eps_expected in expected:
+        t, eps = seeded.draw(x_0)
+        assert torch.equal(t, t_expected) and torch.equal(eps, eps_expected)
+    seeded.check_run(_model(), optimizers={}, callbacks=[])  # a new run restarts the stream
+    t, eps = seeded.draw(x_0)
+    assert torch.equal(t, expected[0][0]) and torch.equal(eps, expected[0][1])
+
+    torch.manual_seed(9)  # an unseeded objective takes one randint(0, 2**62) of the global RNG at first use
+    first = diffusion_objective(SCHEDULE).draw(x_0)
+    after_first_use = torch.get_rng_state()
+    torch.manual_seed(9)
+    seed = int(torch.randint(0, 2**62, (1,)).item())
+    assert torch.equal(torch.get_rng_state(), after_first_use)
+    ((t_expected, eps_expected),) = _documented_draws(torch.Generator().manual_seed(seed), x_0, 1)
+    assert torch.equal(first[0], t_expected) and torch.equal(first[1], eps_expected)
+
+    assert seeded.component_spec() == ComponentSpec("diffusion.objective", version=1)
+    state = seeded.component_state()
+    assert set(state) == {"spec", "generator"}
+    assert state["spec"] == {
+        "objective": "diffusion",
+        "loss": "noise_mse",
+        "T": SCHEDULE.T,
+        "schedule": _schedule_fingerprint(SCHEDULE),
+    }
+    restored = diffusion_objective(SCHEDULE, seed=123)
+    restored.load_component_state(copy.deepcopy(state), version=1)
+    for ours, theirs in zip(restored.draw(x_0), seeded.draw(x_0), strict=True):
+        assert torch.equal(ours, theirs)
+
+    # Both refusal texts are unchanged, word for word.
+    assert seeded.check_component_state({**state, "generator": [0]}, version=1) == [
+        "malformed diffusion objective generator state list"
+    ]
+    other = {**state["spec"], "T": 7}
+    assert seeded.check_component_state({**state, "spec": other}, version=1) == [
+        f"the checkpoint's diffusion objective {other!r} does not match this one {state['spec']!r}: resume "
+        "with the same schedule"
+    ]
+
+
+def test_a_seeded_run_trains_on_the_documented_stream():
+    """FEAT-188: a seeded objective trains loss for loss and weight for
+    weight like a noise_fn that replays the documented stream."""
+    loader = [(_points(4, seed=s), torch.zeros(4)) for s in range(3)]
+    replay_generator = torch.Generator().manual_seed(11)
+
+    def replay(x_0, generator):
+        ((t, eps),) = _documented_draws(replay_generator, x_0, 1)
+        return t, eps
+
+    seeded, replayed = _model(), _model()
+    run_a = seeded.train(_params(loader, n_epochs=2, seed=0), objective=diffusion_objective(SCHEDULE, seed=11))
+    run_b = replayed.train(
+        _params(loader, n_epochs=2, seed=0), objective=diffusion_objective(SCHEDULE, noise_fn=replay)
+    )
+    assert [idp.train_edp.loss for idp in run_a.idps] == [idp.train_edp.loss for idp in run_b.idps]
+    for key, value in seeded.net.state_dict().items():
+        assert torch.equal(replayed.net.state_dict()[key], value), key
```

   Append to `tests/test_objective_resume.py`, and add `LossTerm`, `ObjectiveContext`, `ObjectiveResult` and `StochasticObjective` to its `from nnx import (...)` block:

```diff
--- a/tests/test_objective_resume.py
+++ b/tests/test_objective_resume.py
@@ -25,6 +25,7 @@ from nnx import (
     JEPAObjective,
     JEPAPredictor,
     Losses,
+    LossTerm,
     ModelCheckpoint,
     Nets,
     NNCheckpoint,
@@ -35,6 +36,9 @@ from nnx import (
     NNSchedulerParams,
     NNTrainParams,
     NoiseSchedulers,
+    ObjectiveContext,
+    ObjectiveResult,
+    StochasticObjective,
     ViTNN,
     build_target_encoder,
     diffusion_objective,
@@ -209,3 +213,83 @@ def test_a_diffusion_resume_with_another_schedule_is_rejected():
             objective=diffusion_objective(NoiseSchedulers.COSINE(T=40), seed=0),
         )
     assert all(torch.equal(fresh.net.state_dict()[k], v) for k, v in before.items())
+
+
+# ---------------------------------------------------------------- StochasticObjective (FEAT-188)
+
+
+class _Collocation(StochasticObjective):
+    """Fits net(x) = 2x on n points drawn from the objective's own generator each microbatch."""
+
+    component_id = "test.collocation"
+    spec_label = "collocation objective"
+    resume_hint = "resume with the same n"
+
+    def __init__(self, n: int = 8, *, seed=None) -> None:
+        super().__init__(seed=seed)
+        self.n = n
+
+    def spec(self):
+        return {"n": self.n}
+
+    def __call__(self, ctx: ObjectiveContext) -> ObjectiveResult:
+        ctx.model.net.train()
+        x = torch.rand(self.n, 1, generator=self.generator).to(ctx.device)
+        error = ctx.model.net(x) - 2.0 * x
+        return ObjectiveResult((LossTerm("fit", error.pow(2).sum(), self.n),))
+
+
+def _line(seed: int = 0) -> NNModel:
+    set_seed(seed)
+    return NNModel(module=torch.nn.Linear(1, 1), params=NNModelParams(loss=Losses.MEAN_SQUARED_ERROR))
+
+
+_TICKS = [torch.zeros(1)] * 3  # the objective draws its own inputs; three microbatches per epoch
+
+
+def test_a_stochastic_objective_continues_its_stream_across_a_stateful_resume():
+    uninterrupted, objective_a = _line(), _Collocation()
+    uninterrupted.train(_params(_TICKS, 2, seed=4), objective=objective_a)
+
+    first = _line().train(_params(_TICKS, 1, seed=4), objective=_Collocation())
+    resumed, objective_c = _line(seed=77), _Collocation()
+    second = resumed.train(_params(_TICKS, 1, seed=4, resume_from_run_id=first.id), objective=objective_c)
+
+    assert second.resume_status is not None and "test.collocation" in second.resume_status.restored_components
+    for key, value in uninterrupted.net.state_dict().items():
+        assert torch.equal(resumed.net.state_dict()[key], value), key
+    assert torch.equal(objective_c.generator.get_state(), objective_a.generator.get_state())
+
+
+def test_a_stochastic_objective_refuses_a_resume_with_another_spec():
+    first = _line().train(_params(_TICKS, 1, seed=4), objective=_Collocation(n=8))
+    with pytest.raises(ComponentRestoreError, match=r"the checkpoint's collocation objective \{'n': 8\} does not "):
+        _line().train(_params(_TICKS, 1, resume_from_run_id=first.id), objective=_Collocation(n=16))
+
+
+def test_a_stochastic_objective_needs_an_id_a_dict_spec_and_a_valid_seed():
+    class Nameless(StochasticObjective):
+        def spec(self):
+            return {}
+
+    class ListSpec(_Collocation):
+        def spec(self):
+            return [self.n]
+
+    class NoSpec(StochasticObjective):
+        component_id = "test.no_spec"
+
+    with pytest.raises(TypeError, match="Nameless must set the class attribute component_id"):
+        Nameless()
+    with pytest.raises(ValueError, match=r"_Collocation requires seed >= 0 and <= 18446744073709551615"):
+        _Collocation(seed=-1)
+    with pytest.raises(TypeError, match=r"ListSpec.spec\(\) must return a dict, got list"):
+        _line().train(_params(_TICKS, 1), objective=ListSpec())
+    with pytest.raises(NotImplementedError, match=r"NoSpec must define spec\(\) -> dict"):
+        NoSpec().check_run(_line(), optimizers={}, callbacks=[])
+
+
+def test_the_objective_context_names_the_models_device():
+    model = _line()
+    ctx = ObjectiveContext(model=model, batch=None, epoch_idx=0, batch_idx=0)
+    assert ctx.device == model.device == torch.device("cpu")
```

7. **CHANGELOG.** Under `## [Unreleased]` → `### Added`:

   ```markdown
   - **`StochasticObjective`, a base class for objectives that draw their own random numbers.** It owns a CPU generator seeded from `seed=` (or from one global-RNG draw at first use), restarts it each run, and checkpoints its state with the objective's `spec()`, so a stateful resume continues the stream. `DiffusionObjective` now subclasses it; its draws, component name and saved state are unchanged. `ObjectiveContext.device` names the model's device.
   ```

**Worker setup.** Branch from `develop` after FIX-161 has merged. `uv sync --frozen --all-extras` installs torch and every extra the tests need.

## Acceptance criteria

- [ ] `test_the_draws_are_the_documented_stream_bit_for_bit` and `test_a_seeded_run_trains_on_the_documented_stream` are committed before the refactor and pass on `develop` (first commit) and after it (last commit), unchanged. The first asserts that a `seed=123` objective draws exactly the documented `randint` / `randn` stream three times, restarts it after `check_run`, that an unseeded objective takes exactly one `randint(0, 2**62)` from the global RNG, that `component_spec()` is `ComponentSpec("diffusion.objective", version=1)`, that the state keys are `{"spec", "generator"}` with the same spec dict, and that a restored state continues the stream, and that both refusal texts (`"malformed diffusion objective generator state list"` and `"the checkpoint's diffusion objective ... resume with the same schedule"`) are unchanged word for word; the second asserts a `seed=11` run equals, loss for loss and weight for weight (`torch.equal`), a run whose `noise_fn` replays the documented stream. Check: `uv run pytest tests/test_diffusion_objective.py -k "documented_stream" -q`
- [ ] The four new tests in `tests/test_objective_resume.py` pass and fail on `develop` (no `StochasticObjective`): a toy `_Collocation(StochasticObjective)` continues its stream across a stateful resume (weights and generator state equal an uninterrupted 2-epoch run), refuses a resume with another spec with `ComponentRestoreError` naming `the checkpoint's collocation objective {'n': 8} does not match`, refuses a missing `component_id`, a negative seed, a non-dict `spec()` and a missing `spec()` with the messages in step 2; and `ObjectiveContext.device == model.device`. Check: `uv run pytest tests/test_objective_resume.py -q`
- [ ] Every existing diffusion, objective and resume test passes unchanged, including `test_a_diffusion_resume_with_another_schedule_is_rejected`, which asserts `"resume with the same schedule"`. Check: `uv run pytest tests/test_diffusion_objective.py tests/test_diffusion_training.py tests/test_objective_resume.py tests/test_objective_engine.py tests/test_components.py -q`
- [ ] `DiffusionObjective` no longer defines its own generator or component methods. Check: `grep -cE "def (check_run|generator|component_spec|component_state|check_component_state|load_component_state)" src/nnx/diffusion/objective.py` prints `0`
- [ ] `nnx.StochasticObjective` is exported and catalogued. Check: `uv run python -c "import nnx; assert 'StochasticObjective' in nnx.__all__ and nnx.StochasticObjective is nnx.objectives.StochasticObjective"` and `grep -c "@api nnx.objectives.StochasticObjective" scripts/docs/api_reference_catalog.txt` prints `1`
- [ ] Run ids do not change (objectives are not part of the run id at `747ac31`; FIX-161 adds `spec()` to it). Check: `uv run pytest tests/test_optimizer_factories.py::test_builtin_run_ids_are_unchanged -q`
- [ ] `docs/api.md` is regenerated and the docs build is current. Check: `uv run python -m scripts.docs.build_docs --check`
- [ ] The `docs/concepts.md` §6.5 paragraph is present. Check: `grep -c "Objectives that draw their own random numbers" docs/concepts.md` prints `1`
- [ ] `uv run ruff check src/ tests/ examples/ scripts/` and `uv run ruff format --check src/ tests/ examples/ scripts/` pass. Check: `uv run ruff check src/ tests/ examples/ scripts/ && uv run ruff format --check src/ tests/ examples/ scripts/`
- [ ] `uv run pyright --warnings` passes. Check: `uv run pyright --warnings`
- [ ] The CHANGELOG `### Added` entry of step 7 is present. Check: `grep -c "a base class for objectives that draw their own random numbers" CHANGELOG.md` prints `1`

## Evidence

| Location | What it shows |
|---|---|
| [objective.py L119-L135](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/diffusion/objective.py#L119-L135) | `DiffusionObjective.check_run` and `generator`: the per-run reset and the seeded CPU generator. |
| [objective.py L137-L161](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/diffusion/objective.py#L137-L161) | `draw`: `randint` then `randn` on the CPU generator, the stream the pinning tests fix. |
| [objective.py L194-L225](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/diffusion/objective.py#L194-L225) | The component methods and both refusal texts this ticket moves into the base. |
| [objective.py L53](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/diffusion/objective.py#L53) and [L178-L180](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/diffusion/objective.py#L178-L180) | The `_extract` import and noising lines #960 rewrites; untouched here. |
| [objectives.py L155-L176](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/objectives.py#L155-L176) | `ObjectiveContext` has no device field. |
| [objectives.py L202-L239](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/objectives.py#L202-L239) | `Objective` and its hooks, the base `StochasticObjective` extends. |
| [objectives.py L269-L284](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/objectives.py#L269-L284) | `_check_objective_run` calls `check_run` before any run is reserved. |
| [__init__.py L188-L198](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/__init__.py#L188-L198) | Where the objective names are re-exported. |
| [api_reference_catalog.txt L123-L141](https://github.com/thekaveh/NNx/blob/747ac31/scripts/docs/api_reference_catalog.txt#L123-L141) | Catalog §2.9, the objectives. |
| [concepts.md L1233-L1248](https://github.com/thekaveh/NNx/blob/747ac31/docs/concepts.md#L1233-L1248) | §6.5's hooks and component list, where the new paragraph goes. |
| [test_objective_resume.py L183-L211](https://github.com/thekaveh/NNx/blob/747ac31/tests/test_objective_resume.py#L183-L211) | The diffusion resume and wrong-schedule tests that must stay green. |
| [Generative A Q5, P-OBJ-BASE](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_generative_a.md#L659-L663) | The proposal: a seeded-generator and state base class; `DiffusionObjective` refactored with no behaviour change. |
| [Generative A Q1, Inferences](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_generative_a.md#L560) | The repeated boilerplate measured across nine objectives. |
| [Generative B §3, P-SAMPLED-OBJ](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_generative_b.md#L358-L377) | The same base from the PINN study, `ctx.device`, and the CUDA failure it prevents. |
| [Roadmap report](https://github.com/thekaveh/NNx/blob/173f95b/reports/NNx%20research%20and%20ecosystem%20roadmap.md#L460) | P-OBJ-BASE (size S) in the roadmap's proposal table. |
| #257, #960 | The objective's generator contract; the open noising refactor this ticket leaves alone. |

## Scope

**In:** `StochasticObjective` in `nnx.objectives` (exported at top level), `ObjectiveContext.device`, `DiffusionObjective` moved onto the base with bit-identical draws, the pinning and resume tests, the concepts §6.5 paragraph, the catalog line, the regenerated `docs/api.md` and the CHANGELOG entry.

**Out:**
- A `generator_device="model"` option that draws on the model's device (the roadmap study's suggestion to avoid a host-to-device copy for image-sized noise): a later ticket, once a GPU benchmark shows the copy matters.
- Moving `JEPAObjective`'s spec handling onto the base: it has no generator, so the base does not fit it.
- The objective's spec in the run id: FIX-161.
- The shared forward-noising helper: #960 (FEAT-111).

## Dependencies

**Blocked by:** FIX-161 (adds the public `spec()` this ticket's base class builds on; on `DiffusionObjective` it feeds the run id while `resume_spec()` keeps the saved resume identity).

**Blocks:** FEAT-189, FEAT-192, FEAT-110 (#959) (it moves the KD code next to this ticket's `objectives.py` changes), FEAT-111 (#960) (see History).

**Related:** #960 (FEAT-111: touches the same file, disjoint lines), #257 (FEAT-040: the generator contract kept here). FIX-161 (makes the objective part of the run id) reads the same `spec()` method this base declares. New stochastic objectives (FEAT-189, FEAT-192) define only `spec()`, which then serves both the run id and the resume check; `DiffusionObjective` overrides `resume_spec()` so checkpoints written before this ticket still resume.
