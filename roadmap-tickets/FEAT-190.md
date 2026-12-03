---
id: FEAT-190
title: "[FEAT-190] Add an ODE sampler with Euler and Heun steps and classifier-free guidance"
labels: ["enhancement", "area: inference", "priority: P2", "roadmap: 2026-12-03"]
sources: ["GA Q5 P-FLOW F2", "code/gen_a/01_flow_matching.py"]
depends_on: ["FEAT-189"]
related_issues: [257]
status: READY
---

**Category:** Inference · **Priority:** P2 · **Size:** M · **Evidence:** read at `747ac31` (develop); re-checked at `a237f15`; measured in the roadmap study at `5235014`

## Summary

FEAT-190: A model trained with FEAT-189's `flow_matching_objective` has no NNx sampler: `nnx.diffusion.sample` runs DDPM's `T` ancestral steps on a noise schedule. This ticket adds `nnx.diffusion.ode_sample(model, shape, *, steps, solver="euler"|"heun", ...)`, which integrates the learned velocity from noise at `t = 0` to data at `t = 1`, supports x-prediction nets, and applies classifier-free guidance with a null label. It runs like `sample`: under `torch.no_grad`, in eval mode, restoring the net's training modes.

## Context

**What happens today.** The only sampler is DDPM ancestral sampling (`src/nnx/diffusion/sampling.py` L1–L8):

```python
"""Reverse-diffusion sampling — generate samples from a trained DDPM.

Standard ancestral sampling: start from x_T ~ N(0, I), iterate t = T-1
down to 0, and at each step predict the noise via ``model.net(x_t, t)``
and step ``x_{t-1}`` via the DDPM posterior formula.

The sampler is a single free function; no class state. It runs entirely
under ``torch.no_grad`` and ``model.net.eval()`` mode.
"""
```

`sample(model, schedule, shape, *, device=None, generator=None)` (L22–L108) needs a `NoiseSchedule`, has no step count, no conditioning and no guidance. A flow-matching net predicts a velocity on continuous `t ∈ [0, 1]`; it cannot be sampled with it.

**Why it matters.** The roadmap study had to write its own sampler (`code/gen_a/01_flow_matching.py`, `ode_sample`, "not in NNx yet: nnx.diffusion.sample is DDPM ancestral only (no ODE solver, no step count, no CFG)"). With 20 Heun steps (39 net calls) it sampled the 2-D mixture at MMD² 0.0043, against 0.0152 for the shipped DDPM sampler with 50 steps, and took 47.1 ms for 2,000 points against 64.8 ms (`01_flow_matching.out`). With label dropout and guidance `w = 1` or `3`, all samples landed in the requested mode (0.251 at `w = 0`, the unconditional rate for four modes).

**History.** #257 (FEAT-040) gave diffusion its objective form; `sample` dates from the original diffusion paradigm. Neither changes here: `ode_sample` sits beside `sample` in the same module.

**Background for the worker.**
- *The flow ODE*: a net trained by flow matching (FEAT-189; Lipman et al. 2022, arXiv 2210.02747) predicts the velocity `v(x, t)` of the path from noise (`t = 0`) to data (`t = 1`). Sampling draws `x ~ N(0, I)` and integrates `dx/dt = v(x, t)` from 0 to 1 on `steps` equal steps of size `h = 1 / steps`.
- *Euler*: `x ← x + h · v(x, t)`; one net call per step; error `O(h)`.
- *Heun* (the explicit trapezoid rule; used with the Euler last step by EDM, Karras et al. 2022, arXiv 2206.00364): `d = v(x, t)`, `d' = v(x + h·d, t + h)`, `x ← x + h · (d + d') / 2`; two calls per step and error `O(h²)`. On the last step it takes the Euler step, so the net is never called at `t = 1`, where an x-prediction net's velocity `(out − x) / (1 − t)` divides by the clamp: `2 · steps − 1` calls in all.
- *x-prediction* (JiT, Li & He 2025, repository `LTH14/JiT`): the net predicts the clean sample `x̂`; the sampler uses the velocity it implies, `(x̂ − x) / max(1 − t, t_eps)`, with the same `t_eps` (0.05) as training.
- *Classifier-free guidance* (Ho & Salimans 2022, arXiv 2207.12598): with a net trained with label dropout to a reserved `null_label`, the guided velocity is `v_null + w · (v_label − v_null)`. `w = 1` is the conditional velocity (one call); `w = 0` is unconditional; `w > 1` sharpens towards the label. The mixing is linear, so mixing x-predictions and then converting equals converting and then mixing.
- *`model._net_forward(args, kwargs)`* (`src/nnx/nn/nn_model.py` L6557–L6563): calls `model.net` and reads its return value through the batch adapter's `output()`, as `sample` and the objectives do.
- *Precision policy* (`src/nnx/precision.py`): the mixed-precision rules a model applies to training, evaluation and prediction. `NOT_COVERED` (L68) lists the code paths it does not apply to, `nnx.diffusion.sampling` among them, so both samplers run in the net's own dtype.

**Proposal.**

1. **`src/nnx/diffusion/sampling.py`**: rewrite the module docstring for both samplers, add the imports, and add `ode_sample` after `sample`. `sample` itself is unchanged. The exact change:

```diff
--- a/src/nnx/diffusion/sampling.py
+++ b/src/nnx/diffusion/sampling.py
@@ -1,19 +1,26 @@
-"""Reverse-diffusion sampling — generate samples from a trained DDPM.
+"""Sampling — generate samples from a trained DDPM or flow-matching model.
 
-Standard ancestral sampling: start from x_T ~ N(0, I), iterate t = T-1
-down to 0, and at each step predict the noise via ``model.net(x_t, t)``
-and step ``x_{t-1}`` via the DDPM posterior formula.
+:func:`sample` is standard ancestral sampling for a DDPM: start from
+x_T ~ N(0, I), iterate t = T-1 down to 0, and at each step predict the
+noise via ``model.net(x_t, t)`` and step ``x_{t-1}`` via the DDPM
+posterior formula.
 
-The sampler is a single free function; no class state. It runs entirely
-under ``torch.no_grad`` and ``model.net.eval()`` mode.
+:func:`ode_sample` integrates a flow-matching model's velocity
+``dx/dt = v(x, t)`` from noise at ``t = 0`` to data at ``t = 1`` with
+Euler or Heun steps, with optional classifier-free guidance.
+
+The samplers are free functions; no class state. They run entirely
+under ``torch.no_grad`` and ``model.net.eval()`` mode, and restore the
+net's training modes afterwards.
 """
 
 from __future__ import annotations
 
-from typing import Optional
+from typing import Literal, Optional
 
 import torch
 
+from .._validation import require_count, require_finite_real
 from ..nn.nn_model import NNModel
 from ..utils import _capture_training_modes, _restore_training_modes
 from .schedules import NoiseSchedule
@@ -106,3 +113,117 @@ def sample(
         return x
     finally:
         _restore_training_modes(training_modes)
+
+
+@torch.no_grad()
+def ode_sample(
+    model: NNModel,
+    shape: tuple[int, ...],
+    *,
+    steps: int = 50,
+    solver: Literal["euler", "heun"] = "euler",
+    prediction: Literal["velocity", "x"] = "velocity",
+    t_eps: float = 0.05,
+    labels: Optional[torch.Tensor] = None,
+    null_label: Optional[int] = None,
+    guidance_scale: float = 1.0,
+    device: Optional[torch.device] = None,
+    generator: Optional[torch.Generator] = None,
+) -> torch.Tensor:
+    """Integrate a flow-matching model's velocity from noise (``t = 0``) to data (``t = 1``).
+
+    Starts from ``x ~ N(0, I)`` of ``shape`` and takes ``steps`` equal steps
+    over ``t`` in ``[0, 1]``. ``solver="euler"`` calls the net once per step;
+    ``"heun"`` averages the slope at both ends of a step (two calls), except
+    on the last step, which is an Euler step, so the net is never called at
+    ``t = 1``: ``2 * steps - 1`` calls in all. Classifier-free guidance
+    doubles the calls.
+
+    Args:
+        model: an :class:`NNModel` whose net was trained with
+            :func:`~nnx.diffusion.flow_matching_objective`: called as
+            ``net(x, t)``, or ``net(x, t, labels)`` when ``labels`` is
+            given, with ``t`` of shape ``(B,)``. Its return value is read
+            through the model's batch adapter's ``output()``.
+        shape: the tensor shape to generate, e.g. ``(256, 2)``.
+        steps: the number of steps (at least 1).
+        solver: ``"euler"`` or ``"heun"``.
+        prediction: what the net predicts, as in training: ``"velocity"``
+            or ``"x"`` (the clean sample, turned into the velocity
+            ``(out - x) / (1 - t)`` with ``1 - t`` clamped to at least
+            ``t_eps``).
+        t_eps: the clamp of ``1 - t`` for ``prediction="x"``.
+        labels: optional class labels, an int64 (or int32) tensor of shape
+            ``(shape[0],)``, for a class-conditional net.
+        null_label: the label id the net was trained to read as "no label"
+            (``flow_matching_objective(null_label=...)``); needed for
+            guidance.
+        guidance_scale: classifier-free guidance weight ``w``: the velocity
+            is ``v_null + w * (v_label - v_null)``. ``1.0`` (the default)
+            uses the conditional velocity alone, with one net call.
+        device: target device. Defaults to ``model.device``.
+        generator: optional ``torch.Generator`` for the starting noise, on
+            ``device``.
+
+    Returns:
+        A tensor of shape ``shape`` in the net's floating dtype.
+    """
+    owner = "ode_sample"
+    steps = require_count(steps, "steps", owner=owner, minimum=1)
+    if solver not in ("euler", "heun"):
+        raise ValueError(f"ode_sample solver must be 'euler' or 'heun', got {solver!r}")
+    if prediction not in ("velocity", "x"):
+        raise ValueError(f"ode_sample prediction must be 'velocity' or 'x', got {prediction!r}")
+    t_eps = require_finite_real(
+        t_eps, "t_eps", owner=owner, minimum=0.0, maximum=1.0, exclusive_min=True, exclusive_max=True
+    )
+    guidance_scale = require_finite_real(guidance_scale, "guidance_scale", owner=owner)
+    if null_label is not None:
+        null_label = require_count(null_label, "null_label", owner=owner, minimum=0)
+    if labels is not None and (
+        not isinstance(labels, torch.Tensor)
+        or labels.dtype not in (torch.int32, torch.int64)
+        or labels.shape != (shape[0],)
+    ):
+        got = f"{tuple(labels.shape)} {labels.dtype}" if isinstance(labels, torch.Tensor) else type(labels).__name__
+        raise ValueError(f"ode_sample labels must be an int64 (or int32) tensor of shape ({shape[0]},), got {got}")
+    guided = guidance_scale != 1.0
+    if guided and (labels is None or null_label is None):
+        raise ValueError(
+            f"ode_sample guidance_scale={guidance_scale} needs labels and null_label: classifier-free guidance "
+            "mixes the labelled and the null-label velocities"
+        )
+    if device is None:
+        device = model.device
+    training_modes = _capture_training_modes(model.net)
+    model.net.eval()
+    try:
+        dtype = next((p.dtype for p in model.net.parameters() if p.is_floating_point()), torch.float32)
+        x = torch.randn(*shape, device=device, generator=generator, dtype=dtype)
+        times = torch.linspace(0.0, 1.0, steps + 1, device=device, dtype=dtype)
+        y = None if labels is None else labels.to(device).long()
+        y_null = None if y is None or null_label is None else torch.full_like(y, null_label)
+
+        def velocity(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
+            tb = t.expand(x.shape[0])
+            if y is None:
+                out = model._net_forward((x, tb), {})
+            elif not guided:
+                out = model._net_forward((x, tb, y), {})
+            else:
+                unconditional = model._net_forward((x, tb, y_null), {})
+                conditional = model._net_forward((x, tb, y), {})
+                out = unconditional + guidance_scale * (conditional - unconditional)
+            if prediction == "velocity":
+                return out
+            return (out - x) / (1 - t).clamp_min(t_eps)
+
+        for i in range(steps):
+            t, t_next = times[i], times[i + 1]
+            slope = velocity(x, t)
+            if solver == "heun" and i < steps - 1:
+                slope = 0.5 * (slope + velocity(x + (t_next - t) * slope, t_next))
+            x = x + (t_next - t) * slope
+        return x
+    finally:
+        _restore_training_modes(training_modes)
```

   Refusals, before any net call: `steps < 1` (`ValueError("ode_sample requires steps >= 1, got 0")`); a `solver` or `prediction` outside its literals; `t_eps` outside `(0, 1)`; a non-finite `guidance_scale`; a negative `null_label`; `labels` that are not int64/int32 of shape `(shape[0],)` (`ValueError("ode_sample labels must be an int64 (or int32) tensor of shape (4,), got (3,) torch.int64")`); and `guidance_scale != 1` without `labels` and `null_label` (`ValueError("ode_sample guidance_scale=3.0 needs labels and null_label: classifier-free guidance mixes the labelled and the null-label velocities")`).

   The research proposal put the sampler in a new `diffusion/ode.py`; it goes in `sampling.py` beside `sample`, the module the precision policy already lists as not covered.

   Signature notes against the roadmap plan's `ode_sample(model, shape, steps, solver, guidance_scale, labels, generator)`: `steps` is keyword-only, as `sample`'s options are; `prediction` and `t_eps` are needed for x-prediction nets; `null_label` is needed for guidance, because NNx nets carry no null-label attribute; `device` mirrors `sample`.
2. **`src/nnx/diffusion/flow.py`**: point the module docstring at the sampler:

```diff
--- a/src/nnx/diffusion/flow.py
+++ b/src/nnx/diffusion/flow.py
@@ -12,7 +12,7 @@ Train with::
     model.train(NNTrainParams(...), objective=flow_matching_objective(seed=0))
 
 Sampling integrates ``dx/dt = v(x, t)`` from ``t = 0`` (noise) to
-``t = 1`` (data) with an ODE solver.
+``t = 1`` (data) with an ODE solver: :func:`~nnx.diffusion.ode_sample`.
 
 For each microbatch the objective returns one ``"velocity_mse"`` loss
 term: the **sum** of squared errors between the predicted and the target
```

3. **Exports.** `src/nnx/diffusion/__init__.py`:

```diff
--- a/src/nnx/diffusion/__init__.py
+++ b/src/nnx/diffusion/__init__.py
@@ -12,6 +12,8 @@ Public surface (all reachable via ``nnx.diffusion.<name>``; all but
   - :func:`diffusion_train_step_factory` — turns a schedule into a
     :class:`nnx.TrainStepFn` for use with :meth:`NNModel.train`.
   - :func:`sample` — reverse-diffusion sampler.
+  - :func:`ode_sample` — Euler / Heun ODE sampler for a flow-matching
+    model, with classifier-free guidance.
   - :func:`diffusion_objective` / :class:`DiffusionObjective` — DDPM noise
     prediction as an objective: the shared update engine owns
     the update (accumulation, mixed precision, clipping), and the
@@ -36,7 +38,7 @@ from __future__ import annotations
 from .flow import FlowMatchingObjective, TimeSampler, flow_matching_objective
 from .nets import DiffusionMLP, sinusoidal_time_embed
 from .objective import DiffusionObjective, diffusion_objective
-from .sampling import sample
+from .sampling import ode_sample, sample
 from .schedules import NoiseSchedule, NoiseSchedulers
 from .training import diffusion_train_step_factory
 
@@ -50,6 +52,7 @@ __all__ = [
     "diffusion_objective",
     "diffusion_train_step_factory",
     "flow_matching_objective",
+    "ode_sample",
     "sample",
     "sinusoidal_time_embed",
 ]
```

   `src/nnx/__init__.py`:

```diff
--- a/src/nnx/__init__.py
+++ b/src/nnx/__init__.py
@@ -74,6 +74,7 @@ from .diffusion import (
     diffusion_objective,
     diffusion_train_step_factory,
     flow_matching_objective,
+    ode_sample,
     sample,
 )
 
@@ -536,6 +537,7 @@ __all__ = [
     "flow_matching_objective",
     "FlowMatchingObjective",
     "TimeSampler",
+    "ode_sample",
     "sample",
     # Training paradigms
     "paradigms",
```

4. **API reference.** `scripts/docs/api_reference_catalog.txt` §13, after `@api nnx.diffusion.sampling.sample`:

```diff
--- a/scripts/docs/api_reference_catalog.txt
+++ b/scripts/docs/api_reference_catalog.txt
@@ -960,6 +960,8 @@ PTQ INT8 weight-only + QAT 8da4w via [`torchao`](https://github.com/pytorch/ao)
 
 @api nnx.diffusion.sampling.sample
 
+@api nnx.diffusion.sampling.ode_sample
+
 ## 14. Training paradigms (`nnx.paradigms`)
 
 Each factory returns a `TrainStepFn` for the `train_step_fn=` hook on `NNModel.train`. The training loop, checkpoint cadence, callbacks, and persistence are unchanged — only the per-batch update is swapped.
```

   Regenerate `docs/api.md`: `uv run python -m scripts.docs.build_api_reference`.
5. **Docs.** In `docs/concepts.md`, after §9.5 (FEAT-189) and before `## 10. Training paradigms`, insert:

   ```markdown
   ### 9.6. Flow sampling

   `ode_sample(model, shape, *, steps=50, solver="euler", generator=None)` samples a flow-matching model. It draws `x ~ N(0, I)` and integrates the net's velocity from `t = 0` to `t = 1` on `steps` equal steps. `solver="heun"` averages the slopes at both ends of each step (second order, two net calls) and takes an Euler last step, so the net is never called at `t = 1`. Pass `prediction="x"` (and the training `t_eps`) for a net trained to predict the clean sample. For a class-conditional net, `labels=` picks the class; `guidance_scale=w` with the training `null_label=` applies classifier-free guidance, `v_null + w · (v_label − v_null)`, at two net calls per evaluation. Like `sample`, it runs under `torch.no_grad()` in eval mode and restores the net's training modes; it is outside the precision policy (`nnx.diffusion.sampling` is in `NOT_COVERED`).
   ```

   In `docs/capabilities.md` §4, end FEAT-189's **Flow matching.** bullet with this sentence, on its own continuation line:

   ```markdown
     Sample with `ode_sample` (Euler or Heun steps, classifier-free guidance).
   ```
6. **Tests.** Create `tests/test_diffusion_ode.py`:

```python
"""FEAT-190: the flow-matching ODE sampler.

Euler and Heun take the documented steps (exact errors on a field linear
in t), x-prediction is turned into a velocity, classifier-free guidance
mixes the labelled and null-label velocities, the net's training modes
are restored, the arguments are validated, and a flow-matching model
trained on a 2-D mixture samples it.
"""

from __future__ import annotations

import pytest
import torch

from nnx import (
    DiffusionMLP,
    Losses,
    NNModel,
    NNModelParams,
    NNOptimParams,
    NNTrainParams,
    flow_matching_objective,
    ode_sample,
    set_seed,
)


@pytest.fixture(autouse=True)
def _quiet(monkeypatch, tmp_path):
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    monkeypatch.chdir(tmp_path)


class _Field(torch.nn.Module):
    """A fixed velocity field ``fn(x, t)`` with one dummy parameter (it fixes the dtype); counts its calls."""

    def __init__(self, fn) -> None:
        super().__init__()
        self.fn = fn
        self.anchor = torch.nn.Parameter(torch.zeros(()))
        self.calls = 0

    def forward(self, x, t, y=None):
        self.calls += 1
        return self.fn(x, t, y)


def _wrap(net: torch.nn.Module) -> NNModel:
    return NNModel(module=net, params=NNModelParams(loss=Losses.MEAN_SQUARED_ERROR))


def _noise(shape, seed: int) -> torch.Tensor:
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


@pytest.mark.parametrize("steps", [1, 4, 10])
def test_euler_and_heun_take_the_documented_steps(steps):
    """dx/dt = t: the exact flow adds 1/2. Euler under-shoots by 1/(2N); Heun is exact except
    its last (Euler) step, which under-shoots by h^2/2 = 1/(2N^2)."""
    euler_net, heun_net = (
        _Field(lambda x, t, y: t[:, None].expand_as(x)),
        _Field(lambda x, t, y: t[:, None].expand_as(x)),
    )
    start = torch.randn(5, 2, generator=torch.Generator().manual_seed(3), dtype=torch.float64)
    euler = ode_sample(_wrap(euler_net.double()), (5, 2), steps=steps, generator=torch.Generator().manual_seed(3))
    heun = ode_sample(
        _wrap(heun_net.double()), (5, 2), steps=steps, solver="heun", generator=torch.Generator().manual_seed(3)
    )
    torch.testing.assert_close(euler, start + 0.5 - 1 / (2 * steps))
    torch.testing.assert_close(heun, start + 0.5 - 1 / (2 * steps**2))
    assert euler_net.calls == steps and heun_net.calls == 2 * steps - 1


def test_a_constant_field_is_integrated_exactly():
    net = _Field(lambda x, t, y: torch.full_like(x, 0.25))
    out = ode_sample(_wrap(net), (4, 3), steps=7, generator=torch.Generator().manual_seed(1))
    torch.testing.assert_close(out, _noise((4, 3), seed=1) + 0.25)


def test_x_prediction_is_turned_into_a_velocity():
    """A net that always predicts the clean sample x* reaches x* in one Euler step: v = (x* - x) / (1 - 0)."""
    target = torch.tensor([[1.0, -2.0]])
    net = _Field(lambda x, t, y: target.expand_as(x))
    out = ode_sample(_wrap(net), (3, 2), steps=1, prediction="x", generator=torch.Generator().manual_seed(0))
    torch.testing.assert_close(out, target.expand(3, 2))


def test_guidance_mixes_the_labelled_and_null_label_velocities():
    # The velocity is the label itself: the null label 9 and the label 2 give 9 and 2.
    net = _Field(lambda x, t, y: y[:, None].to(x.dtype).expand_as(x))
    labels = torch.full((4,), 2)
    start = _noise((4, 2), seed=5)

    def run(scale):
        return ode_sample(
            _wrap(net),
            (4, 2),
            steps=1,
            labels=labels,
            null_label=9,
            guidance_scale=scale,
            generator=torch.Generator().manual_seed(5),
        )

    torch.testing.assert_close(run(1.0), start + 2.0)  # conditional only
    torch.testing.assert_close(run(0.0), start + 9.0)  # null label only
    torch.testing.assert_close(run(3.0), start + 9.0 + 3.0 * (2.0 - 9.0))
    net.calls = 0
    run(3.0)
    assert net.calls == 2  # one step, two passes


def test_the_net_is_sampled_in_eval_mode_and_its_modes_are_restored():
    seen = []

    class Probe(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = torch.nn.Linear(2, 2)

        def forward(self, x, t):
            seen.append((self.training, torch.is_grad_enabled()))
            return self.linear(x)

    net = Probe()
    net.train()
    ode_sample(_wrap(net), (3, 2), steps=2)
    assert seen == [(False, False), (False, False)] and net.training is True


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"steps": 0}, r"^ode_sample requires steps >= 1, got 0$"),
        ({"solver": "rk4"}, r"^ode_sample solver must be 'euler' or 'heun', got 'rk4'$"),
        ({"prediction": "eps"}, r"^ode_sample prediction must be 'velocity' or 'x', got 'eps'$"),
        ({"t_eps": 1.0}, r"^ode_sample requires t_eps > 0 and < 1, got 1.0$"),
        ({"guidance_scale": 2.0}, r"^ode_sample guidance_scale=2.0 needs labels and null_label"),
        ({"guidance_scale": 2.0, "labels": torch.zeros(3, dtype=torch.long)}, r"needs labels and null_label"),
        ({"labels": torch.zeros(3)}, r"^ode_sample labels must be an int64 \(or int32\) tensor of shape \(3,\)"),
        ({"labels": torch.zeros(4, dtype=torch.long)}, r"tensor of shape \(3,\), got \(4,\) torch.int64$"),
        ({"null_label": -1}, r"^ode_sample requires null_label >= 0, got -1$"),
    ],
)
def test_arguments_are_validated(kwargs, message):
    net = _Field(lambda x, t, y: torch.zeros_like(x))
    with pytest.raises(ValueError, match=message):
        ode_sample(_wrap(net), (3, 2), **kwargs)
    assert net.calls == 0


class _FlowNet(DiffusionMLP):
    def forward(self, x, t):
        return super().forward(x, 1000.0 * t)


def _mmd2(a: torch.Tensor, b: torch.Tensor, scale: float = 0.5) -> float:
    def k(u, v):
        return torch.exp(-torch.cdist(u, v).pow(2) / (2 * scale * scale)).mean()

    return float(k(a, a) + k(b, b) - 2 * k(a, b))


def test_a_flow_matching_model_samples_a_2d_mixture():
    """The roadmap study's toy: four Gaussian modes, 1,500 steps of batch 256, 20 Heun steps (MMD^2 0.0043 there)."""
    centers = torch.tensor([[2.0, 0.0], [-2.0, 0.0], [0.0, 2.0], [0.0, -2.0]])

    def mixture(n, seed):
        generator = torch.Generator().manual_seed(seed)
        modes = torch.randint(0, 4, (n,), generator=generator)
        return centers[modes] + 0.1 * torch.randn(n, 2, generator=generator)

    set_seed(0)
    x = mixture(256 * 150, seed=0)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x, torch.zeros(len(x))), batch_size=256, shuffle=True
    )
    model = _wrap(_FlowNet(input_dim=2, hidden_dims=[128, 128], time_embed_dim=32))
    model.train(
        NNTrainParams(
            n_epochs=10,
            train_loader=loader,
            optim=NNOptimParams.builder().adam(max_lr=2e-3).build(),
            seed=0,
            overwrite_existing=True,
            save_phase_checkpoints=False,
        ),
        objective=flow_matching_objective(seed=0),
    )
    samples = ode_sample(model, (2000, 2), steps=20, solver="heun", generator=torch.Generator().manual_seed(3))
    assert _mmd2(samples, mixture(2000, seed=1)) < 0.01
```

7. **CHANGELOG.** Under `## [Unreleased]` → `### Added`:

   ```markdown
   - **`ode_sample`, a flow-matching sampler.** `nnx.diffusion.ode_sample` integrates a flow-matching net's velocity from noise to data with Euler or Heun steps, supports x-prediction nets, and applies classifier-free guidance with the training null label. Like `sample`, it runs without gradients in eval mode and restores the net's training modes.
   ```

**Worker setup.** Branch from `develop` after FEAT-189 has merged. `uv sync --frozen --all-extras` installs torch and every extra the tests need.

## Acceptance criteria

- [ ] Written first: the new test file fails on `develop` with FEAT-189 merged (it imports `ode_sample`, which does not exist yet). Check: `uv run pytest tests/test_diffusion_ode.py -q` on that base with only the test file added reports a collection error
- [ ] On `dx/dt = t` from a known start, Euler ends `1/(2N)` short of the exact `+1/2` and Heun `1/(2N²)` short, for `N` = 1, 4 and 10, with `N` and `2N − 1` net calls; a constant field is integrated exactly; an x-prediction net that always predicts `x*` reaches `x*`. Check: `uv run pytest tests/test_diffusion_ode.py -k "documented_steps or constant_field or x_prediction" -q`
- [ ] Guidance: `w = 1` equals the conditional net with one call per step, `w = 0` the null-label net, `w = 3` the documented mix with two calls. Check: `uv run pytest tests/test_diffusion_ode.py::test_guidance_mixes_the_labelled_and_null_label_velocities -q`
- [ ] The net runs in eval mode without gradients, and its training modes are restored afterwards. Check: `uv run pytest tests/test_diffusion_ode.py::test_the_net_is_sampled_in_eval_mode_and_its_modes_are_restored -q`
- [ ] Every refusal of step 1 is raised before any net call. Check: `uv run pytest tests/test_diffusion_ode.py -k "validated" -q`
- [ ] A flow-matching model trained on the 2-D mixture of four Gaussians samples it with 20 Heun steps at MMD² < 0.01 (the study's 0.0043). Check: `uv run pytest tests/test_diffusion_ode.py::test_a_flow_matching_model_samples_a_2d_mixture -q`
- [ ] `sample` and every existing diffusion test are unchanged. Check: `uv run pytest tests/test_diffusion_sampling.py tests/test_diffusion_objective.py tests/test_diffusion_training.py tests/test_diffusion_flow.py -q`
- [ ] `ode_sample` is exported at both levels and catalogued. Check: `uv run python -c "import nnx, nnx.diffusion; assert nnx.ode_sample is nnx.diffusion.ode_sample and 'ode_sample' in nnx.__all__"` and `grep -c "@api nnx.diffusion.sampling.ode_sample" scripts/docs/api_reference_catalog.txt` prints `1`
- [ ] The concepts §9.6 is present. Check: `grep -c "### 9.6. Flow sampling" docs/concepts.md` prints `1`
- [ ] `docs/api.md` is regenerated and the docs build is current. Check: `uv run python -m scripts.docs.build_docs --check`
- [ ] `uv run ruff check src/ tests/ examples/ scripts/` and `uv run ruff format --check src/ tests/ examples/ scripts/` pass. Check: `uv run ruff check src/ tests/ examples/ scripts/ && uv run ruff format --check src/ tests/ examples/ scripts/`
- [ ] `uv run pyright --warnings` passes. Check: `uv run pyright --warnings`
- [ ] The CHANGELOG entry of step 7 is present. Check: `grep -c "a flow-matching sampler" CHANGELOG.md` prints `1`

## Evidence

| Location | What it shows |
|---|---|
| [sampling.py L1-L20](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/diffusion/sampling.py#L1-L20) | The module is DDPM ancestral sampling only. |
| [sampling.py L22-L108](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/diffusion/sampling.py#L22-L108) | `sample`: no_grad, eval mode with restore, noise in the net's dtype; the pattern `ode_sample` follows. |
| [nn_model.py L6557-L6563](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L6557-L6563) | `_net_forward`, the adapter-aware net call. |
| [precision.py L68](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/precision.py#L68) | `nnx.diffusion.sampling` is outside the precision policy. |
| [api_reference_catalog.txt L953](https://github.com/thekaveh/NNx/blob/747ac31/scripts/docs/api_reference_catalog.txt#L953) | `sample` in catalog §13. |
| [Generative A Q5, P-FLOW F2](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_generative_a.md#L676-L679) | The proposed sampler, its refusals and tests. |
| [01_flow_matching.py](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/gen_a/01_flow_matching.py) | The study's `ode_sample`, which this ticket's function reproduces. |
| [01_flow_matching.out](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/gen_a/01_flow_matching.out) | MMD² per variant, guidance hit rates, sampling time. |

Before writing this ticket, the proposed `ode_sample` was run against the study's sampler on the same trained nets and seeds: Euler and Heun samples are bit-identical (MMD² 0.0039 and 0.0043), x-prediction is bit-identical (MMD² 0.0086), and guided samples at `w` = 0, 1 and 3 are bit-identical with mode hit rates 0.251, 1.000 and 1.000, as in `01_flow_matching.out`.

## Scope

**In:** `ode_sample` in `nnx.diffusion.sampling`, exported at both levels; the docstring updates; the tests; concepts §9.6 and the capabilities sentence; the catalog line, the regenerated `docs/api.md` and the CHANGELOG entry.

**Out:**
- Batching the two guidance passes into one net call (`torch.cat` of labelled and null rows): a later optimization; two calls keep the net's batch statistics and memory as in training.
- A guidance interval (research F2's `guidance_interval`), `return_trajectory`, `data_at=0` paths and higher-order or adaptive solvers.
- Running samplers under the model's inference precision policy (research F2): `nnx.diffusion.sampling` stays in `NOT_COVERED` for both samplers.
- Conditioning and guidance for DDPM `sample` (research F2's last sentence).
- MeanFlow's one-step sampler (research F3).

## Dependencies

**Blocked by:** FEAT-189 (the objective that trains the nets this samples; `flow.py`'s docstring).

**Blocks:** none.

**Related:** #257 (FEAT-040).
