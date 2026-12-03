---
id: FEAT-192
title: "[FEAT-192] Add SIGReg and a LeJEPA objective"
labels: ["enhancement", "area: training", "priority: P3", "roadmap: 2026-12-03"]
sources: ["GA Q5 P-SSL-LOSSES S2", "code/gen_a/06_lejepa_sigreg.py"]
depends_on: ["FEAT-188", "FEAT-193"]
related_issues: []
status: READY
---

**Category:** Training · **Priority:** P3 · **Size:** M · **Evidence:** read at `747ac31` (develop); re-checked at `a237f15`; measured in the roadmap study at `5235014`

## Summary

FEAT-192: LeJEPA (Balestriero & LeCun 2025, arXiv 2511.08544) trains a self-supervised encoder with two terms, view invariance and SIGReg, and no EMA teacher, predictor or stop-gradient. NNx's only joint-embedding method is I-JEPA. This ticket adds `nnx.paradigms.lejepa`: `SIGReg`, the Epps–Pulley statistic of random 1-D projections of a batch of embeddings, and `lejepa_objective(lam=0.02, sigreg=None, seed=None)`, a batch-coupled `StochasticObjective` whose random directions come from its checkpointed generator. **The implementation is clean-room, from the paper's definitions given below. The authors' released code is licensed CC BY-NC 4.0 (non-commercial); do not open, copy or adapt it.**

## Context

**What happens today.** `nnx.paradigms` has I-JEPA, which predicts masked patches against an EMA target encoder (`src/nnx/paradigms/jepa_objective.py`), and SimCLR's NT-Xent; nothing regularizes the distribution of embeddings, and no objective takes several views of each sample. The paradigm package exports (`src/nnx/paradigms/__init__.py` L57):

```python
from .jepa_objective import JEPAObjective, jepa_objective
```

and no `SIGReg` or `lejepa` name exists in `src/`.

**Why it matters.** The roadmap study implemented LeJEPA from the paper as an NNx objective (`code/gen_a/06_lejepa_sigreg.py`, 8×8 digits, 4 views, batch 250, 600 steps): SIGReg fell from 75.35 to 5.11 with no collapse (minimum per-dimension standard deviation 0.569), and the linear probe on the learned backbone reached 0.923, against 0.912 on raw pixels and 0.909 for NNx's SimCLR step on the same data and net (`06_lejepa_sigreg.out`). The objective form costs nothing over a raw loop (81.43 vs 81.16 ms/step). It also showed why accumulation must be refused: SIGReg is a statistic of the whole batch.

**History.** No board issue covers LeJEPA or SIGReg. The I-JEPA objective (#257, FEAT-040) is unchanged.

**Background for the worker.**
- *LeJEPA* (Randall Balestriero and Yann LeCun, "LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics", arXiv 2511.08544, November 2025). The paper argues that the isotropic Gaussian is the embedding distribution that minimizes downstream prediction risk, and enforces it with SIGReg (Sketched Isotropic Gaussian Regularization). The loss on `V ≥ 2` augmented views of each of `B` samples, with embeddings `z_{v,b} ∈ R^K`, is

  `L = (1 − λ) · invariance + λ · SIGReg`, with `λ = 0.02`,

  where *invariance* is the mean, over all `V · B · K` elements, of `(z_{v,b} − z̄_b)²`, with `z̄_b` the mean of sample `b`'s `V` view embeddings, and *SIGReg* is computed for each view's batch of `B` embeddings and averaged over the views.
- *The Epps–Pulley statistic* (T. W. Epps and L. B. Pulley, "A test for normality based on the empirical characteristic function", Biometrika 70(3):723–726, 1983), for 1-D samples `x_1 … x_N`, against `N(0, 1)`:

  `EP = N · ∫_{−∞}^{∞} |φ̂_N(t) − φ(t)|² · w(t) dt`, with the empirical characteristic function `φ̂_N(t) = (1/N) Σ_n exp(i·t·x_n)`, the target `φ(t) = exp(−t²/2)` (the characteristic function of `N(0, 1)`) and the window `w(t) = exp(−t²/2)`.

  The integrand is even in `t` (`φ̂_N(−t)` is the conjugate of `φ̂_N(t)`, `φ` and `w` are even), so `EP = 2N · ∫_0^∞ (…) dt`, and `|φ̂_N(t) − φ(t)|² = (mean_n cos(t·x_n) − φ(t))² + (mean_n sin(t·x_n))²`.
- *SIGReg*: draw `S` directions `a_s = g_s / ‖g_s‖`, `g_s ~ N(0, I_K)`; project the batch, `x_n = ⟨a_s, z_n⟩`; average `EP` over the `S` directions (the "sketch": `S` 1-D tests instead of one `K`-dimensional test). For a batch drawn from `N(0, I)`, `N · E|φ̂_N(t) − φ(t)|² = 1 − exp(−t²)`, so the expected statistic is `∫ (1 − e^{−t²}) e^{−t²/2} dt = √(2π)·(1 − 1/√3) ≈ 1.06`; a collapsed batch gives a large value (87.7 in the study).
- *The quadrature and constants*: the integral is evaluated with the trapezoid rule on `P = 17` equally spaced knots `t_k = k · t_max / (P − 1)` of `[0, t_max]`, `t_max = 3`, doubled for `[−t_max, 0]`; `S = 256` directions per call; `λ = 0.02`. The quadrature weight of knot `k` is `2 · h_k · w(t_k)`, with `h_k = t_max / (P − 1)` inside and half that at the two ends.
- *Closed form* (used by the tests to check the quadrature without any reference code): integrating term by term with `∫ cos(a·t) e^{−t²/2} dt = √(2π) e^{−a²/2}`,

  `EP = N · [ (√(2π) / N²) · Σ_j Σ_k exp(−(x_j − x_k)² / 2) − (2√π / N) · Σ_j exp(−x_j² / 4) + √(2π / 3) ]`.

  The 17-knot rule on `[−3, 3]` is within 1% of it on Gaussian data (0.77% in the test's draw); 4001 knots on `[−12, 12]` match it to `1e-7`.
- *How the formula and constants were verified, and the limits*: the arXiv id, title and authors were confirmed. The formula is the Epps–Pulley statistic as defined in the 1983 paper, with the Gaussian target and window the LeJEPA paper uses. The constants (`P = 17`, `t_max = 3` with symmetric doubling, `S = 256`, `λ = 0.02`) are the defaults of the authors' released implementation; the roadmap study ran that implementation only as a numeric reference (it was not copied) and the clean-room code matched it exactly ("SIGReg statistic: reference 1.083138  clean-room 1.083138  |diff|=0.0e+00"; total loss to `3.7e-08`). The paper's full text could not be read while this ticket was written; the defaults are fixed from the released implementation's numeric agreement (step 8). Comparing them with the paper's own listing is out of scope.
- *Licence*: the authors' repository and its minimal listing are CC BY-NC 4.0. NNx is distributed under its own licence for any use, so no line of that code may enter NNx, including in tests. Write `lejepa.py` from the definitions above; the module docstring records this.
- *Batch coupling*: SIGReg depends on every sample of the batch (and scales with `N`), so two half-batches give a different loss and gradient than the whole batch. The objective sets `batch_coupled = True` (FEAT-193) and the engine refuses `accumulate_grad_batches > 1`.
- *Its own random numbers*: the directions are drawn per microbatch from the objective's CPU generator (`StochasticObjective`, FEAT-188; component `"lejepa.objective"`), then moved to the embeddings' device, so a stateful resume draws the same directions as an uninterrupted run.

**Proposal.**

1. **Create `src/nnx/paradigms/lejepa.py`** with exactly this content:

```python
"""LeJEPA: multi-view invariance plus SIGReg, as a regulariser and an objective.

LeJEPA (Balestriero & LeCun, "LeJEPA: Provable and Scalable
Self-Supervised Learning Without the Heuristics", 2025, arXiv 2511.08544)
trains an encoder on ``V`` augmented views of each sample with two terms
and no EMA teacher, predictor or stop-gradient:

- **invariance**: the mean squared deviation of each view's embedding from
  the mean embedding of its sample's views;
- **SIGReg** (Sketched Isotropic Gaussian Regularization): pushes the batch
  of embeddings towards an isotropic Gaussian, by testing 1-D random
  projections of it against ``N(0, 1)`` with the Epps–Pulley statistic.

The loss is ``(1 - lam) * invariance + lam * SIGReg``. SIGReg is a
statistic of the whole batch (it scales with the batch size ``N``), so the
objective is batch-coupled and refuses gradient accumulation.

The Epps–Pulley statistic of 1-D samples ``x_1 .. x_N`` is::

    EP = N * integral over t of |phi_N(t) - exp(-t^2 / 2)|^2 * w(t) dt
    phi_N(t) = (1 / N) * sum_n exp(i * t * x_n)       (empirical characteristic function)
    w(t) = exp(-t^2 / 2)

:class:`SIGReg` evaluates the integral with the trapezoid rule on
``n_points`` equally spaced knots of ``[0, t_max]``, doubled (the integrand
is even in ``t``), and averages ``EP`` over ``n_directions`` random unit
directions drawn from the generator it is given.

This module is written from the paper's definitions. The authors' released
code is licensed CC BY-NC 4.0 and is not used here.
"""

from __future__ import annotations

from typing import Any, Optional

import torch
from torch import nn

from .._step_helpers import first_input, full_precision
from .._validation import require_count, require_finite_real
from ..nn.params.nn_evaluation_data_point import NNEvaluationDataPoint
from ..objectives import LossTerm, ObjectiveContext, ObjectiveResult, StochasticObjective

__all__ = ["LeJEPAObjective", "SIGReg", "lejepa_objective"]


class SIGReg(nn.Module):
    """The Epps–Pulley statistic of random 1-D projections, averaged (LeJEPA's SIGReg).

    Args:
        n_points: trapezoid knots on ``[0, t_max]`` (at least 2).
        t_max: the integration limit (the integral runs over
            ``[-t_max, t_max]``); finite and > 0.
        n_directions: random unit directions (slices) per call; at least 1.
    """

    knots: torch.Tensor
    target_cf: torch.Tensor
    quadrature: torch.Tensor

    def __init__(self, n_points: int = 17, t_max: float = 3.0, n_directions: int = 256) -> None:
        super().__init__()
        self.n_points = require_count(n_points, "n_points", owner="SIGReg", minimum=2)
        self.t_max = require_finite_real(t_max, "t_max", owner="SIGReg", minimum=0.0, exclusive_min=True)
        self.n_directions = require_count(n_directions, "n_directions", owner="SIGReg", minimum=1)
        t = torch.linspace(0.0, self.t_max, self.n_points)
        step = self.t_max / (self.n_points - 1)
        trapezoid = torch.full((self.n_points,), step)
        trapezoid[0] = trapezoid[-1] = step / 2
        gaussian_cf = torch.exp(-0.5 * t * t)  # N(0, 1)'s characteristic function, also the window w(t)
        self.register_buffer("knots", t, persistent=False)
        self.register_buffer("target_cf", gaussian_cf, persistent=False)
        # Quadrature weight per knot: trapezoid * w(t), doubled for [-t_max, 0].
        self.register_buffer("quadrature", 2.0 * trapezoid * gaussian_cf, persistent=False)

    def forward(self, z: torch.Tensor, generator: Optional[torch.Generator] = None) -> torch.Tensor:
        """SIGReg of ``z`` shaped ``(..., N, K)``: the Epps–Pulley statistic of the ``N`` samples along each
        random direction, averaged over the directions and the leading dimensions."""
        if not isinstance(z, torch.Tensor) or z.dim() < 2 or z.shape[-2] < 2 or not z.is_floating_point():
            got = f"{tuple(z.shape)} {z.dtype}" if isinstance(z, torch.Tensor) else type(z).__name__
            raise ValueError(
                f"SIGReg needs floating-point embeddings shaped (..., N, K) with N >= 2 samples, got {got}"
            )
        # Directions drawn on the generator's device (the CPU for an objective's generator), then moved.
        directions = torch.randn(z.shape[-1], self.n_directions, generator=generator).to(z)
        directions = directions / directions.norm(dim=0, keepdim=True)
        knots, target_cf, quadrature = (buffer.to(z) for buffer in (self.knots, self.target_cf, self.quadrature))
        angles = (z @ directions).unsqueeze(-1) * knots  # (..., N, S, P)
        real = angles.cos().mean(-3) - target_cf  # (..., S, P)
        imag = angles.sin().mean(-3)
        statistic = ((real * real + imag * imag) * quadrature).sum(-1) * z.shape[-2]  # Epps–Pulley per slice
        return statistic.mean()

    def spec(self) -> dict[str, Any]:
        """The settings, for the objective's spec."""
        return {"n_points": self.n_points, "t_max": self.t_max, "n_directions": self.n_directions}


class LeJEPAObjective(StochasticObjective):
    """LeJEPA as an objective — see the module docstring.

    Batches are ``views`` or ``(views, labels)`` (labels ignored), with
    ``views`` shaped ``(B, V, ...)``: ``V >= 2`` augmented views of each of
    ``B >= 2`` samples. The net is called once on the ``V * B`` views,
    view-major, and its output is flattened to ``(V, B, K)``. Each
    microbatch returns two terms: ``"invariance"`` (squared deviations from
    the per-sample mean view, summed, over their count; weight
    ``1 - lam``) and ``"sigreg"`` (the statistic; weight ``lam``).

    SIGReg's directions come from the objective's own checkpointed CPU
    generator (:class:`~nnx.StochasticObjective`; component
    ``"lejepa.objective"``), so a stateful resume draws the same slices.
    Batch-coupled (``batch_coupled = True``): accumulation is refused.

    Args:
        lam: the SIGReg weight, in ``(0, 1)``.
        sigreg: the :class:`SIGReg`; ``None`` is ``SIGReg()`` (17 knots,
            ``t_max=3``, 256 directions).
        seed: seeds the objective's generator; ``None`` draws one seed from
            the global RNG at first use.
        nonfinite: the engine's non-finite policy (``"fail"`` / ``"skip"``).
    """

    component_id = "lejepa.objective"
    spec_label = "LeJEPA objective"
    resume_hint = "resume with the same lam and SIGReg settings"
    batch_coupled = True

    def __init__(
        self,
        *,
        lam: float = 0.02,
        sigreg: Optional[SIGReg] = None,
        seed: Optional[int] = None,
        nonfinite: str = "fail",
    ) -> None:
        super().__init__(seed=seed, nonfinite=nonfinite)
        self.lam = require_finite_real(
            lam, "lam", owner="lejepa_objective", minimum=0.0, maximum=1.0, exclusive_min=True, exclusive_max=True
        )
        if sigreg is None:
            sigreg = SIGReg()
        if not isinstance(sigreg, SIGReg):
            raise TypeError(f"lejepa_objective sigreg must be a SIGReg, got {type(sigreg).__name__}")
        self.sigreg = sigreg

    def __call__(self, ctx: ObjectiveContext) -> ObjectiveResult:
        model = ctx.model
        model.net.train()
        views = first_input(model, ctx.batch, who="lejepa_objective")
        if views.dim() < 3 or views.shape[1] < 2 or views.shape[0] < 2:
            raise ValueError(
                "lejepa_objective needs views shaped (B, V, ...) with B >= 2 samples and V >= 2 views, got "
                f"{tuple(views.shape)}"
            )
        n, v = views.shape[:2]
        flat = views.transpose(0, 1).reshape(v * n, *views.shape[2:])
        # Through the model's batch adapter, whose output() extracts a non-tensor return.
        out = model._net_forward((flat,), {})
        if out.dim() < 2 or out.shape[0] != v * n:
            raise ValueError(
                f"lejepa_objective needs model.net to return one embedding per view, shaped ({v * n}, ...), got "
                f"{tuple(out.shape)}"
            )
        z = full_precision(out).reshape(v, n, -1)
        deviation = z - z.mean(0, keepdim=True)
        statistic = self.sigreg(z, generator=self.generator)
        terms = (
            LossTerm("invariance", deviation.pow(2).sum(), deviation.numel(), "mean", 1.0 - self.lam),
            LossTerm("sigreg", statistic, 1, "mean", self.lam),
        )
        invariance, sigreg = terms[0].value, terms[1].value
        assert invariance is not None and sigreg is not None  # B * V * K elements and one statistic
        record = NNEvaluationDataPoint(
            loss=ObjectiveResult(terms).loss(), metrics={"invariance": invariance, "sigreg": sigreg}
        )
        return ObjectiveResult(terms, record)

    def spec(self) -> dict[str, Any]:
        """The terms, ``lam``, the SIGReg settings and ``seed``: part of the run id (FIX-161) and what a
        resume must match."""
        return {
            "objective": "lejepa",
            "loss": ["invariance", "sigreg"],
            "lam": self.lam,
            "sigreg": self.sigreg.spec(),
            "seed": self.seed,
        }


def lejepa_objective(
    *,
    lam: float = 0.02,
    sigreg: Optional[SIGReg] = None,
    seed: Optional[int] = None,
    nonfinite: str = "fail",
) -> LeJEPAObjective:
    """LeJEPA as an objective (see :class:`LeJEPAObjective`)."""
    return LeJEPAObjective(lam=lam, sigreg=sigreg, seed=seed, nonfinite=nonfinite)
```

   Behaviour and refusals:
   - `SIGReg(n_points=17, t_max=3.0, n_directions=256)`: `ValueError("SIGReg requires n_points >= 2, got 1")`, `"SIGReg requires t_max > 0, got 0.0"`, `"SIGReg requires n_directions >= 1, got 0"`. Its knots and weights are non-persistent buffers: `state_dict()` is empty, so a net that holds a `SIGReg` saves no extra keys. `forward(z, generator=None)` takes `z` shaped `(..., N, K)` with `N >= 2` floating rows and refuses anything else with `ValueError("SIGReg needs floating-point embeddings shaped (..., N, K) with N >= 2 samples, got ...")`; it returns the mean of the statistic over the directions and the leading dimensions.
   - `lejepa_objective(*, lam=0.02, sigreg=None, seed=None, nonfinite="fail")`: `lam` outside `(0, 1)` (`ValueError("lejepa_objective requires lam > 0 and < 1, got 0.0")`); a `sigreg` that is not a `SIGReg` (`TypeError("lejepa_objective sigreg must be a SIGReg, got Identity")`).
   - Batches are `views` or `(views, labels)` (labels ignored), `views` shaped `(B, V, ...)`; `B < 2`, `V < 2` or fewer than 3 dimensions: `ValueError("lejepa_objective needs views shaped (B, V, ...) with B >= 2 samples and V >= 2 views, got (8, 1, 6)")`. The net is called once on the `V · B` views (view-major, through `model._net_forward`) and must return one row per view.
   - Each microbatch returns two terms, `LossTerm("invariance", Σ squared deviations, V·B·K, "mean", 1 − lam)` and `LossTerm("sigreg", statistic, 1, "mean", lam)`, and the metrics `invariance` and `sigreg`.
   - `spec()` is `{"objective": "lejepa", "loss": ["invariance", "sigreg"], "lam": lam, "sigreg": {"n_points": ..., "t_max": ..., "n_directions": ...}, "seed": seed}`. It feeds the run id (FIX-161), so two runs that differ only in the objective's seed get different ids. `resume_spec()` is the inherited default, `spec()` (there are no older checkpoints to stay compatible with); a resume with other settings, the seed included, is refused with "...: resume with the same lam and SIGReg settings".
2. **Exports.** `src/nnx/paradigms/__init__.py`:

```diff
--- a/src/nnx/paradigms/__init__.py
+++ b/src/nnx/paradigms/__init__.py
@@ -25,6 +25,9 @@ Public surface — re-exported from the top-level ``nnx`` package:
   - :func:`jepa_objective` / :class:`JEPAObjective` — I-JEPA as an
     objective: the shared update engine owns the update and the
     EMA target advances once per committed update.
+  - :func:`lejepa_objective` / :class:`LeJEPAObjective` + :class:`SIGReg`
+    — LeJEPA: multi-view invariance plus the SIGReg isotropic-Gaussian
+    regulariser, as a batch-coupled objective.
   - :func:`dpo_train_step_factory` — Direct Preference Optimization
     (Rafailov et al., 2023): chosen-vs-rejected log-ratio objective
     against a frozen reference policy.
@@ -55,6 +58,7 @@ from .jepa import (
     update_ema,
 )
 from .jepa_objective import JEPAObjective, jepa_objective
+from .lejepa import LeJEPAObjective, SIGReg, lejepa_objective
 from .moe import moe_train_step_factory
 from .offline_distillation import (
     OfflineDistillationObjective,
@@ -82,6 +86,9 @@ __all__ = [
     "JEPAObjective",
     "jepa_objective",
     "JEPATrainStep",
+    "SIGReg",
+    "LeJEPAObjective",
+    "lejepa_objective",
     "dpo_train_step_factory",
     "TeacherRecord",
     "TeacherDataset",
```

   `src/nnx/__init__.py`:

```diff
--- a/src/nnx/__init__.py
+++ b/src/nnx/__init__.py
@@ -209,6 +209,8 @@ from .paradigms import (
     JEPAObjective,
     JEPAPredictor,
     JEPATrainStep,
+    LeJEPAObjective,
+    SIGReg,
     born_again_train,
     build_target_encoder,
     cutmix_train_step_factory,
@@ -217,6 +219,7 @@ from .paradigms import (
     jepa_objective,
     jepa_train_step_factory,
     kd_train_step_factory,
+    lejepa_objective,
     mixup_train_step_factory,
     moe_train_step_factory,
     nt_xent_loss,
@@ -553,6 +556,10 @@ __all__ = [
     "NNViTParams",
     "ViTBlock",
     "dpo_train_step_factory",
+    # LeJEPA (multi-view invariance + SIGReg)
+    "lejepa_objective",
+    "LeJEPAObjective",
+    "SIGReg",
     # Mixture-of-Experts
     "MoELinear",
     "moe_train_step_factory",
```

3. **API reference.** `scripts/docs/api_reference_catalog.txt` §14.5, after `@api nnx.paradigms.jepa.random_block_mask` (L1029):

```diff
--- a/scripts/docs/api_reference_catalog.txt
+++ b/scripts/docs/api_reference_catalog.txt
@@ -1028,6 +1028,14 @@ Walkthrough at [I-JEPA](jepa.md). The `ViTNN` encoder is documented in §4.
 
 @api nnx.paradigms.jepa.random_block_mask
 
+@api nnx.paradigms.lejepa members=
+
+@api nnx.paradigms.lejepa.lejepa_objective
+
+@api nnx.paradigms.lejepa.LeJEPAObjective
+
+@api nnx.paradigms.lejepa.SIGReg
+
 ### 14.6. DPO
 
 Walkthrough at [DPO](dpo.md).
```

   Regenerate `docs/api.md`: `uv run python -m scripts.docs.build_api_reference`.
4. **Docs.** In `docs/concepts.md` §10, after the **I-JEPA** bullet (L1588), add:

   ```markdown
   - **LeJEPA** — `lejepa_objective(lam=0.02)` trains an encoder on `V ≥ 2` augmented views of each sample, `(B, V, ...)` batches, with an invariance term and SIGReg: the Epps–Pulley test of random 1-D projections of the batch against a Gaussian, which keeps the embeddings spread out without an EMA target, predictor or stop-gradient (arXiv 2511.08544). SIGReg is a statistic of the whole batch, so the objective refuses gradient accumulation. `SIGReg` is also a standalone module for other losses.
   ```

   In `docs/capabilities.md` §4, after the **I-JEPA.** bullet (L141–L143), add:

   ```markdown
   - **LeJEPA.** Multi-view invariance plus SIGReg, an Epps–Pulley test of
     random projections against an isotropic Gaussian, as
     `lejepa_objective`, with no EMA target or predictor. `SIGReg` is also
     exported on its own.
   ```

5. **Tests.** Create `tests/test_lejepa.py`. Its reference for SIGReg is the closed form above, written in the test, never the authors' code:

```python
"""FEAT-192: SIGReg and the LeJEPA objective.

SIGReg is the Epps–Pulley statistic (closed form on the whole line,
Gaussian window) of random unit projections, evaluated by the trapezoid
rule; it is about 1 for Gaussian embeddings and large for collapsed ones.
The LeJEPA objective returns the invariance and SIGReg terms with weights
1 - lam and lam, draws its directions from its own generator (the stream
continues across a resume), refuses accumulation and malformed batches,
and validates its settings.
"""

from __future__ import annotations

import math

import pytest
import torch

from nnx import (
    LeJEPAObjective,
    Losses,
    NNModel,
    NNModelParams,
    NNOptimParams,
    NNTrainParams,
    ObjectiveContext,
    SIGReg,
    StochasticObjective,
    lejepa_objective,
    set_seed,
)


@pytest.fixture(autouse=True)
def _quiet(monkeypatch, tmp_path):
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    monkeypatch.chdir(tmp_path)


def _epps_pulley(x: torch.Tensor) -> torch.Tensor:
    """N * integral over the real line of |phi_N(t) - exp(-t^2/2)|^2 exp(-t^2/2) dt, in closed form."""
    n = x.shape[0]
    gaps = x[:, None] - x[None, :]
    return n * (
        math.sqrt(2 * math.pi) / n**2 * torch.exp(-gaps.pow(2) / 2).sum()
        - 2 * math.sqrt(math.pi) / n * torch.exp(-x.pow(2) / 4).sum()
        + math.sqrt(2 * math.pi / 3)
    )


def _directions(k: int, s: int, seed: int) -> torch.Tensor:
    directions = torch.randn(k, s, generator=torch.Generator().manual_seed(seed)).double()
    return directions / directions.norm(dim=0, keepdim=True)


def test_sigreg_is_the_epps_pulley_statistic_of_random_unit_projections():
    torch.manual_seed(1)
    z = torch.randn(64, 3, dtype=torch.float64)
    directions = _directions(3, 8, seed=2)
    exact = torch.stack([_epps_pulley(z @ directions[:, s]) for s in range(8)]).mean()
    fine = SIGReg(n_points=4001, t_max=12.0, n_directions=8).double()(z, generator=torch.Generator().manual_seed(2))
    torch.testing.assert_close(fine, exact, rtol=1e-7, atol=0)
    default = SIGReg(n_directions=8).double()(z, generator=torch.Generator().manual_seed(2))
    torch.testing.assert_close(default, exact, rtol=1e-2, atol=0)  # 17 knots on [-3, 3]: 0.8% here


def test_sigreg_is_small_for_gaussian_and_large_for_collapsed_embeddings():
    set_seed(0)
    gaussian = torch.randn(4, 512, 16)
    collapsed = torch.randn(4, 512, 1).expand(4, 512, 16)
    sigreg = SIGReg()
    low = sigreg(gaussian, torch.Generator().manual_seed(0))
    high = sigreg(collapsed, torch.Generator().manual_seed(0))
    assert low < 2.0 and high > 50.0  # the roadmap study measured 1.124 and 87.658 for this draw


def test_sigreg_validates_its_settings_and_input():
    with pytest.raises(ValueError, match=r"^SIGReg requires n_points >= 2, got 1$"):
        SIGReg(n_points=1)
    with pytest.raises(ValueError, match=r"^SIGReg requires t_max > 0, got 0.0$"):
        SIGReg(t_max=0.0)
    with pytest.raises(ValueError, match=r"^SIGReg requires n_directions >= 1, got 0$"):
        SIGReg(n_directions=0)
    with pytest.raises(
        ValueError, match=r"^SIGReg needs floating-point embeddings shaped \(\.\.\., N, K\) with N >= 2"
    ):
        SIGReg()(torch.randn(1, 4))
    assert SIGReg().spec() == {"n_points": 17, "t_max": 3.0, "n_directions": 256}
    assert dict(SIGReg().state_dict()) == {}  # the knots are not checkpointed


class _Encoder(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(6, 4)

    def forward(self, x):
        return self.linear(x)


def _model() -> NNModel:
    set_seed(0)
    return NNModel(module=_Encoder(), params=NNModelParams(loss=Losses.MEAN_SQUARED_ERROR))


def _views(b: int = 8, v: int = 3, seed: int = 0) -> torch.Tensor:
    return torch.randn(b, v, 6, generator=torch.Generator().manual_seed(seed))


def test_the_objective_returns_the_invariance_and_sigreg_terms():
    model = _model()
    views = _views()
    objective = lejepa_objective(lam=0.1, sigreg=SIGReg(n_directions=16), seed=4)
    result = objective(ObjectiveContext(model=model, batch=(views, torch.zeros(8)), epoch_idx=0, batch_idx=0))
    invariance, sigreg = result.terms
    with torch.no_grad():
        z = model.net(views.transpose(0, 1).reshape(24, 6)).reshape(3, 8, 4)
    deviation = z - z.mean(0, keepdim=True)
    assert (invariance.name, invariance.denominator, invariance.weight) == ("invariance", 96, 0.9)
    torch.testing.assert_close(invariance.numerator.detach(), deviation.pow(2).sum())
    want = SIGReg(n_directions=16)(z, generator=torch.Generator().manual_seed(4))
    assert (sigreg.name, sigreg.denominator, sigreg.weight) == ("sigreg", 1, 0.1)
    torch.testing.assert_close(sigreg.numerator.detach(), want)
    assert result.record.loss == pytest.approx(0.9 * invariance.value + 0.1 * sigreg.value)
    assert result.record.metrics == {"invariance": invariance.value, "sigreg": sigreg.value}


def test_the_directions_continue_across_a_state_round_trip():
    objective = lejepa_objective(seed=3)
    assert isinstance(objective, StochasticObjective) and LeJEPAObjective.component_id == "lejepa.objective"
    model = _model()
    ctx = ObjectiveContext(model=model, batch=_views(), epoch_idx=0, batch_idx=0)
    objective(ctx)
    state = objective.component_state()
    assert state["spec"] == {
        "objective": "lejepa",
        "loss": ["invariance", "sigreg"],
        "lam": 0.02,
        "sigreg": {"n_points": 17, "t_max": 3.0, "n_directions": 256},
        "seed": 3,
    }
    assert lejepa_objective(seed=1).spec() != lejepa_objective(seed=2).spec()
    resumed = lejepa_objective(seed=3)
    resumed.load_component_state(state, version=1)
    assert objective(ctx).terms[1].value == resumed(ctx).terms[1].value
    (problem,) = lejepa_objective(lam=0.05).check_component_state(state, version=1)
    assert problem.endswith(": resume with the same lam and SIGReg settings")


def test_accumulation_is_refused_because_sigreg_is_a_batch_statistic():
    assert LeJEPAObjective.batch_coupled is True
    params = NNTrainParams(
        n_epochs=1,
        train_loader=[(_views(), torch.zeros(8))] * 2,
        optim=NNOptimParams.builder().adamw(max_lr=1e-3).accumulate_grad(2).build(),
        overwrite_existing=True,
        save_phase_checkpoints=False,
    )
    with pytest.raises(ValueError, match=r"^LeJEPAObjective is batch-coupled \(batch_coupled=True\)"):
        _model().train(params, objective=lejepa_objective(seed=0))


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"lam": 0.0}, ValueError, r"^lejepa_objective requires lam > 0 and < 1, got 0.0$"),
        ({"lam": 1.0}, ValueError, r"^lejepa_objective requires lam > 0 and < 1, got 1.0$"),
        ({"sigreg": torch.nn.Identity()}, TypeError, r"^lejepa_objective sigreg must be a SIGReg, got Identity$"),
    ],
)
def test_settings_are_validated(kwargs, error, message):
    with pytest.raises(error, match=message):
        lejepa_objective(**kwargs)


@pytest.mark.parametrize("shape", [(8, 1, 6), (1, 3, 6), (8, 6)])
def test_batches_need_two_views_of_two_samples(shape):
    objective = lejepa_objective(seed=0)
    with pytest.raises(ValueError, match=r"^lejepa_objective needs views shaped \(B, V, \.\.\.\) with B >= 2"):
        objective(ObjectiveContext(model=_model(), batch=torch.randn(*shape), epoch_idx=0, batch_idx=0))


def test_training_spreads_the_embeddings_towards_a_gaussian():
    generator = torch.Generator().manual_seed(0)
    base = torch.randn(256, 6, generator=generator)
    views = base[:, None, :] + 0.1 * torch.randn(256, 4, 6, generator=generator)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(views, torch.zeros(256)), batch_size=64)
    model = _model()
    run = model.train(
        NNTrainParams(
            n_epochs=10,
            train_loader=loader,
            optim=NNOptimParams.builder().adamw(max_lr=1e-2).build(),
            seed=0,
            overwrite_existing=True,
            save_phase_checkpoints=False,
        ),
        objective=lejepa_objective(seed=0),
    )
    sigreg = [idp.train_edp.metrics["sigreg"] for idp in run.idps]
    assert sum(sigreg[-4:]) < 0.5 * sum(sigreg[:4])
```

6. **CHANGELOG.** Under `## [Unreleased]` → `### Added`:

   ```markdown
   - **LeJEPA and SIGReg.** `lejepa_objective` trains a self-supervised encoder on several views of each sample with a view-invariance term and SIGReg, which pushes the embeddings towards an isotropic Gaussian with an Epps–Pulley test of random projections (Balestriero & LeCun, arXiv 2511.08544). `SIGReg` is exported on its own. The objective draws its directions from its own checkpointed generator and refuses gradient accumulation. Written from the paper; no code from the authors' non-commercial release is used.
   ```

7. **Licence record.** In the pull request description, state: "Clean-room implementation of LeJEPA/SIGReg from arXiv 2511.08544 and Epps & Pulley (1983); the authors' CC BY-NC 4.0 code was not consulted or copied."
8. **Constants.** Use exactly the defaults above: window `w(t) = exp(−t²/2)`, integration over `[0, 3]` doubled (the symmetric range `[−3, 3]`), 17 knots, 256 projections and `λ = 0.02`. They are the defaults of the authors' released implementation, which the roadmap study ran only as a numeric reference and matched to `0.0e+00` with the clean-room code. The closed-form test does not depend on them.

**Worker setup.** Branch from `develop` after FEAT-188 and FEAT-193 have merged. `uv sync --frozen --all-extras` installs torch and every extra the tests need. Do not clone or browse the authors' LeJEPA repository.

## Acceptance criteria

- [ ] Written first: the new test file fails on `develop` with FEAT-188 and FEAT-193 merged (it imports `SIGReg`, which does not exist yet). Check: `uv run pytest tests/test_lejepa.py -q` on that base with only the test file added reports a collection error
- [ ] SIGReg equals the closed-form Epps–Pulley statistic averaged over the same unit directions (4001 knots on `[−12, 12]`: `rtol 1e-7`; the default 17 knots on `[−3, 3]`: within 1%). Check: `uv run pytest tests/test_lejepa.py::test_sigreg_is_the_epps_pulley_statistic_of_random_unit_projections -q`
- [ ] SIGReg is below 2 for Gaussian embeddings and above 50 for collapsed ones (the study's draw: 1.124 and 87.658). Check: `uv run pytest tests/test_lejepa.py::test_sigreg_is_small_for_gaussian_and_large_for_collapsed_embeddings -q`
- [ ] The objective returns the two terms with weights `1 − lam` and `lam`, the invariance numerator and denominator and the SIGReg value of step 1, and a record loss equal to their weighted sum. Check: `uv run pytest tests/test_lejepa.py::test_the_objective_returns_the_invariance_and_sigreg_terms -q`
- [ ] The saved spec records `seed`, and two objectives that differ only in `seed` have different `spec()`; the directions continue across a component-state round trip, and a resume with another `lam` is refused. Check: `uv run pytest tests/test_lejepa.py::test_the_directions_continue_across_a_state_round_trip -q`
- [ ] Accumulation is refused with the FEAT-193 message; every refusal of step 1 is tested; training lowers SIGReg. Check: `uv run pytest tests/test_lejepa.py -q`
- [ ] The module docstring carries the clean-room statement (step 1), and the pull request carries the licence record (step 7). Check: `grep -c "is licensed CC BY-NC 4.0 and is not used here" src/nnx/paradigms/lejepa.py` prints `1`
- [ ] Run ids do not change. Check: `uv run pytest tests/test_optimizer_factories.py::test_builtin_run_ids_are_unchanged -q`
- [ ] The three names are exported at both levels. Check: `uv run python -c "import nnx, nnx.paradigms; assert all(n in nnx.__all__ and n in nnx.paradigms.__all__ for n in ('SIGReg', 'LeJEPAObjective', 'lejepa_objective'))"`
- [ ] The concepts and capabilities bullets are present. Check: `grep -c "lejepa_objective" docs/concepts.md docs/capabilities.md` prints `1` for each file
- [ ] `docs/api.md` is regenerated and the docs build is current. Check: `uv run python -m scripts.docs.build_docs --check`
- [ ] `uv run ruff check src/ tests/ examples/ scripts/` and `uv run ruff format --check src/ tests/ examples/ scripts/` pass. Check: `uv run ruff check src/ tests/ examples/ scripts/ && uv run ruff format --check src/ tests/ examples/ scripts/`
- [ ] `uv run pyright --warnings` passes. Check: `uv run pyright --warnings`
- [ ] The CHANGELOG entry of step 6 is present. Check: `grep -c "LeJEPA and SIGReg" CHANGELOG.md` prints `1`

## Evidence

| Location | What it shows |
|---|---|
| [paradigms/__init__.py L1-L92](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/paradigms/__init__.py#L1-L92) | The paradigm exports; I-JEPA is the only joint-embedding method. |
| [jepa_objective.py L175-L237](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/paradigms/jepa_objective.py#L175-L237) | The I-JEPA objective, unchanged. |
| [objectives.py L81-L152](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/objectives.py#L81-L152) | `LossTerm` with a weight, used for `1 − lam` and `lam`. |
| [_step_helpers.py L43-L72](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/_step_helpers.py#L43-L72) | `first_input`, which reads the views from a batch. |
| [api_reference_catalog.txt L1009-L1029](https://github.com/thekaveh/NNx/blob/747ac31/scripts/docs/api_reference_catalog.txt#L1009-L1029) | Catalog §14.5. |
| [concepts.md L1584-L1590](https://github.com/thekaveh/NNx/blob/747ac31/docs/concepts.md#L1584-L1590) | The §10 paradigm list. |
| [capabilities.md L141-L143](https://github.com/thekaveh/NNx/blob/747ac31/docs/capabilities.md#L141-L143) | The I-JEPA bullet. |
| [Generative A Q5, P-SSL-LOSSES S2](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_generative_a.md#L703) | The proposed `SIGReg` and objective, "Clean-room only (CC BY-NC upstream)". |
| [06_lejepa_sigreg.py](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/gen_a/06_lejepa_sigreg.py) | The study's clean-room objective (header: the reference was "only loaded at run time for the numeric check"). |
| [06_lejepa_sigreg.out](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/gen_a/06_lejepa_sigreg.out) | Gaussian 1.124 vs collapsed 87.658, probe 0.923, exact match, the accumulation refusal. |
| [Roadmap report](https://github.com/thekaveh/NNx/blob/173f95b/reports/NNx%20research%20and%20ecosystem%20roadmap.md#L390) | Method 6, LeJEPA / SIGReg. |

Before writing this ticket, the proposed `lejepa.py` was run against the study's clean-room code on the same embeddings and directions: SIGReg 0.968446 in both, and the objective's total 1.6222930737 in both.

## Scope

**In:** `nnx.paradigms.lejepa` (`SIGReg`, `LeJEPAObjective`, `lejepa_objective`), the exports, the tests, the concepts and capabilities bullets, the catalog lines, the regenerated `docs/api.md`, the CHANGELOG entry and the licence record.

**Out:**
- Multi-crop LeJEPA with separate global and local views (invariance to the mean of the global views only): later, once a view-sampling helper exists.
- SIGReg across processes (the same directions on every rank and the empirical characteristic function averaged across ranks): objective runs refuse `distributed=` at `747ac31`.
- A LeJEPA example script or image augmentation pipeline.
- Moving `JEPAObjective` onto `StochasticObjective`: it has no generator (FEAT-188's Scope).
- Checking the defaults (window, range, knot count, projections, λ) against the paper's own code listing, and changing them if it differs: a follow-up once the paper text is at hand. This ticket fixes them from the released implementation.

## Dependencies

**Blocked by:** FEAT-188 (`StochasticObjective`), FEAT-193 (`batch_coupled`).

**Blocks:** none.

**Related:** none on the board.
