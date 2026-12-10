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
        """The terms, ``lam``, the SIGReg settings and ``seed``: part of the run id (FIX-161 (#1180)) and what a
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
