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
``n_points`` equally spaced knots of ``[-t_max, t_max]``, and averages ``EP``
over ``n_directions`` random unit directions drawn from the generator it is
given. The window is ``exp(-t^2 / 2)``, the weight of the paper's
Algorithm 1. Section 4.2.3 of the paper calls the weight typically
Gaussian, such as ``exp(-t^2 / sigma^2)`` with ``sigma`` commonly 1; at
``sigma = 1`` that is a different weight, and NNx follows the listing.

Every setting is required; none has a default. The paper's recommended
settings (Section 6.1) are ``SIGReg(n_points=17, t_max=5.0,
n_directions=1024)`` with ``lam=0.05``.

This module is written from the paper's definitions and does not use the
authors' released code, which is licensed CC BY-NC 4.0.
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
        n_points: equally spaced trapezoid knots on ``[-t_max, t_max]``, the
            end knots included (at least 2). The paper recommends 17 (Section 6.1).
        t_max: the integration limit, finite and > 0. The paper recommends
            5.0, the domain ``[-5, 5]`` (Section 6.1).
        n_directions: random unit directions (slices) per call, at least 1.
            The paper recommends 1024 (Section 6.1).

    The grid (``knots``, ``target_cf``, ``quadrature``) is held in float64 on
    the CPU as plain attributes, not buffers: ``.to(device)`` and ``.half()``
    leave it alone, and ``forward`` casts it to the embeddings' dtype and
    device on every call. A ``SIGReg`` therefore moves to any device, MPS
    (which has no float64) included, and has an empty ``state_dict()``.
    """

    knots: torch.Tensor
    target_cf: torch.Tensor
    quadrature: torch.Tensor

    def __init__(self, n_points: int, t_max: float, n_directions: int) -> None:
        super().__init__()
        self.n_points = require_count(n_points, "n_points", owner="SIGReg", minimum=2)
        self.t_max = require_finite_real(t_max, "t_max", owner="SIGReg", minimum=0.0, exclusive_min=True)
        self.n_directions = require_count(n_directions, "n_directions", owner="SIGReg", minimum=1)
        t = torch.linspace(-self.t_max, self.t_max, self.n_points, dtype=torch.float64)
        step = 2.0 * self.t_max / (self.n_points - 1)
        trapezoid = torch.full((self.n_points,), step, dtype=torch.float64)
        trapezoid[0] = trapezoid[-1] = step / 2
        gaussian_cf = torch.exp(-0.5 * t * t)  # N(0, 1)'s characteristic function, also the window w(t)
        # Float64 CPU constants, not buffers (FIX-221): Module.to(device) keeps a buffer's dtype and MPS has
        # no float64, so a float64 buffer would make .to("mps") raise. forward casts them on every call.
        self.knots = t
        self.target_cf = gaussian_cf
        self.quadrature = trapezoid * gaussian_cf  # quadrature weight per knot: trapezoid * w(t) over the whole line

    def forward(self, z: torch.Tensor, generator: Optional[torch.Generator] = None) -> torch.Tensor:
        """SIGReg of ``z`` shaped ``(..., N, K)``: the Epps–Pulley statistic of the ``N`` samples along each
        random direction, averaged over the directions and the leading dimensions."""
        if not isinstance(z, torch.Tensor) or z.dim() < 2 or z.shape[-2] < 2 or not z.is_floating_point():
            got = f"{tuple(z.shape)} {z.dtype}" if isinstance(z, torch.Tensor) else type(z).__name__
            raise ValueError(
                f"SIGReg needs floating-point embeddings shaped (..., N, K) with N >= 2 samples, got {got}"
            )
        # Directions drawn on the generator's device (the CPU for an objective's generator), then moved.
        device = None if generator is None else generator.device
        directions = torch.randn(z.shape[-1], self.n_directions, generator=generator, device=device).to(z)
        directions = directions / directions.norm(dim=0, keepdim=True)
        # Cast on the CPU first, then move: only a tensor of z's dtype reaches z's device (MPS has no float64).
        knots, target_cf, quadrature = (
            constant.to(z.dtype).to(z.device) for constant in (self.knots, self.target_cf, self.quadrature)
        )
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
    ``NNTrainParams.extra_metrics`` do not score the training batches; they
    score the validation split only.

    Args:
        lam: the SIGReg weight, in ``(0, 1)``; required. The paper recommends
            0.05 (Section 6.1).
        sigreg: the :class:`SIGReg`; required. The paper's settings are
            ``SIGReg(n_points=17, t_max=5.0, n_directions=1024)``.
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
        lam: float,
        sigreg: SIGReg,
        seed: Optional[int] = None,
        nonfinite: str = "fail",
    ) -> None:
        super().__init__(seed=seed, nonfinite=nonfinite)
        self.lam = require_finite_real(
            lam, "lam", owner="lejepa_objective", minimum=0.0, maximum=1.0, exclusive_min=True, exclusive_max=True
        )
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
    lam: float,
    sigreg: SIGReg,
    seed: Optional[int] = None,
    nonfinite: str = "fail",
) -> LeJEPAObjective:
    """LeJEPA as an objective (see :class:`LeJEPAObjective`)."""
    return LeJEPAObjective(lam=lam, sigreg=sigreg, seed=seed, nonfinite=nonfinite)
