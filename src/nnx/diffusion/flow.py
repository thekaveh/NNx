"""Flow matching (rectified flow) as an objective.

Flow matching trains a net ``v(x_t, t)`` to predict the velocity of a
straight path from a noise sample ``x_0 ~ N(0, I)`` to a data sample
``x_1``::

    x_t = t * x_1 + (1 - t) * x_0        (t = 0 is noise, t = 1 is data)
    target velocity = x_1 - x_0

Train with::

    model.train(NNTrainParams(...), objective=flow_matching_objective(seed=0))

Sampling integrates ``dx/dt = v(x, t)`` from ``t = 0`` (noise) to
``t = 1`` (data) with an ODE solver: :func:`~nnx.diffusion.ode_sample`.

For each microbatch the objective returns one ``"velocity_mse"`` loss
term: the **sum** of squared errors between the predicted and the target
velocity over every element, normalized by the element count, so
microbatches ``[2, 1]`` take the update of the full batch of 3 for
the same draws. ``coupling="ot"`` pairs noise and data inside each
microbatch and is therefore batch-coupled: the engine refuses it with
gradient accumulation.

The noise, the times and the label-dropout coin flips come from the
objective's own checkpointed CPU generator (:class:`~nnx.StochasticObjective`):
a stateful warm resume continues the stream.

The net is called ``net(x_t, t)``, or ``net(x_t, t, labels)`` when
``null_label`` is set; ``t`` is a float tensor of shape ``(B,)`` in
``[0, 1]`` in the input's dtype. :class:`DiffusionMLP` embeds step-scale
timesteps (``0 .. T-1``), so a net built on it scales ``t`` itself (for
example by 1000).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, Optional

import torch

from .._optional import require
from .._step_helpers import first_input, full_precision
from .._validation import require_count, require_finite_real
from ..nn.params.nn_evaluation_data_point import NNEvaluationDataPoint
from ..objectives import LossTerm, ObjectiveContext, ObjectiveResult, StochasticObjective, _callable_name

__all__ = ["FlowMatchingObjective", "TimeSampler", "flow_matching_objective"]

FlowNoiseFn = Callable[[torch.Tensor, torch.Generator], "tuple[torch.Tensor, torch.Tensor]"]

_TERM = "velocity_mse"
_OWNER = "flow_matching_objective"
_PREDICTIONS = ("velocity", "x")
_COUPLINGS = ("independent", "ot")
_TIME_KINDS = ("uniform", "logit_normal")


@dataclass(frozen=True)
class TimeSampler:
    """The distribution of flow-matching times ``t`` in ``[0, 1]`` (``t = 1`` is data).

    Build one with :meth:`uniform` or :meth:`logit_normal`.
    """

    kind: str = "uniform"
    mean: float = 0.0
    std: float = 1.0

    def __post_init__(self) -> None:
        if self.kind not in _TIME_KINDS:
            raise ValueError(f"TimeSampler kind must be 'uniform' or 'logit_normal', got {self.kind!r}")
        object.__setattr__(self, "mean", require_finite_real(self.mean, "mean", owner="TimeSampler"))
        object.__setattr__(
            self, "std", require_finite_real(self.std, "std", owner="TimeSampler", minimum=0.0, exclusive_min=True)
        )

    @classmethod
    def uniform(cls) -> TimeSampler:
        """``t ~ Uniform(0, 1)``."""
        return cls("uniform")

    @classmethod
    def logit_normal(cls, mean: float = 0.0, std: float = 1.0) -> TimeSampler:
        """``t = sigmoid(mean + std * n)`` with ``n ~ N(0, 1)``."""
        return cls("logit_normal", mean, std)

    def draw(self, n: int, generator: torch.Generator) -> torch.Tensor:
        """``n`` float32 times from ``generator``, on its device."""
        if self.kind == "uniform":
            return torch.rand(n, generator=generator, device=generator.device)
        return torch.sigmoid(self.mean + self.std * torch.randn(n, generator=generator, device=generator.device))

    def spec(self) -> dict[str, Any]:
        """The sampler's settings, for the objective's spec."""
        if self.kind == "uniform":
            return {"kind": "uniform"}
        return {"kind": self.kind, "mean": self.mean, "std": self.std}


class FlowMatchingObjective(StochasticObjective):
    """Conditional flow matching as an objective — see the module docstring.

    Callable as an objective and a checkpointable component named
    ``"flow_matching.objective"``: its state is the objective spec and the
    generator's state, so a stateful resume draws what an uninterrupted
    run would have drawn. A resume with other settings is refused before
    anything is restored. ``NNTrainParams.extra_metrics`` do not score the
    training batches; they score the validation split only.

    Args:
        prediction: ``"velocity"`` (the net predicts ``x_1 - x_0``) or
            ``"x"`` (the net predicts the clean sample ``x_1``; the loss is
            taken on the velocity it implies, ``(out - x_t) / (1 - t)``,
            with ``1 - t`` clamped to at least ``t_eps``).
        time_sampler: the distribution of ``t``; ``None`` is
            :meth:`TimeSampler.uniform`.
        coupling: ``"independent"`` (each data sample keeps its own noise)
            or ``"ot"`` (exact minibatch optimal-transport pairing by
            squared Euclidean distance; needs SciPy, extra ``flow-ot``;
            batch-coupled, so accumulation is refused).
        label_dropout: the probability, per sample, of replacing its label
            with ``null_label`` (classifier-free guidance training). Needs
            ``null_label``.
        null_label: ``None`` trains an unconditional net ``net(x_t, t)``.
            An integer trains a class-conditional net ``net(x_t, t,
            labels)`` on ``(x, labels)`` batches; it is the label id the
            net reads as "no label".
        t_eps: the clamp of ``1 - t`` for ``prediction="x"``.
        seed: seeds the objective's generator; ``None`` draws one seed from
            the global RNG at first use.
        noise_fn: optional ``(x_1, generator) -> (t, x_0)``: ``t`` shaped
            ``(B,)`` in ``[0, 1]``, ``x_0`` shaped and typed like ``x_1``.
            Replaces the default draws (noise first, then times).
        nonfinite: the engine's non-finite policy (``"fail"`` / ``"skip"``).
    """

    component_id = "flow_matching.objective"
    spec_label = "flow-matching objective"
    resume_hint = "resume with the same flow-matching settings"

    def __init__(
        self,
        *,
        prediction: Literal["velocity", "x"] = "velocity",
        time_sampler: Optional[TimeSampler] = None,
        coupling: Literal["independent", "ot"] = "independent",
        label_dropout: float = 0.0,
        null_label: Optional[int] = None,
        t_eps: float = 0.05,
        seed: Optional[int] = None,
        noise_fn: Optional[FlowNoiseFn] = None,
        nonfinite: str = "fail",
    ) -> None:
        super().__init__(seed=seed, nonfinite=nonfinite)
        if prediction not in _PREDICTIONS:
            raise ValueError(f"{_OWNER} prediction must be 'velocity' or 'x', got {prediction!r}")
        if time_sampler is None:
            time_sampler = TimeSampler.uniform()
        if not isinstance(time_sampler, TimeSampler):
            raise TypeError(f"{_OWNER} time_sampler must be a TimeSampler, got {type(time_sampler).__name__}")
        if coupling not in _COUPLINGS:
            raise ValueError(f"{_OWNER} coupling must be 'independent' or 'ot', got {coupling!r}")
        label_dropout = require_finite_real(
            label_dropout, "label_dropout", owner=_OWNER, minimum=0.0, maximum=1.0, exclusive_max=True
        )
        if null_label is not None:
            null_label = require_count(null_label, "null_label", owner=_OWNER, minimum=0)
        if label_dropout > 0.0 and null_label is None:
            raise ValueError(
                f"{_OWNER} label_dropout={label_dropout} needs null_label, the label id the net reads as 'no label'"
            )
        t_eps = require_finite_real(
            t_eps, "t_eps", owner=_OWNER, minimum=0.0, maximum=1.0, exclusive_min=True, exclusive_max=True
        )
        if noise_fn is not None and not callable(noise_fn):
            raise TypeError(f"{_OWNER} noise_fn must be callable, got {type(noise_fn).__name__}")
        if coupling == "ot":
            require("scipy.optimize", f"{_OWNER}(coupling='ot')")  # refuse now, not at the first batch
        self.prediction = prediction
        self.time_sampler = time_sampler
        self.coupling = coupling
        self.label_dropout = label_dropout
        self.null_label = null_label
        self.t_eps = t_eps
        self.noise_fn = noise_fn
        # The OT pairing matches each sample against its whole microbatch.
        self.batch_coupled = coupling == "ot"

    # ---------- the objective ----------

    def draw(self, x_1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """This microbatch's noise ``x_0`` and times ``t``, on ``x_1``'s device and dtype."""
        if self.noise_fn is not None:
            t, x_0 = self.noise_fn(x_1, self.generator)
        else:
            # Noise first, then times, both on the CPU generator: the stream is
            # the same on every device.
            x_0 = torch.randn(x_1.shape, generator=self.generator, device=self.generator.device, dtype=x_1.dtype)
            t = self.time_sampler.draw(x_1.shape[0], self.generator)
        if t.shape != (x_1.shape[0],) or x_0.shape != x_1.shape or x_0.dtype != x_1.dtype:
            raise ValueError(
                f"noise_fn must return t of shape ({x_1.shape[0]},) and x_0 shaped and typed like x_1 "
                f"({tuple(x_1.shape)}, {x_1.dtype}); got {tuple(t.shape)} and {tuple(x_0.shape)}, {x_0.dtype}"
            )
        t = t.to(device=x_1.device, dtype=x_1.dtype)
        if self.noise_fn is not None and bool(((t < 0) | (t > 1)).any()):  # one sync
            raise ValueError("noise_fn returned times outside [0, 1]")
        return x_0.to(x_1.device), t

    def _inputs(self, model: Any, batch: Any) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """The batch's data ``x_1`` and, when ``null_label`` is set, its labels, on the model's device."""
        if self.null_label is None:
            return first_input(model, batch, who=_OWNER), None
        args, kwargs, labels = model._split_batch(batch)
        inputs = [*args, *kwargs.values()]
        if len(inputs) != 1 or labels is None:
            raise ValueError(
                f"{_OWNER} with null_label={self.null_label} needs (x, labels) batches: one input and integer class "
                f"labels as the target; the model's batch split gave {len(inputs)} input(s) and "
                f"{'no' if labels is None else 'a'} target"
            )
        x_1 = inputs[0].to(model.device)
        if (
            not isinstance(labels, torch.Tensor)
            or labels.dtype not in (torch.int32, torch.int64)
            or labels.shape != (x_1.shape[0],)
        ):
            got = f"{tuple(labels.shape)} {labels.dtype}" if isinstance(labels, torch.Tensor) else type(labels).__name__
            raise ValueError(
                f"{_OWNER} needs int64 (or int32) class labels of shape ({x_1.shape[0]},) as the batch target, got {got}"
            )
        return x_1, labels.to(model.device).long()

    def _ot_pairs(self, x_0: torch.Tensor, x_1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Row and column indices of the exact minibatch OT pairing (squared Euclidean cost)."""
        optimize = require("scipy.optimize", f"{_OWNER}(coupling='ot')")
        cost = torch.cdist(full_precision(x_0.flatten(1)), full_precision(x_1.flatten(1))).pow(2)
        rows, cols = optimize.linear_sum_assignment(cost.detach().cpu().numpy())
        return torch.as_tensor(rows, device=x_1.device), torch.as_tensor(cols, device=x_1.device)

    def __call__(self, ctx: ObjectiveContext) -> ObjectiveResult:
        model = ctx.model
        model.net.train()
        x_1, labels = self._inputs(model, ctx.batch)
        if x_1.shape[0] == 0 or x_1.numel() == 0:
            raise ValueError(f"{_OWNER} got an empty batch: there is no flow to match")
        if not x_1.is_floating_point():
            raise TypeError(f"{_OWNER} needs floating-point inputs, got {x_1.dtype}")
        x_0, t = self.draw(x_1)
        if self.coupling == "ot":
            rows, cols = self._ot_pairs(x_0, x_1)
            x_0, x_1 = x_0[rows], x_1[cols]
            labels = None if labels is None else labels[cols]
        null_label = self.null_label
        if labels is not None and null_label is not None and self.label_dropout > 0.0:
            draws = torch.rand(labels.shape[0], generator=self.generator, device=self.generator.device)
            drop = draws.to(labels.device) < self.label_dropout
            labels = torch.where(drop, torch.full_like(labels, null_label), labels)
        t_b = t.view(-1, *([1] * (x_1.dim() - 1)))
        x_t = t_b * x_1 + (1 - t_b) * x_0
        # Through the model's batch adapter, whose output() extracts a non-tensor return.
        out = model._net_forward((x_t, t) if labels is None else (x_t, t, labels), {})
        if out.shape != x_1.shape:  # a broadcast would train on a wrong loss silently
            raise ValueError(
                f"the flow-matching net must return a tensor of the input's shape {tuple(x_1.shape)}, "
                f"got {tuple(out.shape)}"
            )
        out = full_precision(out)
        if self.prediction == "velocity":
            target = x_1 - x_0
        else:  # the net predicts clean x; the loss is taken on the velocity it implies
            one_minus_t = (1 - t_b).clamp_min(self.t_eps)
            out = (out - x_t) / one_minus_t
            target = (x_1 - x_t) / one_minus_t
        error = out - full_precision(target)
        term = LossTerm(_TERM, error.pow(2).sum(), error.numel(), "mean")
        value = term.value
        assert value is not None  # a non-empty batch always has elements
        return ObjectiveResult((term,), NNEvaluationDataPoint(loss=value, metrics={_TERM: value}))

    # ---------- checkpointable component, through StochasticObjective ----------

    def spec(self) -> dict[str, Any]:
        """The loss term and every setting that changes the draws or the loss, ``seed`` and ``noise_fn``
        included: part of the run id (FIX-161 (#1180)) and what a resume must match."""
        noise = self.noise_fn
        return {
            "objective": "flow_matching",
            "loss": _TERM,
            "prediction": self.prediction,
            "time_sampler": self.time_sampler.spec(),
            "coupling": self.coupling,
            "label_dropout": self.label_dropout,
            "null_label": self.null_label,
            "t_eps": self.t_eps,
            "seed": self.seed,
            "noise_fn": None if noise is None else _callable_name(noise),
        }


def flow_matching_objective(
    *,
    prediction: Literal["velocity", "x"] = "velocity",
    time_sampler: Optional[TimeSampler] = None,
    coupling: Literal["independent", "ot"] = "independent",
    label_dropout: float = 0.0,
    null_label: Optional[int] = None,
    t_eps: float = 0.05,
    seed: Optional[int] = None,
    noise_fn: Optional[FlowNoiseFn] = None,
    nonfinite: str = "fail",
) -> FlowMatchingObjective:
    """Conditional flow matching as an objective (see :class:`FlowMatchingObjective`)."""
    return FlowMatchingObjective(
        prediction=prediction,
        time_sampler=time_sampler,
        coupling=coupling,
        label_dropout=label_dropout,
        null_label=null_label,
        t_eps=t_eps,
        seed=seed,
        noise_fn=noise_fn,
        nonfinite=nonfinite,
    )
