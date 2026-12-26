"""SigLIP: the pairwise sigmoid contrastive loss, as a loss and an objective.

SigLIP (Zhai et al., "Sigmoid Loss for Language Image Pre-Training",
2023) scores every pair ``(i, j)`` of a batch of ``B`` paired embeddings
on its own: the logit is ``exp(logit_scale) * <z1_i, z2_j> + logit_bias``
on L2-normalized embeddings, the label is ``+1`` on the diagonal (a true
pair) and ``-1`` elsewhere, and the loss is
``-sum log sigmoid(label * logit)`` over the ``B * B`` pairs, divided by
``B`` (open_clip's normalisation). Unlike a softmax loss (InfoNCE,
:func:`~nnx.paradigms.nt_xent_loss`) no row is normalised against the
others, but every row is still a negative for every other row, so the
loss is batch-coupled: :class:`SigLIPObjective` refuses gradient
accumulation.

The learnable ``logit_scale`` (initialised to ``log 10``) and
``logit_bias`` (initialised to ``-10``) live in a
:class:`LogitScaleBias` module registered under ``model.net``, so the
run's optimizer trains them and checkpoints save them with the net::

    net = TwoTower(...)                     # forward(a, b) -> (z_a, z_b)
    scale_bias = LogitScaleBias()
    net.add_module("siglip", scale_bias)
    model = NNModel(module=net, ...)
    model.train(NNTrainParams(...), objective=siglip_objective(scale_bias))
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from .._step_helpers import full_precision, require_real_or_scalar_tensor, submodule_path
from ..nn.params.nn_evaluation_data_point import NNEvaluationDataPoint
from ..objectives import LossTerm, Objective, ObjectiveContext, ObjectiveResult

__all__ = ["LogitScaleBias", "SigLIPObjective", "sigmoid_contrastive_loss", "siglip_objective"]

_TERM = "sigmoid_pair"


def _pair_loss_sum(
    z1: torch.Tensor, z2: torch.Tensor, logit_scale: torch.Tensor | float, logit_bias: torch.Tensor | float
) -> torch.Tensor:
    """``-sum log sigmoid(label * logit)`` over the ``B * B`` pairs (not divided by ``B``).
    Computed in full precision: autocast would cast the matrix product back
    to half precision, and the sum with it, so it is suspended here."""
    z1, z2 = full_precision(z1), full_precision(z2)
    device = z1.device.type  # "meta" has no autocast to suspend
    suspended = torch.amp.is_autocast_available(device)
    with torch.autocast(device, enabled=False) if suspended else contextlib.nullcontext():
        z1, z2 = F.normalize(z1, dim=-1), F.normalize(z2, dim=-1)
        scale = logit_scale.exp() if isinstance(logit_scale, torch.Tensor) else math.exp(logit_scale)
        logits = scale * z1 @ z2.T + logit_bias
        labels = 2 * torch.eye(z1.shape[0], device=logits.device, dtype=logits.dtype) - 1
        return -F.logsigmoid(labels * logits).sum()


def _check_pair(z1: Any, z2: Any, owner: str) -> None:
    if not isinstance(z1, torch.Tensor) or not isinstance(z2, torch.Tensor):
        raise TypeError(f"{owner} needs two embedding tensors, got {type(z1).__name__} and {type(z2).__name__}")
    if z1.dim() != 2 or z1.shape != z2.shape:
        raise ValueError(
            f"{owner} needs two (B, D) embeddings of the same shape, got {tuple(z1.shape)} and {tuple(z2.shape)}"
        )
    if z1.shape[0] < 2:
        raise ValueError(f"{owner} needs a batch of >= 2 pairs (got {z1.shape[0]}): there are no negatives to contrast")


def sigmoid_contrastive_loss(
    z1: torch.Tensor,
    z2: torch.Tensor,
    *,
    logit_scale: torch.Tensor | float,
    logit_bias: torch.Tensor | float,
) -> torch.Tensor:
    """SigLIP's pairwise sigmoid loss over the ``B * B`` pairs of a batch, divided by ``B``.

    Args:
        z1: ``(B, D)`` embeddings of one side of each pair (the images).
        z2: ``(B, D)`` embeddings of the other side (the texts); row ``i``
            of ``z1`` and of ``z2`` are a true pair.
        logit_scale: the **log** of the logit multiplier ``t`` (SigLIP's
            ``t'``; ``t = exp(logit_scale)``): a finite real or a
            one-element tensor (a learnable one keeps its gradient).
        logit_bias: the logit bias ``b``: a finite real or a one-element
            tensor.

    Returns:
        Scalar loss tensor: ``-sum_{i,j} log sigmoid(label_ij * logit_ij) / B``.
        Half-precision embeddings are scored in float32, under autocast too.

    Raises:
        TypeError: ``z1`` or ``z2`` is not a tensor.
        ValueError: the embeddings are not two same-shaped ``(B, D)``
            tensors, ``B < 2``, or ``logit_scale`` / ``logit_bias`` is not
            a finite real or a one-element real tensor.
    """
    owner = "sigmoid_contrastive_loss"
    _check_pair(z1, z2, owner)
    require_real_or_scalar_tensor(logit_scale, "logit_scale", owner=owner)
    require_real_or_scalar_tensor(logit_bias, "logit_bias", owner=owner)
    return _pair_loss_sum(z1, z2, logit_scale, logit_bias) / z1.shape[0]


class LogitScaleBias(nn.Module):
    """SigLIP's learnable logit scale (the log of the multiplier ``t``) and bias ``b``.

    Args:
        init_scale: the initial ``logit_scale``; ``log(10)`` as in SigLIP.
        init_bias: the initial ``logit_bias``; ``-10`` as in SigLIP.
    """

    def __init__(self, init_scale: float = math.log(10.0), init_bias: float = -10.0) -> None:
        super().__init__()
        init_scale = require_real_or_scalar_tensor(init_scale, "init_scale", owner="LogitScaleBias")
        init_bias = require_real_or_scalar_tensor(init_bias, "init_bias", owner="LogitScaleBias")
        self.logit_scale = nn.Parameter(torch.tensor(init_scale))
        self.logit_bias = nn.Parameter(torch.tensor(init_bias))


def _views(batch: Any) -> tuple[torch.Tensor, torch.Tensor]:
    """The two sides of a paired batch: ``(a, b)``, ``(a, b, labels)`` or ``((a, b), labels)``."""
    if isinstance(batch, (list, tuple)):
        if len(batch) == 2 and isinstance(batch[0], (list, tuple)) and len(batch[0]) == 2:
            batch = batch[0]
        if len(batch) >= 2 and torch.is_tensor(batch[0]) and torch.is_tensor(batch[1]):
            return batch[0], batch[1]
    raise ValueError(
        "siglip_objective needs batches of paired inputs: (a, b), (a, b, labels) or ((a, b), labels) tensors; got "
        f"{type(batch).__name__}"
    )


class SigLIPObjective(Objective):
    """SigLIP's pairwise sigmoid loss as an objective — see the module docstring.

    The net is called ``model.net(a, b)`` on the two sides of each pair
    and must return the two ``(B, D)`` embeddings ``(z_a, z_b)``. Each
    microbatch returns one ``"sigmoid_pair"`` term (the pair-loss sum over
    ``B``) and the metrics ``siglip_scale`` (``exp(logit_scale)``) and
    ``siglip_bias``. ``NNTrainParams.extra_metrics`` do not score the
    training batches; they score the validation split only.

    Batch-coupled (``batch_coupled = True``): every row is a negative for
    every other row of its microbatch, so the engine refuses
    ``accumulate_grad_batches`` other than 1.

    Before any run is reserved (:meth:`check_run`) the objective refuses a
    ``scale_bias`` that is not a submodule of ``model.net``, or whose
    parameters are frozen or not owned by the run's optimizers.

    Args:
        scale_bias: the :class:`LogitScaleBias` registered under
            ``model.net``.
        nonfinite: the engine's non-finite policy (``"fail"`` / ``"skip"``).
    """

    batch_coupled = True

    def __init__(self, scale_bias: LogitScaleBias, *, nonfinite: str = "fail") -> None:
        super().__init__(nonfinite=nonfinite)
        if not isinstance(scale_bias, LogitScaleBias):
            raise TypeError(f"siglip_objective needs a LogitScaleBias, got {type(scale_bias).__name__}")
        self.scale_bias = scale_bias

    def check_run(
        self, model: Any, *, optimizers: Mapping[str, torch.optim.Optimizer], callbacks: Sequence[Any]
    ) -> None:
        if not submodule_path(model.net, self.scale_bias):
            raise ValueError(
                "the SigLIP LogitScaleBias must be a submodule of model.net (e.g. "
                "model.net.add_module('siglip', scale_bias)) so the run's optimizer trains it and checkpoints save "
                "it with the net"
            )
        owned = {
            id(p) for optimizer in optimizers.values() for group in optimizer.param_groups for p in group["params"]
        }
        untrained = [n for n, p in self.scale_bias.named_parameters() if not p.requires_grad or id(p) not in owned]
        if untrained:
            raise ValueError(
                f"the run's optimizers do not train the SigLIP parameters {untrained}; leave them trainable "
                "(requires_grad=True) and build the optimizer over model.net after registering the LogitScaleBias"
            )

    def __call__(self, ctx: ObjectiveContext) -> ObjectiveResult:
        model = ctx.model
        model.net.train()
        a, b = (side.to(model.device) for side in _views(ctx.batch))
        out = model.net(a, b)
        if not isinstance(out, (tuple, list)) or len(out) != 2:
            raise ValueError(f"siglip_objective needs model.net(a, b) to return (z_a, z_b), got {type(out).__name__}")
        z_a, z_b = out
        _check_pair(z_a, z_b, "siglip_objective")
        total = _pair_loss_sum(z_a, z_b, self.scale_bias.logit_scale, self.scale_bias.logit_bias)
        term = LossTerm(_TERM, total, z_a.shape[0], "mean")
        value = term.value
        assert value is not None  # a batch of >= 2 pairs
        metrics = {
            _TERM: value,
            "siglip_scale": float(self.scale_bias.logit_scale.detach().exp()),
            "siglip_bias": float(self.scale_bias.logit_bias.detach()),
        }
        return ObjectiveResult((term,), NNEvaluationDataPoint(loss=value, metrics=metrics))

    def spec(self) -> dict[str, Any]:
        """The objective's identity: its loss term (it has no other settings)."""
        return {"objective": "siglip", "loss": _TERM}


def siglip_objective(scale_bias: LogitScaleBias, *, nonfinite: str = "fail") -> SigLIPObjective:
    """SigLIP's pairwise sigmoid loss as an objective (see :class:`SigLIPObjective`)."""
    return SigLIPObjective(scale_bias, nonfinite=nonfinite)
