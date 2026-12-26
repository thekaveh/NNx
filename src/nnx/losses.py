"""Loss functions that need settings the ``Losses`` enum cannot carry.

:func:`pinball_loss` is the quantile (pinball) loss of a ``(N, Q, *rest)``
output against ``(N, *rest)`` targets, where axis 1 holds the predictions
at ``Q`` quantile levels. :class:`PinballLoss` is its module form, which
``Losses.PINBALL`` builds; a ``TaskSpec.quantile(...)`` task supplies the
levels.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Optional

import torch

__all__ = ["PinballLoss", "pinball_loss"]


def _pinball_terms(output: torch.Tensor, target: torch.Tensor, quantiles: Sequence[float]) -> torch.Tensor:
    """``(N, *rest)``: for each target cell, the sum over levels of
    ``2 * max(tau * (y - q), (tau - 1) * (y - q))``."""
    shape = (1, len(quantiles)) + (1,) * (output.ndim - 2)
    levels = torch.tensor(tuple(quantiles), dtype=output.dtype, device=output.device).reshape(shape)
    diff = target.unsqueeze(1) - output
    return (2.0 * torch.maximum(levels * diff, (levels - 1.0) * diff)).sum(dim=1)


def _checked_levels(quantiles: Sequence[float], owner: str) -> tuple[float, ...]:
    """``quantiles`` as plain floats; ``ValueError`` for one outside ``(0, 1)``,
    where the loss has no minimum (percentages such as 90 are)."""
    levels = tuple(float(level) for level in quantiles)
    for i, level in enumerate(levels):
        if not 0.0 < level < 1.0:  # NaN too
            raise ValueError(
                f"{owner} needs quantile levels strictly between 0 and 1, got quantiles[{i}]={level}; "
                "write the 90th percentile as 0.9"
            )
    return levels


def pinball_loss(
    output: torch.Tensor,
    target: torch.Tensor,
    quantiles: Sequence[float],
    *,
    valid: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """The pinball loss summed over quantile levels and averaged over the valid target cells.

    ``output`` is ``(N, Q, *rest)`` with the predictions at level
    ``quantiles[j]`` in ``output[:, j]``, and ``target`` is ``(N, *rest)``. A
    target cell contributes ``sum_j 2 * max(tau_j * u_j, (tau_j - 1) * u_j)``
    with ``u_j = target - output[:, j]``. The result is the mean over the cells
    where ``valid`` is true (every cell when it is ``None``; NaN when none is).
    The factor 2 makes the loss at the single level 0.5 the absolute error.

    Raises:
        ValueError: a level is not strictly between 0 and 1, ``output`` has no axis 1 of length ``len(quantiles)``,
            ``target`` is not ``output`` without that axis, or ``valid`` is not
            a boolean mask of the target's shape.
    """
    quantiles = _checked_levels(quantiles, "pinball_loss")
    if output.ndim < 2 or output.size(1) != len(quantiles):
        raise ValueError(
            f"pinball_loss needs an output with the {len(quantiles)} quantile levels along axis 1, "
            f"got shape {tuple(output.shape)}"
        )
    expected = (output.size(0), *output.shape[2:])
    if tuple(target.shape) != expected:
        raise ValueError(
            f"pinball_loss needs targets of shape {expected} (the output without its quantile axis), "
            f"got {tuple(target.shape)}"
        )
    if valid is None:
        return _pinball_terms(output, target, quantiles).mean()
    if valid.dtype != torch.bool or tuple(valid.shape) != expected:
        raise ValueError(f"pinball_loss needs a boolean valid mask of shape {expected}")
    filled = torch.where(valid, target, torch.zeros_like(target))
    terms = _pinball_terms(output, filled, quantiles)
    return torch.where(valid, terms, torch.zeros_like(terms)).sum() / valid.sum()


class PinballLoss(torch.nn.Module):
    """The pinball loss as a module: ``pinball_loss(output, target, quantiles)``.

    Raises:
        ValueError: a level is not strictly between 0 and 1.
    """

    def __init__(self, quantiles: Optional[Sequence[float]] = None) -> None:
        super().__init__()
        self.quantiles: Optional[tuple[float, ...]] = (
            None if quantiles is None else _checked_levels(quantiles, "PinballLoss")
        )

    def forward(self, output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """``pinball_loss(output, target, self.quantiles)``; ``ValueError`` when the module has no levels."""
        if self.quantiles is None:
            raise ValueError(
                "PinballLoss() has no quantile levels: declare NNModelParams(task=TaskSpec.quantile(...)), "
                "whose adapter supplies them, or build PinballLoss(quantiles=...)"
            )
        return pinball_loss(output, target, self.quantiles)

    def extra_repr(self) -> str:
        """The levels, as ``print(module)`` shows them."""
        return f"quantiles={self.quantiles}"
