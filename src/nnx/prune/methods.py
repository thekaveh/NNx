"""Row-wise pruning with calibration data: :func:`prune` (Wanda and per-row magnitude).

Wanda (Sun et al., 2023) scores each weight by ``|W[i, j]| * ||X[:, j]||_2``,
its magnitude times the norm of the input channel it multiplies over a few
calibration batches, and zeros the lowest-scoring entries **within each
output row**. ``method="magnitude"`` uses ``|W[i, j]|`` alone, compared within
each row as well; :func:`~nnx.prune.magnitude_prune` compares a whole layer.
With ``n_m=(n, m)``, every group of ``m`` consecutive inputs of a row keeps
its ``n`` highest scores (N:M semi-structured sparsity, e.g. 2:4).
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, Any, Optional, Union

import torch
from torch import nn
from torch.nn.parameter import is_lazy

from .._reparameterization import legacy_reparameterizations, weight_reparameterization
from .._validation import require_count, require_finite_real, shown
from ._select import _matched_linears, _refuse_unmaskable
from .masked import MaskedLinear

if TYPE_CHECKING:
    from ..nn.nn_model import NNModel

__all__ = ["METHODS", "prune"]

METHODS = ("wanda", "magnitude")
"""The scores :func:`prune` accepts."""

_OWNER = "nnx.prune.prune"


def _computed_weight(module: nn.Module) -> Optional[str]:
    """What recomputes ``module.weight`` from other tensors, or ``None`` for a plain parameter."""
    kind = weight_reparameterization(module)
    if kind is None and "weight" in legacy_reparameterizations(module)[0]:
        kind = "an unbaked prune mask"
    return kind


def _pruned_entries(score: torch.Tensor, sparsity: float, n_m: Optional[tuple[int, int]]) -> torch.Tensor:
    """``True`` where an entry is pruned: per row, the ``int(in_features *
    sparsity)`` lowest scores; with ``n_m=(n, m)``, the ``m - n`` lowest of
    every ``m`` consecutive columns. Ties keep the lower column index (a
    stable sort), so the result is deterministic."""
    out_features, in_features = score.shape
    if n_m is None:
        k = int(in_features * sparsity)
        order = torch.sort(score, dim=1, stable=True).indices[:, :k]
        return torch.zeros_like(score, dtype=torch.bool).scatter_(1, order, True)
    n, m = n_m
    groups = score.reshape(out_features, in_features // m, m)
    order = torch.sort(groups, dim=2, stable=True).indices[:, :, : m - n]
    return torch.zeros_like(groups, dtype=torch.bool).scatter_(2, order, True).reshape(out_features, in_features)


def _check_n_m(n_m: Any, sparsity: float) -> Optional[tuple[int, int]]:
    if n_m is None:
        return None
    if (
        not isinstance(n_m, tuple)
        or len(n_m) != 2
        or any(isinstance(v, bool) or not isinstance(v, int) for v in n_m)
        or not 0 < n_m[0] < n_m[1]
    ):
        raise ValueError(f"{_OWNER}: n_m must be a tuple (n, m) of integers with 0 < n < m, got {n_m!r}")
    n, m = n_m
    if abs(sparsity - (1 - n / m)) > 1e-9:
        raise ValueError(
            f"{_OWNER}: n_m={n_m!r} keeps {n} of every {m} weights, so sparsity must be {1 - n / m!r}, got {sparsity!r}"
        )
    return n, m


def prune(
    model: Union[NNModel, nn.Module],
    sparsity: float,
    targets: Union[str, Sequence[str]],
    *,
    method: str = "wanda",
    data: Any = None,
    n_m: Optional[tuple[int, int]] = None,
    sequential: bool = True,
    max_batches: Optional[int] = None,
    keep_mask: bool = False,
) -> int:
    """Zero the lowest-scoring fraction of each output row of every matched Linear.

    Args:
        model: an :class:`~nnx.NNModel` (its ``net`` is pruned) or an
            ``nn.Module``. Mutated in place.
        sparsity: the fraction of each row to zero, in ``[0, 1)``; each row
            loses ``int(in_features * sparsity)`` entries.
        targets: fnmatch globs against the dotted paths of the net, as
            :func:`nnx.capture.capture` and :func:`magnitude_prune` take
            them; one string is one glob.
        method: ``"wanda"`` (``|W| * ||X_j||``, needs ``data``) or
            ``"magnitude"`` (``|W|``, reads no data).
        data: calibration batches for ``"wanda"``: a tensor, a list of
            batches or a ``DataLoader`` (read as :func:`nnx.capture.capture`
            reads them). Not a one-shot iterator, since ``sequential``
            reads it once per Linear.
        n_m: ``(n, m)`` keeps the ``n`` highest scores of every ``m``
            consecutive inputs of a row; ``sparsity`` must then be
            ``1 - n / m``.
        sequential: when ``True`` (default), prune one Linear at a time in
            registration order, each calibrated on what the already-pruned
            Linears before it feed it (one pass over ``data`` per Linear).
            When ``False``, one pass calibrates every target on the dense
            net. Ignored by ``"magnitude"``.
        max_batches: read at most this many batches per pass.
        keep_mask: keep the zeros through later training with a recorded
            :class:`MaskedLinear` (see :func:`keep_masks`); needs an
            ``NNModel``.

    Returns:
        The number of Linears pruned.

    Raises:
        TypeError: ``keep_mask`` or ``sequential`` is not a bool;
            ``keep_mask=True`` with a bare module; ``data`` is a one-shot
            iterator; anything :func:`nnx.capture.capture` raises as
            ``TypeError``.
        ValueError: ``sparsity`` outside ``[0, 1)``; an unknown ``method``;
            ``"wanda"`` without ``data``; ``"magnitude"`` with ``data`` or
            ``max_batches``; a malformed ``n_m``, a ``sparsity`` other than
            ``1 - n / m``, or a target whose ``in_features`` ``m`` does not
            divide; no Linear matches; a target whose weight is computed
            (a parametrization, a legacy ``weight_norm`` / ``spectral_norm``
            or an unbaked prune mask); a target with a quantized torchao
            weight, or with ``"magnitude"`` an uninitialized
            ``nn.LazyLinear`` (run one forward pass first); anything
            :func:`nnx.capture.capture` raises as ``ValueError``.
        nnx.transforms.RecipeError: with ``keep_mask=True``, everything
            :func:`keep_masks` refuses.

        Every check above runs before any weight changes, except a capture
        error found during a sequential pass, which leaves the Linears
        pruned before it pruned. An uninitialized lazy layer under ``n_m`` is
        initialized by one forward pass, which runs before the width check and any
        keep_mask check: a call refused after it leaves that layer initialized.

    A weight another module shares (a ``TransformerNN`` head tied to its
    embedding) is one tensor: scored for the matched Linear alone, its zeros
    reach every module that holds it.
    """
    from ..capture import capture
    from ..nn.nn_model import NNModel
    from .masked import _apply_masks, _plan_masks

    sparsity = require_finite_real(
        sparsity,
        "sparsity",
        owner=_OWNER,
        minimum=0,
        maximum=1,
        exclusive_max=True,
        domain_message=f"{_OWNER} sparsity must be in [0, 1), got {shown(sparsity, real=True)}",
    )
    if method not in METHODS:
        raise ValueError(f"{_OWNER}: method must be one of {list(METHODS)}, got {method!r}")
    for name, flag in (("sequential", sequential), ("keep_mask", keep_mask)):
        if flag is not True and flag is not False:
            raise TypeError(f"{_OWNER} {name} must be a bool, got {flag!r}")
    if method == "wanda" and data is None:
        raise ValueError(f"{_OWNER}(method='wanda') needs calibration data")
    if method == "magnitude" and (data is not None or max_batches is not None):
        raise ValueError(f"{_OWNER}(method='magnitude') reads no calibration data; drop data and max_batches")
    if isinstance(data, Iterator):  # a generator: a second pass would find it empty
        raise TypeError(
            f"{_OWNER}: data is a one-shot iterator ({type(data).__name__}); pass a tensor, a list of batches "
            "or a DataLoader"
        )
    pairs = _check_n_m(n_m, sparsity)
    model_ = model if isinstance(model, NNModel) else None
    if keep_mask and model_ is None:
        raise TypeError(
            f"{_OWNER}(keep_mask=True) records the masks on an NNModel, got {type(model).__name__}; pass the model, "
            "not its net"
        )
    net = model_.net if model_ is not None else model
    if not isinstance(net, nn.Module):
        raise TypeError(f"{_OWNER} takes an NNModel or an nn.Module, got {type(model).__name__}")
    patterns = (targets,) if isinstance(targets, str) else tuple(targets)
    if not patterns or not all(isinstance(pattern, str) for pattern in patterns):
        raise TypeError(f"{_OWNER}: targets must be a glob string or a non-empty sequence of them, got {targets!r}")
    matched = _matched_linears(net, patterns)
    if not matched:
        raise ValueError(f"{_OWNER}: no nn.Linear of the net matches {list(patterns)}")
    computed = [f"{path or '<root>'} ({kind})" for path, linear in matched if (kind := _computed_weight(linear))]
    if computed:
        raise ValueError(
            f"{_OWNER}: {', '.join(computed)} {'have' if len(computed) > 1 else 'has'} a computed weight, which "
            "this function cannot zero; bake or remove it first. Nothing was modified."
        )
    _refuse_unmaskable(matched, _OWNER, allow_lazy=method == "wanda")
    if pairs is not None:
        if max_batches is not None:  # refused before the forward pass below, which initializes lazy layers
            require_count(max_batches, "max_batches", owner=_OWNER, minimum=1)
        if any(is_lazy(linear.weight) for _, linear in matched):
            # An uninitialized layer's in_features comes from its first forward pass: run one, so every width is
            # known before any layer is pruned. Only the uninitialized layers are initialized; no weight is pruned.
            capture(model, data, targets=[path for path, _ in matched], stats=("input_sq_sum",), max_batches=1)
        uneven = [path or "<root>" for path, linear in matched if linear.in_features % pairs[1]]
        if uneven:
            raise ValueError(
                f"{_OWNER}: n_m={pairs!r} needs in_features divisible by {pairs[1]}; {', '.join(uneven)} "
                f"{'is' if len(uneven) == 1 else 'are'} not. No weight was pruned."
            )
    plan = _plan_masks(model_, patterns) if keep_mask and model_ is not None else None

    def passes() -> Iterator[list[tuple[str, nn.Linear]]]:
        if sequential and method == "wanda":
            yield from ([target] for target in matched)
        else:
            yield matched

    for group in passes():
        stats = (
            capture(model, data, targets=[path for path, _ in group], stats=("input_sq_sum",), max_batches=max_batches)
            if method == "wanda"
            else {}
        )
        with torch.no_grad():
            for path, linear in group:
                if isinstance(linear, MaskedLinear):
                    linear.weight.mul_(linear.mask)  # score the weight the forward uses
                score = linear.weight.detach().abs().float()
                if method == "wanda":
                    sq_sum = stats[path].input_sq_sum
                    assert sq_sum is not None
                    score = score * sq_sum.sqrt().unsqueeze(0)
                linear.weight.masked_fill_(_pruned_entries(score, sparsity, pairs), 0)
    if plan is not None and model_ is not None:
        _apply_masks(model_, plan)
    return len(matched)
