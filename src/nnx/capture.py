"""Activation statistics over named Linears: :func:`capture`.

Weight-quantization and pruning methods that use calibration data (GPTQ,
SparseGPT, Wanda, AWQ) all start the same way: run a few batches through the
model and record what enters each targeted ``nn.Linear``. :func:`capture`
does that once for every method. It hooks every ``nn.Linear`` of the net one
of whose dotted paths matches ``targets`` (fnmatch globs, the selection
``nnx.prune.magnitude_prune`` uses), runs ``data`` through the net in eval
mode under ``no_grad``, and returns, per Linear, an :class:`InputStats` with
the statistics asked for:

- ``"inputs"``: every input row, ``(n_rows, in_features)`` float32 on the CPU
  (leading axes such as batch and sequence are flattened into rows);
- ``"input_sq_sum"``: the per-channel sum of squares ``sum_rows x**2``,
  ``(in_features,)`` float32 on the Linear's device (Wanda's input norm,
  squared);
- ``"hessian"``: ``2 X^T X / n_rows``, ``(in_features, in_features)`` float32
  on the Linear's device (the GPTQ / SparseGPT Hessian of the layer-wise
  squared error).

``input_sq_sum`` and ``hessian`` are reduced batch by batch, so only
``"inputs"`` grows with the data. Every hook is removed and every
submodule's training mode is restored when the call returns or raises. A
block-sequential method (block ``b`` calibrated on the outputs of the
already-modified blocks before it) calls :func:`capture` once per block with
that block's pattern.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional, Union

import torch
from torch import nn

from ._validation import require_count
from .prune._select import _matched_linears
from .utils import _capture_training_modes, _restore_training_modes

if TYPE_CHECKING:
    from .nn.nn_model import NNModel

__all__ = ["STATS", "InputStats", "capture"]

STATS = ("inputs", "input_sq_sum", "hessian")
"""The statistic names :func:`capture` accepts."""

_OWNER = "nnx.capture.capture"


@dataclass(frozen=True)
class InputStats:
    """What :func:`capture` recorded for one ``nn.Linear``: the number of
    input rows it saw, and each requested statistic (``None`` when not
    requested)."""

    n_rows: int
    inputs: Optional[torch.Tensor] = None
    input_sq_sum: Optional[torch.Tensor] = None
    hessian: Optional[torch.Tensor] = None


class _Accumulator:
    """The running sums of one Linear, fed by its forward pre-hook."""

    def __init__(self, path: str, linear: nn.Linear, stats: tuple[str, ...]) -> None:
        self.path, self.n_rows, self.batch = path, 0, 0
        # The width is read from the first input: a lazy layer has none until its own pre-hook has run.
        self.device = linear.weight.device
        self.rows: Optional[list[torch.Tensor]] = [] if "inputs" in stats else None
        self.wants_sq, self.wants_gram = "input_sq_sum" in stats, "hessian" in stats
        self.sq_sum: Optional[torch.Tensor] = None
        self.gram: Optional[torch.Tensor] = None

    def __call__(self, module: nn.Module, args: tuple[Any, ...]) -> None:
        x = args[0].detach()
        x = x.reshape(-1, x.shape[-1]).to(dtype=torch.float32)
        if not bool(torch.isfinite(x).all()):
            raise ValueError(f"{_OWNER}: the input of {self.path} in batch {self.batch} is not finite (NaN or inf)")
        self.n_rows += x.shape[0]
        width = x.shape[-1]
        if self.wants_sq and self.sq_sum is None:
            self.sq_sum = torch.zeros(width, device=self.device)
        if self.wants_gram and self.gram is None:
            self.gram = torch.zeros(width, width, device=self.device)
        if self.rows is not None:
            self.rows.append(x.to(device="cpu", copy=True))
        if self.sq_sum is not None:
            self.sq_sum += x.pow(2).sum(0)
        if self.gram is not None:
            self.gram += 2 * x.T @ x

    def result(self) -> InputStats:
        return InputStats(
            n_rows=self.n_rows,
            inputs=None if self.rows is None else torch.cat(self.rows),
            input_sq_sum=self.sq_sum,
            hessian=None if self.gram is None else self.gram / self.n_rows,
        )


def _batches(data: Any) -> Iterator[Any]:
    if isinstance(data, torch.Tensor):
        yield data
        return
    if not isinstance(data, Iterable) or isinstance(data, (str, bytes)):
        raise TypeError(
            f"{_OWNER} takes a tensor (one batch) or an iterable of batches (a DataLoader), got {type(data).__name__}"
        )
    yield from data


def _module_call(net: nn.Module, batch: Any) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """How a bare ``nn.Module`` reads a batch: a tensor is the input; a tuple
    or list is ``(inputs, targets, ...)`` and its first item is the input."""
    if isinstance(batch, (tuple, list)) and batch and isinstance(batch[0], torch.Tensor):
        batch = batch[0]
    if not isinstance(batch, torch.Tensor):
        raise TypeError(
            f"{_OWNER}: a bare nn.Module takes tensor batches or (inputs, targets) tuples, got "
            f"{type(batch).__name__}; wrap the module in an NNModel with a batch adapter for other batches"
        )
    device = next((p.device for p in net.parameters()), None)
    return ((batch if device is None else batch.to(device)),), {}


def capture(
    model: Union[NNModel, nn.Module],
    data: Any,
    targets: Union[str, Sequence[str]] = ("blocks.*",),
    stats: Sequence[str] = STATS,
    max_batches: Optional[int] = None,
) -> dict[str, InputStats]:
    """Record the inputs of every matched ``nn.Linear`` over calibration data.

    Args:
        model: an :class:`~nnx.NNModel` (its ``net`` runs; each batch is read
            as :meth:`~nnx.NNModel.predict` reads a loader batch and moved to
            ``model.device``) or a bare ``nn.Module`` (a tensor batch is the
            input; an ``(inputs, targets, ...)`` tuple's first item is; it
            moves to the device of the module's first parameter).
        data: one input batch as a tensor, or an iterable of batches (a
            ``DataLoader``). Targets in a batch are ignored.
        targets: fnmatch globs against the dotted paths of ``model.net``;
            one string is one glob. Every ``nn.Linear`` (subclasses
            included) one of whose registration paths matches is hooked,
            once. The default selects every Linear under ``blocks``
            (``TransformerNN``'s and ``ViTNN``'s blocks).
        stats: which statistics to record, a non-empty subset of
            :data:`STATS`; see the module docstring.
        max_batches: stop after this many batches; ``None`` reads all of
            ``data``.

    Returns:
        ``{path: InputStats}`` in registration order.

    Raises:
        TypeError: ``model`` is neither an ``NNModel`` nor an ``nn.Module``;
            ``data`` is not a tensor or an iterable; ``targets`` or
            ``stats`` holds a non-string; a bare module gets a batch that is
            not a tensor or an ``(inputs, ...)`` tuple.
        ValueError: an unknown, repeated or empty ``stats``; no Linear
            matches ``targets``; ``max_batches`` is not an integer ``>= 1``;
            ``data`` holds no batch; a matched Linear never ran in the
            forward; an input is not finite (the message names the Linear
            and the batch index).
    """
    from .nn.nn_model import NNModel, _to_device

    if isinstance(model, NNModel):
        net = model.net
    elif isinstance(model, nn.Module):
        net = model
    else:
        raise TypeError(f"{_OWNER} takes an NNModel or an nn.Module, got {type(model).__name__}")
    patterns = (targets,) if isinstance(targets, str) else tuple(targets)
    if not patterns or not all(isinstance(pattern, str) for pattern in patterns):
        raise TypeError(f"{_OWNER}: targets must be a glob string or a non-empty sequence of them, got {targets!r}")
    wanted = (stats,) if isinstance(stats, str) else tuple(stats)
    if not all(isinstance(name, str) for name in wanted):
        raise TypeError(f"{_OWNER}: stats must be names from {list(STATS)}, got {stats!r}")
    unknown = [name for name in wanted if name not in STATS]
    if unknown or not wanted or len(set(wanted)) != len(wanted):
        raise ValueError(f"{_OWNER}: stats must be distinct names from {list(STATS)}, got {list(wanted)}")
    if max_batches is not None:
        max_batches = require_count(max_batches, "max_batches", owner=_OWNER, minimum=1)
    matched = _matched_linears(net, patterns)
    if not matched:
        raise ValueError(f"{_OWNER}: no nn.Linear of the net matches {list(patterns)}")

    accumulators = [_Accumulator(path, linear, wanted) for path, linear in matched]
    modes = _capture_training_modes(net)
    handles = [linear.register_forward_pre_hook(acc) for (_, linear), acc in zip(matched, accumulators, strict=True)]
    seen = 0
    try:
        net.eval()
        with torch.no_grad():
            for index, batch in enumerate(_batches(data)):
                if max_batches is not None and index >= max_batches:
                    break
                for acc in accumulators:
                    acc.batch = index
                if isinstance(model, NNModel):
                    args, kwargs, _ = model._split_inference_batch(batch)
                    args = tuple(_to_device(value, model.device) for value in args)
                    kwargs = {name: _to_device(value, model.device) for name, value in kwargs.items()}
                else:
                    args, kwargs = _module_call(net, batch)
                net(*args, **kwargs)
                seen += 1
    finally:
        for handle in handles:
            handle.remove()
        _restore_training_modes(modes)
    if seen == 0:
        raise ValueError(f"{_OWNER}: data held no batch")
    idle = [acc.path for acc in accumulators if acc.n_rows == 0]
    if idle:
        raise ValueError(
            f"{_OWNER}: {idle} never ran in the forward, so they have no statistics; leave them out of targets"
        )
    return {acc.path: acc.result() for acc in accumulators}
