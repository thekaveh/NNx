"""Calibrated weight-only quantization: :func:`quantize` (GPTQ and round-to-nearest).

Both methods store each weight of a Linear as an integer code in
``[0, 2**bits - 1]``, with one scale and one zero point per group of
``group_size`` consecutive inputs of an output row (an asymmetric min-max
grid): ``weight ≈ (code - zero) * scale``. The quantized Linear becomes a
:class:`~nnx.quantize.QuantizedLinear`.

``method="rtn"`` rounds every weight to its nearest code. ``method="gptq"``
(Frantar, Ashkboos, Hoefler and Alistarh, 2022) quantizes the input columns
one at a time and, after rounding a column, spreads its rounding error over
the columns not yet quantized, weighted by the inverse of the Hessian
``H = 2 XᵀX / n`` of the layer's calibration inputs ``X``. It keeps the
layer's *output* ``X Wᵀ`` close to the float one, where round-to-nearest only
keeps each weight close.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from copy import copy, deepcopy
from typing import Any, Optional, TypeVar, Union, cast

import torch
from torch import nn

from .._module_paths import registrations as _registrations
from .._reparameterization import legacy_reparameterizations, weight_reparameterization
from .._validation import require_count, require_finite_real, shown
from ..capture import capture
from ..nn.nn_model import NNModel
from ..prune._select import _matched_linears
from ..surgery._utils import set_module
from ..transforms import TransformRecipe, quant_linear
from ._checks import replacement_problem, weight_reader
from .qlinear import _BITS, QuantizedLinear, _check_layout

__all__ = ["METHODS", "quantize"]

METHODS = ("gptq", "rtn")
"""The methods :func:`quantize` accepts."""

_OWNER = "nnx.quantize.quantize"
# GPTQ's lazy-batch width: errors are pushed to later columns 128 at a time.
# A group's scale and zero point are read from the weight as it stands at the
# start of the block holding the group's first column (as in the reference).
_BLOCKSIZE = 128

_Quantized = tuple[torch.Tensor, torch.Tensor, torch.Tensor]  # codes, scales, zeros
_M = TypeVar("_M", bound=Union["NNModel", nn.Module])


def _group_params(w: torch.Tensor, maxq: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Scale and zero point of each row of ``w`` (an asymmetric min-max grid
    that always holds 0)."""
    lo, hi = w.amin(1).clamp(max=0), w.amax(1).clamp(min=0)
    scale = ((hi - lo) / maxq).clamp(min=1e-8)
    return scale, torch.round(-lo / scale)


def _codes(w: torch.Tensor, scale: torch.Tensor, zero: torch.Tensor, maxq: int) -> torch.Tensor:
    return torch.clamp(torch.round(w / scale) + zero, 0, maxq)


def _dequantized(codes: torch.Tensor, scales: torch.Tensor, zeros: torch.Tensor, group_size: int) -> torch.Tensor:
    """``(code - zero) * scale`` with each group's scale and zero point."""
    return (codes - zeros.repeat_interleave(group_size, 1)) * scales.repeat_interleave(group_size, 1)


@torch.no_grad()
def _rtn(weight: torch.Tensor, *, bits: int, group_size: int) -> _Quantized:
    maxq = 2**bits - 1
    w = weight.detach().float()
    scales, zeros, codes = [], [], torch.empty_like(w)
    for start in range(0, w.shape[1], group_size):
        scale, zero = _group_params(w[:, start : start + group_size], maxq)
        codes[:, start : start + group_size] = _codes(
            w[:, start : start + group_size], scale.unsqueeze(1), zero.unsqueeze(1), maxq
        )
        scales.append(scale)
        zeros.append(zero)
    return codes, torch.stack(scales, 1), torch.stack(zeros, 1)


@torch.no_grad()
def _gptq(weight: torch.Tensor, hessian: torch.Tensor, *, bits: int, group_size: int, percdamp: float) -> _Quantized:
    """GPTQ codes, scales and zero points of ``weight`` ``(out, in)`` for
    ``hessian`` ``(in, in)`` (``2 XᵀX / n``).

    Raises:
        torch.linalg.LinAlgError: the damped Hessian is not positive definite.
    """
    w = weight.detach().clone().float()
    n = w.shape[1]
    maxq = 2**bits - 1
    h = hessian.clone().float()
    dead = torch.diag(h) == 0  # an input that is always zero: its weights do not matter
    h[dead, dead] = 1
    w[:, dead] = 0
    h += percdamp * torch.diag(h).mean() * torch.eye(n, device=h.device)
    h_inv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(h)), upper=True)
    codes = torch.zeros_like(w)
    scales, zeros = [], []
    scale = zero = torch.empty(0)
    for i1 in range(0, n, _BLOCKSIZE):
        i2 = min(i1 + _BLOCKSIZE, n)
        w1, h_inv1 = w[:, i1:i2].clone(), h_inv[i1:i2, i1:i2]
        err1 = torch.zeros_like(w1)
        for i in range(i2 - i1):
            col = i1 + i
            if col % group_size == 0:
                scale, zero = _group_params(w[:, col : col + group_size], maxq)
                scales.append(scale)
                zeros.append(zero)
            code = _codes(w1[:, i], scale, zero, maxq)
            codes[:, col] = code
            err = (w1[:, i] - (code - zero) * scale) / h_inv1[i, i]
            w1[:, i:] -= err.unsqueeze(1) @ h_inv1[i, i:].unsqueeze(0)
            err1[:, i] = err
        w[:, i2:] -= err1 @ h_inv[i1:i2, i2:]
    return codes, torch.stack(scales, 1), torch.stack(zeros, 1)


def _refusal(matched: list[tuple[str, nn.Linear]], net: nn.Module, group_size: int) -> Optional[str]:
    """Why a matched Linear cannot be quantized, or ``None``."""
    registered: dict[int, list[str]] = {}
    for path, _, _, child in _registrations(net):
        registered.setdefault(id(child), []).append(path)
    shared: dict[int, list[str]] = {}
    for name, parameter in net.named_parameters(remove_duplicate=False):
        shared.setdefault(id(parameter), []).append(name)
    for path, linear in matched:
        shown_path = path or "<root>"
        if len(registered.get(id(linear), [])) > 1:
            return f"{shown_path} is registered under {registered[id(linear)]}; quantize a net that registers it once"
        kind = weight_reparameterization(linear)
        if kind is None and "weight" in legacy_reparameterizations(linear)[0]:
            kind = "an unbaked prune mask"
        if kind is not None:
            return f"{shown_path} ({kind}) has a computed weight; bake or remove it first"
        if type(linear.weight.data) is not torch.Tensor:
            return (
                f"{shown_path} holds a {type(linear.weight.data).__name__} weight (already quantized); "
                "quantize the float model"
            )
        holders = [name for name in shared.get(id(linear.weight), []) if name != f"{path}.weight".lstrip(".")]
        if holders:
            return f"{shown_path} shares its weight with {holders[0]} (tied weights); quantizing it would untie them"
        if linear.in_features % group_size:
            return f"{shown_path} has in_features={linear.in_features}, which group_size={group_size} does not divide"
    return None


def _bare_refusal(matched: list[tuple[str, nn.Linear]], net: nn.Module, bits: int, group_size: int) -> Optional[str]:
    """Why a matched Linear of a bare ``nn.Module`` cannot be quantized, or
    ``None``. For an ``NNModel`` the ``quant_linear`` recipe checks this."""
    slots = {path: (parent, attr) for path, parent, attr, _ in _registrations(net)}
    for path, linear in matched:
        shown_path = path or "<root>"
        reader = weight_reader(*slots[path]) if path else None
        if reader is not None:
            return f"{shown_path} is read by its parent {reader}, which never calls it or can skip the call"
        problem = replacement_problem(shown_path, linear, "quantize")
        if problem is not None:
            return problem
        try:
            _check_layout(linear.in_features, bits, group_size)
        except ValueError as refused:
            return f"{shown_path}: {refused}"
        if linear.weight.is_complex():
            return f"{shown_path} has a complex weight, which cannot be quantized"
        if linear.weight.device.type != "meta" and not bool(linear.weight.detach().isfinite().all()):
            return f"{shown_path} has non-finite weights, which cannot be quantized"
    return None


def quantize(
    model: _M,
    targets: Union[str, Sequence[str]],
    *,
    method: str = "gptq",
    data: Any = None,
    bits: int = 4,
    group_size: int = 128,
    percdamp: float = 0.01,
    sequential: bool = True,
    max_batches: Optional[int] = None,
) -> _M:
    """Return a copy of ``model`` whose matched Linears are :class:`~nnx.quantize.QuantizedLinear`.

    Args:
        model: an :class:`~nnx.NNModel` or an ``nn.Module``; not modified.
        targets: fnmatch globs against the dotted paths of the net, as
            :func:`nnx.capture.capture` and :func:`nnx.prune.magnitude_prune`
            take them; one string is one glob.
        method: ``"gptq"`` (needs ``data``) or ``"rtn"`` (round-to-nearest,
            reads no data).
        data: calibration batches for ``"gptq"``: a tensor, a list of batches
            or a ``DataLoader``, read as :func:`nnx.capture.capture` reads
            them. Not a one-shot iterator, since ``sequential`` reads it once
            per Linear.
        bits: code width: 2, 3, 4 or 8, the widths
            :class:`~nnx.quantize.QuantizedLinear` stores.
        group_size: inputs per scale and zero point; it must divide the
            ``in_features`` of every target.
        percdamp: GPTQ adds ``percdamp`` times the mean of the Hessian's
            diagonal to that diagonal before inverting it, in ``(0, 1]``.
        sequential: when ``True`` (default), GPTQ quantizes one Linear at a
            time in registration order, each calibrated on what the already
            quantized Linears before it feed it (one pass over ``data`` per
            Linear). When ``False``, one pass calibrates every target on the
            float net.
        max_batches: read at most this many batches per pass.

    Returns:
        For an ``NNModel``, a new instance of ``type(model)`` (a shallow
        copy, as :func:`~nnx.quantize_int8` returns) whose ``net`` is a
        quantized deep copy; the swap is recorded as a ``quant_linear``
        transform operation, so ``save_pretrained`` / ``from_pretrained``
        and checkpoints rebuild it. For an ``nn.Module``, its quantized deep
        copy.

    Raises:
        TypeError: ``model`` is neither; ``targets`` is not a glob string or
            a sequence of them; ``sequential`` is not a bool; ``data`` is a
            one-shot iterator; anything :func:`nnx.capture.capture` raises
            as ``TypeError``.
        ValueError: an unknown ``method``; ``"gptq"`` without ``data``;
            ``"rtn"`` with ``data`` or ``max_batches``; ``bits``,
            ``group_size``, ``percdamp`` or ``max_batches`` out of range; no
            Linear matches; a target with a computed weight (a
            parametrization, a legacy ``weight_norm`` / ``spectral_norm`` or an
            unbaked prune mask), an already quantized weight, a weight shared
            with another module (tied embeddings) or ``in_features`` that
            ``group_size`` does not divide; for an ``nn.Module``, a target
            the quantized layer could not stand in for (below); a damped Hessian that is not
            positive definite; anything :func:`nnx.capture.capture` raises as
            ``ValueError``.
        nnx.transforms.RecipeError: for an ``NNModel``, everything the
            ``quant_linear`` operation refuses (a hooked target, a model that
            already records a train-end transform, ...).

        An ``nn.Module`` has no recipe, so ``quantize`` refuses these targets
        itself: a :class:`~nnx.prune.MaskedLinear`; a subclass with its own
        ``forward`` (one that keeps ``nn.Linear.forward`` is quantized); a
        parametrized bias; any hook of its own, one that only observes
        included; a layer whose parent reads its weight
        (``MultiheadAttention.out_proj``, ``linear1`` / ``linear2`` of a
        ``TransformerEncoderLayer`` that can take the eval fast path, a
        :class:`~nnx.peft.DoRALinear` base); ``in_features`` that do not fill
        whole bytes of codes; non-finite or complex weights.

        Every check except the Hessian's runs before any quantization; with
        ``sequential=True``, an error capturing a later Linear's inputs can come
        after earlier Linears of the copy were quantized. ``model`` itself is
        never modified.
    """
    if method not in METHODS:
        raise ValueError(f"{_OWNER}: method must be one of {list(METHODS)}, got {method!r}")
    bits = require_count(bits, "bits", owner=_OWNER, minimum=2, maximum=8)
    if bits not in _BITS:
        raise ValueError(f"{_OWNER}: bits must be one of {list(_BITS)}, got {bits}")
    group_size = require_count(group_size, "group_size", owner=_OWNER, minimum=1)
    percdamp = require_finite_real(
        percdamp,
        "percdamp",
        owner=_OWNER,
        minimum=0,
        maximum=1,
        exclusive_min=True,
        domain_message=f"{_OWNER} percdamp must be in (0, 1], got {shown(percdamp, real=True)}",
    )
    if sequential is not True and sequential is not False:
        raise TypeError(f"{_OWNER} sequential must be a bool, got {sequential!r}")
    if method == "gptq" and data is None:
        raise ValueError(f"{_OWNER}(method='gptq') needs calibration data")
    if method == "rtn" and (data is not None or max_batches is not None):
        raise ValueError(f"{_OWNER}(method='rtn') reads no calibration data; drop data and max_batches")
    if isinstance(data, Iterator):  # a generator: a second pass would find it empty
        raise TypeError(
            f"{_OWNER}: data is a one-shot iterator ({type(data).__name__}); pass a tensor, a list of batches "
            "or a DataLoader"
        )
    if isinstance(model, NNModel):
        _ = model.params  # a materialized lazy module's descriptor, shared by both (as quantize_int8 reads it)
        out: Any = copy(model)
        out.net = deepcopy(model.net)
        net = out.net
    elif isinstance(model, nn.Module):
        out = net = deepcopy(model)
    else:
        raise TypeError(f"{_OWNER} takes an NNModel or an nn.Module, got {type(model).__name__}")
    patterns = (targets,) if isinstance(targets, str) else tuple(targets)
    if not patterns or not all(isinstance(pattern, str) for pattern in patterns):
        raise TypeError(f"{_OWNER}: targets must be a glob string or a non-empty sequence of them, got {targets!r}")
    matched = _matched_linears(net, patterns)
    if not matched:
        raise ValueError(f"{_OWNER}: no nn.Linear of the net matches {list(patterns)}")
    refused = _refusal(matched, net, group_size)
    if refused is None and not isinstance(out, NNModel):
        refused = _bare_refusal(matched, net, bits, group_size)
    if refused is not None:
        raise ValueError(f"{_OWNER}: {refused}. Nothing was quantized.")
    recipe = None
    if isinstance(out, NNModel):
        recipe = TransformRecipe((quant_linear(*(path for path, _ in matched), bits=bits, group_size=group_size),))
        recipe.validate(out)

    def passes() -> Iterator[list[tuple[str, nn.Linear]]]:
        if sequential and method == "gptq":
            yield from ([target] for target in matched)
        else:
            yield matched

    quantized: dict[str, _Quantized] = {}
    for group in passes():
        stats = (
            capture(out, data, targets=[path for path, _ in group], stats=("hessian",), max_batches=max_batches)
            if method == "gptq"
            else {}
        )
        for path, linear in group:
            if method == "rtn":
                quantized[path] = _rtn(linear.weight, bits=bits, group_size=group_size)
                continue
            hessian = stats[path].hessian
            assert hessian is not None
            try:
                quantized[path] = _gptq(linear.weight, hessian, bits=bits, group_size=group_size, percdamp=percdamp)
            except torch.linalg.LinAlgError as error:
                raise ValueError(
                    f"{_OWNER}: the damped Hessian of {path or '<root>'} is not positive definite; raise percdamp "
                    f"(got {percdamp})"
                ) from error
            with torch.no_grad():  # later Linears are calibrated on this one's quantized output
                linear.weight.copy_(_dequantized(*quantized[path], group_size).to(linear.weight.dtype))
    if recipe is not None:
        recipe.materialize(out)  # records the quant_linear operation (round-to-nearest layers, replaced below)
    for path, linear in matched:
        codes, scales, zeros = quantized[path]
        replacement = QuantizedLinear.from_codes(
            codes, scales, zeros, bits=bits, group_size=group_size, bias=linear.bias
        ).train(linear.training)
        if path:
            set_module(net, path, replacement)
        else:
            out = replacement
    return cast(_M, out)
