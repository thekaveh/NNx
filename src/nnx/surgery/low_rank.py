"""Low-rank SVD factorization of ``nn.Linear``.

A Linear with weight ``W`` of shape ``(out, in)`` can be factored as
``W ≈ U_k @ S_k @ V_k.T`` where ``U_k`` keeps the top-k left singular
vectors, ``V_k`` the top-k right singular vectors, and ``S_k`` the
top-k singular values. The factored layer is returned as

    Sequential(
        nn.Linear(in, k, bias=False),   # weight = (S_k @ V_k.T)
        nn.Linear(k, out, bias=...),    # weight = U_k, bias preserved
    )

so parameter count drops from ``out * in + bias`` to
``k * (in + out) + bias``. When ``k >= min(out, in)`` the
factorization is exact (within FP rounding) — that's the
function-preservation contract the first test verifies. For
``k < min(out, in)`` the surged forward is an approximation; the
approximation error is bounded by the energy of the discarded singular
values.

Naive truncation; activation-SVD / Fisher-weighted variants are
unshipped follow-ups.
"""

from __future__ import annotations

from typing import cast

import torch
from torch import nn
from torch.nn.utils import skip_init

from .._validation import require_count
from ._utils import copy_param_roles, refuse_hooked, refuse_parametrized, stock_forward

_SUPPORTED_METHODS = ("svd",)


def low_rank_factorize(
    linear: nn.Linear,
    *,
    rank: int,
    method: str = "svd",
) -> nn.Sequential:
    """Factor a Linear into two smaller Linears via rank-``k`` SVD
    truncation.

    Args:
        linear: an :class:`nn.Linear` to factorize. Its weights are
            read but not mutated — the returned Sequential is a fresh
            pair of Linears.
        rank: the truncation rank ``k``. Must be in ``[1, min(out, in)]``.
            When ``k == min(out, in)`` the factorization is exact.
        method: ``"svd"`` (the only option in v1). Reserved for the
            future ``"activation_svd"`` / ``"fisher"`` variants.

    Returns:
        :class:`nn.Sequential` of two Linears whose composition
        approximates the input layer. The first Linear has
        ``bias=False`` (Sx@V.T has no native bias term); the second
        Linear carries the original bias verbatim.

    Raises:
        TypeError: if ``linear`` is not :class:`nn.Linear` (or a subclass
            with its own ``forward``).
        ValueError: if ``rank`` is out of range, ``method`` unknown, or
            ``linear`` carries a parametrization, a legacy ``weight_norm`` /
            ``spectral_norm`` hook or an unbaked prune mask; or if ``linear``
            has any other forward hook, forward pre-hook, backward hook or
            backward pre-hook, which would stay on the discarded Linear
            (remove it and, if it should still apply, re-register it on the
            returned factors). ``linear`` and its hooks are left unchanged.

    A quantized torchao weight that torch cannot read as values is refused with a
    ``ValueError`` that names it, chained to torchao's error.
    """
    if not stock_forward(linear, nn.Linear):  # a subclass's own forward would be dropped
        raise TypeError(f"low_rank_factorize requires an nn.Linear, got {type(linear).__name__}")
    refuse_parametrized(linear, "low_rank_factorize's Linear")
    # The hook would stay on the discarded Linear, not run on the factors.
    refuse_hooked(linear, f"low_rank_factorize's {linear!r}")
    if method not in _SUPPORTED_METHODS:
        raise ValueError(f"unsupported method {method!r}; supported: {_SUPPORTED_METHODS}")

    out_features = linear.out_features
    in_features = linear.in_features
    max_rank = min(out_features, in_features)
    rank = require_count(
        rank, "rank", owner="low_rank_factorize", minimum=0
    )  # the range message below names the bounds
    if not (1 <= rank <= max_rank):
        raise ValueError(f"rank must be in [1, min(out_features, in_features) = {max_rank}]; got {rank}")

    # Run SVD on the float64-promoted weight to keep the reconstruction
    # numerically clean for the "exact at max rank" test. The factored
    # Linears are downcast back to the original dtype before return.
    W = linear.weight.data
    orig_dtype = W.dtype
    # MPS has no float64: decompose a CPU copy there (copy_ moves the
    # factors back onto the layer's device).
    work = W.detach().to("cpu") if W.device.type == "mps" else W
    try:
        wide = torch.complex128 if work.is_complex() else torch.float64  # a complex weight keeps its imaginary part
        U, S, Vh = torch.linalg.svd(work.to(wide), full_matrices=False)
    except (NotImplementedError, AssertionError) as error:  # torchao's error for a weight torch cannot read
        raise ValueError(
            f"low_rank_factorize cannot read the weight of a {type(linear.weight).__name__} as values; "
            "factor the float model before you quantize"
        ) from error
    U_k = U[:, :rank]  # (out, k)
    S_k = S[:rank]  # (k,)
    Vh_k = Vh[:rank, :]  # (k, in)

    factors = _allocate_factors(linear, rank)
    down, up = cast(nn.Linear, factors[0]), cast(nn.Linear, factors[1])
    # First Linear: in → k. Its weight (k, in) is (S_k * Vh_k); no bias
    # since the original bias is added after the second matmul.
    down.weight.data.copy_((S_k.unsqueeze(1) * Vh_k).to(orig_dtype))
    # Second Linear: k → out. Weight is U_k. Bias is the original.
    up.weight.data.copy_(U_k.to(orig_dtype))
    if linear.bias is not None:
        assert up.bias is not None
        up.bias.data.copy_(linear.bias.data)
    return factors


def _allocate_factors(linear: nn.Linear, rank: int) -> nn.Sequential:
    """The rank-``rank`` factor layout of ``linear`` with uninitialized
    values: ``Sequential(Linear(in, k, bias=False), Linear(k, out))``. Shared
    by :func:`low_rank_factorize` and recipe replay (FEAT-016), which
    loads saved factors into it instead of rerunning SVD."""
    W = linear.weight
    # device= threads the original layer's placement — without it a
    # CUDA-resident model gets CPU layers spliced in and the next
    # forward crashes with a device mismatch (widen already does this).
    # skip_init: every param is fully overwritten, so meta-device
    # construction keeps the surgery off the global RNG stream.
    down = cast(nn.Linear, skip_init(nn.Linear, linear.in_features, rank, bias=False, dtype=W.dtype, device=W.device))
    up = cast(
        nn.Linear,
        skip_init(nn.Linear, rank, linear.out_features, bias=linear.bias is not None, dtype=W.dtype, device=W.device),
    )
    # Both factors represent the one source weight and inherit its
    # trainability; only `up.bias` carries (and inherits the role of)
    # the source bias; every new module takes the source's mode. Without
    # this, skip_init's defaults made a frozen layer trainable — FIX-016.
    copy_param_roles(linear, down)
    copy_param_roles(linear, up)
    factors = nn.Sequential(down, up)
    factors.train(linear.training)
    return factors
