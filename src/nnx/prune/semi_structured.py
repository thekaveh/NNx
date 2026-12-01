"""2:4 semi-structured sparsity via :mod:`torchao.sparsity`.

The 2:4 pattern keeps exactly 2 of every 4 consecutive weight entries
and zeros the other 2. NVIDIA's Sparse Tensor Cores (Ampere+) compute
the dense × 2:4-sparse matmul at roughly 2× the FLOP rate of the
dense × dense path — real wall-clock speedup, unlike unstructured
pruning whose zeros don't accelerate dense GEMM.

The implementation delegates to :func:`torchao.sparsity.sparsify_`,
passing :func:`torchao.sparsity.semi_sparse_weight` as the
per-layer transform plus an fnmatch-glob filter for layer selection.
After the swap, each matched :class:`nn.Linear`'s ``weight`` is a
:class:`torch.sparse.SparseSemiStructuredTensor` subclass that the
PyTorch sparse Tensor-Core kernel dispatches to under the hood.

**Hardware requirement.** The underlying kernel only supports CUDA
tensors on Ampere (sm_80) or newer architectures. CPU / pre-Ampere
calls raise :class:`RuntimeError` at the sparse-tensor construction
site (inside torchao / torch.sparse). Users running on unsupported
hardware should either skip pruning altogether or use
:func:`nnx.prune.magnitude_prune` for the pure-compression path.
"""

from __future__ import annotations

from typing import Optional

from torch import nn

from ._select import _matched_linears, _patterns


def semi_structured_24(net: nn.Module, *layer_patterns: str, layer_pattern: Optional[str] = None) -> int:
    """Swap each matched :class:`nn.Linear`'s weight with a 2:4
    semi-structured sparse tensor via :func:`torchao.sparsity.sparsify_`.

    Args:
        net: root module to walk. The function mutates ``net`` in place.
        *layer_patterns: fnmatch globs against dotted submodule paths, as
            :func:`nnx.peft.apply_lora_to` takes them. Every registration
            path counts, so a Linear shared by two paths is selected
            through either and swapped once.
        layer_pattern: one more glob, kept for existing callers; it joins
            ``layer_patterns``. With neither, every :class:`nn.Linear`
            matches (``"*"``).

    Returns:
        The number of :class:`nn.Linear` submodules that were swapped.
        ``0`` if no pattern matched (in which case the
        underlying ``torchao.sparsity.sparsify_`` is NOT invoked — this
        avoids an unnecessary torchao dispatch and the CUDA-only kernel
        error on CPU runners with no Linear targets to swap).

    Raises:
        ImportError: if ``torchao`` isn't installed. The import happens
            inside the function body so :mod:`nnx.prune` doesn't pull
            torchao at package-import time; users on the magnitude-only
            path pay no dep cost.
        RuntimeError: surfaced from the underlying
            ``torch.sparse.SparseSemiStructuredTensor`` constructor on
            unsupported hardware (CPU / pre-Ampere GPU) or on weights
            whose inner dimension isn't a multiple of 4. The error
            originates in torch / torchao; we don't intercept it.

    **Pattern semantics:** same fnmatch convention as
    :func:`nnx.peft.apply_lora_to` and
    :func:`nnx.prune.magnitude_prune` — dotted submodule names against
    shell wildcards. Only :class:`nn.Linear` submodules are eligible
    (Conv2d / BatchNorm / Embedding / etc. are skipped even under a
    wildcard pattern).

    **Note on weights:** ``torchao.sparsity.sparsify_`` does NOT enforce
    the 2:4 mask before the swap, and the conversion encodes each group
    of 4 by the *positions* of its nonzeros, not by magnitude: extra
    nonzeros are dropped by position. Prune the weight to a valid 2:4
    pattern first (a custom 2:4 mask; :func:`magnitude_prune` alone gives
    no per-group structure).

    **Inference only:** torchao replaces each matched weight with a
    ``requires_grad=False`` parameter, so the matched Linears stop
    training after this call.
    """
    # Defer the torchao import so consumers of `nnx.prune.magnitude_prune`
    # don't pay the torchao dep cost just by importing the package.
    try:
        import torchao.sparsity as ao_sparsity
    except ImportError as error:
        raise ImportError(
            "semi_structured_24 requires torchao. Install with `pip install thekaveh-nnx[quantize]` "
            "(or `pip install 'torchao>=0.17'` directly)."
        ) from error

    # Two-phase: select the matched Linears FIRST, on every registration path,
    # so we can return the count and short-circuit when there's nothing to do.
    targets = _matched_linears(net, _patterns(layer_patterns, layer_pattern, "semi_structured_24"))

    if not targets:
        # No-op fast path: avoid invoking torchao at all when the
        # pattern matched nothing. Keeps the CPU-only error path off
        # the call graph for users who want to dry-run their pattern.
        return 0

    pending = {id(module) for _, module in targets}

    def _filter(mod: nn.Module, fqn: str) -> bool:
        # torchao asks per submodule path. Accept each matched Linear once,
        # by identity, so a Linear shared by two paths is swapped once,
        # whichever path torchao reaches it by.
        if isinstance(mod, nn.Linear) and id(mod) in pending:
            pending.discard(id(mod))
            return True
        return False

    ao_sparsity.sparsify_(net, ao_sparsity.semi_sparse_weight(), _filter)
    return len(targets)
