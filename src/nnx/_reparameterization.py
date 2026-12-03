"""Weight reparameterizations (``parametrize`` parametrizations, legacy forward-pre-hooks) on a module. Internal.

An unbaked ``torch.nn.utils.prune`` mask and the legacy ``weight_norm`` /
``spectral_norm`` recompute a tensor (``weight`` from ``weight_orig`` and
``weight_mask``, or from ``weight_g`` / ``weight_v`` / ``weight_orig``) in a
forward pre-hook, so code that reads the tensor without calling the module, or
rebuilds the module, sees a stale value and drops the hook. Surgery, DoRA,
``magnitude_prune`` and the training preflight recognize them here, by hook
type, never by parameter names. A ``torch.nn.utils.parametrize``
parametrization also replaces ``weight`` with a computed tensor;
:func:`weight_reparameterization` detects it alongside the legacy hooks, for
``magnitude_prune``.
The refusals that read these helpers keep the error types their issues
chose, one per API: GGUF export (``nnx.interop.gguf``) raises
``TypeError`` (#525), wrapping a DoRA base ``TypeError`` (#523), the
surgery primitives ``ValueError`` (#524), ``magnitude_prune``
``ValueError`` (#554), and the training preflight (a recipe whose
checkpoints could not rebuild the net) ``ValueError``. A new caller
follows the API family it belongs to.
"""

from __future__ import annotations

from torch import nn
from torch.nn.utils.prune import BasePruningMethod
from torch.nn.utils.spectral_norm import SpectralNorm
from torch.nn.utils.weight_norm import WeightNorm

# The name listed for a hook that does not record its tensor's name (torch's
# own hooks always do).
UNNAMED = "?"


def legacy_reparameterizations(module: nn.Module) -> tuple[list[str], list[str]]:
    """The sorted names of the tensors that ``module``'s own unbaked prune
    masks and legacy ``weight_norm`` / ``spectral_norm`` hooks recompute, as
    ``(masked, normed)``; :data:`UNNAMED` for a hook without a name."""
    masked: list[str] = []
    normed: list[str] = []
    for hook in module._forward_pre_hooks.values():
        if isinstance(hook, BasePruningMethod):
            masked.append(getattr(hook, "_tensor_name", UNNAMED))
        elif isinstance(hook, (WeightNorm, SpectralNorm)):
            normed.append(getattr(hook, "name", UNNAMED))
    return sorted(masked), sorted(normed)


def qualified_name(path: str, name: str) -> str:
    """``name`` under the module at ``path`` (``"blocks.0.w1"`` + ``"weight"``);
    ``name`` itself for the root (``path == ""``)."""
    return f"{path}.{name}" if path else name


def legacy_reparameterized_paths(net: nn.Module) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """``(masked, normed)``: a ``(module path, tensor name)`` pair for every
    tensor an unbaked prune mask or a legacy ``weight_norm`` /
    ``spectral_norm`` hook anywhere in ``net`` recomputes, in
    ``named_modules()`` order (sorted within a module), :data:`UNNAMED`
    for a hook without a name. Callers qualify the names
    (:func:`qualified_name`) and decide what an unnamed hook means."""
    masked: list[tuple[str, str]] = []
    normed: list[tuple[str, str]] = []
    for path, module in net.named_modules():
        masks, norms = legacy_reparameterizations(module)
        masked.extend((path, name) for name in masks)
        normed.extend((path, name) for name in norms)
    return masked, normed


def weight_reparameterization(module: nn.Module) -> str | None:
    """What recomputes ``module``'s ``weight`` from other tensors, so that
    ``weight`` is not a registered parameter: a ``torch.nn.utils.parametrize``
    parametrization (named by its modules' types) or a legacy ``weight_norm`` /
    ``spectral_norm`` hook. ``None`` when nothing does; an unbaked prune mask
    is not counted, since pruning composes with it."""
    from torch.nn.utils import parametrize

    if parametrize.is_parametrized(module, "weight"):
        kinds = [type(p).__name__ for p in module.parametrizations["weight"]]  # type: ignore[union-attr,index]
        return f"parametrized by {', '.join(kinds)}"
    for hook in module._forward_pre_hooks.values():
        if isinstance(hook, (WeightNorm, SpectralNorm)) and getattr(hook, "name", None) == "weight":
            return f"legacy {'weight_norm' if isinstance(hook, WeightNorm) else 'spectral_norm'}"
    return None
