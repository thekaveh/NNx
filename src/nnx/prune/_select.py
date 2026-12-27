"""Layer selection shared by the pruning functions."""

from __future__ import annotations

import fnmatch
from typing import Optional

from torch import nn
from torch.nn.parameter import is_lazy

from .._module_paths import joined_paths
from .._module_paths import registrations as _registrations


def _patterns(layer_patterns: tuple[str, ...], layer_pattern: Optional[str], helper: str) -> tuple[str, ...]:
    """The fnmatch globs a pruning call selects with: the positional
    ``layer_patterns`` and the ``layer_pattern`` keyword together, or
    ``("*",)`` (every Linear) when neither is given."""
    patterns = (*layer_patterns, *(() if layer_pattern is None else (layer_pattern,)))
    for pattern in patterns:
        if not isinstance(pattern, str):
            raise TypeError(f"{helper}: a layer pattern must be a string, got {pattern!r}")
    return patterns or ("*",)


def _matched_linears(net: nn.Module, patterns: tuple[str, ...]) -> list[tuple[str, nn.Linear]]:
    """Every ``nn.Linear`` of ``net`` (``net`` itself included, under the name
    ``""``) one of whose registration paths matches one of ``patterns``, once
    each, under its first matching path, in registration order. Unlike
    ``named_modules()``, which reports a module shared by two paths under the
    first only, a pattern for either path selects it."""
    found: dict[int, tuple[str, nn.Linear]] = {}
    paths = [("", net), *((path, child) for path, _, _, child in _registrations(net))]
    for path, module in paths:
        if isinstance(module, nn.Linear) and id(module) not in found:
            if any(fnmatch.fnmatchcase(path, pattern) for pattern in patterns):
                found[id(module)] = (path, module)
    return list(found.values())


def _refuse_unmaskable(targets: list[tuple[str, nn.Linear]], owner: str, *, allow_lazy: bool = False) -> None:
    """Raise ``ValueError`` when a target's weight holds no plain values to
    zero: an uninitialized ``nn.LazyLinear`` or a torchao tensor. Call before
    the first layer is pruned. ``allow_lazy`` is for a caller that runs the
    net, and so initializes the layer, before it reads the weight."""
    from ..peft.dora import _is_torchao_tensor  # keeps nnx.peft out of the module's import

    lazy = [path or "<root>" for path, linear in targets if is_lazy(linear.weight)]
    quantized = [path or "<root>" for path, linear in targets if _is_torchao_tensor(linear.weight)]
    problems = []
    if lazy and not allow_lazy:
        kind = "is an uninitialized lazy layer" if len(lazy) == 1 else "are uninitialized lazy layers"
        problems.append(f"{joined_paths(lazy)} {kind}: run one forward pass through the net first")
    if quantized:
        have = "has a quantized weight" if len(quantized) == 1 else "have a quantized weight"
        problems.append(
            f"{joined_paths(quantized)} {have} (torchao), which cannot be masked: prune before you quantize, or "
            "exclude the layer with the layer patterns"
        )
    if problems:
        raise ValueError(f"{owner}: {'; '.join(problems)}. Nothing was modified.")
