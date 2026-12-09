"""Layer selection shared by the pruning functions."""

from __future__ import annotations

import fnmatch
from typing import Optional

from torch import nn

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
