"""Every registration path of a module tree, and how a refusal lists them.

``nn.Module.named_modules()`` reports a module object once, so a layer
registered under two names is visible at its first path only.
:func:`registrations` walks every path; PEFT target selection
(``nnx.peft._targets``), QAT, magnitude pruning and the transform recipes
read it. Internal; imports torch only; not part of the public API.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence

from torch import nn

MAX_LISTED_PATHS = 10
"""How many paths a refusal names before it says how many more there are."""


# Parents that read a child Linear's weight directly (MultiheadAttention's
# out_proj; the Transformer layers' eval fast path over linear1 / linear2):
# a wrapped or factorized child breaks them.
WEIGHT_READING_PARENTS: tuple[type[nn.Module], ...] = (
    nn.MultiheadAttention,
    nn.TransformerEncoderLayer,
    nn.TransformerDecoderLayer,
)


def registrations(root: nn.Module) -> Iterator[tuple[str, nn.Module, str, nn.Module]]:
    """Yield ``(path, parent, attr, child)`` for every registration path.

    Unlike ``named_modules()`` repeated objects are not skipped; a module
    already on the current ancestor chain is reported but not descended
    into, so a cyclic registration cannot recurse forever. The number of
    paths equals the number of distinct routes to each module, which is
    linear for ordinary sharing (e.g. one block repeated in a list).
    """
    ancestors = {id(root)}

    def walk(module: nn.Module, prefix: str) -> Iterator[tuple[str, nn.Module, str, nn.Module]]:
        for attr, child in module._modules.items():
            if child is None:
                continue
            path = f"{prefix}.{attr}" if prefix else attr
            yield path, module, attr, child
            if id(child) not in ancestors:
                ancestors.add(id(child))
                yield from walk(child, path)
                ancestors.discard(id(child))

    yield from walk(root, "")


def joined_paths(paths: Sequence[str]) -> str:
    """The first :data:`MAX_LISTED_PATHS` paths, comma-separated, then
    ``", … and <n> more"`` when some are left out."""
    extra = len(paths) - MAX_LISTED_PATHS
    shown = ", ".join(paths[:MAX_LISTED_PATHS])
    return f"{shown}, … and {extra} more" if extra > 0 else shown


def listed_paths(paths: Sequence[str]) -> str:
    """:func:`joined_paths` in parentheses: ``"(a, b, … and 3 more)"``."""
    return f"({joined_paths(paths)})"
