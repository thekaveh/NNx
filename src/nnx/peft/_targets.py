"""Target selection for the ``apply_*_to`` PEFT helpers (FIX-014).

``nn.Module.named_modules()`` deduplicates repeated module objects, so a
``Linear`` registered under two names was visible at its first path only:
a wildcard wrapped one registration and left the other pointing at the raw
layer (the aliases silently stopped being one layer), and selecting the
second name matched nothing. Selection here walks *every* registration
path and groups them by registration slot — the ``(parent module,
attribute)`` pair a wrapper replaces:

* a ``Linear`` inside a shared *container* has a single slot, reached by
  several paths; it is selected when any of its paths matches, wrapped
  once, and every path observes the same wrapper;
* a ``Linear`` registered in more than one slot is an alias. If any of its
  slots is selected, the helper raises ``ValueError`` naming every path —
  before a single wrapper is built, because building one already freezes
  the base's parameters. Nothing is modified.

Only several registrations of *one* ``Linear`` are covered; tied tensors
shared between distinct modules (e.g. tied embeddings) are not aliases.

Internal; not part of the public API.
"""

from __future__ import annotations

import fnmatch
from collections.abc import Callable

from torch import nn
from torch.nn.parameter import is_lazy

from .._module_paths import MAX_LISTED_PATHS, WEIGHT_READING_PARENTS, listed_paths, registrations
from ..seeding import _global_rng_state, _restore_rng_state

# The old private names, kept for importers and pickles (moved to nnx._module_paths).
_MAX_LISTED_PATHS = MAX_LISTED_PATHS
_registrations = registrations
_listed = listed_paths

_Slot = tuple[int, str]

_LAZY_REMEDY = "run one forward pass through the net first"


def refuse_lazy_base(base: nn.Linear, owner: str) -> None:
    """Raise ``ValueError`` for an uninitialized ``nn.LazyLinear``: it has no
    shape yet to size ``lora_A`` by."""
    if any(is_lazy(parameter) for parameter in base.parameters()):
        raise ValueError(
            f"{owner} cannot wrap a {type(base).__name__} that is uninitialized: {_LAZY_REMEDY}. Nothing was modified."
        )


def select_linear_slots(
    module: nn.Module,
    name_patterns: tuple[str, ...],
    *,
    skip_inside: type[nn.Module] | tuple[type[nn.Module], ...],
    refuse_inside: tuple[type[nn.Module], ...] = (),
    refuse_lazy: bool = False,
    helper: str,
) -> list[tuple[nn.Module, str]]:
    """Return the ``(parent, attr)`` slots of the ``nn.Linear`` layers to wrap.

    A slot is selected when any of its dotted paths matches any fnmatch
    glob in ``name_patterns`` and no wrapper of a ``skip_inside`` type sits
    on its ``.base`` chain (so re-applying never wraps an existing ``.base``).
    The root module itself is never a slot. Raises ``ValueError`` — before
    any mutation — when ``name_patterns`` is empty, a selected layer is
    registered in more than one slot, its parent reads its weight directly
    (``WEIGHT_READING_PARENTS``), it is the ``.base`` of a
    ``refuse_inside`` wrapper, or with ``refuse_lazy`` it is an
    uninitialized ``nn.LazyLinear``.
    """
    if not name_patterns:
        raise ValueError(f"{helper} requires at least one name pattern")

    # slot -> (parent, every path reaching it); layer -> its slots.
    slots: dict[_Slot, tuple[nn.Module, list[str]]] = {}
    layer_slots: dict[int, list[_Slot]] = {}
    for path, parent, attr, child in registrations(module):
        if not isinstance(child, nn.Linear):
            continue
        slot = (id(parent), attr)
        if slot not in slots:
            slots[slot] = (parent, [])
            layer_slots.setdefault(id(child), []).append(slot)
        slots[slot][1].append(path)

    matched = [
        slot
        for slot, (parent, paths) in slots.items()
        if any(fnmatch.fnmatchcase(path, pattern) for path in paths for pattern in name_patterns)
    ]

    def inside_skip(path: str) -> bool:
        """Whether a ``skip_inside`` wrapper sits anywhere in the chain of
        ``.base`` wrappers above this Linear (a LoRA over an IA3 over the
        Linear is already adapted, not only its immediate parent)."""
        while path == "base" or path.endswith(".base"):
            path = path[: -len("base")].rstrip(".")
            owner = module.get_submodule(path) if path else module
            if isinstance(owner, skip_inside):
                return True
        return False

    # Already-adapted layers are skipped first: a re-application wraps
    # nothing, so it cannot trip the refusal below.
    matched = [
        slot
        for slot in matched
        if not isinstance(slots[slot][0], skip_inside) and not any(inside_skip(path) for path in slots[slot][1])
    ]
    # A wrapper in ``refuse_inside`` reads its .base as an nn.Linear
    # (weight / bias) in forward: wrapping that base would break it.
    # torch's MultiheadAttention (out_proj) and Transformer layers' eval fast
    # path (linear1 / linear2) read a child Linear's weight directly as well.
    read_directly = [
        f"{path} (read by its parent {type(slots[slot][0]).__name__})"
        for slot in matched
        if isinstance(slots[slot][0], WEIGHT_READING_PARENTS)
        for path in slots[slot][1]
    ]
    if read_directly:
        raise ValueError(
            f"{helper}: {', '.join(read_directly)}: a parent that reads its Linear's weight directly would break "
            "if it were wrapped; select other projections. Nothing was modified."
        )
    refused = tuple(refuse_inside)
    foreign = [path for slot in matched if isinstance(slots[slot][0], refused) for path in slots[slot][1]]
    if foreign:
        wrapper = type(slots[next(s for s in matched if isinstance(slots[s][0], refused))][0]).__name__
        raise ValueError(
            f"{helper}: {listed_paths(foreign)} are the base of a {wrapper}, which reads its base's weight "
            "directly; wrapping it would break that layer. Nothing was modified."
        )
    aliased: dict[int, list[str]] = {}
    for slot in matched:
        parent, _ = slots[slot]
        layer_id = id(getattr(parent, slot[1]))
        if len(layer_slots[layer_id]) > 1:
            aliased[layer_id] = [path for other in layer_slots[layer_id] for path in slots[other][1]]
    if aliased:
        groups = "; ".join(listed_paths(paths) for paths in aliased.values())
        raise ValueError(
            f"{helper}: cannot wrap an nn.Linear registered under more than one name {groups}: wrapping "
            "one registration would split the shared layer into independent layers. Nothing was "
            "modified. Register the layer once (reuse the owning module from both call sites) or "
            "select only unaliased layers. Tied tensors between distinct modules are not covered "
            "by this check."
        )
    if refuse_lazy:
        lazy = [
            slots[slot][1][0]
            for slot in matched
            if any(is_lazy(parameter) for parameter in getattr(slots[slot][0], slot[1]).parameters())
        ]
        if lazy:
            raise ValueError(
                f"{helper}: {listed_paths(lazy)} {'is' if len(lazy) == 1 else 'are'} uninitialized (nn.LazyLinear): "
                f"{_LAZY_REMEDY}. Nothing was modified."
            )
    return [(slots[slot][0], slot[1]) for slot in matched]


def wrap_selected_linears(
    module: nn.Module,
    name_patterns: tuple[str, ...],
    *,
    skip_inside: type[nn.Module] | tuple[type[nn.Module], ...],
    refuse_inside: tuple[type[nn.Module], ...] = (),
    refuse_lazy: bool = False,
    helper: str,
    wrap: Callable[[nn.Linear], nn.Module],
) -> int:
    """Select and validate every target first, then replace each slot's
    ``Linear`` with ``wrap(linear)``; return the number of new wrappers.

    Building a wrapper already freezes its base, so nothing is constructed
    until the whole matched set has passed :func:`select_linear_slots`.
    Every wrapper is built before any slot is replaced; a wrapper that
    fails to build (a base DoRA refuses, say) restores the bases'
    trainability and train/eval modes, leaves every slot as it was and
    restores the global random streams (Python, NumPy, torch CPU and the
    accelerators'), which the wrappers built before it drew their
    initializations from. A seeded retry or fallback then initializes as
    if the failed call had never run (as ``TransformRecipe.materialize``).
    """
    targets = select_linear_slots(
        module,
        name_patterns,
        skip_inside=skip_inside,
        refuse_inside=refuse_inside,
        refuse_lazy=refuse_lazy,
        helper=helper,
    )
    bases = [getattr(parent, attr) for parent, attr in targets]
    flags = [(p, p.requires_grad) for base in bases for p in base.parameters()]
    modes = [(m, m.training) for base in bases for m in base.modules()]
    streams = _global_rng_state()  # each LoRA-family wrapper draws its lora_A init
    try:
        wrappers = [wrap(base) for base in bases]
    except BaseException:
        try:
            for parameter, flag in flags:
                parameter.requires_grad_(flag)
            for submodule, training in modes:
                submodule.training = training
        finally:
            _restore_rng_state(streams, None)
        raise
    for (parent, attr), wrapper in zip(targets, wrappers, strict=True):
        setattr(parent, attr, wrapper)
    return len(targets)
