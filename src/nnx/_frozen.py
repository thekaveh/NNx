"""Read-only snapshots of name-keyed mappings, shared by NNTrainerParams,
MetricSnapshot, ExperimentPlan and the decision benchmark. Internal;
standard library only."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any, Generic, Optional, TypeVar

_V = TypeVar("_V")


class FrozenMapping(Mapping[str, _V], Generic[_V]):
    """Insertion-ordered, read-only snapshot of a name-keyed mapping.

    `NNTrainerParams.__post_init__` wraps `optims`, `schedulers` and
    `extra_metrics` in this so a caller (or a reused builder) mutating
    the dict it passed in can no longer change an already-constructed
    configuration — its `state()` and the `run.id` derived from it must
    describe the optimizers that actually execute. Only the *container*
    is copied: values are the existing immutable params dataclasses or
    intentionally shared runtime callables, never deep-copied.

    Item assignment / deletion raise `TypeError` (the `Mapping` ABC
    defines neither). Runtime insertion order is preserved for
    deterministic optimizer construction; `state()` still sorts keys.
    Equality and the hash ignore that order, so equal snapshots (a
    `from_state` reload, which rebuilds sorted, included) hash equal.
    Shallow/deep copy and pickle rebuild an equivalent snapshot via
    `__reduce__` (pickling requires pickleable values, as before).

    Also the read-only values of ``MetricSnapshot``, a plan's frozen
    ``extra_metrics`` and the decision benchmark's report mappings.
    """

    __slots__ = ("_items",)

    def __init__(self, values: Optional[Mapping[str, _V]] = None) -> None:
        self._items: dict[str, _V] = dict(values or {})

    def __getitem__(self, key: str) -> _V:
        return self._items[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._items)

    def __len__(self) -> int:
        return len(self._items)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Mapping) and dict(self.items()) == dict(other.items())

    def __hash__(self) -> int:
        # Order-free, like __eq__ (#563); a frozenset needs no orderable keys,
        # and plans._frozen_mapping wraps any mapping.
        return hash(frozenset(self._items.items()))

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self._items!r})"

    def __reduce__(self):
        return (FrozenMapping, (self._items,))


def thaw_json(value: Any) -> Any:
    """The plain JSON form of a frozen JSON-like value: every mapping as a
    ``dict`` and every tuple as a ``list``, at every depth; anything else as
    it is. Shared by ``_config._thaw_config``, ``provenance._thaw`` and
    ``transforms._plain``."""
    if isinstance(value, Mapping):
        return {key: thaw_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [thaw_json(item) for item in value]
    return value
