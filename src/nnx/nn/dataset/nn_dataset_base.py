from __future__ import annotations

from abc import ABC
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any, Optional, Protocol

from ..._validation import require_count
from ...seeding import dataloader_worker_init_fn


class DatasetProtocol(Protocol):
    def __iter__(self) -> Iterable: ...

    def __len__(self) -> int: ...


@dataclass(frozen=True, kw_only=True, slots=True)
class NNDatasetBase(ABC):
    """Base of the NNx datasets: a name, the input and output sizes and the
    train / validation / test loaders, all set by the subclass at
    construction."""

    name: str = field(init=False)

    input_dim: int = field(init=False)
    output_dim: int = field(init=False)

    train_loader: DatasetProtocol = field(init=False)
    # val/test may be None: the tabular and preference subclasses set
    # them to None for empty splits (their documented contract).
    val_loader: Optional[DatasetProtocol] = field(init=False)
    test_loader: Optional[DatasetProtocol] = field(init=False)

    _state: dict = field(repr=False, init=False)

    def state(self) -> dict:
        return self._state


def _loader_options(dataset: Any, owner: str) -> dict[str, Any]:
    """The ``DataLoader`` keyword arguments that ``dataset``'s ``n_workers``,
    ``pin_memory`` and ``persistent_workers`` ask for, after validating them
    (``n_workers`` is normalized to ``int`` in place). Empty at the defaults,
    so a default dataset builds exactly the loaders it built before
    (FEAT-148). Workers get :func:`~nnx.seeding.dataloader_worker_init_fn`."""
    n_workers = require_count(dataset.n_workers, "n_workers", owner=owner, minimum=0)
    object.__setattr__(dataset, "n_workers", n_workers)
    for name in ("pin_memory", "persistent_workers"):
        value = getattr(dataset, name)
        if not isinstance(value, bool):
            raise ValueError(f"{owner}.{name} must be a bool, got {value!r}")
    if dataset.persistent_workers and n_workers == 0:
        raise ValueError(f"{owner}.persistent_workers=True needs n_workers > 0, got n_workers=0")
    options: dict[str, Any] = {}
    if n_workers:
        options["num_workers"] = n_workers
        options["worker_init_fn"] = dataloader_worker_init_fn
    if dataset.pin_memory:
        options["pin_memory"] = True
    if dataset.persistent_workers:
        options["persistent_workers"] = True
    return options


def _loader_state(dataset: Any) -> dict[str, Any]:
    """The loader options a dataset's ``state()`` records: only those that
    differ from their defaults, so a default dataset's state is unchanged
    (FEAT-148)."""
    state: dict[str, Any] = {}
    if dataset.n_workers:
        state["n_workers"] = dataset.n_workers
    if dataset.pin_memory:
        state["pin_memory"] = True
    if dataset.persistent_workers:
        state["persistent_workers"] = True
    return state
