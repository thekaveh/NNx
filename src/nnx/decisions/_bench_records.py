"""Benchmark records and their JSONL files.

Internal: import from :mod:`nnx.decisions.benchmark`."""

from __future__ import annotations

import json
import math
import numbers
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Optional, Union

from .._artifacts import check_keys, read_jsonl, write_jsonl
from .._frozen import FrozenMapping
from .._json_depth import MAX_JSON_DEPTH, too_deep
from ._bench_samples import (
    RECORD_FORMAT,
    STATUSES,
    BenchmarkError,
    _text,
)
from .schema import (
    PROBABILITY_TOLERANCE,
)

# --- records ------------------------------------------------------------------------------------


def _real(value: Any) -> Optional[float]:
    """``float(value)`` for a real number (never a bool), else ``None`` —
    including an integer too large for a float."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        return None
    try:
        return float(value)
    except (OverflowError, ValueError):
        return None


def _finite_probability(value: Any, what: str) -> float:
    number = _real(value)
    if number is None or not 0.0 <= number <= 1.0:
        raise BenchmarkError(f"{what} must be a probability in [0, 1], got {value!r}")
    return number


class _FrozenList(tuple[Any, ...]):
    """A JSON array frozen by :func:`_frozen`: a tuple, told apart from a
    caller's tuple, which ``Record.execution`` still refuses (it would read
    back as a list)."""

    __slots__ = ()

    def __reduce__(self) -> tuple[Any, ...]:
        # Copied and pickled as its plain form, refrozen: level by level, a
        # value as deep as the depth bound admits would overflow the stack.
        return (_frozen, (_plain(self),))


class _FrozenDict(FrozenMapping[Any]):
    """A JSON object frozen by :func:`_frozen`: a :class:`FrozenMapping`
    copied and pickled, like a :class:`_FrozenList`, as its plain form."""

    __slots__ = ()

    def __reduce__(self) -> tuple[Any, ...]:
        return (_frozen, (_plain(self),))


def _frozen(value: Any) -> Any:
    """A read-only copy of a JSON-like value: mappings as order-free, hashable
    snapshots and lists as tuples, at every depth."""
    if isinstance(value, Mapping):
        return _FrozenDict({key: _frozen(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return _FrozenList([_frozen(item) for item in value])  # a generator would add a frame per level
    return value


def _check_depth(value: Any, what: str, holder: str) -> None:
    """Refuse a value nested past what ``holder`` (a record line, a report
    file: one level around the value) can hold, before the recursive copies,
    which would overflow."""
    limit = MAX_JSON_DEPTH - 1
    if too_deep(value, limit):
        raise BenchmarkError(f"{what} nests more than {limit} levels; {holder} holds at most {MAX_JSON_DEPTH}")


def _plain(value: Any) -> Any:
    """The plain JSON form (dicts and lists) of a value :func:`_frozen` made,
    whole or in part; anything else as it is."""
    if isinstance(value, (dict, FrozenMapping)):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, _FrozenList)):
        return [_plain(item) for item in value]
    return value


def _snapshot(value: Any, what: str, *, deep: bool = False) -> Any:
    """A read-only copy of a mapping — of its values as they are (counts,
    metrics, slices: immutable already) or, ``deep``, of a JSON-like value
    at every depth (:func:`_frozen`, within the report file's depth bound);
    anything else raises."""
    if not isinstance(value, Mapping):
        raise BenchmarkError(f"{what} must be a mapping, got {value!r}")
    if not deep:
        return FrozenMapping(value)
    _check_depth(value, what, "a report file")
    return _frozen(value)


@dataclass(frozen=True)
class Record:
    """One provider output for one sample.

    ``status`` is ``"answered"`` (with ``distribution`` for a Choice or
    Score, ``p_true`` for a Boolean, plus ``p_false`` when the provider gave
    its own), ``"unsupported"`` (the provider declared it cannot serve the
    request) or ``"failed"`` (the call raised); the latter two carry a
    ``reason``. ``revision`` is the model revision, ``prompt_identity`` how
    the provider rendered the question (a digest of its settings),
    ``execution`` free JSON metadata (batch, timing, whether the budget cut
    the batch short). ``execution`` is a read-only copy at every depth, its
    lists as tuples (``state()`` gives the plain JSON), so equal records
    hash equal. ``state()`` writes ``p_false`` only when it is set, so a
    record without one reads in NNx 0.5.0."""

    sample_id: str
    question_digest: str
    provider: str
    status: str
    distribution: Optional[tuple[tuple[str, float], ...]] = None
    p_true: Optional[float] = None
    reason: Optional[str] = None
    revision: Optional[str] = None
    prompt_identity: Optional[str] = None
    execution: Mapping[str, Any] = field(default_factory=dict)
    p_false: Optional[float] = None

    def __post_init__(self) -> None:
        _text(self.sample_id, "Record.sample_id")
        _text(self.question_digest, "Record.question_digest")
        _text(self.provider, "Record.provider")
        if self.status not in STATUSES:
            raise BenchmarkError(f"Record.status must be one of {STATUSES}, got {self.status!r}")
        if self.status == "answered":
            if (self.distribution is None) == (self.p_true is None):
                raise BenchmarkError(f"record {self.sample_id!r}: an answer is a distribution or a p_true")
            if self.reason is not None:
                raise BenchmarkError(f"record {self.sample_id!r}: an answered record has no reason")
        else:
            _text(self.reason, f"record {self.sample_id!r}'s reason")
            if self.distribution is not None or self.p_true is not None:
                raise BenchmarkError(f"record {self.sample_id!r}: a {self.status} record has no answer")
        if self.distribution is not None:
            try:
                pairs = tuple((k, _finite_probability(p, "a record probability")) for k, p in self.distribution)
            except BenchmarkError:
                raise
            except (TypeError, ValueError) as error:
                raise BenchmarkError(
                    f"record {self.sample_id!r}: a distribution is (option id, probability) pairs, "
                    f"got {self.distribution!r}"
                ) from error
            if not all(isinstance(k, str) and k for k, _ in pairs):
                raise BenchmarkError(f"record {self.sample_id!r}: option ids are non-empty strings")
            if len({k for k, _ in pairs}) != len(pairs) or len(pairs) < 2:
                raise BenchmarkError(f"record {self.sample_id!r}: a distribution needs 2+ distinct option ids")
            total = math.fsum(p for _, p in pairs)
            if abs(total - 1.0) > PROBABILITY_TOLERANCE:
                raise BenchmarkError(f"record {self.sample_id!r}: the distribution sums to {total!r}, not 1")
            object.__setattr__(self, "distribution", pairs)
        if self.p_true is not None:
            object.__setattr__(self, "p_true", _finite_probability(self.p_true, "Record.p_true"))
        if self.p_false is not None:
            if self.p_true is None:
                raise BenchmarkError(f"record {self.sample_id!r}: p_false needs p_true")
            p_false = _finite_probability(self.p_false, "Record.p_false")
            if abs(self.p_true + p_false - 1.0) > PROBABILITY_TOLERANCE:
                raise BenchmarkError(f"record {self.sample_id!r}: p_true + p_false = {self.p_true + p_false!r}, not 1")
            object.__setattr__(self, "p_false", p_false)
        for name in ("revision", "prompt_identity"):
            _text(getattr(self, name), f"Record.{name}", optional=True)
        if not isinstance(self.execution, Mapping):
            raise BenchmarkError(f"Record.execution must be a mapping, got {self.execution!r}")
        # Strict JSON with string keys, as write_records needs it (a NumPy
        # scalar, a NaN or an int key would fail or change on the round trip).
        if not all(isinstance(key, str) for key in self.execution):
            raise BenchmarkError(f"Record.execution keys must be strings, got {list(self.execution)!r}")
        _check_depth(self.execution, "Record.execution", "a record line")
        execution = _plain(dict(self.execution))  # a record's own read-only execution (replace()) checks again
        try:
            round_trip = json.loads(json.dumps(execution, allow_nan=False))
        except (TypeError, ValueError) as error:
            raise BenchmarkError(f"Record.execution must be strict JSON: {error}") from error
        if round_trip != execution:  # a nested int key or a tuple would change on the round trip
            raise BenchmarkError(
                "Record.execution must survive a JSON round trip unchanged (string keys, lists, plain numbers)"
            )
        # Read-only at every depth (#558): an edit can no longer skip this check, and the record hashes.
        object.__setattr__(self, "execution", _frozen(execution))

    def state(self) -> dict[str, Any]:
        """The record as plain JSON (``nnx.decision-record/1``), as :func:`write_records` writes it: ``distribution`` as
        ``[id, probability]`` pairs and ``execution`` as plain lists and dicts."""
        out: dict[str, Any] = {
            "format": RECORD_FORMAT,
            "sample_id": self.sample_id,
            "question_digest": self.question_digest,
            "provider": self.provider,
            "status": self.status,
            "distribution": None if self.distribution is None else [list(pair) for pair in self.distribution],
            "p_true": self.p_true,
            "reason": self.reason,
            "revision": self.revision,
            "prompt_identity": self.prompt_identity,
            "execution": _plain(self.execution),
        }
        if self.p_false is not None:  # only when given: NNx 0.5.0 refuses unknown keys
            out["p_false"] = self.p_false
        return out

    @staticmethod
    def from_state(state: Mapping[str, Any]) -> Record:
        """Rebuild a record from :meth:`state` (one line of a :func:`read_records` file); a mapping that is not a
        ``nnx.decision-record/1`` record, or whose keys or fields do not validate, raises :class:`BenchmarkError`.
        ``p_false`` is present only when the provider gave one, so ``"p_false": null`` is refused, as the published
        schema refuses it."""
        if not isinstance(state, Mapping) or state.get("format") != RECORD_FORMAT:
            raise BenchmarkError(f"not a {RECORD_FORMAT} record: {state!r}")
        check_keys(
            state,
            required=("format", "sample_id", "question_digest", "provider", "status"),
            optional=("distribution", "p_true", "p_false", "reason", "revision", "prompt_identity", "execution"),
            what="decision record",
            error=BenchmarkError,
        )
        if "p_false" in state and state["p_false"] is None:  # state() never writes it; NNx 0.5.0 refuses the key
            raise BenchmarkError(
                f"record {state['sample_id']!r}: p_false is written only when the provider gave one, never as null"
            )
        distribution = state.get("distribution")
        return Record(
            sample_id=state["sample_id"],
            question_digest=state["question_digest"],
            provider=state["provider"],
            status=state["status"],
            distribution=distribution,
            p_true=state.get("p_true"),
            reason=state.get("reason"),
            revision=state.get("revision"),
            prompt_identity=state.get("prompt_identity"),
            execution={} if state.get("execution") is None else state["execution"],
            p_false=state.get("p_false"),
        )


def write_records(path: Union[str, os.PathLike[str]], records: Iterable[Record]) -> None:
    """One JSON object per line (strict JSON, sorted keys)."""
    write_jsonl(path, (record.state() for record in records))  # an interrupted write never leaves half a file


def read_records(path: Union[str, os.PathLike[str]]) -> list[Record]:
    """The records of a JSONL file written by :func:`write_records`."""
    return read_jsonl(path, "records", BenchmarkError, Record.from_state)
