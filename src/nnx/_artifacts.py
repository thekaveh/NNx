"""Frozen JSON artifacts: canonical bytes, equality, hashing, JSON text and
atomic files, all derived from ``state()``. Internal; standard library only
(the atomic writer is imported from ``nnx.nn.params.nn_run`` when saving).

Shared by the calibration and abstention artifacts, so their digests,
equality and file handling cannot drift apart.

A new artifact type subclasses :class:`JsonArtifact`: its digest is
``sha256:`` plus the SHA-256 of ``_config._canonical_json(state())``
(sorted keys, compact separators, Unicode kept). Older digests use other
canonical forms (``LinkSplit``, ``SearchSpace``, ``Question`` and the
benchmark's provider identity) and are saved in checkpoints and records,
so they keep their forms.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections.abc import Callable, Iterable, Mapping
from functools import cached_property
from typing import Any, Optional, TypeVar, Union, cast

from ._config import _canonical_json, _freeze_config, _FrozenConfig
from ._json_depth import MAX_JSON_DEPTH, too_deep
from ._validation import required_id


def frozen_json(value: Any, what: str, error: type[Exception], *, enclosing: int) -> _FrozenConfig:
    """An immutable, picklable JSON-like copy of a mapping (nested mappings
    frozen, lists as tuples), so an artifact's state cannot drift from its
    digest; anything else raises ``error``. ``enclosing`` counts the levels
    of the artifact's file around the value: it nests at most
    ``MAX_JSON_DEPTH - enclosing`` levels, so the saved file reads back."""
    if not isinstance(value, Mapping):
        raise error(f"{what} must be a mapping, got {value!r}")
    limit = MAX_JSON_DEPTH - enclosing
    if too_deep(value, limit):  # before the recursive copy, which would overflow
        raise error(f"{what} nests more than {limit} levels; an artifact file holds at most {MAX_JSON_DEPTH}")
    try:
        return _freeze_config(value, "", owner=what)
    except (TypeError, ValueError) as exc:
        raise error(
            f"{what} must be JSON-like with finite numbers: None, bool, int, float, str, lists and str-keyed mappings"
        ) from exc


OVERRIDE_FIELDS = ("labels", "model_id")


def override_record(value: Any, *, error: type[Exception], what: str = "an override record") -> Optional[Any]:
    """A calibration override record (``nnx.calibration``), frozen: ``None``,
    or a name plus the label / model-id mismatches it accepted, each
    ``{expected, actual}``; anything else raises ``error``."""
    if value is None:
        return None
    if not isinstance(value, Mapping) or set(value) != {"name", "mismatches"}:
        raise error(f"{what} has exactly 'name' and 'mismatches', got {value!r}")
    required_id(value["name"], "override name", error=error)
    mismatches = value["mismatches"]
    if not isinstance(mismatches, Mapping) or not mismatches or not set(mismatches) <= set(OVERRIDE_FIELDS):
        raise error(f"override mismatches must name some of {OVERRIDE_FIELDS}, got {mismatches!r}")
    for name, pair in mismatches.items():
        if not isinstance(pair, Mapping) or set(pair) != {"expected", "actual"}:
            raise error(f"override mismatch {name!r} must hold 'expected' and 'actual', got {pair!r}")
    return frozen_json(value, "override", error, enclosing=1)  # a top-level key of every file that holds one


def atomic_write(path: Union[str, os.PathLike[str]], text: str) -> None:
    from .nn.params.nn_run import _atomic_write_text

    _atomic_write_text(os.fspath(path), text, full_flush=True)


def read_text(path: Union[str, os.PathLike[str]], what: str, error: type[Exception]) -> str:
    """The UTF-8 text of ``path``; a non-UTF-8 file raises ``error``."""
    with open(path, "rb") as handle:
        data = handle.read()
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise error(f"the {what} file is UTF-8 JSON; {os.fspath(path)!r} is not text: {exc}") from exc


def parse_json(text: str, what: str, error: type[Exception], *, max_depth: Optional[int] = None) -> Any:
    """Strict JSON: ``NaN`` / ``Infinity`` (which ``json`` would accept), a
    number too large for a float (``1e999``), an object that names a key
    twice (``json`` would keep the last one), and malformed text raise
    ``error``; so does nesting past ``max_depth`` levels, when given, and
    past the parser's own limit, whatever it is on this Python."""

    def constant(name: str) -> Any:
        raise error(f"the {what} file is strict JSON; {name} is not a JSON number")

    def number(text: str) -> float:
        value = float(text)
        if not math.isfinite(value):
            raise error(f"the {what} file holds {text}, which overflows a float")
        return value

    def no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        seen: dict[str, Any] = {}
        for key, item in pairs:
            if key in seen:
                raise error(f"the {what} file repeats the key {key!r}; a JSON object may name a key only once")
            seen[key] = item
        return seen

    try:
        value = json.loads(text, parse_constant=constant, parse_float=number, object_pairs_hook=no_duplicate_keys)
    except error:
        raise  # the constant hook's own message
    except (ValueError, RecursionError) as exc:  # malformed, an over-long integer, or nesting too deep
        raise error(f"the {what} file is JSON: {exc}") from exc
    # FIX-083: below the parser's limit, a deep value parsed and then overflowed
    # the loader's recursive freeze; refused here, the same on every version.
    if max_depth is not None and too_deep(value, max_depth):
        raise error(f"the {what} file nests more than {max_depth} levels")
    return value


def check_keys(
    state: Mapping[str, Any],
    *,
    required: Iterable[str],
    optional: Iterable[str] = (),
    what: str,
    error: type[Exception],
) -> None:
    """Refuse a serialized ``state`` with unknown or missing keys, naming both."""
    need = set(required)  # read once: ``required`` may be a one-shot iterable
    allowed = need | set(optional)
    unknown, missing = sorted(set(state) - allowed, key=repr), sorted(need - set(state))  # keys of any type
    problems = [f"has unknown keys {unknown} (expected {sorted(allowed)})"] if unknown else []
    problems += [f"lacks {missing}"] if missing else []
    if problems:
        raise error(f"the {what} " + " and ".join(problems))


_T = TypeVar("_T")


def write_jsonl(path: Union[str, os.PathLike[str]], states: Iterable[Mapping[str, Any]]) -> None:
    """Write one strict-JSON object per line (sorted keys, no NaN / ±inf),
    atomically: every line is serialized first, and an interrupted write
    never leaves half a file."""
    lines = [json.dumps(state, sort_keys=True, allow_nan=False) for state in states]
    atomic_write(path, "".join(line + "\n" for line in lines))


def read_jsonl(
    path: Union[str, os.PathLike[str]], what: str, error: type[Exception], from_state: Callable[[Any], _T]
) -> list[_T]:
    """The records of a UTF-8 JSONL file written by :func:`write_jsonl`:
    each non-blank line is parsed as strict JSON (:func:`parse_json`) and
    rebuilt by ``from_state``. A line that fails raises ``error`` prefixed
    with ``<path>:<line>: ``."""
    records: list[_T] = []
    for number, line in enumerate(read_text(path, what, error).split("\n"), start=1):
        if not line.strip():
            continue
        try:
            records.append(from_state(parse_json(line, what, error)))
        except error as exc:
            raise error(f"{os.fspath(path)}:{number}: {exc}") from exc
    return records


class JsonArtifact:
    """Canonical bytes, equality, hashing, ``sha256:`` digest, JSON text and
    atomic saving, all from ``state()``. Subclasses are frozen, so the
    canonical bytes and digest are computed once."""

    def state(self) -> dict[str, Any]:
        raise NotImplementedError

    @cached_property
    def _canonical(self) -> bytes:
        return _canonical_json(self.state())

    def canonical_bytes(self) -> bytes:
        return self._canonical

    @cached_property
    def _digest(self) -> str:
        return f"sha256:{hashlib.sha256(self.canonical_bytes()).hexdigest()}"

    def __eq__(self, other: object) -> bool:
        if type(other) is not type(self):
            return NotImplemented
        return self.canonical_bytes() == cast(JsonArtifact, other).canonical_bytes()

    def __hash__(self) -> int:
        return hash(self.canonical_bytes())

    def to_json(self) -> str:
        return json.dumps(self.state(), indent=2, sort_keys=True, allow_nan=False) + "\n"

    def save(self, path: Union[str, os.PathLike[str]]) -> None:
        """Write :meth:`to_json` to ``path`` atomically."""
        atomic_write(path, self.to_json())


def file_digest(path: Union[str, os.PathLike[str]], chunk_size: int = 1 << 20) -> tuple[str, int]:
    """The SHA-256 hex digest and the byte size of the file at ``path``, read
    in ``chunk_size`` blocks (1 MiB by default; the block size changes the
    memory used, never the digest). ``chunk_size`` must be ``>= 1``: a caller
    that takes it from users checks it first (``nnx.provenance.hash_file``)."""
    digest = hashlib.sha256()
    size = 0
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
            size += len(block)
    return digest.hexdigest(), size


def file_sha256(path: str) -> str:
    """SHA-256 of a file's bytes, read in 1 MiB blocks. Export and checkpoint
    verification both use it, so one digest rule covers every artifact."""
    return file_digest(path)[0]


def _created_file_mode() -> int:
    """The mode ``open(path, "w")`` creates a file with under the current umask."""
    umask = os.umask(0)  # read once at import: os.umask is process-wide
    os.umask(umask)
    return 0o666 & ~umask


_CREATED_FILE_MODE = _created_file_mode()


def atomic_torch_save(obj: Any, path: Union[str, os.PathLike[str]]) -> None:
    """``torch.save(obj, path)`` written to a temporary file beside ``path``, flushed to disk, then
    renamed onto ``path``. A failure removes the temporary file and leaves ``path`` as it was, so a
    reader never sees a truncated file under the final name."""
    import torch  # lazy: this module is imported by modules that do not need torch

    target = os.fspath(path)
    fd, tmp = tempfile.mkstemp(prefix=f".{os.path.basename(target)}.", dir=os.path.dirname(os.path.abspath(target)))
    try:
        with os.fdopen(fd, "wb") as handle:
            torch.save(obj, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp, _CREATED_FILE_MODE)  # what a plain write gives, not mkstemp's 0600
        os.replace(tmp, target)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
