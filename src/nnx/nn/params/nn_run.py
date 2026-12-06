from __future__ import annotations

import contextlib
import errno
import hashlib
import html
import io
import json
import os
import secrets
import shutil
import stat
import tempfile
import warnings
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field, replace
from pathlib import PurePath
from typing import TYPE_CHECKING, Any, Optional, TypeVar, cast

import pandas as pd
import yaml
from filelock import FileLock

from ..._metrics import _resolve_metric
from ..._validation import plain_str
from ..._warnings import _warn_at_user_frame
from ...compilation import CompileRecord
from ...components import ResumeStatus
from ...history import (
    _SERIES,
    HISTORY_DIR,
    HistoryCorruptionError,
    _journal_epoch_series,
    _JournalReader,
    has_journal,
)
from ...precision import ResolvedPrecision
from ...provenance import ATTEMPT_FILE, MANIFEST_FILE, ProvenanceRecord, load_provenance
from ..enum.checkpoints import Checkpoints
from ..params.nn_checkpoint import (
    _UNSUPPORTED_FLUSH,
    NNCheckpoint,
    NNCheckpointTransform,
    _fsync_directory,
    _full_fsync,
)
from ..params.nn_iteration_data_point import NNIterationDataPoint
from ..params.nn_model_params import NNModelParams
from ..params.nn_optim_params import NNOptimParams
from ..params.nn_params import NNParams
from ..params.nn_train_params import NNTrainParams

if TYPE_CHECKING:
    from ...optimizers import NNOptimFactoryParams
    from ...trainer.params import NNTrainerParams


_HISTORY_PROTOCOL_FILE = ".history-committed-by-last"
_BEST_POINTER = "best"
_BEST_TEMP = f"{_BEST_POINTER}.tmp"  # _point_best's temporary symlink


def _runs_root(root: Optional[str] = None) -> str:
    """Resolve the on-disk root for `runs/`. Defaults to `<cwd>/runs` so
    existing notebook callers (which pass nothing) keep their layout."""
    return os.path.join(root if root is not None else os.getcwd(), "runs")


def _factory_text(optim: NNOptimFactoryParams) -> str:
    """``id@vN`` plus the config (when non-empty) of a registered factory.
    Reads the spec as plain data — never resolves or runs the factory."""
    config = optim.factory.state()["config"]
    return f"{optim.factory} {config}" if config else str(optim.factory)


def _field_total(records: list[Any], name: str) -> tuple[float, int]:
    """``(sum, weight)`` of a per-batch field over an epoch's records, whose
    ratio is the epoch mean: weighted by each record's ``count`` (labeled
    targets, FEAT-002 / FEAT-026) when every record with the field carries
    one and they add up to more than zero, else the plain sum over those
    records and their number. Left-to-right running sums, as the history
    journal's epoch rows accumulate them batch by batch (FEAT-036)."""
    present = [record for record in records if getattr(record, name) is not None]
    if present and all(getattr(record, "count", None) is not None for record in present):
        weight = sum(record.count for record in present)
        if weight:
            return _running_sum([getattr(record, name) * record.count for record in present]), weight
    return _running_sum([getattr(record, name) for record in present]), len(present)


def _optim_summary(optim: object) -> str:
    """``str(NNRun)`` optimizer fields. A registered factory is named by its
    ``id@vN`` and config — no fabricated ``momentum`` / ``name``."""
    from ...optimizers import NNOptimFactoryParams

    if isinstance(optim, NNOptimParams):
        return f", max_lr={optim.max_lr}, momentum={optim.momentum}, decay={optim.weight_decay}"
    if isinstance(optim, NNOptimFactoryParams):
        return f", optimizer={_factory_text(optim)}, max_lr={optim.max_lr}, decay={optim.weight_decay}"
    return f", optim={optim}"


def _optim_label(optim: object) -> str:
    """Notebook-view optimizer name: the built-in variant, or the
    registered factory's ``id@vN`` and config."""
    from ...optimizers import NNOptimFactoryParams

    if isinstance(optim, NNOptimParams):
        return str(optim.name)
    if isinstance(optim, NNOptimFactoryParams):
        return f"registered factory {_factory_text(optim)}"
    return str(optim)


def _net_summary(net: Optional[NNParams], descriptor: object) -> str:
    """``__str__`` fields of the network: a built-in net's dimensions, or a
    registered / runtime module's descriptor (FEAT-006)."""
    if net is not None:
        return f", dims={net.dims}, dropout={net.dropout_prob}, activation={net.activation}, n_heads={net.n_heads}"
    return "".join(f", {key}={value}" for key, value in _descriptor_fields(descriptor))


def _net_rows(net: Optional[NNParams], descriptor: object) -> list[tuple[str, str]]:
    """Config-table rows of the network (see :func:`_net_summary`)."""
    if net is not None:
        return [
            ("input_dim → output_dim", f"{net.input_dim} → {net.output_dim}"),
            ("hidden_dims", str(net.hidden_dims)),
            ("dropout", str(net.dropout_prob)),
            ("activation", str(net.activation)),
        ]
    return list(_descriptor_fields(descriptor))  # escaped with every row


def _descriptor_fields(descriptor: object) -> list[tuple[str, str]]:
    state = getattr(descriptor, "state", None)
    if not callable(state):
        return []
    fields: dict[str, Any] = dict(cast(Callable[[], Mapping[str, Any]], state)())
    kind = str(fields.pop("kind", ""))
    rows = [("kind", kind)]
    if kind == "registered":
        rows += [
            ("factory", f"{fields.get('id')}@v{fields.get('version')}"),  # what selects the architecture
            ("config", json.dumps(fields.get("config", {}), sort_keys=True)),
            ("seed", str(fields.get("seed"))),
        ]
    else:
        rows += [("module", str(fields.get("module"))), ("reconstructible", "False")]
    return rows


def _run_display_path(run_id: str) -> str:
    """Return the portable *display* path of a run directory (#190).

    Used only for the training completion message, never as artifact
    provenance. It is the persistence location ``_runs_root()/<id>``
    expressed relative to the working directory — ``runs/<id>`` — with
    ``/`` separators, so captured notebook output never embeds the
    executing machine's absolute working directory and reads the same on
    every platform.
    """
    return PurePath(os.path.relpath(os.path.join(_runs_root(), run_id))).as_posix()


def _print_run_saved(run_id: str) -> None:
    """Print the completion message shared by ``NNModel.train`` and
    ``Trainer.train`` — the one place its wording and path rule live."""
    print()
    print(f"Run saved to {_run_display_path(run_id)} (relative to the working directory)")


# Windows drops a trailing space or dot from a path component, so there "run." and ".. " name "run" and "..".
_ON_WINDOWS = os.name == "nt"


def _refuse_windows_alias(run_id: str) -> None:
    """Refuse a run id that Windows would read as another directory's name:
    one that ends in a space or a dot, or is empty or ``..`` once stripped."""
    if run_id[-1] in " ." or not run_id.strip() or run_id.strip() == "..":
        raise ValueError(f"run id must not end in a space or a dot, or be empty or `..` once stripped; got {run_id!r}")


def _validate_recorded_run_id(run_id: str) -> str:
    """The rules of :func:`_validate_run_id` that hold on every platform.

    For a run id an artifact records rather than one NNx opens under
    ``runs/``: a run bundle's ``source.run_id``. A bundle is meant to be
    portable, and Linux and macOS still read runs NNx 0.5.0 saved under an
    id Windows would read as another name (``runs/legacy.``), so a bundle
    exported from one validates on Windows too. The Windows rule applies
    when a read opens ``runs/<id>`` (:func:`_validate_run_id`).

    Raises `ValueError` on any traversal-shaped input.
    """
    if not isinstance(run_id, str) or not run_id:
        raise ValueError(f"run id must be a non-empty string; got {run_id!r}")
    # `os.path.basename` strips trailing separators and the prefix path; if
    # the result differs from the input, the input contained a separator.
    # The explicit ``..`` and null-byte checks catch the residual cases that
    # basename happens to leave alone (e.g., `..` itself is its own basename).
    if "/" in run_id or "\\" in run_id or "\x00" in run_id or run_id in (".", ".."):
        raise ValueError(f"run id must not contain path separators or `..`; got {run_id!r}")
    if any(character in run_id for character in "*?["):
        raise ValueError(f"run id must not contain glob metacharacters; got {run_id!r}")
    if os.path.basename(run_id) != run_id:
        raise ValueError(f"run id must be a single path component; got {run_id!r}")
    return run_id


def _validate_run_id(run_id: str) -> str:
    """Reject `run_id` values that would escape the `runs/` directory.

    `NNRun.load(id=...)` and `NNCheckpoint.load(run=...)` join the caller-
    supplied identifier directly into a path under `runs/`. Internal
    callers always pass the md5 hex of `NNRun.state()` (32 hex chars), so
    the happy-path identifier is harmless. But the API surface is public,
    and a value like `"../../etc/passwd"` would resolve `runs/<id>/run.yaml`
    to a filesystem location outside the runs root — a classic path-
    traversal escalation if NNx is running anywhere a sensitive file
    sits next to `runs/`. Defense-in-depth: validate at the boundary.

    Accepts: any non-empty string that is its own basename (no path
    separators, no `..`, no embedded null). On Windows it also refuses an id
    that ends in a space or a dot, or is empty or `..` once stripped;
    :func:`_validate_new_run_id` refuses those on every platform, and
    :func:`_validate_recorded_run_id` (the platform-independent rules) on
    none.

    Raises `ValueError` on any traversal-shaped input.
    """
    _validate_recorded_run_id(run_id)
    # A read refuses a Windows alias only on Windows, where it names another directory. Linux and macOS hold such
    # directories (NNx 0.5.0 saved them), which keep loading; a new run id is refused everywhere (_validate_new_run_id).
    if _ON_WINDOWS:
        _refuse_windows_alias(run_id)
    return run_id


def _validate_new_run_id(run_id: str) -> str:
    """:func:`_validate_run_id` for an id that names a run a save writes: a
    Windows alias (a trailing space or dot, or empty or ``..`` once stripped)
    is refused on every platform, so the run reads as itself wherever it is
    copied."""
    _validate_run_id(run_id)
    _refuse_windows_alias(run_id)
    return run_id


def _atomic_write_text(path: str, content: str, *, plain_mode: bool = False, full_flush: bool = False) -> None:
    """Write `content` to `path` atomically — fsync, rename. A
    KeyboardInterrupt during the rename either leaves the prior file
    intact OR the new file fully written; never a half-written file.

    The temporary file is created next to the resolved destination (also
    for a bare filename, so the rename never crosses filesystems) and is
    owned by this call until the rename: a failure while opening, writing,
    flushing or closing it, or in the rename itself — a
    ``KeyboardInterrupt`` included — releases the descriptor (through the
    file object that owns it, never by a bare descriptor number that
    another thread may have reused), unlinks that temp and re-raises the
    original exception; a cleanup error never replaces it. An ``fsync``
    the filesystem does not support (``ENOTSUP``, ``EINVAL``, ...) is
    tolerated and does not abort the write; a real I/O error (``EIO``, a
    full disk) is raised before the rename, so the destination keeps its
    previous content (#552). Once the rename has returned, the temp name is
    never touched again. (FIX-025; ordinary exceptions only — SIGKILL or
    power loss can still leave a stale temp.) The rename itself is not
    flushed: a caller that needs it durable flushes the directory. The temporary
    file is ``mkstemp``'s, mode 0600, which the rename keeps: run and provenance
    files stay private. ``plain_mode=True`` (a file the user exports) creates it
    as a plain write creates a file (masked by the umask in force at the write), the mode a plain
    ``open(path, "w")`` gives, and gives it an existing destination's permission
    bits before the rename, so a re-export never widens them. The temporary
    file is flushed with ``os.fsync``, the policy of run files, which a later
    directory flush before LAST takes to stable storage (#552).
    ``full_flush=True`` (a standalone artifact that no later flush covers)
    flushes it with ``F_FULLFSYNC`` on macOS instead (``_full_fsync``).
    """
    directory = os.path.dirname(os.path.abspath(path))
    prefix = f".{os.path.basename(path)}."
    committed = False
    tmp = ""
    try:
        if plain_mode:
            raw, tmp = _create_exclusive(directory, prefix, "")
        else:
            fd, tmp = tempfile.mkstemp(prefix=prefix, dir=directory)
            try:
                raw = io.FileIO(fd, "w", closefd=True)
            except BaseException:
                _quietly(os.close, fd)  # FileIO never took ownership of the descriptor
                raise
        try:
            # Explicit utf-8 — the default text encoding varies by platform
            # locale (cp1252 on Windows pre-3.15 / PEP 686). yaml.safe_dump
            # output is ASCII-safe today, but pinning utf-8 here makes the
            # contract platform-independent if a future state() ever emits
            # non-ASCII (e.g., a user-supplied tokenizer path with unicode).
            f = io.TextIOWrapper(io.BufferedWriter(raw), encoding="utf-8")
            try:
                f.write(content)
                f.flush()
                if full_flush:
                    # A standalone artifact: no later flush covers it, so F_FULLFSYNC on macOS
                    # (_full_fsync tolerates the same unsupported-flush errors and raises any other).
                    _full_fsync(raw.fileno())
                else:
                    try:
                        os.fsync(raw.fileno())
                    except OSError as error:
                        # fsync isn't supported on every filesystem (e.g., some
                        # network mounts): the atomic rename is still useful
                        # without it. Any other error is a failed write.
                        if error.errno not in _UNSUPPORTED_FLUSH:
                            raise
            except BaseException:
                _quietly(f.close)
                raise
            f.close()
        finally:
            # Idempotent: FileIO releases the descriptor at most once, even
            # when the text wrapper's close raised part-way.
            _quietly(raw.close)
        if plain_mode:
            existing = _destination_mode(path)
            if existing is not None:
                os.chmod(tmp, existing)
        os.replace(tmp, path)
        committed = True
    except BaseException:
        if not committed:
            # Still ours: the rename did not happen.
            _quietly(os.unlink, tmp)
        raise


def _create_exclusive(directory: str, prefix: str, suffix: str) -> tuple[io.FileIO, str]:
    """Create a new file ``<directory>/<prefix><16 hex digits><suffix>`` and
    return it, open for writing, with its path. It is created as a plain
    ``open(path, "w")`` creates a file, so the kernel masks it with the umask
    in force now and nothing reads or changes the process umask. ``O_EXCL``
    makes the name this call's own: an existing file or symlink of that name
    is never opened, symlinks included. Raises ``FileExistsError`` when 100
    names in a row are taken."""
    for _ in range(100):
        name = os.path.join(directory, f"{prefix}{secrets.token_hex(8)}{suffix}")
        try:
            return io.FileIO(name, "x"), name
        except FileExistsError:
            continue
    raise FileExistsError(errno.EEXIST, "no unused temporary name", os.path.join(directory, f"{prefix}*{suffix}"))


def _destination_mode(path: str) -> Optional[int]:
    """The permission bits of the regular file at ``path`` (followed through a
    symlink), or ``None`` when there is none: a writer replacing it gives its
    new file these bits, so a re-export never widens what the user set."""
    try:
        status = os.stat(path)
    except (FileNotFoundError, NotADirectoryError):
        return None
    return stat.S_IMODE(status.st_mode) if stat.S_ISREG(status.st_mode) else None


def _reserve_partial(path: str) -> str:
    """An empty, uniquely named file beside ``path``, for a writer to fill
    before :func:`_commit_partial` renames it onto ``path`` (the same
    filesystem, so the rename is atomic)."""
    directory = os.path.dirname(os.path.abspath(path))
    # Created as a plain write of ``path`` creates a file: the umask in force now applies.
    raw, partial = _create_exclusive(directory, f".{os.path.basename(path)}.", ".partial")
    raw.close()
    return partial


def _fsync_file(path: str) -> None:
    """Flush the file at ``path`` to stable storage (through a writable
    descriptor: Windows' fsync needs one, and fails a read-only handle with
    ``EBADF``, which the flush would tolerate as unsupported). The file is one
    NNx just wrote; an error opening it propagates."""
    fd = os.open(path, os.O_RDWR | getattr(os, "O_BINARY", 0))
    try:
        _full_fsync(fd)
    finally:
        os.close(fd)


def _commit_partial(partial: str, path: str) -> None:
    """Rename the finished ``partial`` onto ``path``, after flushing it to stable
    storage. It keeps the mode it was created with (:func:`_reserve_partial`:
    the umask in force at creation), unless ``path`` is an existing file: then
    it takes that file's permission bits, so a re-export never widens them. A
    failure before the rename leaves ``path`` untouched; the caller discards
    ``partial`` (:func:`_discard_partial`)."""
    existing = _destination_mode(path)
    if existing is not None:
        os.chmod(partial, existing)
    _fsync_file(partial)
    os.replace(partial, path)


def _discard_partial(partial: str) -> None:
    """Remove a partial file a failed write left behind (if it still exists)."""
    with contextlib.suppress(OSError):
        os.unlink(partial)


def _reserve_export_dir(path: str) -> tuple[str, str]:
    """A new, empty hidden directory beside ``path`` (``.<name>.<random>.partial``,
    on the same filesystem, so each later rename is atomic) and the path a
    writer fills inside it, ``<staging>/<name>``: a writer that names side
    files after its target (an ONNX exporter's ``<name>.data``) then names
    them after the final file. :func:`_commit_export_dir` moves the result
    into place; :func:`_discard_export_dir` removes it."""
    directory = os.path.dirname(os.path.abspath(path))
    name = os.path.basename(path)
    staging = tempfile.mkdtemp(prefix=f".{name}.", suffix=".partial", dir=directory)
    return staging, os.path.join(staging, name)


def _commit_export_dir(staging: str, path: str) -> None:
    """Move what a writer left in ``staging`` beside ``path``: every side file
    first, under the name the writer gave it, then the file at ``path``
    itself, last, each flushed and renamed by :func:`_commit_partial`, so a
    reader never finds the new file before the data it references. The moves
    are not one atomic step: a failure between two renames leaves the side
    files that already moved. Removes the emptied ``staging``."""
    name = os.path.basename(path)
    directory = os.path.dirname(os.path.abspath(path))
    entries = sorted(os.listdir(staging))
    if name not in entries:
        raise FileNotFoundError(errno.ENOENT, "the writer left no file to commit", os.path.join(staging, name))
    for entry in entries:
        if entry != name:
            _commit_partial(os.path.join(staging, entry), os.path.join(directory, entry))
    _commit_partial(os.path.join(staging, name), path)
    os.rmdir(staging)


def _discard_export_dir(staging: str) -> None:
    """Remove a staging directory a failed write left behind, with whatever it holds."""
    shutil.rmtree(staging, ignore_errors=True)


def _quietly(fn, *args) -> None:
    """Run a cleanup step without letting its failure replace the exception
    that is already propagating."""
    try:
        fn(*args)
    except BaseException:
        pass


def _release_empty_reservation(run_path: str) -> None:
    """Remove a reservation that holds nothing but the history marker (or a
    temporary left by a failed marker write), so the run can be retried."""
    if not os.path.isdir(run_path):
        return
    # Provenance files (FEAT-019) are reservation bookkeeping too: an attempt
    # that failed before its first committed epoch leaves nothing behind.
    bookkeeping = (_HISTORY_PROTOCOL_FILE, MANIFEST_FILE, ATTEMPT_FILE, ".run.lock")
    # ".run.lock" is NNRun.save's lock: a first save that failed before
    # writing any run file leaves only it behind.
    temps = tuple(f".{name}." for name in bookkeeping)
    entries = os.listdir(run_path)
    # A history journal (FEAT-036) written before the first run.yaml holds no
    # committed epoch either: it goes with the reservation.
    if not all(name in bookkeeping or name.startswith(temps) or name == HISTORY_DIR for name in entries):
        return
    for name in entries:
        path = os.path.join(run_path, name)
        if name == HISTORY_DIR and os.path.isdir(path) and not os.path.islink(path):
            _quietly(shutil.rmtree, path)
        else:
            _quietly(os.remove, path)
    if not os.listdir(run_path):
        os.rmdir(run_path)


def _running_sum(values: list[float]) -> float:
    """Left-to-right ``+=`` from ``0.0`` — what the history journal's epoch
    rows accumulate batch by batch (FEAT-036), so both charts agree to the
    bit on every Python version (``sum()`` of floats is compensated from
    3.12 on, a plain running sum before)."""
    total = 0.0
    for value in values:
        total += value
    return total


def _epoch_values(
    summary: Any, losses: tuple[float, int], errors: tuple[float, int], val_edp: Any, record: Any
) -> dict[str, Any]:
    """One epoch's chart values: training loss / error from the whole-epoch
    summary when recorded, else the mean of the per-batch values (``(sum,
    count)``); the epoch's validation record; the monitored value and
    whether it improved. NaN where there is nothing to plot. Shared by
    ``NNRun._epoch_series`` and the history journal's epoch rows (FEAT-036)."""
    nan = float("nan")

    def mean(total: tuple[float, int]) -> float:
        return total[0] / total[1] if total[1] else nan

    def value(edp: Any, name: str) -> float:
        field_value = getattr(edp, name, None) if edp is not None else None
        return field_value if field_value is not None else nan

    return {
        "train_loss": value(summary, "loss") if summary is not None else mean(losses),
        "train_err": value(summary, "error") if summary is not None else mean(errors),
        "val_loss": value(val_edp, "loss"),
        "val_err": value(val_edp, "error"),
        "monitor": record.value if record is not None and record.value is not None else nan,
        "improved": bool(record is not None and record.improved),
    }


_COMPUTE: Any = object()  # NNRun._load: derive the committed epoch itself


def _lease_path(runs_root: str, run_id: str) -> str:
    """The lock a training run holds for its whole session (``writable_lease``),
    outside ``runs/<id>/`` so an overwrite cannot unlink it."""
    return os.path.join(runs_root, ".leases", f"{run_id}.lock")


def _committed_epoch(run_id: str, run_path: str, root: Optional[str]) -> Optional[int]:
    """The epoch of a run's LAST checkpoint — its commit marker — under the
    history protocol (``-1`` before the first commit); ``None`` for a legacy
    run written before the protocol, whose history is not filtered. An
    empty or corrupt LAST raises instead of hiding otherwise valid history.
    Shared by ``NNRun.load`` and ``nnx.history`` (FEAT-036)."""
    if not os.path.isfile(os.path.join(run_path, _HISTORY_PROTOCOL_FILE)):
        return None
    if _uncommitted(run_path):
        return -1
    last = NNCheckpoint.load(run=run_id, type=Checkpoints.LAST, root=root)
    if last is None:
        raise ValueError(f"malformed LAST checkpoint at {_last_path(run_path)}")
    return last.idp.epoch_idx


def _last_path(run_path: str) -> str:
    """A run's LAST checkpoint: the commit marker of the history protocol."""
    return os.path.join(run_path, "checkpoints", f"{Checkpoints.LAST}.pt")


def _uncommitted(run_path: str) -> bool:
    """Whether a run under the history protocol has committed nothing yet:
    its marker is present and its LAST is not (``_committed_epoch`` is
    ``-1``). The one definition ``_committed_epoch`` and ``_read_run_idps``
    share, so a leftover reads the same through both (#522)."""
    return os.path.isfile(os.path.join(run_path, _HISTORY_PROTOCOL_FILE)) and not os.path.isfile(_last_path(run_path))


def _is_run_entry(runs_root: str, entry: str) -> bool:
    """Whether ``runs/<entry>`` is a run: a directory holding ``run.yaml``,
    and never the ``best`` pointer, the ``best.tmp`` temporary an interrupt
    inside ``_point_best`` can strand (or a case variant of either that the
    filesystem opens as it, :func:`_opens_as`), or a dot-name (``.leases``,
    locks). Shared by ``NNRun.all`` and the ``runs/best`` election, so
    neither sees a run twice through a stale alias (#522). On a
    case-sensitive filesystem a run named ``BEST`` is a run. A name no reader
    accepts as a run id (glob characters; on Windows, a trailing space or dot)
    is no run either."""
    if entry.startswith(".") or any(_opens_as(runs_root, entry, name) for name in (_BEST_POINTER, _BEST_TEMP)):
        return False
    try:
        _validate_run_id(entry)
    except ValueError:
        return False  # no reader opens it by this name (glob characters; a Windows alias on Windows)
    run_path = os.path.join(runs_root, entry)
    return os.path.isdir(run_path) and os.path.isfile(os.path.join(run_path, "run.yaml"))


def _read_run_idps(run_path: str) -> list[NNIterationDataPoint]:
    """A CSV run's ``idps.csv`` (see ``_read_idps_csv``). A run under the
    history protocol with neither LAST nor ``idps.csv`` reads as empty: an
    interrupt during its first save, after ``run.yaml`` and before
    ``idps.csv``, committed nothing (#522). Without the file, any other run
    is malformed. Shared by ``NNRun.load`` and ``nnx.history``."""
    csv_path = os.path.join(run_path, "idps.csv")
    if not os.path.lexists(csv_path) and _uncommitted(run_path):
        return []
    return _read_idps_csv(csv_path)


def _idps_csv_text(idps: list[NNIterationDataPoint]) -> str:
    """The ``idps.csv`` that ``NNRun.save`` writes for ``idps``."""
    return pd.json_normalize(data=[idp.state() for idp in idps]).to_csv()


def _read_idps_csv(csv_path: str) -> list[NNIterationDataPoint]:
    """Every record of an ``idps.csv``, its floats parsed round-trip, so a
    loaded run's finite values equal the trained run's bit for bit
    (``to_csv`` writes each float's shortest round-trip repr; pandas'
    default parser misreads about one in five by one ULP). A NaN cell reads
    back as absent: ``None``, a dropped ``extra`` / ``metrics`` key, or no
    record when every value was NaN."""
    try:
        # "round_trip" is accepted by every supported pandas, though pandas 2.x
        # leaves it out of the parameter's annotation.
        frame = pd.read_csv(csv_path, float_precision=cast(Any, "round_trip"))
        raw_idps = frame.to_dict(orient="records")
    except FileNotFoundError as e:
        # A committed or legacy run that lost its history (#522): name the file.
        raise ValueError(f"missing idps.csv at {csv_path}: {e.strerror}") from e
    except pd.errors.EmptyDataError as e:
        # A zero-byte file (external truncation — our own atomic
        # writes never produce one; even an idps-less run writes the
        # frame header) raises a pandas error with no file context.
        raise ValueError(f"malformed idps.csv at {csv_path}: {e}") from e
    # Separate try-scopes per source file so a missing key names the
    # FILE that's actually corrupt (a dropped CSV column must not be
    # reported as a run.yaml problem, and vice versa).
    try:
        return [NNIterationDataPoint.from_state(idp) for idp in raw_idps]
    except KeyError as e:
        raise ValueError(f"malformed idps.csv at {csv_path}: missing column/key {e}") from e


def _point_best(best_run_path: str, run_path: str) -> None:
    """Make `best_run_path` point at `run_path`. Uses a symlink where the
    platform supports it (POSIX and Windows-with-developer-mode); falls
    back to writing a `best/POINTER.txt` text file with the run path.
    Either way ``_read_best_pointer`` can recover the target run.

    Atomicity: the symlink is created at a temp name and os.replace'd
    over the old pointer, so a crash mid-repoint leaves either the old
    or the new pointer — never none (a missing pointer would make the
    next save claim `best` unconditionally). Concurrent savers from
    separate processes race check-then-act benignly (last writer wins);
    multi-process best tracking is out of scope.

    target_is_directory=True matters on Windows-with-developer-mode:
    without it a *file* symlink to a directory is created, which
    Windows cannot traverse — best tracking would silently break."""
    tmp_link = os.path.join(os.path.dirname(best_run_path), _BEST_TEMP)
    # The symlink target is the sibling run-dir BASENAME: a symlink
    # target resolves relative to the symlink's own directory (the runs
    # root), not the creator's cwd. A raw run_path target broke under a
    # relative root= (dangling from birth, so every save took the
    # repoint-unconditionally branch — best tracked the most RECENT run,
    # not the best); an absolute target would dangle on any repo move.
    target = os.path.basename(os.path.normpath(run_path))
    try:
        if os.path.lexists(tmp_link):
            os.remove(tmp_link)  # stale temp from a prior crash
        os.symlink(src=target, dst=tmp_link, target_is_directory=True)
        if os.path.lexists(best_run_path) and not os.path.islink(best_run_path):
            # Prior POINTER.txt fallback layout — clear the directory so
            # os.replace can land the symlink (one-time layout upgrade;
            # this transition window existed before and is unavoidable).
            shutil.rmtree(best_run_path)
        os.replace(tmp_link, best_run_path)
    except (OSError, NotImplementedError):
        if os.path.lexists(tmp_link):
            os.remove(tmp_link)
        # Windows without developer mode: write a pointer file instead.
        # Atomic write so a KeyboardInterrupt during the fallback can't
        # leave a half-written POINTER.txt that confuses _read_best_pointer.
        os.makedirs(best_run_path, exist_ok=True)
        _atomic_write_text(os.path.join(best_run_path, "POINTER.txt"), run_path)


def _read_best_pointer(best_run_path: str) -> Optional[str]:
    """Return the run id currently pointed to by `runs/best`, or None when
    nothing is pointed there yet. Supports both symlink and POINTER.txt
    fallback layouts."""
    if not os.path.lexists(best_run_path):
        return None
    if os.path.islink(best_run_path):
        # Resolve the symlink to a run path → the basename is the run id.
        target = os.readlink(best_run_path)
        return os.path.basename(target.rstrip(os.sep)) or None
    pointer_file = os.path.join(best_run_path, "POINTER.txt")
    if os.path.isfile(pointer_file):
        with open(pointer_file, encoding="utf-8") as f:
            target = f.read().strip()
        return os.path.basename(target.rstrip(os.sep)) or None
    return None


def _opens_as(runs_root: str, entry: str, name: str) -> bool:
    """Whether ``runs/<entry>`` is the entry ``runs/<name>``: ``entry`` is
    ``name``, or a case variant of it that the filesystem opens as the same
    entry (``lstat`` gives both one ``(st_dev, st_ino)``), as the default
    macOS and Windows filesystems open ``runs/BEST`` as ``runs/best``. On a
    case-sensitive filesystem a case variant is an entry of its own, or
    none."""
    if entry == name:
        return True
    if entry.casefold() != name:
        return False
    try:
        own, named = os.lstat(os.path.join(runs_root, entry)), os.lstat(os.path.join(runs_root, name))
    except OSError:  # either is absent: not one entry
        return False
    return (own.st_dev, own.st_ino) == (named.st_dev, named.st_ino)


def _may_name_best_pointer(run_id: str) -> bool:
    """Whether ``run_id`` is ``"best"`` in some case, from the string alone:
    the DDP gate of a resume, which every rank passes or skips alike even
    if a repoint races an ``lstat``. Whether it addresses the pointer
    (:func:`_addresses_best_pointer`) the writer rank decides inside the
    gather."""
    return run_id.casefold() == _BEST_POINTER


def _addresses_best_pointer(run_id: str, root: Optional[str]) -> bool:
    """Whether ``run_id`` addresses the ``runs/best`` pointer: it is
    ``"best"``, or a case variant the filesystem opens as ``runs/best``
    (:func:`_opens_as`). Run ids are user-chosen through
    ``NNCheckpoint.save(run=...)``, so on a case-sensitive filesystem a run
    named ``BEST`` is that run. The one rule the readers, the
    ``migrate_history`` and ``export_bundle`` refusals and the recorded
    parents of ``nnx.history`` and ``nnx.comparison`` share."""
    return isinstance(run_id, str) and _opens_as(_runs_root(root), run_id, _BEST_POINTER)


def _resolve_run_id(run_id: str, root: Optional[str]) -> Optional[str]:
    """The run a read of ``run_id`` opens: ``run_id`` itself, validated, or
    for the ``runs/best`` pointer the run `NNRun.best_id` names, ``None``
    when no run holds it. Read by that rule, the POINTER.txt layout reads
    like the symlink, and a pointer naming no run (a deleted run, a
    dot-name, ``..``) is never followed out of the runs root. Each reader
    resolves once per call; saves to ``run="best"`` never resolve."""
    run_id = _validate_run_id(run_id)
    if not _addresses_best_pointer(run_id, root):
        return run_id
    best = NNRun.best_id(root)
    return None if best is None else _validate_run_id(best)


def _no_best_pointer(root: Optional[str]) -> FileNotFoundError:
    """The error a reader that refuses an absent run raises when no run
    holds the ``runs/best`` pointer."""
    best_path = os.path.join(_runs_root(root), _BEST_POINTER)
    return FileNotFoundError(errno.ENOENT, "no saved run holds the runs/best pointer", best_path)


def _best_err(checkpoint: Optional[NNCheckpoint]) -> float:
    """Pull the comparable metric from a checkpoint via the shared
    finite-only val→train, error→loss fallback resolver (the same walk
    the schedulers and tqdm postfix use). Returns +inf for missing
    checkpoints, fully missing metrics, or metrics that are all NaN/±inf,
    so caller comparisons always prefer the *new* run when there's no
    prior finite signal — a legacy NaN-ranked BEST is therefore
    replaceable instead of frozen (`x < nan` is always False).

    The loss fallback keeps BEST tracking alive for runs whose steps
    leave `.error` unset (custom trainer/GAN step functions — the
    shipped diffusion/SimCLR/DPO factories do populate `.error`) —
    previously every such run scored +inf, `inf < inf` is False, and
    `runs/best` stayed frozen on whichever run saved first.
    Disclosure: in a runs root mixing error-scored and loss-scored
    runs, the cross-run comparison is between unlike metrics
    (error ∈ [0,1] vs unbounded loss) — accepted, since the
    alternative was a best pointer paradigm runs could never claim."""
    if checkpoint is None:
        return float("inf")
    metric = _resolve_metric(checkpoint.idp.val_edp, checkpoint.idp.train_edp)
    return float("inf") if metric is None else metric


def _committed_best_checkpoint(runs_root: str, run_id: str, root: Optional[str]) -> Optional[NNCheckpoint]:
    """Return the BEST checkpoint of `run_id` if it is an eligible
    `runs/best` candidate, else None (FIX-008).

    Eligible means: a real run directory carrying `run.yaml` (so `best`,
    a stale `best.tmp`, `.leases`, bare reservations and stray files are
    skipped), whose run.yaml/history load through :meth:`NNRun.load`
    (malformed artifacts are excluded, not fatal; `metadata.yaml` and
    provenance are not read), whose BEST checkpoint parses, and — when the
    history protocol marker is present — whose BEST epoch is not beyond
    the committed LAST epoch (speculative history after a kill is not a
    winner). Legacy runs without the marker stay on their compatibility
    path. Runs that select BEST with a named monitor (FEAT-003) are never
    eligible: their ranking is not comparable with other runs'. Reads are lockless snapshots, so this can run while holding
    `.best.lock` without touching any other run's lease or run lock.
    """
    run_path = os.path.join(runs_root, run_id)
    if not _is_run_entry(runs_root, run_id):
        return None
    try:
        # A journal run (FEAT-036) is checked through its manifest and index;
        # no history record is read to elect a winner. LAST is read once.
        committed_epoch = _committed_epoch(run_id, run_path, root)
        # No metadata.yaml or provenance (#522): neither decides eligibility,
        # and an unreadable provenance's warning (an error under `-W error`)
        # must neither reach another run's save nor drop this run.
        NNRun._load(run_id, root, records=False, committed_epoch=committed_epoch, sidecars=False)
        best = NNCheckpoint.load(run=run_id, type=Checkpoints.BEST, root=root)
        if best is None:
            return None
        if best.idp.selection is not None:
            # FEAT-003: a named-monitor run ranks BEST by its own monitor,
            # which is not comparable with other runs' error/loss — it is
            # never elected into runs/best.
            return None
        if committed_epoch is not None and best.idp.epoch_idx > committed_epoch:
            return None
        return best
    except Exception:  # a scan over untrusted directories must skip, not abort
        return None


def _elect_best(
    runs_root: str,
    root: Optional[str],
    *,
    exclude: Optional[str] = None,
    prefer: Optional[str] = None,
) -> Optional[str]:
    """Pick the run id with the lowest `_best_err` among eligible
    committed candidates (see `_committed_best_checkpoint`), or None when
    no candidate is eligible. Deterministic ties: `prefer` (the incumbent)
    wins when it is eligible, otherwise the lexicographically smallest
    run id. `exclude` drops a run that is being destroyed."""
    winner: Optional[str] = None
    winner_score = float("inf")
    for entry in sorted(os.listdir(runs_root)):
        if entry == exclude:
            continue
        checkpoint = _committed_best_checkpoint(runs_root, entry, root)
        if checkpoint is None:
            continue
        score = _best_err(checkpoint)
        if winner is None or score < winner_score or (score == winner_score and entry == prefer):
            winner, winner_score = entry, score
    return winner


def _publish_best(runs_root: str, best_run_path: str, winner: Optional[str]) -> None:
    """Point `runs/best` at `winner`, or remove the pointer when there is
    no eligible winner (a missing pointer is the documented "no best"
    state during recovery; readers must not be handed an emptied run)."""
    if winner is not None:
        _point_best(best_run_path, os.path.join(runs_root, winner))
    elif os.path.islink(best_run_path):
        os.remove(best_run_path)
    elif os.path.isdir(best_run_path):
        shutil.rmtree(best_run_path)


def _load_provenance_tolerantly(run_id: str, root: Optional[str]) -> Optional[ProvenanceRecord]:
    """A run's provenance (FEAT-019), or ``None`` — with a warning when the
    files exist but are unreadable (truncated, edited, a newer format): like
    ``metadata.yaml`` it is never needed to reload the run itself. The
    warning names the caller's line, not one inside NNx (#522)."""
    try:
        return load_provenance(run_id, root)
    except (OSError, ValueError, KeyError, TypeError) as error:
        _warn_at_user_frame(
            f"run {run_id}: unreadable provenance ignored ({error}); run.provenance is None", once_per_location=True
        )
        return None


def _read_metadata(metadata_path: str) -> Optional[dict[str, Any]]:
    """``metadata.yaml`` parsed once for the readers below; ``None`` when
    absent or unreadable — provenance, never needed to reload the run."""
    if not os.path.isfile(metadata_path):
        return None
    try:
        with open(metadata_path, encoding="utf-8") as f:
            metadata = yaml.safe_load(f)
    except (OSError, yaml.YAMLError):
        return None
    return metadata if isinstance(metadata, dict) else None


_Record = TypeVar("_Record")


def _metadata_record(
    metadata: Optional[Mapping[str, Any]], key: str, parse: Callable[[dict[str, Any]], _Record]
) -> Optional[_Record]:
    """The record ``metadata.yaml`` holds under ``key``, rebuilt by ``parse``;
    ``None`` when there is no metadata, no such record, a record that is not
    a mapping, or one ``parse`` refuses (``KeyError``, ``TypeError``,
    ``ValueError``): provenance, never needed to reload the run."""
    record = metadata.get(key) if metadata is not None else None
    if not isinstance(record, dict):
        return None
    try:
        return parse(record)
    except (KeyError, TypeError, ValueError):
        return None


def _load_resume_status(metadata: Optional[Mapping[str, Any]]) -> Optional[ResumeStatus]:
    """The :class:`~nnx.ResumeStatus` recorded in ``metadata.yaml``
    (FEAT-005); ``None`` for runs written before it or when unreadable."""
    return _metadata_record(metadata, "resume", ResumeStatus.from_state)


def _recorded_attempt_token(run_path: str) -> Optional[str]:
    """The attempt token the run at ``run_path`` records in its
    ``metadata.yaml`` (#553); ``None`` for a run recorded without one, or
    when unreadable."""
    status = _load_resume_status(_read_metadata(os.path.join(run_path, "metadata.yaml")))
    return None if status is None else status.attempt_token


def _load_compile(metadata: Optional[Mapping[str, Any]]) -> Optional[CompileRecord]:
    """The compile record in ``metadata.yaml`` (FEAT-029); ``None`` for an
    eager run, runs written before it, or when unreadable."""
    return _metadata_record(metadata, "compile", CompileRecord.from_record)


def _load_precision(metadata: Optional[Mapping[str, Any]]) -> Optional[ResolvedPrecision]:
    """The resolved precision recorded in ``metadata.yaml`` (FEAT-028);
    ``None`` for runs written before it or when unreadable."""
    return _metadata_record(metadata, "precision", ResolvedPrecision.from_record)


@dataclass(frozen=True, kw_only=True, slots=True)
class NNRun:
    """A training run: its network, training and model parameters, its id
    and its persisted history and checkpoints under ``runs/<id>/``. Load
    one with `NNRun.load`."""

    # Built-in nets only; ``None`` for a registered or runtime module
    # (FEAT-006), whose descriptor is ``model.net``.
    net: Optional[NNParams]
    train: NNTrainParams
    model: NNModelParams

    # Optional trainer-mode marker. Populated by Trainer.train(); None for
    # NNModel.train()-produced runs. state() omits it when None so existing
    # run.id hashes for NNModel runs are preserved exactly.
    trainer: Optional[NNTrainerParams] = field(default=None)

    # Optional salt folded into the run.id hash so identical
    # (model, net, train) configs can run as distinct experiments
    # without altering any of the modeled params. None (default) is
    # omitted from state() so existing run.id hashes are preserved
    # byte-for-byte — same omit-when-default contract as `trainer`.
    salt: Optional[str] = field(default=None)

    # FEAT-016: the transformation recipe (nnx.transforms) the trained model
    # carries. Omitted from state() when empty, so every run without one
    # keeps its run id byte-for-byte; a recipe run gets its own id.
    transforms: tuple[NNCheckpointTransform, ...] = field(default=())

    # FIX-161: the objective's identity (nnx.objectives._objective_identity: name, a non-default nonfinite policy,
    # spec()). Omitted from state() when None, so every run without an objective keeps its run id.
    objective: Optional[Mapping[str, Any]] = field(default=None)

    _id: str = field(init=False, repr=False)
    _state: dict[str, object] = field(init=False, repr=False)
    idps: Optional[list[NNIterationDataPoint]] = field(repr=False, default=None)
    # How the training session started (FEAT-005): fresh, a stateful warm
    # resume, or a weights-only warm start, plus the components restored.
    # Runtime/provenance only — never part of state() or the run id; it is
    # written to metadata.yaml and read back by NNRun.load.
    resume_status: Optional[ResumeStatus] = field(repr=False, compare=False, default=None)
    # The declared manifest and this run's attempt (FEAT-019), read from
    # runs/<id>/provenance.json and attempt.json. Opt-in and never part of
    # state() or the run id; None means absent — never "equal".
    provenance: Optional[ProvenanceRecord] = field(repr=False, compare=False, default=None)
    # The run's history journal directory (FEAT-036, ``nnx.history``) when it
    # keeps a bounded window in ``idps`` and every record in
    # ``runs/<id>/history/`` instead of ``idps.csv``. Runtime only — never
    # part of state() or the run id; ``None`` for an ordinary (CSV) run.
    history: Optional[str] = field(repr=False, compare=False, default=None)
    # The precision the run trained in (FEAT-028): requested, effective,
    # the fallback reason and TF32, separately. Runtime/provenance only —
    # never part of state() or the run id; written to metadata.yaml.
    precision: Optional[ResolvedPrecision] = field(repr=False, compare=False, default=None)
    # What train(compile=...) asked for and what took effect (FEAT-029);
    # ``None`` for an eager run. Runtime/provenance only — never part of
    # state() or the run id; written to metadata.yaml.
    compile: Optional[CompileRecord] = field(repr=False, compare=False, default=None)

    def __str__(self):
        # Delegate to NNSchedulerParams.__str__ for the scheduler block —
        # it knows which fields apply to the configured `kind` (the
        # plateau-only `patience`/`cooldown`/`threshold` are misleading
        # for cosine/onecycle/linear-warmup schedulers).
        return (
            "{"
            f"loss={self.model.loss}"
            f"{f', task={self.model.task}' if self.model.task is not None else ''}"
            f", device={self.model.device}"
            f", net={self.model.net}"
            f"{_net_summary(self.net, self.model.net)}"
            f", n_epochs={self.train.n_epochs}"
            f"{_optim_summary(self.train.optim)}"
            f", scheduler={self.train.scheduler}"
            f"{''.join(f', {name}={value}' for name, value in self._monitoring_rows())}"
            "}"
        )

    @property
    def id(self) -> str:
        return self._id

    def __post_init__(self):
        # `salt` is optional, but when provided it must be a non-empty,
        # non-whitespace string.
        # An empty/whitespace salt is semantically meaningless (defeats
        # the only reason to set salt), is a likely caller bug (`""`
        # instead of `None`), and produces a confusing, hard-to-debug
        # identity (it IS folded into state() and hashes to a distinct
        # run.id — just a meaningless one). Validate the runtime type too,
        # since callers can reach this API without a static type checker.
        if self.salt is not None and (not isinstance(self.salt, str) or not self.salt.strip()):
            raise ValueError("NNRun.salt must be a non-empty string when provided")
        # A numpy.str_ salt is stored (and hashed) as the plain str (#515).
        object.__setattr__(self, "salt", plain_str(self.salt))
        # Key order is part of the run id: model, net, train. `net` is absent
        # for registered / runtime modules (FEAT-006), described by `model`.
        state: dict[str, object] = dict(model=self.model.state())
        if self.net is not None:
            state["net"] = self.net.state()
        state["train"] = self.train.state()
        # `trainer` is omitted when None so existing NNModel runs hash to
        # the same run.id as before this field existed. Same omit-when-
        # default pattern as NNTrainParams.seed / save_phase_checkpoints
        # and NNOptimParams.param_groups.
        if self.trainer is not None:
            state["trainer"] = self.trainer.state()
        # `salt` mirrors the trainer omit-when-default contract: None (the
        # default) is left out of state() so existing run.id hashes are
        # preserved byte-for-byte. A non-None salt is folded into the hash
        # to distinguish otherwise-identical configs.
        if self.salt is not None:
            state["salt"] = self.salt
        object.__setattr__(self, "transforms", tuple(self.transforms))
        if self.transforms:
            # Canonical key order: run.yaml round-trips sorted keys and the id
            # hashes the state, so a reloaded run keeps its id.
            state["transforms"] = json.loads(json.dumps([t.state() for t in self.transforms], sort_keys=True))
        if self.objective is not None:
            # Canonical key order, as for transforms: run.yaml sorts keys (FIX-161).
            object.__setattr__(self, "objective", json.loads(json.dumps(dict(self.objective), sort_keys=True)))
            state["objective"] = self.objective

        id = hashlib.md5(str(state).encode("utf-8")).hexdigest()

        object.__setattr__(self, "_id", id)
        object.__setattr__(self, "_state", {"id": id, **state})

    def state(self) -> dict:
        return deepcopy(self._state)

    def _repr_html_(self) -> str:
        """Jupyter rich-display: config table + per-epoch metric chart.

        Returns the HTML Jupyter will render when this :class:`NNRun`
        is the last expression in a cell. Outside Jupyter the same
        method can be called directly to grab the HTML string.

        The config table reflects the same state the run.id is hashed
        from. The metric chart plots train/val loss + error across
        epochs when ``self.idps`` is populated; otherwise the chart is
        omitted and only the config table appears.
        """
        config_html = self._render_config_table_html()
        # Empty list and None both collapse to "no chart" — only render
        # when self.idps actually has at least one idp to chart from.
        # The explicit `is not None and len()` form (vs truthy `if self.idps`)
        # narrows the type for static checkers and makes the empty-list
        # case visible to readers.
        chart_html = self._render_metric_chart_html() if self.idps is not None and len(self.idps) > 0 else ""
        return f'<div style="font-family: sans-serif;">{config_html}{chart_html}</div>'

    def _render_config_table_html(self) -> str:
        """HTML table of the canonical run config (subset of state())."""
        rows = [
            ("run.id", self.id),
            ("net", str(self.model.net)),
            ("device", str(self.model.device)),
            ("loss", str(self.model.loss)),
            *([("task", str(self.model.task))] if self.model.task is not None else []),
            *_net_rows(self.net, self.model.net),
            ("n_epochs", str(self.train.n_epochs)),
            ("optim", f"{_optim_label(self.train.optim)} (max_lr={self.train.optim.max_lr})"),
            *self._monitoring_rows(),
        ]
        # Every value is escaped: a registered factory's config or a
        # descriptor is user data, never markup.
        rows_html = "".join(
            f'<tr><td style="padding:2px 8px;font-weight:600;">{html.escape(k)}</td>'
            f'<td style="padding:2px 8px;font-family:monospace;">{html.escape(v)}</td></tr>'
            for k, v in rows
        )
        return f'<table style="border-collapse:collapse;border:1px solid #ddd;margin-bottom:8px;">{rows_html}</table>'

    def _monitoring_rows(self) -> list[tuple[str, str]]:
        """Config-table rows for declared metrics and the monitor (FEAT-003)."""
        source = self.trainer if self.trainer is not None else self.train
        rows: list[tuple[str, str]] = []
        metrics = getattr(source, "metrics", ())
        if metrics:
            rows.append(("metrics", ", ".join(spec.label for spec in metrics)))
        monitor = getattr(source, "monitor", None)
        if monitor is not None:
            # A declared metric's direction is resolved when training starts;
            # the epoch records carry it.
            mode = monitor.mode
            if mode is None:
                record = next((i.selection for i in reversed(self.idps or []) if i.selection is not None), None)
                mode = record.monitor.mode if record is not None else None
            direction = f"{mode}, " if mode is not None else ""
            rows.append(("monitor", f"{monitor.key} ({direction}min_delta={monitor.min_delta})"))
        return rows

    def _epoch_series(self) -> dict[str, list[Any]]:
        """Per-epoch chart series: ``epochs``, train / val loss and error
        and — for runs with a monitor (FEAT-003) — the monitored value and
        whether each epoch improved. The training series come from each
        epoch's whole-epoch summary when recorded (full-epoch denominators,
        so a short last batch weighs no more than its samples), else from
        the mean of the per-batch records. A journal run (FEAT-036) reads
        the per-epoch rows its journal wrote — never the records — up to the
        epoch of its last record."""
        if self.history is not None:
            last_epoch = self.idps[-1].epoch_idx if self.idps else -1
            try:
                return _journal_epoch_series(self.history, last_epoch)
            except (HistoryCorruptionError, OSError) as exc:
                warnings.warn(
                    f"run {self.id}'s history journal is unreadable ({exc}); the chart shows only the "
                    f"{len(self.idps or [])} records in memory, and their oldest epoch may be partial",
                    RuntimeWarning,
                    stacklevel=3,
                )
        epoch_buckets: dict[int, list[NNIterationDataPoint]] = defaultdict(list)
        for idp in cast(list[NNIterationDataPoint], self.idps or []):
            epoch_buckets[idp.epoch_idx].append(idp)
        series: dict[str, list[Any]] = {name: [] for name in ("epochs", *_SERIES, "improved")}
        for epoch_idx in sorted(epoch_buckets):
            idp_list = epoch_buckets[epoch_idx]
            series["epochs"].append(epoch_idx)
            summary = next((i.train_summary for i in reversed(idp_list) if i.train_summary is not None), None)
            records = [i.train_edp for i in idp_list if i.train_edp is not None]
            # val_edp is set only on the last idp of each epoch (when a
            # val_loader was supplied). Use the last non-None val_edp found.
            val_idp = next((i for i in reversed(idp_list) if i.val_edp is not None), None)
            record = next((i.selection for i in reversed(idp_list) if i.selection is not None), None)
            values = _epoch_values(
                summary,
                _field_total(records, "loss"),
                _field_total(records, "error"),
                val_idp.val_edp if val_idp is not None else None,
                record,
            )
            for name, value in values.items():
                series[name].append(value)
        return series

    def _render_metric_chart_html(self) -> str:
        """Plotly per-epoch metric chart embedded as HTML."""
        # Plotly is the plots extra (FEAT-031): without it the HTML repr
        # keeps its text table and drops the chart. Imported on use, so
        # callers who never trigger _repr_html_ don't pay the import cost.
        from ..._optional import available, require

        if not available("plotly"):
            return ""
        go = require("plotly.graph_objects", "NNRun._repr_html_")

        series = self._epoch_series()
        epochs = series["epochs"]
        if not epochs:
            return ""  # No data at all.
        train_losses, train_errs = series["train_loss"], series["train_err"]
        val_losses, val_errs = series["val_loss"], series["val_err"]

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=epochs, y=train_losses, name="train_loss", mode="lines+markers"))
        # Only add val traces when at least one epoch had a val_edp.
        if any(v == v for v in val_losses):  # any non-NaN
            fig.add_trace(go.Scatter(x=epochs, y=val_losses, name="val_loss", mode="lines+markers"))
        if any(v == v for v in train_errs):
            fig.add_trace(go.Scatter(x=epochs, y=train_errs, name="train_err", mode="lines+markers", yaxis="y2"))
        if any(v == v for v in val_errs):
            fig.add_trace(go.Scatter(x=epochs, y=val_errs, name="val_err", mode="lines+markers", yaxis="y2"))
        record = next((i.selection for i in reversed(cast(list, self.idps)) if i.selection is not None), None)
        if record is not None:
            # FEAT-003: the monitored series and the epochs that improved
            # it (the last marked epoch is BEST).
            key = record.monitor.key
            fig.add_trace(go.Scatter(x=epochs, y=series["monitor"], name=f"monitor: {key}", mode="lines+markers"))
            improved = [(e, v) for e, v, ok in zip(epochs, series["monitor"], series["improved"], strict=True) if ok]
            if improved:
                fig.add_trace(
                    go.Scatter(
                        x=[e for e, _ in improved],
                        y=[v for _, v in improved],
                        name=f"improved {key}",
                        mode="markers",
                        marker=dict(symbol="star", size=11),
                    )
                )
        fig.update_layout(
            title=f"NNRun {self.id[:8]}… — {len(epochs)} epoch{'s' if len(epochs) != 1 else ''}",
            xaxis_title="Epoch",
            yaxis=dict(title="Loss"),
            yaxis2=dict(title="Error", overlaying="y", side="right"),
            height=350,
            margin=dict(t=40, b=40, l=40, r=40),
        )
        return fig.to_html(full_html=False, include_plotlyjs="cdn")

    def with_resume_status(self, value: Optional[ResumeStatus]) -> NNRun:
        return replace(self, resume_status=value)

    def with_precision(self, value: Optional[ResolvedPrecision]) -> NNRun:
        return replace(self, precision=value)

    def with_compile(self, value: Optional[CompileRecord]) -> NNRun:
        return replace(self, compile=value)

    def with_idps(self, value: list[NNIterationDataPoint]) -> NNRun:
        return replace(self, idps=value)

    def with_provenance(self, value: Optional[ProvenanceRecord]) -> NNRun:
        return replace(self, provenance=value)

    def with_history(self, value: Optional[str]) -> NNRun:
        return replace(self, history=value)

    def ensure_writable(self, root: Optional[str] = None, *, overwrite: bool = False) -> None:
        runs_root = _runs_root(root)
        run_path = os.path.join(runs_root, self.id)
        os.makedirs(runs_root, exist_ok=True)
        with FileLock(os.path.join(runs_root, ".admission.lock")):
            if os.path.exists(run_path) and not overwrite:
                raise FileExistsError(
                    f"run {self.id} already exists; set overwrite_existing=True or "
                    "provide a distinct data_id to preserve the existing history"
                )
            if overwrite and os.path.exists(run_path):
                # If this run currently owns `runs/best`, re-elect the best
                # surviving committed run BEFORE the artifacts disappear so
                # the pointer never dangles and the emptied replacement is
                # never advertised (FIX-008). Lock order: lease → admission
                # → best; election only takes lockless snapshots of other
                # runs, so it cannot block on a live run's lease/run lock.
                best_run_path = os.path.join(runs_root, _BEST_POINTER)
                with FileLock(os.path.join(runs_root, ".best.lock")):
                    if _read_best_pointer(best_run_path) == self.id:
                        _publish_best(runs_root, best_run_path, _elect_best(runs_root, root, exclude=self.id))
                shutil.rmtree(run_path)
            # Reserve the run identity before any trainer can pass admission.
            os.makedirs(run_path, exist_ok=False)

    @contextmanager
    def writable_lease(self, root: Optional[str] = None, *, overwrite: bool = False) -> Iterator[None]:
        """Reserve this run ID and hold exclusive ownership until training ends."""
        runs_root = _runs_root(root)
        lease = _lease_path(runs_root, self.id)
        os.makedirs(os.path.dirname(lease), exist_ok=True)
        # Keep the lease outside runs/<id>/ so an admitted overwrite cannot
        # unlink the lock file whose ownership it is waiting to acquire.
        with FileLock(lease):
            self.ensure_writable(root=root, overwrite=overwrite)
            run_path = os.path.join(runs_root, self.id)
            try:
                # Inside the release guard (FIX-025): a failed marker write
                # must not strand the empty reservation, which would make a
                # retry of the same run fail with "already exists".
                _atomic_write_text(os.path.join(run_path, _HISTORY_PROTOCOL_FILE), "1\n")
                # The new runs/<id>/ entry is durable before the first LAST
                # (#552), as the entries inside it are (history.save_epoch,
                # NNCheckpoint.save).
                _fsync_directory(runs_root)
                yield
            except BaseException:
                _quietly(_release_empty_reservation, run_path)
                raise

    def checkpoints(self, root: Optional[str] = None) -> list[Optional[NNCheckpoint]]:
        """Load this run's five phase checkpoints, in cadence order
        (FIRST, Q1, Q2, Q3, LAST). Entries are None when the tag was
        never written — e.g. runs trained with
        ``save_phase_checkpoints=False`` write only LAST and BEST.

        BEST is not a cadence checkpoint, so it is not in this list (its
        epoch is often none of the phase epochs). Load it directly via
        ``NNCheckpoint.load(run=run.id, type=Checkpoints.BEST)``.
        """
        return [
            NNCheckpoint.load(run=self.id, type=Checkpoints.FIRST, root=root),
            NNCheckpoint.load(run=self.id, type=Checkpoints.Q1, root=root),
            NNCheckpoint.load(run=self.id, type=Checkpoints.Q2, root=root),
            NNCheckpoint.load(run=self.id, type=Checkpoints.Q3, root=root),
            NNCheckpoint.load(run=self.id, type=Checkpoints.LAST, root=root),
        ]

    def save(self, root: Optional[str] = None, *, update_best: bool = True) -> NNRun:
        run_path = os.path.join(_runs_root(root), self.id)
        if self.history is not None and os.path.realpath(self.history) != os.path.realpath(
            os.path.join(run_path, HISTORY_DIR)
        ):
            # FEAT-036: the records live in the journal, which a save neither
            # copies nor rewrites — a copy under another root would have none.
            raise ValueError(
                f"run {self.id} keeps its history in the journal at {self.history}, not under {run_path}: save it "
                "from its own runs root, or export the history with nnx.history.export_history_csv"
            )
        os.makedirs(run_path, exist_ok=True)
        with FileLock(os.path.join(run_path, ".run.lock")):
            return self._save_locked(root, update_best=update_best)

    def _save_locked(self, root: Optional[str] = None, *, update_best: bool = True) -> NNRun:
        runs_root = _runs_root(root)
        run_path = os.path.join(runs_root, self.id)
        best_run_path = os.path.join(runs_root, _BEST_POINTER)

        csv_path = os.path.join(run_path, "idps.csv")
        yaml_path = os.path.join(run_path, "run.yaml")
        metadata_path = os.path.join(run_path, "metadata.yaml")

        if not os.path.exists(run_path):
            os.makedirs(run_path)

        # All three writes go through the atomic write helper so a
        # KeyboardInterrupt mid-save leaves either the old file or the
        # new file, never a half-written one. This is what makes the
        # per-epoch incremental save actually safe — without atomicity,
        # a partial write here corrupts the run.
        # safe_dump — never plain `yaml.dump`. NNRun.state() is a plain
        # dict of primitive types (the round-trip contract — see the
        # corresponding safe_load call in NNRun.load); using safe_dump
        # here makes that contract enforced at write-time too, so a
        # future state() change that smuggles in a non-primitive (e.g.
        # a torch.dtype or a numpy scalar) fails loudly here rather
        # than producing a run.yaml that fails to safe_load.
        # sort_keys=True is explicit so the on-disk YAML stays stable
        # across PyYAML versions (the default was False prior to 5.1
        # and True from 5.1 onward; we pin to the post-5.1 alphabetical
        # ordering so a future major-version bump can't silently shift
        # the file shape downstream tooling diffs against).
        _atomic_write_text(yaml_path, yaml.safe_dump(self.state(), sort_keys=True))

        # Env snapshot: written separately so it does NOT contribute to
        # run.id (which is md5(state())). Captures library/torch/python
        # versions + git commit so a run.yaml from six months ago is
        # debuggable even if the library has moved on.
        from ...seeding import env_snapshot

        metadata = env_snapshot()
        if self.resume_status is not None:
            metadata["resume"] = self.resume_status.state()
        if self.precision is not None:
            metadata["precision"] = self.precision.record()
        if self.compile is not None:
            metadata["compile"] = self.compile.record()
        _atomic_write_text(metadata_path, yaml.safe_dump(metadata, sort_keys=True))

        if self.history is None:
            # `or []`: idps defaults to None on the dataclass; an empty
            # frame round-trips cleanly through read_csv on load.
            _atomic_write_text(csv_path, _idps_csv_text(self.idps or []))
        # A journal run (FEAT-036) has written and published its records in
        # runs/<id>/history/ already; `idps` is only its window.

        if update_best:
            self._update_best_pointer(runs_root, run_path, best_run_path, root)

        return self

    def _update_best_pointer(self, runs_root: str, run_path: str, best_run_path: str, root: Optional[str]) -> None:
        """Cross-run `runs/best` maintenance, serialized by `.best.lock`
        (always the innermost lock: lease → admission → best on overwrite,
        lease → run → best on save; checkpoint locks are never held here).

        Only a run with an eligible committed BEST checkpoint can claim the
        pointer — saving history for an incomplete run is allowed but
        cannot advertise it. When the pointer is absent, dangling, or owned
        by this run, a full election runs (incumbent wins ties); otherwise
        the existing strict lower-is-better comparison against the current
        winner applies, so an equal score keeps the incumbent.
        """
        with FileLock(os.path.join(runs_root, ".best.lock")):
            dangling = os.path.lexists(best_run_path) and not os.path.exists(best_run_path)
            current = None if dangling else _read_best_pointer(best_run_path)
            mine = _committed_best_checkpoint(runs_root, self.id, root)
            if mine is None:
                # Incomplete or malformed — never publish it. If it somehow
                # still owns the pointer, hand the slot to a valid survivor.
                if current == self.id:
                    _publish_best(runs_root, best_run_path, _elect_best(runs_root, root, exclude=self.id))
                return
            if current is None or current == self.id:
                winner = _elect_best(runs_root, root, prefer=self.id)
                if winner != current:
                    _publish_best(runs_root, best_run_path, winner)
                return
            # The incumbent's files may be damaged: an ineligible incumbent
            # is skipped as the election skips it, never fatal to this run.
            best_ckpt = _committed_best_checkpoint(runs_root, current, root)
            if best_ckpt is None:
                _publish_best(runs_root, best_run_path, _elect_best(runs_root, root, prefer=self.id))
            elif _best_err(mine) < _best_err(best_ckpt):
                _point_best(best_run_path, run_path)

    @staticmethod
    def load(id: str, root: Optional[str] = None) -> NNRun:
        """Load a saved run. Its history is ``idps.csv`` read whole — or, for
        a run with a history journal, the journal's committed tail:
        the last ``retention`` records, from the chunks that hold them. Either
        way records past the LAST checkpoint's epoch are left out. A run
        interrupted before its first commit (no LAST, no ``idps.csv``) loads
        with an empty history; a committed or legacy run without
        ``idps.csv`` raises ``ValueError`` naming the file.

        ``id="best"`` (or a case variant the filesystem opens as
        ``runs/best``) loads the run `NNRun.best_id` names, in the symlink
        and the ``best/POINTER.txt`` layout alike, and raises
        ``FileNotFoundError`` when no run holds the pointer, as for an
        absent run."""
        return NNRun._load(id, root)

    @staticmethod
    def best_id(root: Optional[str] = None) -> Optional[str]:
        """The id of the run ``runs/best`` points at, or ``None`` when no run
        holds the pointer (it is absent, or names no run: a deleted run, a
        dot-name, the pointer itself, or a directory without ``run.yaml``,
        by the rule `NNRun.all` uses). Reads both layouts: the symlink, and the
        ``best/POINTER.txt`` file written where symlinks are unavailable
        (Windows without developer mode). Reads only the pointer; load the
        run with `NNRun.load` and its checkpoints by this id."""
        runs_root = _runs_root(root)
        id = _read_best_pointer(os.path.join(runs_root, _BEST_POINTER))
        return id if id is not None and _is_run_entry(runs_root, id) else None

    @staticmethod
    def _load(
        id: str,
        root: Optional[str] = None,
        *,
        records: bool = True,
        committed_epoch: Any = _COMPUTE,
        sidecars: bool = True,
    ) -> NNRun:
        # ``sidecars=False`` (the runs/best election) reads neither
        # metadata.yaml nor provenance: the run loads without them.

        # Reject path-traversal identifiers before joining; see
        # `_validate_run_id` for the threat model. Internal callers pass
        # md5 hex (always safe), so this is a defense-in-depth guard on
        # the public API surface.
        resolved = _resolve_run_id(id, root)
        if resolved is None:
            raise _no_best_pointer(root)
        id = resolved
        run_path = os.path.join(_runs_root(root), id)
        yaml_path = os.path.join(run_path, "run.yaml")

        with open(yaml_path, encoding="utf-8") as f:
            # safe_load — never FullLoader. NNRun.state() is a plain dict
            # of primitive types (strings / ints / floats / lists / nested
            # dicts), so safe_load round-trips it losslessly. Using
            # FullLoader would let a tampered or attacker-supplied
            # run.yaml instantiate arbitrary Python objects via the
            # `!!python/object/...` tag — defense-in-depth even though
            # the file is normally application-written. Matches the
            # safe_dump/safe_load pair the sibling metadata.yaml has
            # always used (see seeding.py's "yaml.safe_load-compatible"
            # comment for the metadata round-trip).
            rep = yaml.safe_load(f)
        if not isinstance(rep, dict):
            # An empty / truncated-to-zero file safe_loads to None and
            # would otherwise die on rep.get(...) with no file context.
            raise ValueError(f"malformed run.yaml at {yaml_path}: expected a mapping, got {type(rep).__name__}")

        journal = _JournalReader(os.path.join(run_path, HISTORY_DIR)) if has_journal(run_path) else None
        idps: list[NNIterationDataPoint] = []
        if journal is None:
            idps = _read_run_idps(run_path)  # round-trip floats: the history as it was trained

        if committed_epoch is _COMPUTE:
            committed_epoch = _committed_epoch(id, run_path, root)
        if journal is None and committed_epoch is not None:
            idps = [idp for idp in idps if idp.epoch_idx <= committed_epoch]
        if journal is not None and records:
            # FEAT-036: only the committed tail, from the chunks holding it.
            idps = journal.tail(journal.retention, committed_epoch)

        try:
            # Lazy import for trainer params — keeps `nnx.nn.params`
            # importable without dragging the trainer subpackage in, and
            # avoids a cycle if anything in `nnx.trainer` ever needs to
            # import NNRun.
            trainer_state = rep.get("trainer")
            if trainer_state is not None:
                from ...trainer.params import NNTrainerParams

                trainer = NNTrainerParams.from_state(trainer_state)
            else:
                trainer = None

            model = NNModelParams.from_state(rep["model"])
            metadata = _read_metadata(os.path.join(run_path, "metadata.yaml")) if sidecars else None
            return NNRun(
                # resolve_from_state: a TRANSFORMER run's net params must
                # come back as NNTransformerParams, not be downgraded to
                # NNParams. Registered / runtime modules (FEAT-006) have none.
                net=NNParams.resolve_from_state(rep["net"]) if model.builtin else None,
                train=NNTrainParams.from_state(rep["train"]),
                model=model,
                trainer=trainer,
                salt=rep.get("salt"),
                transforms=tuple(NNCheckpointTransform.from_state(item) for item in rep.get("transforms") or ()),
                objective=rep.get("objective"),
                idps=idps,
                resume_status=_load_resume_status(metadata),
                precision=_load_precision(metadata),
                compile=_load_compile(metadata),
                provenance=_load_provenance_tolerantly(id, root) if sidecars else None,
                # realpath: a run loaded through runs/best keeps its own journal.
                history=os.path.realpath(journal.directory) if journal is not None else None,
            )
        except KeyError as e:
            # A hand-edited / truncated run.yaml otherwise surfaces as a
            # bare KeyError with no file context.
            raise ValueError(f"malformed run.yaml at {yaml_path}: missing key {e}") from e

    @staticmethod
    def all(root: Optional[str] = None) -> list[NNRun]:
        """List every saved NNRun under the runs root, skipping the `best`
        pointer and a stale `best.tmp` left by an interrupted repoint.
        Returns [] when the runs/ directory doesn't exist yet. Non-directory
        entries (stray files, .DS_Store), dot-names and directories without
        run.yaml (a leftover from an aborted experiment) are filtered out so
        they don't trigger spurious NNRun.load failures. A run interrupted
        before its first commit loads with an empty history."""
        runs_root = _runs_root(root)
        if not os.path.isdir(runs_root):
            return []
        return [NNRun.load(id=entry, root=root) for entry in os.listdir(runs_root) if _is_run_entry(runs_root, entry)]
