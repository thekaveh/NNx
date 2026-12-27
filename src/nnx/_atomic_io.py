"""Atomic, durable file writes (FEAT-071). Standard library only.

The one home of NNx's flush primitive (:func:`full_fsync`: ``F_FULLFSYNC``
where the platform has it, else ``os.fsync``), its directory and path
variants, the atomic text and bytes writers, and the partial-file protocol
(:func:`reserve_partial` / :func:`commit_partial` / :func:`discard_partial`,
or the :func:`partial_file` context manager), the staged-directory publisher
(:func:`publish_staged`) and the safetensors mode reset
(:func:`save_safetensors`). Tests patch
``nnx._atomic_io.full_fsync`` to see every flush except a run file's:
:func:`atomic_write_text` without ``full_flush`` calls ``os.fsync``
directly. Internal; not part of the public API.
"""

from __future__ import annotations

import contextlib
import errno
import io
import os
import secrets
import stat
import tempfile
from collections.abc import Callable, Collection, Iterator, Mapping
from typing import Any, Optional, Union

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None  # type: ignore[assignment]


# A flush the filesystem or descriptor does not support (FIX-030): tolerated.
# Anything else (EIO, ENOSPC, EDQUOT, ...) is a failed write and propagates.
UNSUPPORTED_FLUSH = frozenset(
    code
    for code in (errno.ENOTSUP, getattr(errno, "EOPNOTSUPP", None), errno.EINVAL, errno.ENOTTY, errno.EBADF)
    if code is not None
)


def full_fsync(fd: int) -> None:
    """Flush ``fd`` to stable storage (FIX-030): ``fcntl(fd, F_FULLFSYNC)``
    where the platform has it — on macOS ``fsync`` only reaches the drive's
    cache, which a power loss can drop — else ``os.fsync``. A filesystem that
    does not support ``F_FULLFSYNC`` falls back to ``os.fsync``, and one that
    supports neither does not fail the save; a real I/O error (``EIO``,
    ``ENOSPC``, ...) is raised, so a save never reports success over it."""
    full = getattr(fcntl, "F_FULLFSYNC", None)
    if fcntl is not None and full is not None:
        try:
            fcntl.fcntl(fd, full)
            return
        except OSError as error:
            if error.errno not in UNSUPPORTED_FLUSH:
                raise
    try:
        os.fsync(fd)
    except OSError as error:
        if error.errno not in UNSUPPORTED_FLUSH:
            raise


def fsync_directory(path: str) -> None:
    """Persist a rename: flush the directory (a no-op where unsupported —
    on Windows a directory cannot be opened); a real I/O error raises."""
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        full_fsync(fd)
    finally:
        os.close(fd)


def fsync_path(path: str) -> None:
    """Flush a written file (or a directory entry) to stable storage as a
    resume point's are (#552): a filesystem that cannot flush is tolerated,
    a real I/O error (``EIO``, ...) raises before the epoch is published."""

    try:
        # A file is opened for writing: Windows' fsync needs a writable handle.
        fd = os.open(path, os.O_RDONLY if os.path.isdir(path) else os.O_RDWR)
    except FileNotFoundError:
        return  # never written (the index of a migration with no records): nothing to flush
    except OSError:
        if os.path.isdir(path):
            return  # a directory is not openable on Windows: nothing to flush
        raise  # a file that cannot be reopened (EACCES, EIO, ...) was never flushed
    try:
        full_fsync(fd)
    finally:
        os.close(fd)


def atomic_write_text(
    path: Union[str, os.PathLike[str]],
    content: str,
    *,
    plain_mode: bool = False,
    full_flush: bool = False,
) -> None:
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
    bits before the rename, so a re-export never widens them; it refuses a
    destination that is not a regular file (:func:`refuse_non_regular`)
    before anything is written, as every export does. The temporary
    file is flushed with ``os.fsync``, the policy of run files, which a later
    directory flush before LAST takes to stable storage (#552).
    ``full_flush=True`` (a standalone artifact that no later flush covers)
    flushes it with ``F_FULLFSYNC`` on macOS instead (``full_fsync``).
    """
    path = os.fspath(path)
    if plain_mode:
        refuse_non_regular(path)
    directory = os.path.dirname(os.path.abspath(path))
    prefix = f".{os.path.basename(path)}."
    committed = False
    tmp = ""
    try:
        if plain_mode:
            raw, tmp = create_exclusive(directory, prefix, "")
        else:
            fd, tmp = tempfile.mkstemp(prefix=prefix, dir=directory)
            try:
                raw = io.FileIO(fd, "w", closefd=True)
            except BaseException:
                quietly(os.close, fd)  # FileIO never took ownership of the descriptor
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
                    # (full_fsync tolerates the same unsupported-flush errors and raises any other).
                    full_fsync(raw.fileno())
                else:
                    try:
                        os.fsync(raw.fileno())
                    except OSError as error:
                        # fsync isn't supported on every filesystem (e.g., some
                        # network mounts): the atomic rename is still useful
                        # without it. Any other error is a failed write.
                        if error.errno not in UNSUPPORTED_FLUSH:
                            raise
            except BaseException:
                quietly(f.close)
                raise
            f.close()
        finally:
            # Idempotent: FileIO releases the descriptor at most once, even
            # when the text wrapper's close raised part-way.
            quietly(raw.close)
        if plain_mode:
            existing = destination_mode(path)
            if existing is not None:
                os.chmod(tmp, existing)
        os.replace(tmp, path)
        committed = True
    except BaseException:
        if not committed:
            # Still ours: the rename did not happen.
            quietly(os.unlink, tmp)
        raise


def create_exclusive(directory: str, prefix: str, suffix: str) -> tuple[io.FileIO, str]:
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


def destination_mode(path: str) -> Optional[int]:
    """The permission bits of the regular file at ``path`` (followed through a
    symlink), or ``None`` when there is none: a writer replacing it gives its
    new file these bits, so a re-export never widens what the user set."""
    try:
        status = os.stat(path)
    except (FileNotFoundError, NotADirectoryError):
        return None
    return stat.S_IMODE(status.st_mode) if stat.S_ISREG(status.st_mode) else None


# What a destination that is not a regular file is called in refuse_non_regular's message.
_NOT_REGULAR_KINDS = (
    (stat.S_ISDIR, "a directory"),
    (stat.S_ISFIFO, "a FIFO"),
    (stat.S_ISSOCK, "a socket"),
    (stat.S_ISCHR, "a character device"),
    (stat.S_ISBLK, "a block device"),
)


def refuse_non_regular(path: Union[str, os.PathLike[str]]) -> None:
    """Raise ``OSError`` when ``path`` exists and NNx must not replace it
    (FIX-225). A writer renames its finished file onto its destination, so the
    destination may be absent, a regular file, or a symlink to a regular file
    or to nothing: the rename replaces the link and never writes its target.
    Anything else is refused: a directory (``IsADirectoryError``, errno
    ``EISDIR``), a FIFO, a socket or a device node (errno ``EINVAL``), or a
    symlink to one of these. The error's ``filename`` is ``path``."""
    path = os.fspath(path)
    try:
        status = os.lstat(path)
    except (FileNotFoundError, NotADirectoryError):
        return
    through_link = stat.S_ISLNK(status.st_mode)
    if through_link:
        try:
            status = os.stat(path)
        except (FileNotFoundError, NotADirectoryError):
            return  # a link to nothing is replaced like a link to a regular file
    if stat.S_ISREG(status.st_mode):
        return
    kind = next((name for test, name in _NOT_REGULAR_KINDS if test(status.st_mode)), "a special file")
    raise OSError(
        errno.EISDIR if stat.S_ISDIR(status.st_mode) else errno.EINVAL,
        f"the destination exists and is not a regular file ({'a symlink to ' if through_link else ''}{kind}); "
        "NNx replaces only a regular file or a symlink to one",
        path,
    )


def reserve_partial(path: str) -> str:
    """An empty, uniquely named file beside ``path``, for a writer to fill
    before :func:`commit_partial` renames it onto ``path`` (the same
    filesystem, so the rename is atomic). A ``path`` that is not a regular
    file is refused first (:func:`refuse_non_regular`), before anything is
    created."""
    refuse_non_regular(path)
    directory = os.path.dirname(os.path.abspath(path))
    # Created as a plain write of ``path`` creates a file: the umask in force now applies.
    raw, partial = create_exclusive(directory, f".{os.path.basename(path)}.", ".partial")
    raw.close()
    return partial


def fsync_file(path: str) -> None:
    """Flush the file at ``path`` to stable storage (through a writable
    descriptor: Windows' fsync needs one, and fails a read-only handle with
    ``EBADF``, which the flush would tolerate as unsupported). The file is one
    NNx just wrote; an error opening it propagates."""
    fd = os.open(path, os.O_RDWR | getattr(os, "O_BINARY", 0))
    try:
        full_fsync(fd)
    finally:
        os.close(fd)


def commit_partial(partial: str, path: str) -> None:
    """Rename the finished ``partial`` onto ``path``, after flushing it to stable
    storage. It keeps the partial's mode (:func:`reserve_partial` creates it
    with the umask in force; a writer that renames its own file over the
    partial, as ``safetensors.save_file`` does, leaves that file's mode, which
    the caller resets), unless ``path`` is an existing file: then it takes
    that file's permission bits, so a re-export never widens them. The flush
    comes first, because it opens the partial for writing: a read-only
    ``path`` is replaced and stays read-only (FIX-224). On Windows
    ``os.replace`` cannot replace a read-only file, so that rename still
    fails there. A ``path`` that is not a regular file is refused
    (:func:`refuse_non_regular`), also one that appeared after the partial
    was reserved. A failure before the rename leaves ``path`` untouched; the
    caller discards ``partial`` (:func:`discard_partial`)."""
    refuse_non_regular(path)
    fsync_file(partial)
    existing = destination_mode(path)
    if existing is not None:
        os.chmod(partial, existing)
    os.replace(partial, path)


def discard_partial(partial: str) -> None:
    """Remove a partial file a failed write left behind (if it still exists)."""
    with contextlib.suppress(OSError):
        os.unlink(partial)


def quietly(fn, *args) -> None:
    """Run a cleanup step without letting its failure replace the exception
    that is already propagating."""
    try:
        fn(*args)
    except BaseException:
        pass


def atomic_write_bytes(path: Union[str, os.PathLike[str]], data: bytes, *, durable: bool = True) -> None:
    """Write ``data`` to ``path`` atomically: an owned temporary file beside
    it (mode 0600, as ``tempfile.mkstemp`` creates it), flushed with
    :func:`full_fsync` when ``durable``, then renamed onto ``path``. The
    temporary is removed if anything fails before the rename."""
    path = os.fspath(path)
    fd, temporary = tempfile.mkstemp(prefix=f".{os.path.basename(path)}.", dir=os.path.dirname(os.path.abspath(path)))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            if durable:
                handle.flush()
                full_fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        quietly(os.remove, temporary)
        raise


@contextlib.contextmanager
def partial_file(path: Union[str, os.PathLike[str]]) -> Iterator[str]:
    """A reserved partial file beside ``path`` for the caller to write
    (:func:`reserve_partial`). It is committed onto ``path`` when the block
    ends normally (:func:`commit_partial`: flushed, then renamed) and
    discarded when the block raises (:func:`discard_partial`)."""
    path = os.fspath(path)
    partial = reserve_partial(path)
    try:
        yield partial
        commit_partial(partial, path)
    except BaseException:
        discard_partial(partial)
        raise


def save_safetensors(
    save_file: Callable[..., Any],
    tensors: Mapping[str, Any],
    path: str,
    metadata: Optional[Mapping[str, str]] = None,
) -> None:
    """Write ``tensors`` over the existing file ``path`` with ``save_file``
    and give the result the mode ``path`` had (FIX-226). ``save_file`` is
    ``safetensors.torch.save_file``, passed in because this module imports
    the standard library only: it renames its own 0600 temporary file over
    ``path``, which would leave the weights private beside files that got
    the mode a plain write gives. The caller creates ``path`` first, as a
    plain write does (:func:`reserve_partial`, or ``open(path, "xb")``).
    ``metadata`` is passed on only when given."""
    mode = stat.S_IMODE(os.stat(path).st_mode)
    if metadata is None:
        save_file(tensors, path)
    else:
        save_file(tensors, path, metadata=metadata)
    os.chmod(path, mode)


def publish_staged(
    staging: str,
    target: str,
    *,
    order: Optional[Mapping[str, int]] = None,
    skip: Collection[str] = (),
) -> None:
    """Move every file a writer left in the directory ``staging`` into the
    directory ``target``, under its own name (FIX-226). Names in ``skip``
    stay in ``staging``. The files move sorted by name, then by ``order``
    (a name it lacks counts as 0), so the names with the highest numbers
    move last. Every destination is checked before the first move
    (:func:`refuse_non_regular`), so nothing moves when one is refused. Each
    file is then flushed, given the permission bits of the file it replaces
    and renamed (:func:`commit_partial`), and ``target`` is flushed after the
    last rename (:func:`fsync_directory`). ``staging`` must be on
    ``target``'s filesystem. The moves are not one atomic step: a failure
    between two renames leaves the files that already moved. ``staging``
    itself is left for the caller to remove."""
    ranks = order or {}
    names = sorted((name for name in sorted(os.listdir(staging)) if name not in skip), key=lambda n: ranks.get(n, 0))
    for name in names:
        refuse_non_regular(os.path.join(target, name))
    for name in names:
        commit_partial(os.path.join(staging, name), os.path.join(target, name))
    fsync_directory(target)
