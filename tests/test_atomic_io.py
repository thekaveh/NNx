"""FEAT-071: nnx._atomic_io, the standard-library-only home of NNx's atomic writes."""

from __future__ import annotations

import ast
import errno
import os
import stat
import sys

import pytest

import nnx._atomic_io as atomic_io
import nnx.history as history
import nnx.nn.params.nn_checkpoint as nn_checkpoint
import nnx.nn.params.nn_run as nn_run


def test_atomic_io_imports_only_the_standard_library():
    with open(atomic_io.__file__, encoding="utf-8") as handle:
        tree = ast.parse(handle.read())
    roots = {
        alias.name.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names
    }
    roots |= {
        node.module.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module and node.level == 0
    }
    assert not any(isinstance(node, ast.ImportFrom) and node.level for node in ast.walk(tree))
    assert roots - {"__future__"} <= set(sys.stdlib_module_names), roots


def test_every_old_name_reaches_the_one_flush_seam(tmp_path, monkeypatch):
    flushed: list[int] = []
    real = atomic_io.full_fsync
    monkeypatch.setattr(atomic_io, "full_fsync", lambda fd: (flushed.append(fd), real(fd))[1])
    target = tmp_path / "f.txt"
    nn_run._atomic_write_text(str(target), "x", full_flush=True)  # a standalone artifact: full_fsync (FIX-115 (#872))
    nn_run._fsync_file(str(target))
    history._fsync_path(str(target))
    nn_checkpoint._fsync_directory(str(tmp_path))
    with open(target, "rb") as handle:
        nn_checkpoint._full_fsync(handle.fileno())
    assert len(flushed) == (5 if os.name != "nt" else 4)  # Windows cannot open a directory to flush it


def test_atomic_write_bytes_replaces_or_keeps_the_previous_file(tmp_path, monkeypatch):
    target = tmp_path / "chunk.bin"
    atomic_io.atomic_write_bytes(target, b"one", durable=False)
    assert target.read_bytes() == b"one" and os.listdir(tmp_path) == ["chunk.bin"]
    if os.name != "nt":
        assert target.stat().st_mode & 0o777 == 0o600

    def refuse(*args):
        raise OSError("rename refused")

    monkeypatch.setattr(atomic_io.os, "replace", refuse)
    with pytest.raises(OSError, match="rename refused"):
        atomic_io.atomic_write_bytes(target, b"two")
    assert target.read_bytes() == b"one" and os.listdir(tmp_path) == ["chunk.bin"]


def test_partial_file_commits_on_success_and_discards_on_error(tmp_path):
    target = tmp_path / "model.bin"
    with atomic_io.partial_file(target) as partial:
        assert os.path.dirname(partial) == str(tmp_path) and partial.endswith(".partial")
        with open(partial, "wb") as handle:
            handle.write(b"new")
    assert target.read_bytes() == b"new" and os.listdir(tmp_path) == ["model.bin"]
    with pytest.raises(RuntimeError, match="writer failed"):
        with atomic_io.partial_file(target) as partial:
            with open(partial, "wb") as handle:
                handle.write(b"half")
            raise RuntimeError("writer failed")
    assert target.read_bytes() == b"new" and os.listdir(tmp_path) == ["model.bin"]


def test_the_core_writers_call_atomic_io_through_its_module(tmp_path, monkeypatch):
    """FEAT-072: nn_checkpoint, nn_run, history and bundles write through
    nnx._atomic_io, and history imports no atomic helper in a function."""
    import inspect

    import nnx.bundles as bundles

    source = inspect.getsource(history)
    assert "import _atomic_write_text" not in source and "import _quietly" not in source
    assert "import _fsync_directory" not in source and "import _full_fsync" not in source
    assert "import _full_fsync" not in inspect.getsource(bundles)
    written = []
    real = atomic_io.atomic_write_text
    monkeypatch.setattr(
        atomic_io, "atomic_write_text", lambda path, text, **kw: (written.append(path), real(path, text, **kw))[1]
    )
    nn_checkpoint._write_manifest(str(tmp_path / "LAST.pt"), {"format": "nnx.resume-point/1"})
    assert written == [str(tmp_path / "LAST.pt.manifest.json")]
    assert (tmp_path / "LAST.pt.manifest.json").read_text(encoding="utf-8") == '{\n "format": "nnx.resume-point/1"\n}'


def test_no_module_imports_the_atomic_writer_from_nn_run_any_more():
    """FEAT-073: every writer imports nnx._atomic_io at module top, and no
    module outside nn_run imports nn_run's atomic or partial-file names."""
    import pathlib

    import nnx

    root = pathlib.Path(nnx.__file__).parent
    names = ("_atomic_write_text", "_fsync_file", "_reserve_partial", "_commit_partial", "_discard_partial")
    hits = [
        f"{path.relative_to(root)}:{number}"
        for path in root.rglob("*.py")
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if "nn_run import" in line and any(name in line for name in names)
    ]
    assert hits == []


# --- FIX-224: commit_partial over a read-only file -----------------------------------------------


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
def test_commit_partial_flushes_the_partial_before_it_takes_the_destinations_mode(tmp_path, monkeypatch):
    """The flush opens the partial for writing, so it comes before the chmod to the destination's bits."""
    target = tmp_path / "model.onnx"
    target.write_bytes(b"old")
    target.chmod(0o640)
    partial = atomic_io.reserve_partial(str(target))
    os.chmod(partial, 0o600)
    modes_when_flushed: list[int] = []
    real = atomic_io.full_fsync

    def recording_flush(fd: int) -> None:
        modes_when_flushed.append(stat.S_IMODE(os.fstat(fd).st_mode))
        real(fd)

    monkeypatch.setattr(atomic_io, "full_fsync", recording_flush)
    atomic_io.commit_partial(partial, str(target))
    assert modes_when_flushed == [0o600]  # flushed while it still had its own mode
    assert stat.S_IMODE(target.stat().st_mode) == 0o640 and os.listdir(tmp_path) == ["model.onnx"]


@pytest.mark.skipif(
    not hasattr(os, "geteuid") or os.geteuid() == 0, reason="root opens a read-only file for writing; POSIX modes"
)
def test_commit_partial_replaces_a_read_only_file_and_keeps_its_mode(tmp_path):
    """Over a 0444 file the partial was made read-only first, and the flush then failed with a
    ``PermissionError`` that named the hidden partial."""
    target = tmp_path / "model.onnx"
    target.write_bytes(b"old")
    target.chmod(0o444)
    partial = atomic_io.reserve_partial(str(target))
    with open(partial, "wb") as handle:
        handle.write(b"new")
    atomic_io.commit_partial(partial, str(target))
    assert target.read_bytes() == b"new"
    assert stat.S_IMODE(target.stat().st_mode) == 0o444
    assert os.listdir(tmp_path) == ["model.onnx"]


# --- FIX-225: a destination that is not a regular file -------------------------------------------

_NOT_REGULAR = "the destination exists and is not a regular file"
_needs_fifo = pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="this platform has no FIFOs")


def _write(partial: str) -> None:
    with open(partial, "wb") as handle:
        handle.write(b"new")


@_needs_fifo
def test_a_fifo_at_the_destination_is_refused_before_anything_is_written(tmp_path):
    """A FIFO (or a socket or device node) at the path was renamed over: the node was gone and a regular file
    took its place. It is refused before a partial file or a staging directory is created."""
    target = tmp_path / "model.bin"
    os.mkfifo(target)
    message = rf"{_NOT_REGULAR} \(a FIFO\); NNx replaces only a regular file or a symlink to one"
    with pytest.raises(OSError, match=message) as refused:
        with atomic_io.partial_file(target) as partial:
            _write(partial)
    assert refused.value.errno == errno.EINVAL and refused.value.filename == str(target)
    with pytest.raises(OSError, match=message):
        nn_run._reserve_export_dir(str(target))  # to_onnx and netron_export stage through it
    assert stat.S_ISFIFO(os.lstat(target).st_mode)
    assert os.listdir(tmp_path) == ["model.bin"]


@_needs_fifo
def test_commit_partial_refuses_a_fifo_that_appeared_after_the_reservation(tmp_path):
    target = tmp_path / "model.bin"
    partial = atomic_io.reserve_partial(str(target))
    _write(partial)
    os.mkfifo(target)
    with pytest.raises(OSError, match=rf"{_NOT_REGULAR} \(a FIFO\)"):
        atomic_io.commit_partial(partial, str(target))
    assert stat.S_ISFIFO(os.lstat(target).st_mode)
    assert os.path.exists(partial)  # the caller discards it, as after any failed commit


@_needs_fifo
def test_a_symlink_to_a_fifo_is_refused(tmp_path):
    os.mkfifo(tmp_path / "pipe")
    target = tmp_path / "model.bin"
    target.symlink_to("pipe")
    with pytest.raises(OSError, match=rf"{_NOT_REGULAR} \(a symlink to a FIFO\)"):
        with atomic_io.partial_file(target) as partial:
            _write(partial)
    assert target.is_symlink() and stat.S_ISFIFO(os.lstat(tmp_path / "pipe").st_mode)
    assert sorted(os.listdir(tmp_path)) == ["model.bin", "pipe"]


@_needs_fifo
def test_a_text_file_the_user_names_never_replaces_a_fifo(tmp_path):
    """The artifact ``save`` methods and the CSV, JSONL and report writers follow the exports' rule."""
    pipe = tmp_path / "policy.json"
    os.mkfifo(pipe)
    with pytest.raises(OSError, match=rf"{_NOT_REGULAR} \(a FIFO\)") as refused:
        atomic_io.atomic_write_text(pipe, "{}", plain_mode=True)
    assert refused.value.filename == str(pipe)
    assert stat.S_ISFIFO(os.lstat(pipe).st_mode) and os.listdir(tmp_path) == ["policy.json"]


@pytest.mark.skipif(os.name == "nt", reason="creating a symlink needs a privilege")
def test_a_symlink_to_a_regular_file_is_replaced_and_its_target_kept(tmp_path):
    """The rule every NNx writer follows (FIX-116): the link becomes a regular file, its target is not written."""
    real = tmp_path / "real.bin"
    real.write_bytes(b"original")
    target = tmp_path / "model.bin"
    target.symlink_to("real.bin")
    with atomic_io.partial_file(target) as partial:
        _write(partial)
    assert not target.is_symlink() and target.read_bytes() == b"new"
    assert real.read_bytes() == b"original"
    dangling = tmp_path / "other.bin"  # a link whose target is missing is replaced the same way
    dangling.symlink_to("missing.bin")
    with atomic_io.partial_file(dangling) as partial:
        _write(partial)
    assert not dangling.is_symlink() and dangling.read_bytes() == b"new"
    assert sorted(os.listdir(tmp_path)) == ["model.bin", "other.bin", "real.bin"]


def test_a_directory_at_the_destination_is_refused_before_anything_is_written(tmp_path):
    """The rename onto a directory failed only after the whole file had been written beside it."""
    target = tmp_path / "model.bin"
    target.mkdir()
    with pytest.raises(IsADirectoryError, match=rf"{_NOT_REGULAR} \(a directory\)") as refused:
        with atomic_io.partial_file(target) as partial:
            _write(partial)
    assert refused.value.errno == errno.EISDIR and refused.value.filename == str(target)
    assert os.listdir(tmp_path) == ["model.bin"] and os.listdir(target) == []


@pytest.mark.parametrize(
    ("file_type", "kind"),
    [(stat.S_IFCHR, "a character device"), (stat.S_IFBLK, "a block device"), (stat.S_IFSOCK, "a socket")],
    ids=["character-device", "block-device", "socket"],
)
def test_a_device_or_socket_is_refused_by_its_kind(tmp_path, monkeypatch, file_type, kind):
    """No device node or socket is created: ``os.lstat`` reports one at the path."""
    target = str(tmp_path / "node")
    with monkeypatch.context() as patched:
        patched.setattr(atomic_io.os, "lstat", lambda path: os.stat_result((file_type | 0o666, *([0] * 9))))
        with pytest.raises(OSError, match=rf"{_NOT_REGULAR} \({kind}\)") as refused:
            atomic_io.refuse_non_regular(target)
    assert refused.value.errno == errno.EINVAL and refused.value.filename == target
    assert os.listdir(tmp_path) == []


# --- FIX-226: one staged-directory publisher and one safetensors writer ---------------------------


def test_publish_staged_flushes_moves_and_keeps_modes(tmp_path, monkeypatch):
    """Every staged file is flushed, takes the mode of the file it replaces and is renamed into the target,
    in the given order; the target directory is flushed once, after the last move."""
    target = tmp_path / "out"
    staging = target / ".staging"
    staging.mkdir(parents=True)
    for name in ("b.bin", "a.bin", "config.json", "README.md", "manifest.json"):
        (staging / name).write_bytes(name.encode())
    (target / "a.bin").write_bytes(b"old")
    (target / "README.md").write_bytes(b"the user's card")
    if os.name != "nt":
        os.chmod(target / "a.bin", 0o600)
        os.chmod(staging / "a.bin", 0o700)
    events: list[tuple[str, str]] = []
    real_fsync_file, real_fsync_directory, real_replace = atomic_io.fsync_file, atomic_io.fsync_directory, os.replace

    def fsync_file(path):
        events.append(("flush", os.path.basename(path)))
        real_fsync_file(path)

    def fsync_directory(path):
        events.append(("flush-directory", os.fspath(path)))
        real_fsync_directory(path)

    def replace(src, dst, *args, **kwargs):
        events.append(("move", os.path.basename(dst)))
        return real_replace(src, dst, *args, **kwargs)

    monkeypatch.setattr(atomic_io, "fsync_file", fsync_file)
    monkeypatch.setattr(atomic_io, "fsync_directory", fsync_directory)
    monkeypatch.setattr(atomic_io.os, "replace", replace)
    atomic_io.publish_staged(
        str(staging), str(target), order={"config.json": 1, "manifest.json": 2}, skip={"README.md"}
    )
    monkeypatch.undo()

    moved = ["a.bin", "b.bin", "config.json", "manifest.json"]  # by name, then the ordered ones last
    assert events == [step for name in moved for step in (("flush", name), ("move", name))] + [
        ("flush-directory", str(target))
    ]
    assert {name: (target / name).read_bytes() for name in moved} == {name: name.encode() for name in moved}
    assert (target / "README.md").read_bytes() == b"the user's card"  # skipped: it stays in the staging directory
    assert os.listdir(staging) == ["README.md"]
    if os.name != "nt":
        assert stat.S_IMODE((target / "a.bin").stat().st_mode) == 0o600  # the replaced file's mode is kept


@_needs_fifo
def test_publish_staged_moves_nothing_when_one_destination_is_not_a_regular_file(tmp_path):
    target = tmp_path / "out"
    staging = target / ".staging"
    staging.mkdir(parents=True)
    for name in ("a.bin", "b.bin"):
        (staging / name).write_bytes(b"new")
    os.mkfifo(target / "b.bin")
    with pytest.raises(OSError, match=rf"{_NOT_REGULAR} \(a FIFO\)"):
        atomic_io.publish_staged(str(staging), str(target))
    assert sorted(os.listdir(target)) == [".staging", "b.bin"]  # a.bin, first in order, did not move
    assert sorted(os.listdir(staging)) == ["a.bin", "b.bin"]


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
def test_save_safetensors_gives_the_file_back_the_mode_it_had(tmp_path):
    """``safetensors.torch.save_file`` renames its own 0600 temporary file over its target."""
    path = tmp_path / "model.safetensors"
    path.write_bytes(b"")
    os.chmod(path, 0o700)
    calls: list[tuple] = []

    def save_file(tensors, filename, **kwargs):
        calls.append((tensors, filename, kwargs))
        temporary = f"{filename}.tmp"
        with open(os.open(temporary, os.O_WRONLY | os.O_CREAT, 0o600), "wb") as handle:
            handle.write(b"weights")
        os.replace(temporary, filename)

    atomic_io.save_safetensors(save_file, {"w": 1}, str(path))
    atomic_io.save_safetensors(save_file, {"w": 2}, str(path), metadata={"format": "pt"})
    assert calls == [({"w": 1}, str(path), {}), ({"w": 2}, str(path), {"metadata": {"format": "pt"}})]
    assert path.read_bytes() == b"weights" and stat.S_IMODE(path.stat().st_mode) == 0o700
