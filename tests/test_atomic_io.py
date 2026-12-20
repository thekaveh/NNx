"""FEAT-071: nnx._atomic_io, the standard-library-only home of NNx's atomic writes."""

from __future__ import annotations

import ast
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
