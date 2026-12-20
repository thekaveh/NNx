"""An interrupted save_pretrained never leaves a truncated weights file under its final name."""

from __future__ import annotations

import os
import stat
import tempfile

import pytest

from tests.test_hub_mixin import _tiny_model  # skips this module when safetensors is absent


def test_failed_weights_write_leaves_no_partial_or_final_file(tmp_path, monkeypatch):
    import safetensors.torch

    model = _tiny_model()

    def interrupted_save(tensors, path):
        with open(path, "wb") as handle:  # a partial write, then the failure
            handle.write(b"truncated")
        raise OSError("disk full")

    monkeypatch.setattr(safetensors.torch, "save_file", interrupted_save)
    with pytest.raises(OSError, match="disk full"):
        model.save_pretrained(str(tmp_path))
    names = set(os.listdir(tmp_path))
    assert "model.safetensors" not in names
    assert not any(name.endswith(".partial") for name in names)


def test_successful_save_leaves_only_the_final_files(tmp_path):
    _tiny_model().save_pretrained(str(tmp_path))
    names = set(os.listdir(tmp_path))
    assert "model.safetensors" in names
    assert not any(name.endswith(".partial") for name in names)


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
def test_exported_files_keep_the_mode_a_plain_write_gives(tmp_path):
    _tiny_model().save_pretrained(str(tmp_path))
    reference = tmp_path / "reference.txt"
    reference.write_text("x", encoding="utf-8")
    expected = stat.S_IMODE(reference.stat().st_mode)
    # config.json is written through the atomic writer, which must not leave mkstemp's 0600.
    assert stat.S_IMODE((tmp_path / "config.json").stat().st_mode) == expected


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
@pytest.mark.parametrize(("umask", "expected"), [(0o022, 0o644), (0o027, 0o640)], ids=["umask-022", "umask-027"])
def test_a_fresh_save_gives_the_weights_the_mode_of_their_sibling_files(tmp_path, umask, expected):
    """FIX-182: safetensors renames its own 0600 temporary file over the reserved partial, so a fresh
    model.safetensors was private beside readable config.json, manifest and README.md."""
    old = os.umask(umask)
    try:
        _tiny_model().save_pretrained(str(tmp_path / "hub"))
    finally:
        os.umask(old)
    modes = {entry.name: stat.S_IMODE(entry.stat().st_mode) for entry in (tmp_path / "hub").iterdir()}
    assert modes == {
        "README.md": expected,
        "config.json": expected,
        "model.safetensors": expected,
        "nnx_hub_manifest.json": expected,
    }


def test_a_failed_export_state_dict_leaves_the_previous_file_intact(tmp_path, monkeypatch):
    """export_state_dict writes beside its target and renames only a finished file, so a failed export
    keeps the earlier one at that path and leaves no temporary file behind."""
    import torch

    model = _tiny_model()
    target = tmp_path / "weights.pt"
    model.export_state_dict(str(target))
    previous = target.read_bytes()

    def interrupted_save(obj, path, *args, **kwargs):
        with open(path, "wb") as handle:  # a partial write, then the failure
            handle.write(b"truncated")
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", interrupted_save)
    with pytest.raises(OSError, match="disk full"):
        model.export_state_dict(str(target))
    assert target.read_bytes() == previous
    assert os.listdir(tmp_path) == ["weights.pt"]


def test_an_export_state_dict_round_trips_after_the_atomic_write(tmp_path):
    import torch

    model = _tiny_model()
    target = model.export_state_dict(str(tmp_path / "weights.pt"))
    loaded = torch.load(target, weights_only=True)
    for key, value in model.net.state_dict().items():
        assert torch.equal(loaded[key], value), key


def _record_opens(monkeypatch) -> list[tuple[str, int]]:
    """Every os.open of the test as (path, flags), as nnx.nn.params.nn_run sees it."""
    import nnx.nn.params.nn_run as nn_run

    opened: list[tuple[str, int]] = []
    real_open = nn_run.os.open

    def spy(path, flags, *args, **kwargs):
        opened.append((os.fspath(path), flags))
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(nn_run.os, "open", spy)
    return opened


def _flush_opens_of_partials(opened: list[tuple[str, int]]) -> list[int]:
    """The flags of every reopening of a ``.partial`` file: not its creation (O_CREAT), which mkstemp does
    read-write anyway, but the open the flush makes."""
    return [flags for path, flags in opened if path.endswith(".partial") and not flags & os.O_CREAT]


def test_a_committed_export_is_flushed_through_a_writable_descriptor(tmp_path, monkeypatch):
    """Windows' fsync fails a read-only handle with EBADF, which the flush tolerated: the export was renamed
    into place unflushed."""
    opened = _record_opens(monkeypatch)
    _tiny_model().export_state_dict(str(tmp_path / "weights.pt"))
    flushes = _flush_opens_of_partials(opened)
    assert flushes and all(flags & os.O_RDWR for flags in flushes)


def test_hub_weights_are_flushed_through_a_writable_descriptor(tmp_path, monkeypatch):
    opened = _record_opens(monkeypatch)
    _tiny_model().save_pretrained(str(tmp_path / "hub"))
    flushes = _flush_opens_of_partials(opened)
    assert flushes and all(flags & os.O_RDWR for flags in flushes)


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
def test_a_resave_keeps_the_mode_of_the_files_it_replaces(tmp_path):
    """The save is staged and moved in, so an existing file's mode was lost; it is kept."""
    names = ("config.json", "model.safetensors", "nnx_hub_manifest.json")
    old = os.umask(0o022)  # a fresh file gives 0644, so a kept 0640 is visible
    try:
        _tiny_model().save_pretrained(str(tmp_path))
        for name in names:
            os.chmod(tmp_path / name, 0o600)
        _tiny_model().save_pretrained(str(tmp_path))
    finally:
        os.umask(old)
    for name in names:
        assert stat.S_IMODE((tmp_path / name).stat().st_mode) == 0o600, name


# --- FIX-213: the save is staged inside the directory save_directory resolves to ---

_HUB_FILES = ["README.md", "config.json", "model.safetensors", "nnx_hub_manifest.json"]


@pytest.mark.parametrize(
    "through_symlink",
    [
        False,
        pytest.param(True, marks=pytest.mark.skipif(os.name == "nt", reason="creating a symlink needs a privilege")),
    ],
    ids=["directory", "symlink"],
)
def test_save_pretrained_stages_inside_the_resolved_save_directory(tmp_path, monkeypatch, through_symlink):
    """FIX-213: the staging directory was created in save_directory's parent, and for a symlink in the link's
    parent, so a save into a mount point, or through a link to a directory on another filesystem, failed with
    EXDEV at the first move. It is created inside the directory the path resolves to, and every move stays there."""
    real = tmp_path / "elsewhere" / "real"
    if through_symlink:
        real.mkdir(parents=True)
        (tmp_path / "parent").mkdir()
        save_directory = tmp_path / "parent" / "hub"
        save_directory.symlink_to(real, target_is_directory=True)
    else:
        save_directory = real
    staged_in: list[str] = []
    renames: list[tuple[str, str]] = []
    real_mkdtemp, real_replace = tempfile.mkdtemp, os.replace

    def mkdtemp(*args, **kwargs):
        if kwargs.get("prefix") == ".nnx-hub-":
            staged_in.append(os.fspath(kwargs["dir"]))
        return real_mkdtemp(*args, **kwargs)

    def replace(src, dst, *args, **kwargs):
        renames.append((os.fspath(src), os.fspath(dst)))
        return real_replace(src, dst, *args, **kwargs)

    monkeypatch.setattr(tempfile, "mkdtemp", mkdtemp)
    monkeypatch.setattr(os, "replace", replace)
    _tiny_model().save_pretrained(str(save_directory))
    monkeypatch.undo()

    inside = str(real.resolve()) + os.sep
    assert staged_in == [str(real.resolve())]
    moved_in = sorted(os.path.basename(dst) for _, dst in renames if os.path.dirname(dst) + os.sep == inside)
    assert moved_in == _HUB_FILES
    assert all(src.startswith(inside) and dst.startswith(inside) for src, dst in renames)
    assert sorted(os.listdir(real)) == _HUB_FILES
    if through_symlink:
        assert save_directory.is_symlink()  # the link is kept: the files went into the directory it names
        assert os.listdir(tmp_path / "parent") == ["hub"]


# --- FIX-225: a file of the save that is not a regular file ---------------------------------------


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="this platform has no FIFOs")
def test_a_fifo_where_a_hub_file_goes_is_refused_before_any_file_moves(tmp_path):
    """The move loop renamed each staged file over whatever was at its name: a FIFO was replaced."""
    _tiny_model().save_pretrained(str(tmp_path))
    kept = {name: (tmp_path / name).read_bytes() for name in ("model.safetensors", "nnx_hub_manifest.json")}
    os.remove(tmp_path / "config.json")
    os.mkfifo(tmp_path / "config.json")
    with pytest.raises(OSError, match=r"is not a regular file \(a FIFO\)") as refused:
        _tiny_model().save_pretrained(str(tmp_path))
    assert refused.value.filename == str(tmp_path / "config.json")
    assert stat.S_ISFIFO(os.lstat(tmp_path / "config.json").st_mode)
    assert {name: (tmp_path / name).read_bytes() for name in kept} == kept  # no file of the new save moved in
    assert sorted(os.listdir(tmp_path)) == ["README.md", "config.json", "model.safetensors", "nnx_hub_manifest.json"]
