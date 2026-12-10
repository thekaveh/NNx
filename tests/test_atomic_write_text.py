"""FIX-025: ``_atomic_write_text`` cleans up its own temporary file.

The helper writes a same-directory ``mkstemp`` temp and renames it over the
destination. It used to unlink the temp only around ``os.replace``, so a
failure in ``fdopen`` / ``write`` / ``flush`` / close leaked a
``.<name>.XXXXXX`` file beside every run text file. Faults are injected at
the helper's own boundary (``os.fdopen`` / ``os.replace`` / ``os.unlink`` as
seen from ``nnx.nn.params.nn_run``).
"""

from __future__ import annotations

import errno
import os
import stat
import tempfile
import types
from unittest import mock

import pytest

import nnx._atomic_io as atomic_io
import nnx.nn.params.nn_run as nn_run
from nnx.nn.params.nn_run import _atomic_write_text


class Injected(Exception):
    pass


class _FileProxy:
    """Wrap the helper's real text file and fail one operation on demand."""

    def __init__(self, real, fail, error=None):
        self._real = real
        self._fail = fail
        self._error = error

    def _raise(self, op):
        raise self._error if self._error is not None else Injected(op)

    def write(self, text):
        if self._fail == "write":
            self._raise("write")
        return self._real.write(text)

    def flush(self):
        if self._fail == "flush":
            self._raise("flush")
        return self._real.flush()

    def close(self):
        if self._fail == "close":
            self._real.close()  # an OS-level close error still releases the fd
            self._raise("close")
        if self._fail == "close-unreleased":
            self._real.flush()
            self._raise("close-unreleased")  # the file object is left open
        return self._real.close()


def _inject(monkeypatch, fail, record, error=None):
    """Patch only the helper's boundary: ``tempfile.mkstemp`` (to observe the
    owned temp / descriptor), the ``io`` constructors it uses and
    ``os.replace``, as seen from ``nnx.nn.params.nn_run``."""
    import io
    from types import SimpleNamespace

    real_mkstemp = tempfile.mkstemp
    real_replace = os.replace

    def mkstemp(*args, **kwargs):
        fd, path = real_mkstemp(*args, **kwargs)
        record.update(fd=fd, tmp=path, dir=kwargs.get("dir"))
        record.setdefault("tmps", []).append(path)
        return fd, path

    def file_io(*args, **kwargs):
        if fail == "fileio":
            raise Injected("fileio")
        return io.FileIO(*args, **kwargs)

    def text_wrapper(*args, **kwargs):
        if fail == "wrapper":
            raise Injected("wrapper")
        return _FileProxy(io.TextIOWrapper(*args, **kwargs), fail, error)

    def replace(src, dst):
        if fail == "replace":
            raise Injected("replace")
        return real_replace(src, dst)

    monkeypatch.setattr(atomic_io.tempfile, "mkstemp", mkstemp)
    monkeypatch.setattr(
        atomic_io, "io", SimpleNamespace(FileIO=file_io, TextIOWrapper=text_wrapper, BufferedWriter=io.BufferedWriter)
    )
    monkeypatch.setattr(nn_run.os, "replace", replace)


_FAILURES = ["fileio", "wrapper", "write", "flush", "close", "close-unreleased", "replace"]


@pytest.mark.parametrize("existing", [True, False], ids=["existing", "absent"])
@pytest.mark.parametrize("fail", _FAILURES)
def test_failure_leaves_no_owned_temp_or_descriptor(tmp_path, monkeypatch, fail, existing):
    target = tmp_path / "run.yaml"
    if existing:
        target.write_bytes(b"old")
    sentinel = tmp_path / ".run.yaml.sentinel"  # somebody else's temp
    sentinel.write_bytes(b"unowned")
    record: dict = {}
    _inject(monkeypatch, fail, record)

    with pytest.raises(Injected, match=fail):
        _atomic_write_text(str(target), "new")

    assert not os.path.exists(record["tmp"])
    with pytest.raises(OSError) as info:
        os.fstat(record["fd"])
    assert info.value.errno == errno.EBADF
    assert sentinel.read_bytes() == b"unowned"
    if existing:
        assert target.read_bytes() == b"old"
    else:
        assert not target.exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
        [".run.yaml.sentinel"] + (["run.yaml"] if existing else [])
    )


@pytest.mark.parametrize("code", [errno.ENOTSUP, errno.EINVAL, errno.ENOTTY], ids=["ENOTSUP", "EINVAL", "ENOTTY"])
def test_atomic_text_success_utf8(tmp_path, monkeypatch, code):
    """A flush the filesystem does not support does not fail the write."""
    target = tmp_path / "run.yaml"
    target.write_bytes(b"old")
    monkeypatch.setattr(nn_run.os, "fsync", mock.Mock(side_effect=OSError(code, "fsync unsupported")))
    _atomic_write_text(str(target), "label: café\n")
    assert target.read_bytes() == "label: café\n".encode()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["run.yaml"]


@pytest.mark.parametrize("existing", [True, False], ids=["replace", "create"])
def test_a_real_flush_io_error_fails_the_write_before_the_rename(tmp_path, monkeypatch, existing):
    """#552: an EIO (a failing disk, an NFS write-back error) is a failed
    write: it raises, the destination keeps its content and no temp is left."""
    target = tmp_path / "journal.json"
    if existing:
        target.write_bytes(b"old")
    replace = mock.Mock(wraps=os.replace)
    monkeypatch.setattr(nn_run.os, "fsync", mock.Mock(side_effect=OSError(errno.EIO, "Input/output error")))
    monkeypatch.setattr(nn_run.os, "replace", replace)
    with pytest.raises(OSError) as caught:
        _atomic_write_text(str(target), "new")
    assert caught.value.errno == errno.EIO
    replace.assert_not_called()
    assert sorted(p.name for p in tmp_path.iterdir()) == (["journal.json"] if existing else [])
    if existing:
        assert target.read_bytes() == b"old"


def test_the_temp_is_flushed_before_it_is_renamed(tmp_path, monkeypatch):
    events = []
    real_fsync, real_replace = os.fsync, os.replace

    def fsync(fd):
        stat = os.fstat(fd)
        events.append(("flush", (stat.st_dev, stat.st_ino)))
        return real_fsync(fd)

    def replace(src, dst):
        stat = os.stat(src)
        events.append(("rename", (stat.st_dev, stat.st_ino)))
        return real_replace(src, dst)

    monkeypatch.setattr(nn_run.os, "fsync", fsync)
    monkeypatch.setattr(nn_run.os, "replace", replace)
    _atomic_write_text(str(tmp_path / "idps.csv"), "x")
    renamed = os.stat(tmp_path / "idps.csv")
    assert events == [("flush", (renamed.st_dev, renamed.st_ino)), ("rename", (renamed.st_dev, renamed.st_ino))]


def test_success_never_unlinks_the_renamed_temp_path(tmp_path, monkeypatch):
    unlink = mock.Mock(wraps=os.unlink)
    remove = mock.Mock(wraps=os.remove)
    monkeypatch.setattr(nn_run.os, "unlink", unlink)
    monkeypatch.setattr(nn_run.os, "remove", remove)
    _atomic_write_text(str(tmp_path / "run.yaml"), "x")
    unlink.assert_not_called()
    remove.assert_not_called()


@pytest.mark.parametrize("error", [KeyboardInterrupt(), Injected("write")], ids=["keyboard", "exception"])
@pytest.mark.parametrize("unlink_error", [OSError("unlink failed"), KeyboardInterrupt()], ids=["oserror", "interrupt"])
def test_cleanup_never_masks_the_first_exception(tmp_path, monkeypatch, error, unlink_error):
    record: dict = {}
    _inject(monkeypatch, "write", record, error=error)
    monkeypatch.setattr(nn_run.os, "unlink", mock.Mock(side_effect=unlink_error))
    with pytest.raises(type(error)) as info:
        _atomic_write_text(str(tmp_path / "run.yaml"), "new")
    assert info.value is error


def test_bare_filename_keeps_temp_in_destination_directory(tmp_path, monkeypatch):
    workdir = tmp_path / "work"
    workdir.mkdir()
    monkeypatch.chdir(workdir)
    # A private system temp dir: parallel workers (pytest-xdist) write to the shared one.
    system_tmp = tmp_path / "system-tmp"
    system_tmp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(system_tmp))
    before_system_tmp = set(os.listdir(tempfile.gettempdir()))
    record: dict = {}
    _inject(monkeypatch, "none", record)
    _atomic_write_text("run.yaml", "bare")
    assert os.path.realpath(record["dir"]) == os.path.realpath(workdir)
    assert (workdir / "run.yaml").read_text(encoding="utf-8") == "bare"
    assert set(os.listdir(tempfile.gettempdir())) - before_system_tmp == set()

    _inject(monkeypatch, "write", record)
    with pytest.raises(Injected):
        _atomic_write_text("run.yaml", "again")
    assert sorted(p.name for p in workdir.iterdir()) == ["run.yaml"]
    assert (workdir / "run.yaml").read_text(encoding="utf-8") == "bare"


# --- caller level --------------------------------------------------------------


def _tiny_run(tmp_path, monkeypatch, n_epochs=1):
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    from nnx import (
        Activations,
        Devices,
        Losses,
        Nets,
        NNModel,
        NNModelParams,
        NNOptimParams,
        NNParams,
        NNTrainParams,
        Optims,
    )

    monkeypatch.chdir(tmp_path)
    torch.manual_seed(0)
    loader = DataLoader(TensorDataset(torch.randn(8, 4), torch.randint(0, 2, (8,))), batch_size=4)
    model = NNModel(
        net_params=NNParams(input_dim=4, output_dim=2, hidden_dims=[4], dropout_prob=0.0, activation=Activations.RELU),
        params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )
    params = NNTrainParams(
        n_epochs=n_epochs,
        train_loader=loader,
        optim=NNOptimParams(name=Optims.ADAM, max_lr=1e-2, momentum=(0.9, 0.999), weight_decay=0.0),
    )
    return model, params


def _owned_temps_left(record):
    return [path for path in record.get("tmps", []) if os.path.exists(path)]


def test_nnrun_save_failure_preserves_files_and_leaves_no_temp(tmp_path, monkeypatch):
    model, params = _tiny_run(tmp_path, monkeypatch)
    run = model.train(params=params)
    run_dir = tmp_path / "runs" / run.id
    before = {name: (run_dir / name).read_bytes() for name in ("run.yaml", "metadata.yaml", "idps.csv")}
    record: dict = {}
    _inject(monkeypatch, "write", record)
    with pytest.raises(Injected):
        run.save()
    assert {name: (run_dir / name).read_bytes() for name in before} == before
    assert record["tmps"] and _owned_temps_left(record) == []


def test_writable_lease_failure_leaves_no_temp(tmp_path, monkeypatch):
    model, params = _tiny_run(tmp_path, monkeypatch)
    record: dict = {}
    _inject(monkeypatch, "flush", record)
    with pytest.raises(Injected):
        model.train(params=params)
    # The history-protocol marker is the lease's first text write.
    assert record["tmps"] and os.path.basename(record["tmps"][0]).startswith(".")
    assert _owned_temps_left(record) == []


def test_pointer_fallback_failure_preserves_pointer_and_leaves_no_temp(tmp_path, monkeypatch):
    best = tmp_path / "best"
    best.mkdir()
    (best / "POINTER.txt").write_text("runs/previous", encoding="utf-8")
    monkeypatch.setattr(nn_run.os, "symlink", mock.Mock(side_effect=OSError("no symlinks here")))
    record: dict = {}
    _inject(monkeypatch, "write", record)
    with pytest.raises(Injected):
        nn_run._point_best(str(best), str(tmp_path / "runs" / "next"))
    assert (best / "POINTER.txt").read_text(encoding="utf-8") == "runs/previous"
    assert sorted(p.name for p in best.iterdir()) == ["POINTER.txt"]
    assert not (tmp_path / "best.tmp").exists()


def test_resume_sample_text_save_failure(tmp_path, monkeypatch):
    """A text-save fault in a resumed run (examples/02 setup) leaves the
    source run loadable and resumable."""
    import runpy
    from dataclasses import replace

    from nnx import NNRun, NNTrainParams, set_seed
    from tests._repo_files import repo_file

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    example = runpy.run_path(
        str(repo_file("examples", "02_resume_training.py")),
        run_name="__nnx_fault_injection__",
    )  # import stays fault-free
    set_seed(0)
    model, loader = example["_make_model_and_loader"]()
    first = model.train(
        params=NNTrainParams(
            n_epochs=2, train_loader=loader, optim=example["_base_optim"](), scheduler=example["_base_sched"]()
        )
    )
    resumed_params = NNTrainParams(
        n_epochs=3,
        train_loader=loader,
        optim=example["_base_optim"](),
        scheduler=example["_base_sched"](),
        resume_from_run_id=first.id,
    )
    record: dict = {}
    _inject(monkeypatch, "write", record)
    with pytest.raises(Injected):
        model.train(params=resumed_params)
    assert record["tmps"] and _owned_temps_left(record) == []
    monkeypatch.undo()  # drop the fault injection before the recovery half
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")

    source = NNRun.load(first.id)
    assert source is not None and len({idp.epoch_idx for idp in source.idps}) == 2
    set_seed(0)
    model2, loader2 = example["_make_model_and_loader"]()
    resumed = model2.train(params=replace(resumed_params, train_loader=loader2))
    assert NNRun.load(resumed.id) is not None


def test_failed_lease_marker_releases_the_reservation(tmp_path, monkeypatch):
    """A failed history-marker write releases the empty reservation so the
    same run can be retried (no stranded ``runs/<id>/``)."""
    model, params = _tiny_run(tmp_path, monkeypatch)
    record: dict = {}
    _inject(monkeypatch, "write", record)
    with pytest.raises(Injected):
        model.train(params=params)
    monkeypatch.undo()
    monkeypatch.chdir(tmp_path)
    run_dirs = [p for p in (tmp_path / "runs").iterdir() if p.is_dir() and not p.name.startswith(".")]
    assert run_dirs == []
    assert model.train(params=params) is not None


def test_reservation_release_also_clears_a_stranded_marker_temp(tmp_path):
    """If a failed marker write could not unlink its temp, the lease's release
    rule still frees the otherwise-empty reservation."""
    run_path = tmp_path / "runs" / "abc"
    run_path.mkdir(parents=True)
    (run_path / f".{nn_run._HISTORY_PROTOCOL_FILE}.x1y2z3").write_text("1\n")
    nn_run._release_empty_reservation(str(run_path))
    assert not run_path.exists()

    kept = tmp_path / "runs" / "kept"
    kept.mkdir()
    (kept / nn_run._HISTORY_PROTOCOL_FILE).write_text("1\n")
    (kept / "run.yaml").write_text("x")
    nn_run._release_empty_reservation(str(kept))
    assert sorted(p.name for p in kept.iterdir()) == [nn_run._HISTORY_PROTOCOL_FILE, "run.yaml"]


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
def test_the_plain_mode_follows_the_umask_at_write_time(tmp_path, monkeypatch):
    """The mode was read once at import (with os.umask(0) and a restore), so a stricter umask set later was
    ignored. The kernel now applies the umask in force at each write."""
    model, _ = _tiny_run(tmp_path, monkeypatch)
    old = os.umask(0o077)
    try:
        _atomic_write_text(str(tmp_path / "config.json"), "x", plain_mode=True)
        model.export_state_dict(str(tmp_path / "weights.pt"))
    finally:
        os.umask(old)
    assert stat.S_IMODE((tmp_path / "config.json").stat().st_mode) == 0o600
    assert stat.S_IMODE((tmp_path / "weights.pt").stat().st_mode) == 0o600


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
def test_an_existing_files_mode_is_kept(tmp_path, monkeypatch):
    model, _ = _tiny_run(tmp_path, monkeypatch)
    config, weights = tmp_path / "config.json", tmp_path / "weights.pt"
    old = os.umask(0o022)  # a fresh plain write gives 0644, so a kept 0640 is visible
    try:
        _atomic_write_text(str(config), "old", plain_mode=True)
        model.export_state_dict(str(weights))
        os.chmod(config, 0o600)
        os.chmod(weights, 0o600)
        _atomic_write_text(str(config), "new", plain_mode=True)
        model.export_state_dict(str(weights))
    finally:
        os.umask(old)
    assert config.read_text(encoding="utf-8") == "new"
    assert stat.S_IMODE(config.stat().st_mode) == 0o600
    assert stat.S_IMODE(weights.stat().st_mode) == 0o600


def test_a_failed_plain_mode_write_leaves_no_temp(tmp_path, monkeypatch):
    target = tmp_path / "config.json"
    target.write_text("old", encoding="utf-8")
    monkeypatch.setattr(nn_run.os, "replace", mock.Mock(side_effect=Injected("replace")))
    with pytest.raises(Injected):
        _atomic_write_text(str(target), "new", plain_mode=True)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["config.json"]
    assert target.read_text(encoding="utf-8") == "old"


def test_create_exclusive_never_opens_a_taken_name(tmp_path, monkeypatch):
    names = iter(["taken", "free"])
    monkeypatch.setattr(atomic_io.secrets, "token_hex", lambda nbytes: next(names))
    (tmp_path / ".x.taken.partial").write_text("someone else's", encoding="utf-8")
    raw, path = nn_run._create_exclusive(str(tmp_path), ".x.", ".partial")
    raw.close()
    assert os.path.basename(path) == ".x.free.partial"
    assert (tmp_path / ".x.taken.partial").read_text(encoding="utf-8") == "someone else's"


def _fake_full_fsync(monkeypatch, command=None):
    """F_FULLFSYNC present: record each fcntl command, or run ``command`` for it."""
    calls: list[int] = []

    def fcntl(fd, cmd, *args):
        calls.append(cmd)
        return command(fd, cmd) if command is not None else 0

    monkeypatch.setattr(atomic_io, "fcntl", types.SimpleNamespace(F_FULLFSYNC=51, fcntl=fcntl))
    return calls


@pytest.mark.parametrize("full_flush", [True, False], ids=["standalone", "run-file"])
def test_a_standalone_artifact_gets_full_fsync_and_a_run_file_keeps_fsync(tmp_path, monkeypatch, full_flush):
    full_calls = _fake_full_fsync(monkeypatch)
    fsync_calls: list[int] = []
    real_fsync = os.fsync
    monkeypatch.setattr(nn_run.os, "fsync", lambda fd: fsync_calls.append(fd) or real_fsync(fd))
    _atomic_write_text(str(tmp_path / "artifact.json"), "x", full_flush=full_flush)
    assert (full_calls, len(fsync_calls)) == (([51], 0) if full_flush else ([], 1))


def test_json_artifacts_are_flushed_with_full_fsync(tmp_path, monkeypatch):
    """JsonArtifact.save, the comparison and benchmark reports all go through nnx._artifacts.atomic_write."""
    from nnx._artifacts import atomic_write

    full_calls = _fake_full_fsync(monkeypatch)
    atomic_write(tmp_path / "report.json", "{}")
    assert full_calls == [51]


def test_a_real_full_flush_error_fails_a_standalone_write_before_the_rename(tmp_path, monkeypatch):
    def eio(fd, cmd):
        raise OSError(errno.EIO, "Input/output error")

    _fake_full_fsync(monkeypatch, command=eio)
    target = tmp_path / "split.json"
    target.write_text("old", encoding="utf-8")
    with pytest.raises(OSError) as caught:
        _atomic_write_text(str(target), "new", full_flush=True)
    assert caught.value.errno == errno.EIO
    assert sorted(p.name for p in tmp_path.iterdir()) == ["split.json"]
    assert target.read_text(encoding="utf-8") == "old"


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
def test_user_exports_get_the_plain_mode_and_run_files_stay_private(tmp_path):
    from nnx._artifacts import atomic_write
    from nnx.decisions.benchmark import write_records
    from nnx.preprocessing import Standardizer

    old = os.umask(0o022)
    try:
        atomic_write(tmp_path / "export.json", "{}\n", plain_mode=True)
        atomic_write(tmp_path / "internal.json", "{}\n")
        Standardizer.fit([[1.0], [3.0]], rows=[0, 1], dtype="float64").save(tmp_path / "standardizer.json")
        write_records(tmp_path / "records.jsonl", [])
    finally:
        os.umask(old)

    def mode(name):
        return stat.S_IMODE((tmp_path / name).stat().st_mode)

    assert mode("export.json") == mode("standardizer.json") == mode("records.jsonl") == 0o644
    assert mode("internal.json") == 0o600  # the default, which run files use
