"""A failed torch.save never leaves a truncated file under its final name (the PEFT, net and FAISS saves)."""

from __future__ import annotations

import errno
import os
import stat
import types

import pytest
import torch
from torch import nn

import nnx._atomic_io as atomic_io
from nnx import apply_lora_to, save_lora_weights
from nnx._artifacts import atomic_torch_save
from nnx.nn.enum.activations import Activations
from nnx.nn.net.feed_fwd_nn import FeedFwdNN
from nnx.nn.params.nn_params import NNParams


def _truncating_save(monkeypatch):
    """torch.save that writes a truncated payload and then fails, as a full disk would."""

    def interrupted(obj, target, *args, **kwargs):
        if isinstance(target, (str, os.PathLike)):
            with open(target, "wb") as handle:
                handle.write(b"truncated")
        else:
            target.write(b"truncated")
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", interrupted)


def _feed_forward() -> FeedFwdNN:
    params = NNParams(input_dim=6, output_dim=3, hidden_dims=[8], dropout_prob=0.0, activation=Activations.RELU)
    return FeedFwdNN(params)


def test_a_failed_net_save_leaves_the_previous_file_intact(tmp_path, monkeypatch):
    path = tmp_path / "net.pt"
    net = _feed_forward()
    net.to_file(str(path))
    previous = path.read_bytes()
    _truncating_save(monkeypatch)
    with pytest.raises(OSError, match="disk full"):
        net.to_file(str(path))
    assert path.read_bytes() == previous
    assert sorted(os.listdir(tmp_path)) == ["net.pt"]  # no temporary file left beside it


def test_a_failed_lora_save_leaves_the_previous_file_intact(tmp_path, monkeypatch):
    model = nn.Sequential(nn.Linear(4, 4))
    apply_lora_to(model, "*", r=2, alpha=4.0)
    path = tmp_path / "lora.pt"
    save_lora_weights(model, path)
    previous = path.read_bytes()
    _truncating_save(monkeypatch)
    with pytest.raises(OSError, match="disk full"):
        save_lora_weights(model, path)
    assert path.read_bytes() == previous
    assert sorted(os.listdir(tmp_path)) == ["lora.pt"]


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
def test_a_fresh_net_file_gets_the_mode_a_plain_write_gives(tmp_path):
    reference = tmp_path / "reference.txt"
    reference.write_text("x", encoding="utf-8")
    expected = stat.S_IMODE(os.stat(reference).st_mode)
    path = tmp_path / "net.pt"
    _feed_forward().to_file(str(path))
    assert stat.S_IMODE(os.stat(path).st_mode) == expected


def _fake_full_fsync(monkeypatch, error=None):
    """F_FULLFSYNC present (as on macOS): record each flushed descriptor, or raise ``error`` for it."""
    flushed: list[int] = []

    def fcntl(fd, command, *args):
        assert command == 51
        flushed.append(fd)
        if error is not None:
            raise OSError(error, os.strerror(error))
        return 0

    monkeypatch.setattr(atomic_io, "fcntl", types.SimpleNamespace(F_FULLFSYNC=51, fcntl=fcntl))
    return flushed


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
def test_a_save_follows_the_umask_in_force_when_it_writes(tmp_path):
    """The mode was read once at import (with os.umask(0) and a restore), so a stricter umask set later was
    ignored. The kernel now applies the umask in force at each save."""
    old = os.umask(0o077)
    try:
        _feed_forward().to_file(str(tmp_path / "net.pt"))
        atomic_torch_save({"w": torch.ones(2)}, tmp_path / "state.pt")
    finally:
        os.umask(old)
    assert stat.S_IMODE((tmp_path / "net.pt").stat().st_mode) == 0o600
    assert stat.S_IMODE((tmp_path / "state.pt").stat().st_mode) == 0o600


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
def test_a_resave_keeps_the_existing_files_mode(tmp_path):
    model = nn.Sequential(nn.Linear(4, 4))
    apply_lora_to(model, "*", r=2, alpha=4.0)
    net = _feed_forward()
    net_path, lora_path = tmp_path / "net.pt", tmp_path / "lora.pt"
    old = os.umask(0o022)  # a fresh save gives 0644, so a kept 0640 is visible
    try:
        net.to_file(str(net_path))
        save_lora_weights(model, lora_path)
        os.chmod(net_path, 0o640)
        os.chmod(lora_path, 0o640)
        net.to_file(str(net_path))
        save_lora_weights(model, lora_path)
    finally:
        os.umask(old)
    assert stat.S_IMODE(net_path.stat().st_mode) == 0o640
    assert stat.S_IMODE(lora_path.stat().st_mode) == 0o640


def test_a_save_is_flushed_with_full_fsync_where_the_platform_has_it(tmp_path, monkeypatch):
    """On macOS os.fsync reaches only the drive's cache; F_FULLFSYNC reaches stable storage."""
    flushed = _fake_full_fsync(monkeypatch)
    plain: list[int] = []
    monkeypatch.setattr(os, "fsync", plain.append)
    _feed_forward().to_file(str(tmp_path / "net.pt"))
    assert len(flushed) == 1 and plain == []


def test_a_filesystem_that_cannot_flush_does_not_fail_the_save(tmp_path, monkeypatch):
    """An unsupported flush is tolerated, as for every other NNx file (#552)."""
    _fake_full_fsync(monkeypatch, error=errno.ENOTSUP)

    def unsupported(fd):
        raise OSError(errno.EINVAL, os.strerror(errno.EINVAL))

    monkeypatch.setattr(os, "fsync", unsupported)
    path = tmp_path / "net.pt"
    _feed_forward().to_file(str(path))
    assert path.stat().st_size > 0
    assert sorted(os.listdir(tmp_path)) == ["net.pt"]


def test_a_real_flush_error_fails_the_save_and_keeps_the_previous_file(tmp_path, monkeypatch):
    path = tmp_path / "net.pt"
    net = _feed_forward()
    net.to_file(str(path))
    previous = path.read_bytes()
    with torch.no_grad():
        net.layers[0].weight.add_(1.0)  # the new save would write other bytes
    _fake_full_fsync(monkeypatch, error=errno.EIO)
    with pytest.raises(OSError) as caught:
        net.to_file(str(path))
    assert caught.value.errno == errno.EIO
    assert path.read_bytes() == previous
    assert sorted(os.listdir(tmp_path)) == ["net.pt"]  # the partial is discarded


# --- FIX-225: NNCheckpoint.to_file onto a path that is not a regular file -------------------------


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="this platform has no FIFOs")
@pytest.mark.parametrize("fmt", ["pickle", "safetensors"])
def test_a_checkpoint_file_never_replaces_a_fifo(tmp_path, fmt):
    """to_file renamed its temporary file over a FIFO at the path, in both formats."""
    from nnx import Devices, Losses, Nets, NNCheckpoint, NNModelParams
    from nnx.nn.params.nn_evaluation_data_point import NNEvaluationDataPoint
    from nnx.nn.params.nn_iteration_data_point import NNIterationDataPoint

    if fmt == "safetensors":
        pytest.importorskip("safetensors")
    net = _feed_forward()
    checkpoint = NNCheckpoint(
        idp=NNIterationDataPoint(
            lr=1e-3, iter_idx=0, epoch_idx=0, batch_idx=0, train_edp=NNEvaluationDataPoint(loss=0.5)
        ),
        model_params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
        net_params=net.params,
        net_state=net.state_dict(),
    )
    target = tmp_path / "exports" / "checkpoint.bin"
    target.parent.mkdir()
    os.mkfifo(target)
    with pytest.raises(OSError, match=r"is not a regular file \(a FIFO\)") as refused:
        checkpoint.to_file(str(target), format=fmt)
    assert refused.value.errno == errno.EINVAL and refused.value.filename == str(target)
    assert stat.S_ISFIFO(os.lstat(target).st_mode) and os.listdir(target.parent) == ["checkpoint.bin"]
