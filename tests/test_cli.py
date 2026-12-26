"""The ``nnx`` command (``nnx.cli``): configuration, validate, fit, resume, export."""

from __future__ import annotations

import errno
import importlib
import os
import stat
import sys
import textwrap
import tomllib
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

import nnx.nn.params.nn_checkpoint as nn_checkpoint
from nnx import ExperimentPlan, NNModelParams, NNParams, NNTrainParams
from nnx.cli import build_plan, load_config, main
from nnx.nn.enum.activations import Activations
from nnx.nn.enum.checkpoints import Checkpoints
from nnx.nn.enum.devices import Devices
from nnx.nn.enum.losses import Losses
from nnx.nn.enum.nets import Nets
from nnx.nn.nn_model import NNModel
from nnx.nn.params.nn_checkpoint import NNCheckpoint
from nnx.nn.params.nn_run import NNRun
from nnx.precision import PrecisionPolicy

DATA_MODULE = """
import torch
from torch.utils.data import DataLoader, TensorDataset


def _split(seed):
    g = torch.Generator().manual_seed(seed)
    return TensorDataset(torch.randn(64, 8, generator=g), torch.randint(0, 3, (64,), generator=g))


def train_loader():
    return DataLoader(_split(0), batch_size=16)


def val_loader():
    return DataLoader(_split(1), batch_size=16)


def needs_argument(batch_size):
    return DataLoader(_split(0), batch_size=batch_size)
"""

CONFIG = """
model: {net: feed_fwd, loss: cross_entropy, device: cpu}
net: {input_dim: 8, output_dim: 3, hidden_dims: '[16]', dropout_prob: 0.1, activation: relu}
train: {n_epochs: 1, seed: 0}
data: {train: cli_toy_data:train_loader, val: cli_toy_data:val_loader, identity: toy-v1}
"""

TOKEN_DATA_MODULE = """
import torch


def train_loader():
    g = torch.Generator().manual_seed(0)
    tokens = torch.randint(0, 32, (16, 9), generator=g)
    return [(tokens[i : i + 4, :-1], tokens[i : i + 4, 1:]) for i in range(0, 16, 4)]
"""

TRANSFORMER_CONFIG = """
model: {net: transformer, loss: cross_entropy, device: cpu}
net: {input_dim: 32, output_dim: 32, hidden_dims: None, dropout_prob: 0.0, activation: relu, vocab_size: 32,
  n_layers: 1, d_model: 16, n_heads: 2, max_seq_len: 8}
train: {n_epochs: 1, seed: 0}
data: {train: cli_token_data:train_loader, identity: tokens-v1}
"""


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    """A working directory with the data module and config, not on sys.path,
    as under the console script."""
    (tmp_path / "cli_toy_data.py").write_text(textwrap.dedent(DATA_MODULE))
    (tmp_path / "experiment.yaml").write_text(CONFIG)
    (tmp_path / "cli_token_data.py").write_text(textwrap.dedent(TOKEN_DATA_MODULE))
    (tmp_path / "lm.yaml").write_text(TRANSFORMER_CONFIG)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", [p for p in sys.path if p not in ("", ".", str(tmp_path))])
    monkeypatch.delitem(sys.modules, "cli_toy_data", raising=False)
    monkeypatch.delitem(sys.modules, "cli_token_data", raising=False)
    return tmp_path


def _last_line(capsys) -> str:
    return capsys.readouterr().out.strip().splitlines()[-1]


def test_console_script_is_declared():
    pyproject = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())
    assert pyproject["project"]["scripts"] == {"nnx": "nnx.cli:main"}


def test_set_overrides_keep_state_forms(workdir):
    doc = load_config("experiment.yaml", ["train.n_epochs=3", "net.hidden_dims=[32, 16]", "data.identity=toy-v2"])
    assert doc["train"]["n_epochs"] == 3
    assert doc["net"]["hidden_dims"] == "[32, 16]"  # the Python-literal string state() writes
    assert doc["data"]["identity"] == "toy-v2"


def test_validate_exit_status(workdir, capsys):
    assert main(["validate", "experiment.yaml"]) == 0
    assert _last_line(capsys) == "ok"
    assert main(["validate", "experiment.yaml", "--set", "data.train=cli_toy_data:needs_argument"]) == 1
    assert "data.train: a data factory is called with no arguments" in capsys.readouterr().err
    assert main(["validate", "experiment.yaml", "--set", "train.n_epochs=0"]) == 2
    assert "n_epochs >= 1" in capsys.readouterr().err
    assert main(["validate", "experiment.yaml", "--set", "data.train=cli_toy_data:missing"]) == 2
    assert "cannot import 'cli_toy_data:missing'" in capsys.readouterr().err
    registered = CONFIG.replace("net: feed_fwd", "net: {kind: registered, id: my.encoder, version: 1}")
    (workdir / "registered.yaml").write_text(registered)
    assert main(["validate", "registered.yaml"]) == 2
    assert "nnx validate: model.net: the nnx command builds built-in networks only" in capsys.readouterr().err
    (workdir / "extra.yaml").write_text(CONFIG + "callbacks: []\n")
    assert main(["validate", "extra.yaml"]) == 2
    assert "unknown top-level keys ['callbacks']" in capsys.readouterr().err


def test_fit_resume_export(workdir, capsys):
    assert main(["fit", "experiment.yaml", "--attempt", "a1"]) == 0
    run_id = _last_line(capsys)
    assert NNRun.load(run_id).train.data_id == "toy-v1"
    assert main(["fit", "experiment.yaml", "--attempt", "a1"]) == 2
    assert "attempt 'a1' already has a run" in capsys.readouterr().err

    assert main(["resume", "experiment.yaml", run_id, "--epochs", "additional"]) == 0
    resumed = _last_line(capsys)
    assert resumed != run_id
    assert NNRun.load(resumed).train.parent_run_id == run_id

    pytest.importorskip("safetensors")  # the core install (the floor lane) has no safetensors
    export = ["export", run_id, "--format", "safetensors", "--out", "model.safetensors", "--checkpoint", "last"]
    assert main(export) == 0
    assert (workdir / "model.safetensors").stat().st_size > 0
    assert main(["export", "0" * 32, "--format", "safetensors", "--out", "x.safetensors"]) == 2
    assert "has no 'best' checkpoint" in capsys.readouterr().err


def test_export_onnx(workdir, capsys):
    pytest.importorskip("onnx")
    assert main(["fit", "experiment.yaml"]) == 0
    run_id = _last_line(capsys)
    assert main(["export", run_id, "--format", "onnx", "--out", "model.onnx"]) == 2
    assert "needs --example-shape" in capsys.readouterr().err
    assert main(["export", run_id, "--format", "onnx", "--out", "model.onnx", "--example-shape", "1,8"]) == 0
    assert (workdir / "model.onnx").stat().st_size > 0


def test_export_onnx_traces_the_dtype_each_net_consumes(workdir, capsys, monkeypatch):
    """FIX-176: the example `nnx export --format onnx` traces has the `--example-shape` given and holds int64
    token ids for a transformer run, float32 features for every other net."""
    traced: list[tuple[str, torch.dtype, tuple[int, ...]]] = []

    def to_onnx(self, path, example_input, **kwargs):  # noqa: ARG001
        traced.append((type(self.net).__name__, example_input.dtype, tuple(example_input.shape)))

    monkeypatch.setattr(NNModel, "to_onnx", to_onnx)
    for config, shape in (("experiment.yaml", "2,8"), ("lm.yaml", "1,8")):
        assert main(["fit", config]) == 0
        run_id = _last_line(capsys)
        assert main(["export", run_id, "--format", "onnx", "--out", "x.onnx", "--example-shape", shape]) == 0
    assert traced == [("FeedFwdNN", torch.float32, (2, 8)), ("TransformerNN", torch.int64, (1, 8))]


@pytest.mark.parametrize("precision", [None, "fp16"], ids=["fp32", "fp16"])
@pytest.mark.parametrize(("device", "backend"), [("cuda", torch.cuda), ("mps", torch.backends.mps)])
def test_export_onnx_of_a_run_from_a_device_this_host_lacks(workdir, capsys, monkeypatch, device, backend, precision):
    """The export rebuilt the network on the run's own device, so a run trained on CUDA or MPS ended in torch's
    traceback on a host without it. The traced graph names no device: the export rebuilds on the CPU, in fp32."""
    assert main(["fit", "experiment.yaml"]) == 0
    run_id = _last_line(capsys)
    checkpoint = NNCheckpoint.load(run_id, Checkpoints.BEST)
    assert checkpoint is not None
    policy = None if precision is None else PrecisionPolicy(precision)
    params = replace(checkpoint.model_params, device=Devices(device), precision=policy)
    elsewhere = replace(checkpoint, model_params=params)
    monkeypatch.setattr(NNCheckpoint, "load", lambda *args, **kwargs: elsewhere)
    monkeypatch.setattr(backend, "is_available", lambda: False)
    exported: list[NNModel] = []
    monkeypatch.setattr(NNModel, "to_onnx", lambda self, path, example, **kwargs: exported.append(self))
    assert main(["export", run_id, "--format", "onnx", "--out", "x.onnx", "--example-shape", "1,8"]) == 0
    (model,) = exported
    assert model.params.device is Devices.CPU
    for name, tensor in model.net.state_dict().items():
        assert torch.equal(tensor, checkpoint.net_state[name])


def test_export_onnx_of_a_transformer_run_runs_in_onnx_runtime(workdir, capsys):
    """FIX-176: the export example was a float32 `torch.zeros(shape)`, which a TransformerNN's token embedding
    refuses, so `nnx export --format onnx` failed for every transformer run. With the documented
    `--example-shape 1,8` a transformer run now exports, and the file takes int64 token ids and matches the
    checkpoint's network in ONNX Runtime at batch 3."""
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    assert main(["fit", "lm.yaml"]) == 0
    run_id = _last_line(capsys)
    assert main(["export", run_id, "--format", "onnx", "--out", "lm.onnx", "--example-shape", "1,8"]) == 0
    assert _last_line(capsys) == "lm.onnx"
    session = ort.InferenceSession(str(workdir / "lm.onnx"), providers=["CPUExecutionProvider"])
    assert session.get_inputs()[0].type == "tensor(int64)"
    tokens = np.random.default_rng(0).integers(0, 32, size=(3, 8), dtype=np.int64)
    (logits,) = session.run(None, {session.get_inputs()[0].name: tokens})
    model = NNModel.from_checkpoint(NNCheckpoint.load(run_id, Checkpoints.BEST))
    model.net.eval()
    with torch.no_grad():
        expected = model.net(torch.from_numpy(tokens)).numpy()
    assert logits.shape == (3, 8, 32)
    np.testing.assert_allclose(logits, expected, rtol=1e-4, atol=1e-5)


def test_cli_run_id_matches_python_plan(workdir, capsys, monkeypatch):
    assert main(["fit", "experiment.yaml", "--attempt", "a1"]) == 0
    cli_run_id = _last_line(capsys)

    data = importlib.import_module("cli_toy_data")  # imported from the working directory by the fit above
    (workdir / "python").mkdir()
    monkeypatch.chdir(workdir / "python")
    plan = (
        ExperimentPlan()
        .with_net(NNParams(input_dim=8, output_dim=3, hidden_dims=[16], dropout_prob=0.1, activation=Activations.RELU))
        .with_model(NNModelParams(net=Nets.FEED_FWD, loss=Losses.CROSS_ENTROPY, device=Devices.CPU))
        .with_train(NNTrainParams(n_epochs=1, seed=0))
        .with_data(data.train_loader, val=data.val_loader, identity="toy-v1")
    )
    assert plan.fit(attempt="a1").run.id == cli_run_id


# --- FIX-193: unusable input exits 2 with one line, sys.path is restored -------------------------

WSD_CONFIG = """
model: {net: feed_fwd, loss: cross_entropy, device: cpu}
net: {input_dim: 8, output_dim: 3, hidden_dims: '[16]', dropout_prob: 0.0, activation: relu}
train:
  n_epochs: 1
  seed: 0
  scheduler: {kind: wsd, clock: optimizer_update, total_steps: 4, warmup_steps: 1, decay_fraction: 0.5,
              decay_shape: cosine, min_lr: 0.0, factor: 0.5, patience: 1, cooldown: 0, threshold: 0.0001}
data: {train: cli_toy_data:train_loader, identity: toy-v1}
"""


def _refused(argv: list[str], capsys) -> str:
    """Run ``argv``; assert exit 2 and exactly one stderr line, and return it."""
    assert main(argv) == 2
    err = capsys.readouterr().err
    assert err.endswith("\n") and err.count("\n") == 1, err
    return err.rstrip("\n")


@pytest.mark.parametrize(
    ("argv", "files", "message"),
    [
        (
            ["validate", "broken.yaml"],
            {"broken.yaml": "model: {net: feed_fwd\n  bad: [\n"},
            "nnx validate: broken.yaml: not valid YAML: expected ',' or '}', but got ':' at line 2, column 6",
        ),
        (
            ["validate", "binary.yaml"],
            {"binary.yaml": b"\xff\xfe\x00"},
            "nnx validate: binary.yaml: not UTF-8 text: invalid start byte at byte 0",
        ),
        (
            ["validate", "experiment.yaml", "--set", "train.n_epochs=[1"],
            {},
            "nnx validate: --set 'train.n_epochs=[1': not valid YAML: expected ',' or ']', but got '<stream end>' "
            "at line 1, column 3",
        ),
        (
            ["resume", "experiment.yaml", "no-such-run"],
            {},
            "nnx resume: run 'no-such-run' has no 'last' checkpoint",
        ),
        (
            ["resume", "experiment.yaml", "../etc"],
            {},
            "nnx resume: run id must not contain path separators or `..`; got '../etc'",
        ),
        (
            ["export", "../etc", "--format", "safetensors", "--out", "x.safetensors"],
            {},
            "nnx export: run id must not contain path separators or `..`; got '../etc'",
        ),
    ],
    ids=["malformed-yaml", "not-utf8", "set-not-yaml", "resume-missing-run", "resume-bad-run-id", "export-bad-run-id"],
)
def test_unusable_input_exits_2_with_one_line(workdir, capsys, argv, files, message):
    for name, content in files.items():
        if isinstance(content, bytes):
            (workdir / name).write_bytes(content)
        else:
            (workdir / name).write_text(content)
    assert _refused(argv, capsys) == message


def test_unusable_export_arguments_exit_2_with_one_line(workdir, capsys, monkeypatch):
    assert main(["fit", "experiment.yaml"]) == 0
    run_id = _last_line(capsys)
    onnx = ["export", run_id, "--format", "onnx", "--out", "model.onnx", "--checkpoint", "last"]
    positive = "expected positive integers such as 1,8"
    assert _refused([*onnx, "--example-shape", "0,8"], capsys) == f"nnx export: --example-shape '0,8': {positive}"
    assert _refused([*onnx, "--example-shape=-1,8"], capsys) == f"nnx export: --example-shape '-1,8': {positive}"
    message = _refused([*onnx, "--example-shape", "1,9"], capsys)  # torch words the reason by version
    assert message.startswith(
        "nnx export: --example-shape '1,9': the run's network cannot take an input of shape (1, 9): "
    )
    assert message.endswith("mat1 and mat2 shapes cannot be multiplied (1x9 and 8x16)")
    safetensors = ["export", run_id, "--format", "safetensors", "--checkpoint", "last"]
    with monkeypatch.context() as missing:  # the hub extra is not installed
        missing.setitem(sys.modules, "safetensors", None)
        missing.setitem(sys.modules, "safetensors.torch", None)
        assert _refused([*safetensors, "--out", "model.safetensors"], capsys) == (
            'nnx export: NNCheckpoint.to_file(format="safetensors") needs safetensors: '
            'pip install "thekaveh-nnx[hub]" (or pip install safetensors)'
        )
    pytest.importorskip("safetensors")
    (workdir / "a_file").write_text("")
    message = _refused([*safetensors, "--out", "a_file/model.safetensors"], capsys)
    assert message.startswith("nnx export: cannot write a_file/model.safetensors: ")


def test_an_onnx_export_to_a_missing_directory_exits_2(workdir, capsys):
    pytest.importorskip("onnx")
    assert main(["fit", "experiment.yaml"]) == 0
    run_id = _last_line(capsys)
    argv = ["export", run_id, "--format", "onnx", "--out", "missing/model.onnx", "--example-shape", "1,8"]
    assert _refused(argv, capsys).startswith("nnx export: cannot write missing/model.onnx: ")


def test_a_corrupted_checkpoint_is_refused_by_resume_and_export(workdir, capsys):
    assert main(["fit", "experiment.yaml"]) == 0
    run_id = _last_line(capsys)
    last = workdir / "runs" / run_id / "checkpoints" / "last.pt"
    last.write_bytes(last.read_bytes()[:100])
    refusal = f"{run_id}/last: digest mismatch in last.pt — the file changed after it was written"
    assert _refused(["resume", "experiment.yaml", run_id], capsys) == f"nnx resume: {refusal}"
    export = ["export", run_id, "--format", "safetensors", "--out", "x.safetensors", "--checkpoint", "last"]
    assert _refused(export, capsys) == f"nnx export: {refusal}"


def test_a_resume_its_components_refuse_exits_2_with_one_line(workdir, capsys):
    (workdir / "wsd.yaml").write_text(WSD_CONFIG)
    assert main(["fit", "wsd.yaml"]) == 0  # 4 updates use the whole total_steps=4 budget
    run_id = _last_line(capsys)
    message = _refused(["resume", "wsd.yaml", run_id, "--epochs", "additional"], capsys)
    assert message.startswith(
        "nnx resume: cannot restore component state: incompatible component 'nnx.scheduler_clock': "
        "resuming at update 4 with 4 planned updates would pass the scheduler's budget of 4 (total_steps)"
    )


def test_sys_path_is_restored_and_factories_import_from_the_working_directory(workdir, capsys):
    (workdir / "cli_toy_helper.py").write_text("from cli_toy_data import train_loader\n")
    (workdir / "cli_toy_lazy.py").write_text(
        "def train_loader():\n    from cli_toy_helper import train_loader\n\n    return train_loader()\n"
    )
    before = list(sys.path)
    build_plan(load_config("experiment.yaml"))
    assert sys.path == before
    assert main(["validate", "experiment.yaml"]) == 0
    assert sys.path == before
    # the factory imports a module from the working directory when the fit calls it
    assert main(["fit", "experiment.yaml", "--set", "data.train=cli_toy_lazy:train_loader"]) == 0
    assert sys.path == before


# --- FIX-225: an --out that is not a regular file ------------------------------------------------


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="this platform has no FIFOs")
@pytest.mark.parametrize("fmt", ["onnx", "safetensors"])
def test_export_to_a_fifo_exits_2(workdir, capsys, fmt):
    """The export renamed its file over a FIFO or a device node at --out, which replaced the node."""
    pytest.importorskip(fmt)
    assert main(["fit", "experiment.yaml"]) == 0
    run_id = _last_line(capsys)
    os.mkfifo("pipe.out")
    before = sorted(os.listdir(workdir))
    export = ["export", run_id, "--format", fmt, "--out", "pipe.out", "--checkpoint", "last"]
    if fmt == "onnx":
        export += ["--example-shape", "1,8"]
    assert _refused(export, capsys) == (
        "nnx export: cannot write pipe.out: the destination exists and is not a regular file (a FIFO); "
        "NNx replaces only a regular file or a symlink to one"
    )
    assert stat.S_ISFIFO(os.lstat("pipe.out").st_mode)
    assert sorted(os.listdir(workdir)) == before  # no partial file, staging directory or external data left


# --- FIX-212: export from a run directory the process cannot write -------------------------------


class _UnwritableLock:
    """``filelock.FileLock`` in a directory this process cannot write: the lock file cannot be opened."""

    def __init__(self, path, *args, **kwargs):
        self.path = path

    def acquire(self, *args, **kwargs):
        raise PermissionError(errno.EACCES, "Permission denied", self.path)

    __enter__ = acquire

    def __exit__(self, *exc):
        return False


def test_export_reads_a_run_directory_it_cannot_write(workdir, capsys, monkeypatch):
    """FIX-212: the manifest check `nnx export` runs took the checkpoint's lock, whose file cannot be created or
    opened in a run directory the process can read but not write; the export ended in a `PermissionError`."""
    pytest.importorskip("safetensors")
    assert main(["fit", "experiment.yaml"]) == 0
    run_id = _last_line(capsys)
    monkeypatch.setattr(nn_checkpoint, "FileLock", _UnwritableLock)
    assert NNCheckpoint.verify(run_id, Checkpoints.LAST) is not None  # the digests are still checked
    export = ["export", run_id, "--format", "safetensors", "--out", "m.safetensors", "--checkpoint", "last"]
    assert main(export) == 0
    assert (workdir / "m.safetensors").stat().st_size > 0


@pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0, reason="a read-only folder is writable by root")
def test_export_reads_a_read_only_run(workdir, capsys):
    """FIX-212: `chmod -R a-w runs` (an archived run, a read-only mount) must not stop an export, and the export
    leaves no lock file behind."""
    pytest.importorskip("safetensors")
    assert main(["fit", "experiment.yaml"]) == 0
    run_id = _last_line(capsys)
    runs = workdir / "runs"
    checkpoints = runs / run_id / "checkpoints"
    for lock in checkpoints.glob("*.lock"):
        lock.unlink()  # as in a copied or archived run
    modes = {path: path.stat().st_mode & 0o777 for path in (runs, *runs.rglob("*")) if not path.is_symlink()}
    for path, mode in modes.items():
        path.chmod(mode & ~0o222)
    try:
        export = ["export", run_id, "--format", "safetensors", "--out", "m.safetensors", "--checkpoint", "last"]
        assert main(export) == 0
        assert list(checkpoints.glob("*.lock")) == []
    finally:
        for path, mode in modes.items():
            path.chmod(mode)
    assert (workdir / "m.safetensors").stat().st_size > 0


def test_export_of_a_run_it_cannot_read_exits_2(workdir, capsys, monkeypatch):
    """FIX-212: any other I/O error while the checkpoint is verified or loaded is one line, not a traceback."""
    assert main(["fit", "experiment.yaml"]) == 0
    run_id = _last_line(capsys)

    class _FailingLock(_UnwritableLock):
        def acquire(self, *args, **kwargs):
            raise OSError(errno.EIO, "Input/output error", self.path)

        __enter__ = acquire

    monkeypatch.setattr(nn_checkpoint, "FileLock", _FailingLock)
    export = ["export", run_id, "--format", "safetensors", "--out", "m.safetensors", "--checkpoint", "last"]
    assert _refused(export, capsys) == f"nnx export: cannot read run {run_id!r}: Input/output error"


# --- FIX-230: unreadable checkpoints, unbuildable examples and graph runs exit 2 -----------------

GRAPH_DATA_MODULE = """
import torch
from torch_geometric.data import Data


def train_loader():
    g = torch.Generator().manual_seed(0)
    edge_index = torch.tensor([list(range(12)), [(i + 1) % 12 for i in range(12)]])
    return [Data(x=torch.randn(12, 8, generator=g), edge_index=edge_index, y=torch.randint(0, 3, (12,), generator=g))]
"""

GRAPH_CONFIG = """
model: {net: graph_conv, loss: cross_entropy, device: cpu}
net: {input_dim: 8, output_dim: 3, hidden_dims: '[16]', dropout_prob: 0.1, activation: relu}
train: {n_epochs: 1, seed: 0}
data: {train: cli_graph_data:train_loader, identity: graph-v1}
"""


def test_a_corrupted_checkpoint_without_a_manifest_exits_2(workdir, capsys):
    """FIX-230: a checkpoint written before manifests (NNx < 0.4.0), or whose manifest is gone, has no digest
    to refuse it by; a torn one reached `torch.load` and ended in a `RuntimeError` traceback."""
    assert main(["fit", "experiment.yaml"]) == 0
    run_id = _last_line(capsys)
    last = workdir / "runs" / run_id / "checkpoints" / "last.pt"
    (last.parent / "last.pt.manifest.json").unlink()
    assert main(["resume", "experiment.yaml", run_id, "--epochs", "additional"]) == 0  # intact: loads as before
    capsys.readouterr()
    export = ["export", run_id, "--format", "safetensors", "--out", "x.safetensors", "--checkpoint", "last"]
    last.write_bytes(last.read_bytes()[:100])  # torn: the archive's directory is gone
    refusal = f"{run_id}/last: cannot read last.pt: not the zip archive torch.save writes"
    assert _refused(export, capsys) == f"nnx export: {refusal}"
    assert _refused(["resume", "experiment.yaml", run_id], capsys) == f"nnx resume: {refusal}"
    with zipfile.ZipFile(last, "w") as archive:  # a zip archive, but not one torch.save wrote
        archive.writestr("notes.txt", "not a checkpoint")
    assert _refused(export, capsys).startswith(f"nnx export: {run_id}/last: cannot read last.pt: ")
    assert not (workdir / "x.safetensors").exists()


_MARKING_DATA_MODULE = (
    "from pathlib import Path\n\nfrom cli_toy_data import train_loader as _train_loader\n\n\n"
    "def train_loader():\n    Path('factory_ran.txt').touch()\n    return _train_loader()\n"
)


@pytest.mark.parametrize("content", ["foreign-zip", "bad-pickle", "other-object"])
@pytest.mark.parametrize("mode", ["stateful", "weights_only"])
def test_resume_refuses_an_archive_that_is_no_checkpoint_before_any_data_factory_runs(workdir, capsys, content, mode):
    """Without a manifest, only a load can tell that a zip archive is not a checkpoint. `nnx export` refused one in
    one line; `nnx resume` called the data factories and ended in a traceback."""
    (workdir / "cli_marking_data.py").write_text(_MARKING_DATA_MODULE)
    assert main(["fit", "experiment.yaml"]) == 0
    run_id = _last_line(capsys)
    last = workdir / "runs" / run_id / "checkpoints" / "last.pt"
    (last.parent / "last.pt.manifest.json").unlink()
    if content == "other-object":
        torch.save({"not": "a checkpoint"}, last)
    else:
        with zipfile.ZipFile(last) as archive:
            members = {name: archive.read(name) for name in archive.namelist()}
        if content == "foreign-zip":
            members = {"notes.txt": b"not a checkpoint"}
        with zipfile.ZipFile(last, "w") as archive:
            for name, data in members.items():
                archive.writestr(name, b"garbage" if name.endswith("data.pkl") else data)
    export = ["export", run_id, "--format", "safetensors", "--out", "x.safetensors", "--checkpoint", "last"]
    refusal = _refused(export, capsys).removeprefix("nnx export: ")
    argv = ["resume", "experiment.yaml", run_id, "--mode", mode, "--set", "data.train=cli_marking_data:train_loader"]
    assert _refused(argv, capsys) == f"nnx resume: {refusal}"
    assert not (workdir / "factory_ran.txt").exists()


def test_a_corrupted_checkpoint_is_refused_before_any_data_factory_runs(workdir, capsys):
    """FIX-230: `nnx resume` called the data factories before training refused the checkpoint's digest."""
    (workdir / "cli_marking_data.py").write_text(_MARKING_DATA_MODULE)
    assert main(["fit", "experiment.yaml"]) == 0
    run_id = _last_line(capsys)
    last = workdir / "runs" / run_id / "checkpoints" / "last.pt"
    last.write_bytes(last.read_bytes()[:100])  # the manifest stays: a digest mismatch
    argv = ["resume", "experiment.yaml", run_id, "--set", "data.train=cli_marking_data:train_loader"]
    refusal = f"{run_id}/last: digest mismatch in last.pt — the file changed after it was written"
    assert _refused(argv, capsys) == f"nnx resume: {refusal}"
    assert not (workdir / "factory_ran.txt").exists()


def test_an_example_shape_too_large_for_a_tensor_exits_2(workdir, capsys):
    """FIX-230: the example was built outside any `try`; a size past int64 raised torch's `TypeError`."""
    assert main(["fit", "experiment.yaml"]) == 0
    run_id = _last_line(capsys)
    argv = ["export", run_id, "--format", "onnx", "--out", "m.onnx", "--checkpoint", "last"]
    message = _refused([*argv, "--example-shape", "99999999999999999999,8"], capsys)
    assert message.startswith(
        "nnx export: --example-shape '99999999999999999999,8': cannot build an example of shape "
        "(99999999999999999999, 8): "
    )
    assert not (workdir / "m.onnx").exists()


def _fit_graph_run(workdir, capsys, monkeypatch) -> str:
    pytest.importorskip("torch_geometric")
    (workdir / "cli_graph_data.py").write_text(textwrap.dedent(GRAPH_DATA_MODULE))
    monkeypatch.delitem(sys.modules, "cli_graph_data", raising=False)
    (workdir / "graph.yaml").write_text(GRAPH_CONFIG)
    assert main(["fit", "graph.yaml"]) == 0
    return _last_line(capsys)


def test_an_onnx_export_of_a_graph_run_exits_2(workdir, capsys, monkeypatch):
    """FIX-230: a graph net's forward takes node features and an edge index, so the one `--example-shape`
    tensor ended in `TypeError: GraphNNBase.forward() missing 1 required positional argument: 'E'`."""
    run_id = _fit_graph_run(workdir, capsys, monkeypatch)
    argv = ["export", run_id, "--format", "onnx", "--out", "g.onnx", "--checkpoint", "last", "--example-shape", "12,8"]
    assert _refused(argv, capsys) == (
        "nnx export: --format onnx traces one input tensor, and a graph run's network takes node features and an "
        "edge index; export it from Python with NNModel.to_onnx(path, (x, edge_index), dynamic_batch=False)"
    )
    assert not (workdir / "g.onnx").exists()


def test_a_graph_run_exports_to_onnx_from_python_as_the_refusal_says(workdir, capsys, monkeypatch):
    """FIX-230: the call the refusal names writes the file."""
    pytest.importorskip("onnx")
    run_id = _fit_graph_run(workdir, capsys, monkeypatch)
    model = NNModel.from_checkpoint(NNCheckpoint.load(run_id, Checkpoints.LAST))
    edge_index = torch.tensor([list(range(12)), [(i + 1) % 12 for i in range(12)]])
    model.to_onnx("g.onnx", (torch.zeros(12, 8), edge_index), dynamic_batch=False)
    assert (workdir / "g.onnx").stat().st_size > 0


# --- FIX-231: the remaining unusable values exit 2; a factory's own errors keep their traceback ---


@pytest.mark.parametrize(
    ("config", "start", "end"),
    [
        (
            CONFIG + "1: x\nfoo: y\n",
            "nnx validate: bad.yaml: unknown top-level keys ['foo', 1]; expected model, net, train and data",
            "",
        ),
        (
            CONFIG.replace("identity: toy-v1}", "identity: toy-v1, 1: x}"),
            "nnx validate: data: expected train and ",
            ", got ['identity', 'train', 'val', 1]",
        ),
        (
            CONFIG.replace("hidden_dims: '[16]'", "hidden_dims: '[16'"),
            "nnx validate: model / net / train: '[16' is not a Python literal: ",  # then Python's own reason
            "",
        ),
        (
            CONFIG.replace("seed: 0}", "seed: 0, scheduler: plateau}"),
            "nnx validate: train.scheduler: a mapping is required",
            "",
        ),
        (
            CONFIG.replace("seed: 0}", "seed: 0, optim: adam}"),
            "nnx validate: train.optim: a mapping is required",
            "",
        ),
        (
            "model: " + "[" * 5000 + "\n",
            "nnx validate: bad.yaml: not valid YAML: nested too deeply",
            "",
        ),
    ],
    ids=[
        "mixed-key-types",
        "data-mixed-key-types",
        "unclosed-literal",
        "scheduler-not-a-mapping",
        "optim-not-a-mapping",
        "nested-too-deeply",
    ],
)
def test_unusable_config_values_exit_2(workdir, capsys, config, start, end):
    """FIX-231: each of these ended in a `TypeError`, `SyntaxError`, `AttributeError` or `RecursionError`
    traceback with exit status 1 (a scalar `train.optim` exited 2 with the message of a failed `dict()`)."""
    (workdir / "bad.yaml").write_text(config)
    line = _refused(["validate", "bad.yaml"], capsys)
    assert line.startswith(start) and line.endswith(end)


_TAG_MISMATCH = "a value does not match its YAML type tag"


@pytest.mark.parametrize(
    ("scalar", "reason"),
    [
        ("2026-13-45", "month must be in 1..12"),
        ("2026-02-30", "day is out of range for month"),  # newer Pythons say which days the month has
        ("0x_", "invalid literal for int() with base 16: ''"),
        ("!!bool x", _TAG_MISMATCH),
        ("!!timestamp x", _TAG_MISMATCH),
        ("!!int ''", _TAG_MISMATCH),
        ("1" + ":0" * 200 + ".0", "int too large to convert to float"),
    ],
    ids=["month", "day", "hex", "bool-tag", "timestamp-tag", "int-tag", "sexagesimal-overflow"],
)
def test_a_yaml_scalar_pyyaml_cannot_build_exits_2(workdir, capsys, scalar, reason):
    """PyYAML raises plain ValueError, KeyError, AttributeError, IndexError or OverflowError for these, not a
    YAMLError, so each ended in a traceback with exit status 1: the status of a plan with problems."""
    (workdir / "bad.yaml").write_text(CONFIG.replace("identity: toy-v1", f"identity: {scalar}"))
    override = f"data.identity={scalar}"
    for argv, where in (
        (["validate", "bad.yaml"], "bad.yaml"),
        (["fit", "bad.yaml"], "bad.yaml"),
        (["validate", "experiment.yaml", "--set", override], f"--set {override!r}"),
    ):
        line = _refused(argv, capsys)
        assert line.startswith(f"nnx {argv[0]}: {where}: not valid YAML: ")
        assert scalar == "2026-02-30" or line.endswith(reason)


def test_an_override_nested_too_deeply_exits_2(workdir, capsys):
    argv = ["validate", "experiment.yaml", "--set", "train.n_epochs=" + "[" * 5000]
    assert _refused(argv, capsys) == "nnx validate: --set train.n_epochs: not valid YAML: nested too deeply"


def test_a_factorys_own_file_exists_error_keeps_its_traceback(workdir):
    """FIX-231: `nnx fit` reported every `FileExistsError` as an attempt that already has a run."""
    (workdir / "cli_mkdir_data.py").write_text(
        "import os\n\nfrom cli_toy_data import train_loader as _train_loader\n\n\n"
        "def train_loader():\n    os.mkdir('cache')\n    return _train_loader()\n"
    )
    (workdir / "cache").mkdir()
    with pytest.raises(FileExistsError) as raised:
        main(["fit", "experiment.yaml", "--set", "data.train=cli_mkdir_data:train_loader"])
    assert type(raised.value) is FileExistsError and raised.value.filename == "cache"


def test_a_run_collision_raises_run_exists_error(workdir, capsys, monkeypatch):
    """FIX-231: the run-directory collision has its own type, a `FileExistsError`, and the command reports
    only that one; without `--attempt` its line no longer reads "attempt None"."""
    from nnx import RunExistsError

    plan = build_plan(load_config("experiment.yaml"))
    plan.fit(attempt="a1")
    with pytest.raises(RunExistsError, match="already exists") as raised:
        plan.fit(attempt="a1")
    assert isinstance(raised.value, FileExistsError)
    capsys.readouterr()
    assert _refused(["fit", "experiment.yaml", "--attempt", "a1"], capsys) == (
        "nnx fit: attempt 'a1' already has a run for this configuration"
    )

    def taken(self, root=None, *, overwrite=False):
        raise RunExistsError(f"run {self.id} already exists")

    monkeypatch.setattr(NNRun, "ensure_writable", taken)
    assert _refused(["fit", "experiment.yaml"], capsys) == "nnx fit: a run for this configuration already exists"


def test_a_plan_error_is_one_line(workdir, capsys):
    """FIX-231: a `PlanError` printed a header line and one indented line per problem."""
    (workdir / "cli_str_data.py").write_text("def train_loader():\n    return 'not a loader'\n")
    factory = "cli_str_data:train_loader"
    argv = ["fit", "experiment.yaml", "--set", f"data.train={factory}", "--set", f"data.val={factory}"]
    problem = "needs a re-iterable of batches (a DataLoader or a list); the factory returned 'not a loader'"
    assert _refused(argv, capsys) == f"nnx fit: data.train: {problem}; data.val: {problem}"


# --- FIX-232: an unknown key inside model, net or train is refused -------------------------------


@pytest.mark.parametrize(
    ("overrides", "refusal"),
    [
        (["train.seeed=7"], "train: unknown keys ['seeed']"),
        (["net.dropout_probz=0.5"], "net: unknown keys ['dropout_probz']"),
        (["model.devcie=cuda"], "model: unknown keys ['devcie']"),
        (["train.verbose=false"], "train: unknown keys ['verbose']"),  # an NNTrainParams field state() never holds
        (
            ["train.seeed=7", "net.dropout_probz=0.5", "model.devcie=cuda"],
            "model: unknown keys ['devcie']; net: unknown keys ['dropout_probz']; train: unknown keys ['seeed']",
        ),
    ],
    ids=["train", "net", "model", "runtime-only-field", "all-three"],
)
def test_unknown_keys_inside_a_section_exit_2(workdir, capsys, overrides, refusal):
    """FIX-232: `from_state` ignores a key it does not read, so a mistyped optional key validated `ok` and the
    fit trained without it, under the run id of the configuration without the key."""
    options = [part for item in overrides for part in ("--set", item)]
    assert _refused(["validate", "experiment.yaml", *options], capsys) == f"nnx validate: {refusal}"
    assert _refused(["fit", "experiment.yaml", *options], capsys) == f"nnx fit: {refusal}"
    assert not (workdir / "runs").exists()


_OPTIM, _SCHEDULER = NNTrainParams(n_epochs=1).optim.state(), NNTrainParams(n_epochs=1).scheduler.state()
_FACTORY = {"id": "cli.sgd", "version": 1, "config": {"nested": {"any": "key"}}}


@pytest.mark.parametrize(
    ("train", "refusal"),
    [
        ({"optim": {**_OPTIM, "grad_clip_nrom": 1.0}}, "train.optim: unknown keys ['grad_clip_nrom']"),
        ({"scheduler": {**_SCHEDULER, "clok": "optimizer_update"}}, "train.scheduler: unknown keys ['clok']"),
        (
            {
                "optim": {
                    **_OPTIM,
                    "param_groups": [{"name_pattern": "a*"}, {"name_pattern": "*", "lr_multiplyer": 0.1}],
                }
            },
            "train.optim.param_groups[1]: unknown keys ['lr_multiplyer']",
        ),
        (
            {"optim": {"factory": {**_FACTORY, "confg": {}}, "max_lr": 0.1, "wieght_decay": 0.0}, "seeed": 7},
            "train: unknown keys ['seeed']; train.optim: unknown keys ['wieght_decay']; "
            "train.optim.factory: unknown keys ['confg']",
        ),
    ],
    ids=["optim", "scheduler", "param-group", "factory-and-every-level"],
)
def test_unknown_keys_nested_in_the_train_section_exit_2(workdir, capsys, train, refusal):
    """The nested readers ignore an unknown key too: a mistyped `grad_clip_norm` trained without clipping."""
    doc = yaml.safe_load(CONFIG)
    doc["train"].update(train)
    (workdir / "nested.yaml").write_text(yaml.safe_dump(doc))
    assert _refused(["validate", "nested.yaml"], capsys) == f"nnx validate: {refusal}"
    assert _refused(["fit", "nested.yaml"], capsys) == f"nnx fit: {refusal}"
    assert not (workdir / "runs").exists()


def test_nested_defaults_written_out_validate(workdir, capsys):
    """A key a nested reader reads is known even where `state()` leaves its default out."""
    doc = yaml.safe_load(CONFIG)
    params = NNTrainParams(n_epochs=1)
    doc["train"]["optim"] = dict(params.optim.state(), grad_clip_norm=None, accumulate_grad_batches=1)
    doc["train"]["optim"]["param_groups"] = [{"name_pattern": "*", "lr": None, "options": None}]
    doc["train"]["scheduler"] = dict(params.scheduler.state(), kind=None, clock="epoch")
    doc["model"]["precision"] = {"mode": "fp32"}  # normalized away
    (workdir / "defaults.yaml").write_text(yaml.safe_dump(doc))
    assert main(["validate", "defaults.yaml"]) == 0, capsys.readouterr().err
    assert _last_line(capsys) == "ok"


def test_a_fitted_runs_run_yaml_with_a_data_section_validates(workdir, capsys):
    """FIX-232: every key a run's own `run.yaml` holds inside `model`, `net` and `train` stays accepted (the
    lineage keys a resume writes among them), and so does a default written out explicitly."""
    assert main(["fit", "experiment.yaml"]) == 0
    first = _last_line(capsys)
    assert main(["resume", "experiment.yaml", first, "--epochs", "additional"]) == 0
    doc = yaml.safe_load((workdir / "runs" / _last_line(capsys) / "run.yaml").read_text())
    assert {"data_id", "seed", "parent_run_id", "parent_checkpoint"} <= set(doc["train"])
    doc["data"] = yaml.safe_load(CONFIG)["data"]
    doc["train"].update(save_phase_checkpoints=True, resume_epochs="additional")  # defaults state() leaves out
    doc["model"]["mixed_precision"] = False
    doc["net"]["n_heads"] = None
    (workdir / "from_run.yaml").write_text(yaml.safe_dump(doc))
    assert main(["validate", "from_run.yaml"]) == 0
    assert _last_line(capsys) == "ok"


def test_a_fitted_runs_run_yaml_validates_and_fits_as_written(workdir, capsys):
    """FIX-232: every plan fit records its attempt as a top-level `salt` in `run.yaml`, and the command refused
    it as an unknown top-level key, so no `nnx fit` run's file was the starting point the docs promise."""
    assert main(["fit", "experiment.yaml", "--attempt", "first"]) == 0
    run_id = _last_line(capsys)
    recorded = (workdir / "runs" / run_id / "run.yaml").read_text()
    assert "\nsalt: plan-attempt:first\n" in recorded
    data = "data: {train: cli_toy_data:train_loader, val: cli_toy_data:val_loader, identity: toy-v1}\n"
    (workdir / "from_run.yaml").write_text(recorded + data)
    assert main(["validate", "from_run.yaml"]) == 0
    assert _last_line(capsys) == "ok"
    # the recorded salt is ignored: the attempt is a new one, or the one --attempt names
    assert main(["fit", "from_run.yaml"]) == 0
    again = _last_line(capsys)
    assert again != run_id and NNRun.load(again).salt != "plan-attempt:first"
    assert main(["fit", "from_run.yaml", "--attempt", "second"]) == 0
    assert NNRun.load(_last_line(capsys)).salt == "plan-attempt:second"
    # the file describes the same configuration: the first attempt's id is taken
    assert _refused(["fit", "from_run.yaml", "--attempt", "first"], capsys) == (
        "nnx fit: attempt 'first' already has a run for this configuration"
    )
    # every other top-level key is still refused
    (workdir / "extra.yaml").write_text(recorded + data + "transforms: []\n")
    assert _refused(["validate", "extra.yaml"], capsys) == (
        "nnx validate: extra.yaml: unknown top-level keys ['transforms']; expected model, net, train and data"
    )


@pytest.mark.skipif(not os.path.isdir("/dev/fd"), reason="needs /dev/fd")
def test_a_configuration_can_come_through_a_pipe(workdir, capsys):
    """`cat experiment.yaml | nnx validate /dev/stdin`: a pipe can be read once; a second read finds it empty."""
    reader, writer = os.pipe()
    try:
        os.write(writer, CONFIG.encode())
        os.close(writer)
        assert main(["validate", f"/dev/fd/{reader}", "--set", "train.seed=1"]) == 0
    finally:
        os.close(reader)
    assert _last_line(capsys) == "ok"


def test_a_resumed_runs_run_yaml_resumes_and_fits_as_written(workdir, capsys):
    """A resumed run's `run.yaml` records its source as `train.parent_run_id`, and `nnx resume` refused the file
    for it. A resume records its own source, so it leaves the recorded one out; a fit keeps it as lineage."""
    assert main(["fit", "experiment.yaml"]) == 0
    first = _last_line(capsys)
    assert main(["resume", "experiment.yaml", first, "--epochs", "additional"]) == 0
    second = _last_line(capsys)
    recorded = (workdir / "runs" / second / "run.yaml").read_text()
    assert f"parent_run_id: {first}" in recorded
    (workdir / "from_run.yaml").write_text(recorded + "data: " + str(yaml.safe_load(CONFIG)["data"]) + "\n")
    assert main(["resume", "from_run.yaml", second, "--epochs", "additional"]) == 0
    third = NNRun.load(_last_line(capsys))
    assert third.train.parent_run_id == second
    assert main(["fit", "from_run.yaml"]) == 0
    fresh = NNRun.load(_last_line(capsys))
    assert fresh.train.parent_run_id == first
    # how the recorded session counted its epochs is not a setting of the next run
    planned = yaml.safe_load((workdir / "from_run.yaml").read_text())
    planned["train"]["resume_epochs"] = "planned"
    (workdir / "planned.yaml").write_text(yaml.safe_dump(planned))
    assert main(["validate", "planned.yaml"]) == 0
    assert main(["fit", "planned.yaml"]) == 0
    assert main(["fit", "planned.yaml", "--set", "train.parent_run_id=null"]) == 0
    assert NNRun.load(_last_line(capsys)).train.parent_run_id is None
    assert main(["resume", "planned.yaml", second]) == 0
    assert NNRun.load(_last_line(capsys)).train.resume_epochs == "additional"
    # a hand-written value stays, whatever --set does to a parent the file never recorded
    (workdir / "written.yaml").write_text(CONFIG.replace("seed: 0", "seed: 0, resume_epochs: planned"))
    refusal = "train.resume_epochs: 'planned' continues a run's plan"
    assert refusal in _refused(["fit", "written.yaml", "--set", "train.parent_run_id=null"], capsys)
    # a parent set on the command line is no leftover of the file: the plan still refuses it beside a resume
    assert _refused(["resume", "from_run.yaml", second, "--set", "train.parent_run_id=other"], capsys).startswith(
        "nnx resume: resume: conflicts with train.parent_run_id='other'"
    )


def test_a_device_this_host_lacks_exits_2_before_a_data_factory_runs(workdir, capsys, monkeypatch):
    """`nnx fit` called the data factories and then ended in torch's traceback. `nnx validate` stays silent: the
    file may be meant for another host."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    (workdir / "loud_data.py").write_text("def train_loader():\n    raise RuntimeError('the factory ran')\n")
    data = ["--set", "data.train=loud_data:train_loader", "--set", "model.device=cuda"]
    assert main(["validate", "experiment.yaml", *data]) == 0
    assert _last_line(capsys) == "ok"
    message = _refused(["fit", "experiment.yaml", *data], capsys)
    assert message.startswith("nnx fit: model.device: ") and "CUDA" in message


# --- FIX-233: fit and resume print the run id, and only it, on stdout ----------------------------


def test_fit_and_resume_print_only_the_run_id_on_stdout(workdir, capsys):
    """FIX-233: stdout also held the "Run Details..." table and the "Run saved to" line, so
    `RUN_ID=$(nnx fit experiment.yaml)` captured 29 lines."""
    (workdir / "cli_printing_data.py").write_text(
        "from cli_toy_data import train_loader as _train_loader\n\nprint('importing the data module')\n\n\n"
        "def train_loader():\n    print('building the loader')\n    return _train_loader()\n"
    )
    assert main(["fit", "experiment.yaml", "--set", "data.train=cli_printing_data:train_loader"]) == 0
    fit = capsys.readouterr()
    (run_id,) = fit.out.splitlines()
    assert NNRun.load(run_id).id == run_id
    for line in ("importing the data module", "building the loader", "Run Details...", f"Run saved to runs/{run_id}"):
        assert line in fit.err
    assert main(["resume", "experiment.yaml", run_id, "--epochs", "additional"]) == 0
    resume = capsys.readouterr()
    (resumed,) = resume.out.splitlines()
    assert resumed != run_id and NNRun.load(resumed).train.parent_run_id == run_id
    assert "Run Details..." in resume.err


# --- FIX-234: a built plan calls its factories with the working directory importable -------------


def test_a_built_plan_calls_its_factories_with_the_working_directory_importable(workdir, monkeypatch):
    """FIX-234: outside `main`, the working directory was importable only while `build_plan` imported the
    factory, so a factory that imports a sibling module when it is called raised `ModuleNotFoundError`."""
    (workdir / "cli_lazy_helper.py").write_text("from cli_toy_data import train_loader\n")
    (workdir / "cli_lazy_data.py").write_text(
        "def train_loader():\n    from cli_lazy_helper import train_loader\n\n    return train_loader()\n\n\n"
        "def needs_argument(batch_size):\n    return train_loader()\n"
    )
    monkeypatch.delitem(sys.modules, "cli_lazy_helper", raising=False)
    before = list(sys.path)
    plan = build_plan(load_config("experiment.yaml", ["data.train=cli_lazy_data:train_loader"]))
    assert "cli_lazy_helper" not in sys.modules and sys.path == before
    (workdir / "elsewhere").mkdir()
    monkeypatch.chdir(workdir / "elsewhere")  # the directory the plan was built in stays the one imported from
    run = plan.fit().run
    assert "cli_lazy_helper" in sys.modules and sys.path == before
    assert (workdir / "elsewhere" / "runs" / run.id).is_dir()
    # the plan still sees the factory's own signature and name
    monkeypatch.chdir(workdir)
    report = build_plan(load_config("experiment.yaml", ["data.train=cli_lazy_data:needs_argument"])).validate()
    (diagnostic,) = report.diagnostics
    assert diagnostic.path == "data.train" and "<function needs_argument at " in diagnostic.message


def test_a_checkpoint_naming_a_class_torch_cannot_import_is_one_config_error(monkeypatch):
    from nnx import cli

    def unimportable(*args, **kwargs):
        raise ModuleNotFoundError("No module named 'gone'")

    monkeypatch.setattr(cli.NNCheckpoint, "load", unimportable)
    with pytest.raises(cli.ConfigError, match="cannot read best.pt: No module named 'gone'"):
        cli._load_run_checkpoint("some-run", "best", "label")
