"""The ``nnx`` command (``nnx.cli``): configuration, validate, fit, resume, export."""

from __future__ import annotations

import importlib
import sys
import textwrap
import tomllib
from pathlib import Path

import numpy as np
import pytest
import torch

from nnx import ExperimentPlan, NNModelParams, NNParams, NNTrainParams
from nnx.cli import load_config, main
from nnx.nn.enum.activations import Activations
from nnx.nn.enum.checkpoints import Checkpoints
from nnx.nn.enum.devices import Devices
from nnx.nn.enum.losses import Losses
from nnx.nn.enum.nets import Nets
from nnx.nn.nn_model import NNModel
from nnx.nn.params.nn_checkpoint import NNCheckpoint
from nnx.nn.params.nn_run import NNRun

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
