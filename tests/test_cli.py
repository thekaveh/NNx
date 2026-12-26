"""The ``nnx`` command (``nnx.cli``): configuration, validate, fit, resume, export."""

from __future__ import annotations

import importlib
import os
import sys
import textwrap
import tomllib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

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
