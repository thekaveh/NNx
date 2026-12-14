"""Input-coercion contracts for ``NNModel.to_onnx``.

The exporter accepts three shapes for ``example_input``:

  * ``torch.Tensor`` (single input)         — historical Python API.
  * ``np.ndarray``   (single input)         — convenience for numpy callers.
  * ``tuple[Tensor | ndarray, ...]``        — multi-input nets.

The bug this file regresses against: the np.ndarray singleton case used
to fall into the iterable branch of the normalizer and get unpacked
row-by-row, so a single ``np.zeros((2, 4))`` produced an ONNX model with
two inputs of shape ``(4,)`` instead of one input of shape ``(2, 4)``.
"""

from __future__ import annotations

import os
import re
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from nnx.nn.enum.activations import Activations
from nnx.nn.enum.devices import Devices
from nnx.nn.enum.losses import Losses
from nnx.nn.enum.nets import Nets
from nnx.nn.nn_model import NNModel
from nnx.nn.params.nn_model_params import NNModelParams
from nnx.nn.params.nn_params import NNParams


def _model() -> NNModel:
    return NNModel(
        net_params=NNParams(
            input_dim=4,
            output_dim=2,
            hidden_dims=[8],
            dropout_prob=0.0,
            activation=Activations.RELU,
        ),
        params=NNModelParams(
            net=Nets.FEED_FWD,
            device=Devices.CPU,
            loss=Losses.CROSS_ENTROPY,
        ),
    )


def _onnx_input_count(path: str) -> int:
    """Return the number of declared inputs on the exported ONNX graph."""
    import onnx

    model = onnx.load(path)
    return len(model.graph.input)


def test_to_onnx_accepts_torch_tensor_single_input(tmp_path):
    """Baseline — torch.Tensor singleton produces exactly one ONNX input.
    Pairs with the np.ndarray regression below; locks the two paths to
    the same observable contract."""
    pytest.importorskip("onnx")

    model = _model()
    onnx_path = tmp_path / "torch_singleton.onnx"
    out = model.to_onnx(str(onnx_path), example_input=torch.randn(2, 4))

    assert Path(out).exists()
    assert os.path.getsize(out) > 0
    assert _onnx_input_count(out) == 1


def test_to_onnx_accepts_numpy_ndarray_single_input(tmp_path):
    """Regression — a single 2-D np.ndarray must produce ONE ONNX input,
    not ``first_dim`` of them. The buggy normalizer treated the array
    as iterable (np.ndarray IS iterable — it iterates rows) and unpacked
    ``np.zeros((2, 4))`` into two rank-1 inputs of shape ``(4,)``."""
    pytest.importorskip("onnx")

    model = _model()
    onnx_path = tmp_path / "numpy_singleton.onnx"
    out = model.to_onnx(str(onnx_path), example_input=np.zeros((2, 4), dtype=np.float32))

    assert Path(out).exists()
    assert os.path.getsize(out) > 0
    assert _onnx_input_count(out) == 1, (
        f"single np.ndarray must produce 1 ONNX input, got {_onnx_input_count(out)} "
        "— normalizer is unpacking the array row-by-row"
    )

    import onnx

    onnx.checker.check_model(str(onnx_path))


def test_to_onnx_accepts_tuple_of_tensors(tmp_path):
    """Tuple-of-tensors path — multi-input nets stay supported. Reaches
    the tuple branch by construction; FeedFwdNN only has one input so we
    re-use the singleton coercion through a length-1 tuple."""
    pytest.importorskip("onnx")

    model = _model()
    onnx_path = tmp_path / "tuple_singleton.onnx"
    out = model.to_onnx(str(onnx_path), example_input=(torch.randn(2, 4),))

    assert Path(out).exists()
    assert os.path.getsize(out) > 0
    assert _onnx_input_count(out) == 1


def test_to_onnx_accepts_tuple_with_numpy_element(tmp_path):
    """Mixed tuple — one numpy element gets coerced to tensor at the
    boundary; no row-unpacking. Same input-count contract."""
    pytest.importorskip("onnx")

    model = _model()
    onnx_path = tmp_path / "tuple_with_numpy.onnx"
    out = model.to_onnx(str(onnx_path), example_input=(np.zeros((2, 4), dtype=np.float32),))

    assert Path(out).exists()
    assert _onnx_input_count(out) == 1


def test_to_onnx_restores_training_mode_after_call(tmp_path):
    """Regression: `to_onnx` must leave `self.net.training` exactly as
    it found it. Pre-fix it called `self.net.eval()` without a paired
    restore — the canonical train → to_onnx → train-more loop silently
    disabled Dropout / BatchNorm-running-stats on the next training
    step. Matches the non-destructive contract enforced by every
    sibling inference helper (predict / evaluate / generate / sample /
    embed_texts / lr_finder)."""
    pytest.importorskip("onnx")

    model = _model()
    model.net.train()
    assert model.net.training is True

    model.to_onnx(str(tmp_path / "restore_train.onnx"), example_input=torch.randn(2, 4))

    assert model.net.training is True, "to_onnx() did not restore training-mode"


def test_to_onnx_preserves_eval_mode_caller(tmp_path):
    """Symmetric: a caller already in eval() must stay in eval() after
    `to_onnx` returns. The fix's `if was_training: self.net.train()`
    branch must not flip an eval-mode caller into train."""
    pytest.importorskip("onnx")

    model = _model()
    model.net.eval()
    assert model.net.training is False

    model.to_onnx(str(tmp_path / "preserve_eval.onnx"), example_input=torch.randn(2, 4))

    assert model.net.training is False


class _TensorToy(torch.nn.Module):
    """A registered, tensor-output toy (FEAT-006)."""

    def __init__(self, width: int = 5) -> None:
        super().__init__()
        self.body = torch.nn.Sequential(torch.nn.Linear(4, width), torch.nn.GELU(), torch.nn.Linear(width, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


def test_registered_tensor_output_modules_export_and_match_onnx_runtime(tmp_path):
    """The exported graph of a registered module runs in ONNX Runtime and
    matches the CPU model. Needs `onnxruntime` (the `dev` extra): without it
    the test reports skipped, never passed."""
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    from nnx import ModelSpec, register_model_factory, unregister_model_factory

    register_model_factory("tests.onnx_toy", 1, lambda config: _TensorToy(**config))
    try:
        model = NNModel(params=NNModelParams(net=ModelSpec("tests.onnx_toy", 1, {"width": 5}), device=Devices.CPU))
        path = str(tmp_path / "toy.onnx")
        model.to_onnx(path, example_input=torch.randn(2, 4))
        X = torch.randn(7, 4, generator=torch.Generator().manual_seed(0))
        session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        (onnx_out,) = session.run(None, {session.get_inputs()[0].name: X.numpy()})
        np.testing.assert_allclose(onnx_out, model.predict(X).logits, rtol=1e-4, atol=1e-5)
        assert onnx_out.shape == (7, 3)  # the batch dimension stayed dynamic
    finally:
        unregister_model_factory("tests.onnx_toy", 1)


def test_to_onnx_without_onnx_raises_an_import_error_naming_the_extra(tmp_path, monkeypatch):
    """#570: without `onnx`, torch's legacy exporter raised a RuntimeError
    (``OnnxExporterError: Module onnx is not installed!``) naming no extra.
    ``to_onnx(dynamo=False)`` refuses first with an ImportError naming
    ``thekaveh-nnx[onnx]``; nothing is written and the training mode stays."""
    monkeypatch.setitem(sys.modules, "onnx", None)  # not installed
    model = _model()
    model.net.train()
    out = tmp_path / "missing_onnx.onnx"
    with pytest.raises(ImportError, match=re.escape("pip install thekaveh-nnx[onnx]")):
        model.to_onnx(str(out), example_input=torch.randn(2, 4))
    assert not out.exists() and model.net.training


def _fake_dynamo_export(fail: bool):
    def export(net, args, f, *, dynamo=False, **kwargs):
        with open(f, "wb") as handle:
            handle.write(b"graph")
        with open(f"{f}.data", "wb") as handle:  # torch names external data after the file it writes
            handle.write(b"weights")
        if fail:
            raise RuntimeError("export failed")

    return export


def test_external_data_moves_beside_the_target_under_the_exporters_name(tmp_path, monkeypatch):
    pytest.importorskip("onnx")
    monkeypatch.setitem(sys.modules, "onnxscript", types.ModuleType("onnxscript"))
    monkeypatch.setattr(torch.onnx, "export", _fake_dynamo_export(fail=False))
    path = tmp_path / "model.onnx"
    out = _model().to_onnx(str(path), example_input=torch.randn(2, 4), dynamic_batch=False, dynamo=True)
    assert out == str(path)
    assert sorted(os.listdir(tmp_path)) == ["model.onnx", "model.onnx.data"]
    assert (tmp_path / "model.onnx.data").read_bytes() == b"weights"


def test_a_failed_export_leaves_no_external_data_behind(tmp_path, monkeypatch):
    pytest.importorskip("onnx")
    path = tmp_path / "model.onnx"
    path.write_bytes(b"previous export")
    monkeypatch.setitem(sys.modules, "onnxscript", types.ModuleType("onnxscript"))
    monkeypatch.setattr(torch.onnx, "export", _fake_dynamo_export(fail=True))
    with pytest.raises(RuntimeError, match="export failed"):
        _model().to_onnx(str(path), example_input=torch.randn(2, 4), dynamic_batch=False, dynamo=True)
    assert path.read_bytes() == b"previous export"
    assert sorted(os.listdir(tmp_path)) == ["model.onnx"]


def test_a_failed_export_leaves_the_previous_onnx_file_intact(tmp_path, monkeypatch):
    """torch's legacy writer opens its target with "wb": a failed export used to truncate an
    existing model.onnx. The export now goes to a partial file that is renamed only when complete."""
    pytest.importorskip("onnx")
    path = tmp_path / "model.onnx"
    path.write_bytes(b"previous export")

    def failing_export(net, args, f, **kwargs):
        with open(f, "wb") as handle:  # a partial write, then the failure
            handle.write(b"trunc")
        raise RuntimeError("export failed")

    monkeypatch.setattr(torch.onnx, "export", failing_export)
    model = _model()
    with pytest.raises(RuntimeError, match="export failed"):
        model.to_onnx(str(path), example_input=torch.randn(2, 4))

    assert path.read_bytes() == b"previous export"
    assert sorted(os.listdir(tmp_path)) == ["model.onnx"]
