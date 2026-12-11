"""Tests for the exporter choice on `NNModel.to_onnx`.

PyTorch 2.5+ ships a `torch.export`-based ONNX exporter (`dynamo=True`),
which became `torch.onnx.export`'s default in 2.9. `to_onnx(dynamo=None)`,
the default, follows that default; `dynamo=True` and `dynamo=False` select
an exporter explicitly. The `onnx` extra installs `onnxscript`, which the
`torch.export`-based exporter needs.

What's covered here:

- The default resolves to torch's own default on torch 2.4, 2.5-2.8 and
  2.9+ (a fake exporter with each signature), with opset 17 for the
  TorchScript exporter and 18 for the `torch.export`-based one; explicit
  arguments override both, and the default writes a checker-clean file.
- `dynamo=True` produces a non-empty file via the new exporter (gated by
  an `onnxscript` importorskip).
- When `onnxscript` isn't importable, the default names `dynamo=False`,
  and both the default and `dynamo=True` name the
  `thekaveh-nnx[onnx-dynamo]` extra.
"""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path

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


def test_to_onnx_dynamo_true_writes_file(tmp_path, skip_on_dynamo_dispatch_error):
    """`dynamo=True` runs the torch.export-based exporter and writes a
    non-empty ONNX file. Skipped when `onnxscript` isn't installed (the
    dep is intentionally opt-in via `thekaveh-nnx[onnx-dynamo]`), or when the
    installed torch / onnxscript combo can't dispatch one of the prims/aten
    ops this model emits — see ``_skip_if_dynamo_dispatch_error`` in
    ``conftest.py`` for the upstream-version-skew rationale."""
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")

    model = _model()
    onnx_path = tmp_path / "model_dynamo.onnx"
    example = torch.randn(2, 4)

    try:
        out = model.to_onnx(str(onnx_path), example_input=example, dynamo=True)
    except Exception as e:
        skip_on_dynamo_dispatch_error(e)
        raise  # unreachable — helper either skips or re-raises

    assert Path(out).exists()
    assert os.path.getsize(out) > 0


def test_to_onnx_default_writes_a_checker_clean_file(tmp_path, skip_on_dynamo_dispatch_error):
    """Omitting `dynamo` runs the exporter torch.onnx.export defaults to on the installed torch, and the
    file passes the ONNX checker."""
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")

    onnx_path = tmp_path / "model_default.onnx"
    try:
        out = _model().to_onnx(str(onnx_path), example_input=torch.randn(2, 4))
    except Exception as e:
        skip_on_dynamo_dispatch_error(e)
        raise  # unreachable — helper either skips or re-raises

    import onnx

    onnx.checker.check_model(out)


def _fake_export(calls, dynamo_default):
    """A stand-in for torch.onnx.export with the signature of a given torch: no `dynamo` argument
    (torch 2.4) or one whose default is `dynamo_default` (False on torch 2.5-2.8, True from 2.9)."""

    def export_without_dynamo(
        model, args, f, input_names=None, output_names=None, dynamic_axes=None, opset_version=None
    ):
        calls.append({"opset_version": opset_version})
        Path(f).write_bytes(b"onnx")

    def export_with_dynamo(
        model,
        args,
        f,
        input_names=None,
        output_names=None,
        dynamic_axes=None,
        dynamic_shapes=None,
        opset_version=None,
        dynamo=dynamo_default,
        verbose=None,
    ):
        calls.append({"dynamo": dynamo, "opset_version": opset_version})
        Path(f).write_bytes(b"onnx")

    return export_without_dynamo if dynamo_default is None else export_with_dynamo


@pytest.mark.parametrize(
    ("dynamo_default", "expected"),
    [
        (None, {"opset_version": 17}),
        (False, {"dynamo": False, "opset_version": 17}),
        (True, {"dynamo": True, "opset_version": 18}),
    ],
    ids=["torch-2.4", "torch-2.5-to-2.8", "torch-2.9-and-later"],
)
def test_to_onnx_follows_the_exporter_torch_defaults_to(tmp_path, monkeypatch, dynamo_default, expected):
    """`dynamo=None` resolves to torch.onnx.export's own default and passes it explicitly (torch 2.4 has
    no `dynamo` argument, so none is passed); `opset_version=None` asks the TorchScript exporter for 17
    and the torch.export-based one for 18."""
    pytest.importorskip("onnx")
    monkeypatch.setitem(sys.modules, "onnxscript", types.ModuleType("onnxscript"))
    calls: list[dict] = []
    monkeypatch.setattr(torch.onnx, "export", _fake_export(calls, dynamo_default))

    _model().to_onnx(str(tmp_path / "model.onnx"), example_input=torch.randn(2, 4))

    assert calls == [expected]


def test_an_explicit_exporter_and_opset_override_the_default(tmp_path, monkeypatch):
    pytest.importorskip("onnx")
    monkeypatch.setitem(sys.modules, "onnxscript", types.ModuleType("onnxscript"))
    calls: list[dict] = []
    monkeypatch.setattr(torch.onnx, "export", _fake_export(calls, True))

    _model().to_onnx(str(tmp_path / "legacy.onnx"), example_input=torch.randn(2, 4), dynamo=False)
    _model().to_onnx(str(tmp_path / "dynamo.onnx"), example_input=torch.randn(2, 4), dynamo=True, opset_version=19)

    assert calls == [{"dynamo": False, "opset_version": 17}, {"dynamo": True, "opset_version": 19}]


def test_the_default_exporter_without_onnxscript_names_the_extra_and_dynamo_false(tmp_path, monkeypatch):
    """On torch>=2.9 the default is the torch.export-based exporter: without `onnxscript` the
    ImportError names `dynamo=False` and the registry's extra for `onnxscript`, and nothing is written."""
    pytest.importorskip("onnx")
    monkeypatch.setitem(sys.modules, "onnxscript", None)
    calls: list[dict] = []
    monkeypatch.setattr(torch.onnx, "export", _fake_export(calls, True))
    out = tmp_path / "model.onnx"

    expected = r'^to_onnx\(\) .*pass dynamo=False.* needs onnxscript: pip install "thekaveh-nnx\[onnx-dynamo\]"'
    with pytest.raises(ImportError, match=expected):
        _model().to_onnx(str(out), example_input=torch.randn(2, 4))

    assert calls == [] and not out.exists()


def test_to_onnx_dynamo_true_without_onnxscript_raises_clear_error(tmp_path, monkeypatch):
    """When `onnxscript` is missing, `dynamo=True` must raise an
    `ImportError` that names the `thekaveh-nnx[onnx-dynamo]` extra. Without this
    lazy guard, torch would surface a less actionable error (or even
    appear to succeed in some versions) — both bad UX."""
    pytest.importorskip("onnx")
    # Simulate `onnxscript` being uninstalled even if it happens to be
    # available in the test environment.
    monkeypatch.setitem(sys.modules, "onnxscript", None)

    model = _model()
    onnx_path = tmp_path / "model_no_onnxscript.onnx"
    example = torch.randn(2, 4)

    with pytest.raises(ImportError, match=r"onnx-dynamo"):
        model.to_onnx(str(onnx_path), example_input=example, dynamo=True)


def test_to_onnx_dynamo_true_preserves_exporter_typeerror(tmp_path, monkeypatch):
    """A real exporter/model TypeError must not be rewritten as an
    old-torch missing-dynamo message."""
    pytest.importorskip("onnxscript")

    def fake_export(*args, dynamo=False, **kwargs):  # noqa: ARG001
        raise TypeError("model exploded")

    monkeypatch.setattr(torch.onnx, "export", fake_export)

    model = _model()
    with pytest.raises(TypeError, match="model exploded"):
        model.to_onnx(str(tmp_path / "model.onnx"), example_input=torch.randn(2, 4), dynamo=True)


def test_dynamo_external_data_is_named_after_the_target(tmp_path, skip_on_dynamo_dispatch_error):
    """torch names external data after the file it writes. The export used to write into a hidden partial
    file, so model.onnx referenced `.model.onnx.<random>.partial.data` and every export leaked one."""
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    model = NNModel(
        net_params=NNParams(input_dim=4, output_dim=2, hidden_dims=[64], dropout_prob=0.0, activation=Activations.RELU),
        params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )
    path = tmp_path / "model.onnx"
    try:
        for _ in range(2):  # a re-export leaks nothing either
            model.to_onnx(str(path), example_input=torch.randn(2, 4), dynamo=True)
    except Exception as error:
        skip_on_dynamo_dispatch_error(error)
        raise
    assert sorted(os.listdir(tmp_path)) == ["model.onnx", "model.onnx.data"]
    graph = onnx.load(str(path), load_external_data=False).graph
    locations = {
        entry.value
        for init in graph.initializer
        if init.data_location == onnx.TensorProto.EXTERNAL
        for entry in init.external_data
        if entry.key == "location"
    }
    assert locations == {"model.onnx.data"}
    onnx.checker.check_model(str(path))
