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
  `thekaveh-nnx[onnx]` extra.
- A 1-row example exports with a dynamic batch, and a TorchScript net takes
  the TorchScript exporter by default (FIX-174).
"""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from nnx._onnx import export_accepts_dynamo
from nnx.nn.enum.activations import Activations
from nnx.nn.enum.devices import Devices
from nnx.nn.enum.losses import Losses
from nnx.nn.enum.nets import Nets
from nnx.nn.nn_model import NNModel
from nnx.nn.params.nn_model_params import NNModelParams
from nnx.nn.params.nn_params import NNParams
from nnx.nn.params.nn_transformer_params import NNTransformerParams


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

    expected = r'^to_onnx\(\) .*pass dynamo=False.* needs onnxscript: pip install "thekaveh-nnx\[onnx\]"'
    with pytest.raises(ImportError, match=expected):
        _model().to_onnx(str(out), example_input=torch.randn(2, 4))

    assert calls == [] and not out.exists()


def test_to_onnx_dynamo_true_without_onnxscript_raises_clear_error(tmp_path, monkeypatch):
    """When `onnxscript` is missing, `dynamo=True` must raise an
    `ImportError` that names the `thekaveh-nnx[onnx]` extra. Without this
    lazy guard, torch would surface a less actionable error (or even
    appear to succeed in some versions) — both bad UX."""
    pytest.importorskip("onnx")
    # Simulate `onnxscript` being uninstalled even if it happens to be
    # available in the test environment.
    monkeypatch.setitem(sys.modules, "onnxscript", None)

    model = _model()
    onnx_path = tmp_path / "model_no_onnxscript.onnx"
    example = torch.randn(2, 4)

    with pytest.raises(ImportError, match=r'thekaveh-nnx\[onnx\]"'):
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


# --- FIX-174: a 1-row example and a TorchScript net under the default exporter ---


def _transformer() -> NNModel:
    """A 1-layer TransformerNN over 32 token ids: int64 input (batch, 8), logits (batch, 8, 32) out."""
    torch.manual_seed(0)
    return NNModel(
        net_params=NNTransformerParams(
            input_dim=32,
            output_dim=32,
            vocab_size=32,
            n_layers=1,
            d_model=16,
            n_heads=2,
            max_seq_len=8,
            dropout_prob=0.0,
        ),
        params=NNModelParams(net=Nets.TRANSFORMER, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )


def _scripted() -> NNModel:
    """An NNModel around a TorchScript (`torch.jit.script`) net, 4 features in, 2 logits out."""
    torch.manual_seed(0)
    return NNModel(
        module=torch.jit.script(torch.nn.Sequential(torch.nn.Linear(4, 2))),
        params=NNModelParams(device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )


@pytest.mark.parametrize("dynamo", [None, True], ids=["default", "dynamo-true"])
def test_a_one_row_transformer_example_exports_and_runs_at_any_batch(tmp_path, dynamo, skip_on_dynamo_dispatch_error):
    """FIX-174: torch.export fixes a batch of 1 as a constant, which contradicts the dynamic batch
    `dynamic_batch=True` declares, and a TransformerNN export failed with "Invalid ranges [2:1]". The
    `torch.export`-based exporter now traces two copies of a 1-row example, so the export succeeds and the
    file runs in ONNX Runtime at batch 1 and batch 3."""
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    ort = pytest.importorskip("onnxruntime")
    if dynamo and not export_accepts_dynamo():
        pytest.skip("dynamo=True needs torch>=2.5")
    model = _transformer()
    path = tmp_path / "lm.onnx"
    example = torch.randint(0, 32, (1, 8), generator=torch.Generator().manual_seed(0))
    try:
        model.to_onnx(str(path), example_input=example, dynamo=dynamo)
    except Exception as error:
        skip_on_dynamo_dispatch_error(error)
        raise
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    model.net.eval()
    for batch in (1, 3):
        tokens = torch.randint(0, 32, (batch, 8), generator=torch.Generator().manual_seed(batch))
        (logits,) = session.run(None, {session.get_inputs()[0].name: tokens.numpy()})
        with torch.no_grad():
            expected = model.net(tokens).numpy()
        assert logits.shape == (batch, 8, 32)
        np.testing.assert_allclose(logits, expected, rtol=1e-4, atol=1e-5)


def test_a_one_row_example_is_traced_as_two_rows_only_by_the_dynamic_torch_export_path(monkeypatch, tmp_path):
    """FIX-174: the `torch.export`-based exporter with `dynamic_batch=True` gets two copies of a 1-row
    example; `dynamic_batch=False`, the TorchScript exporter and a 2-row example get the example as given."""
    pytest.importorskip("onnx")
    monkeypatch.setitem(sys.modules, "onnxscript", types.ModuleType("onnxscript"))
    seen: list[tuple[bool, tuple[int, ...]]] = []

    def export(net, args, f, *, dynamo=False, **kwargs):  # noqa: ARG001
        seen.append((dynamo, tuple(args[0].shape)))
        Path(f).write_bytes(b"onnx")

    monkeypatch.setattr(torch.onnx, "export", export)
    model, row = _model(), torch.randn(1, 4)
    model.to_onnx(str(tmp_path / "a.onnx"), example_input=row, dynamo=True)
    model.to_onnx(str(tmp_path / "b.onnx"), example_input=row, dynamo=True, dynamic_batch=False)
    model.to_onnx(str(tmp_path / "c.onnx"), example_input=row, dynamo=False)
    model.to_onnx(str(tmp_path / "d.onnx"), example_input=torch.randn(2, 4), dynamo=True)
    assert seen == [(True, (2, 4)), (True, (1, 4)), (False, (1, 4)), (True, (2, 4))]


def test_a_torchscript_net_takes_the_torchscript_exporter_by_default(tmp_path, monkeypatch):
    """FIX-174: torch.export cannot trace a ScriptModule, so where torch defaults to the `torch.export`-based
    exporter, a default export of a ScriptModule net resolves to `dynamo=False` (opset 17) and needs no
    `onnxscript`. An explicit `dynamo=True` is passed through unchanged."""
    pytest.importorskip("onnx")
    monkeypatch.setitem(sys.modules, "onnxscript", None)  # the default no longer needs it for this net
    calls: list[dict] = []
    monkeypatch.setattr(torch.onnx, "export", _fake_export(calls, True))
    model = _scripted()
    model.to_onnx(str(tmp_path / "default.onnx"), example_input=torch.randn(2, 4))
    monkeypatch.setitem(sys.modules, "onnxscript", types.ModuleType("onnxscript"))
    model.to_onnx(str(tmp_path / "explicit.onnx"), example_input=torch.randn(2, 4), dynamo=True)
    assert calls == [{"dynamo": False, "opset_version": 17}, {"dynamo": True, "opset_version": 18}]


def test_a_torchscript_net_exports_by_default_and_runs_in_onnx_runtime(tmp_path):
    """FIX-174: a default `to_onnx` of a ScriptModule net used to raise `TorchExportError` on torch>=2.9.
    It now writes one self-contained file that matches the net in ONNX Runtime at a new batch size."""
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    model = _scripted()
    path = tmp_path / "scripted.onnx"
    model.to_onnx(str(path), example_input=torch.randn(2, 4))
    assert sorted(os.listdir(tmp_path)) == ["scripted.onnx"]  # the TorchScript exporter writes no external data
    x = torch.randn(5, 4, generator=torch.Generator().manual_seed(0))
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    (out,) = session.run(None, {session.get_inputs()[0].name: x.numpy()})
    with torch.no_grad():
        expected = model.net(x).numpy()
    np.testing.assert_allclose(out, expected, rtol=1e-4, atol=1e-5)
