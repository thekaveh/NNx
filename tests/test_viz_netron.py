"""Tests for nnx.viz.netron_export — ONNX-via-torch.onnx export.

Contracts:
- Produces a non-empty .onnx file at the given path.
- File parses as valid ONNX (round-trip through `onnx.load`).
- Accepts NNModel (unwraps to .net) and raw nn.Module.
- `launch=False` (default) does NOT spawn the Netron viewer — we never
  import / call `netron.start` in CI.
"""

from __future__ import annotations

import os

import pytest
import torch
from torch import nn

# Same optional-extra convention every other gated test file follows:
# skip gracefully when the required extras aren't installed (the
# shipped sdist's suite must not hard-fail without them).
# onnx is needed by torch.onnx.export's proto save in EVERY test here,
# not just the explicit round-trip import below.
pytest.importorskip("onnx")

from nnx import (  # noqa: E402
    Activations,
    Devices,
    Losses,
    Nets,
    NNModel,
    NNModelParams,
    NNParams,
)
from nnx.viz import netron_export


@pytest.fixture
def tiny_feedfwd() -> NNModel:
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


def test_netron_export_produces_valid_onnx_file(tmp_path, tiny_feedfwd):
    out = tmp_path / "model.onnx"
    returned = netron_export(tiny_feedfwd, str(out), torch.randn(1, 4))
    assert returned == str(out)
    assert out.exists()
    assert os.path.getsize(out) > 0
    # Round-trip via the onnx package (gated module-level above) to
    # confirm the file is structurally valid, not just non-empty.
    import onnx

    model_proto = onnx.load(str(out))
    onnx.checker.check_model(model_proto)


def test_netron_export_accepts_raw_nn_module(tmp_path):
    net = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
    out = tmp_path / "raw.onnx"
    netron_export(net, str(out), torch.randn(1, 4))
    assert out.exists() and os.path.getsize(out) > 0


def test_netron_export_does_not_launch_by_default(tmp_path, tiny_feedfwd, monkeypatch):
    # Sentinel: if netron.start gets called under launch=False the test
    # fails loudly. Guards against future regressions where someone
    # flips the default or forgets the `if launch:` gate.
    called = {"v": False}

    def _fail_if_called(_path: str) -> None:
        called["v"] = True
        raise AssertionError("netron.start must not run under launch=False")

    # Stub the import target so the test doesn't require `netron` to be
    # installed in CI's minimal env. (It *is* installed in this worktree
    # but we want the test resilient to the dep being optional.)
    import sys
    import types

    fake_netron = types.ModuleType("netron")
    fake_netron.start = _fail_if_called  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "netron", fake_netron)

    netron_export(tiny_feedfwd, str(tmp_path / "no_launch.onnx"), torch.randn(1, 4))
    assert called["v"] is False


def test_netron_export_launch_true_invokes_netron_start(tmp_path, tiny_feedfwd, monkeypatch):
    # When the caller explicitly opts in to `launch=True` we should
    # forward to `netron.start(path)`. Stub it out so the test doesn't
    # actually spawn a viewer process.
    seen: dict[str, str] = {}

    def _capture(path: str) -> None:
        seen["path"] = path

    import sys
    import types

    fake_netron = types.ModuleType("netron")
    fake_netron.start = _capture  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "netron", fake_netron)

    out = tmp_path / "launched.onnx"
    netron_export(tiny_feedfwd, str(out), torch.randn(1, 4), launch=True)
    assert seen.get("path") == str(out)


def test_netron_export_launch_true_without_netron_raises(tmp_path, tiny_feedfwd, monkeypatch):
    # Simulate `netron` not being installed so we can verify the
    # ImportError message names the correct extra. The import is checked
    # before the export, so a missing viewer leaves no file on disk.
    import sys

    monkeypatch.setitem(sys.modules, "netron", None)
    out = tmp_path / "missing_netron.onnx"
    with pytest.raises(ImportError, match=r"viz-interactive"):
        netron_export(tiny_feedfwd, str(out), torch.randn(1, 4), launch=True)
    assert not out.exists()


def test_netron_export_without_onnx_raises_an_import_error_naming_the_extra(tmp_path, tiny_feedfwd, monkeypatch):
    # #570: torch's exporter raised a RuntimeError naming no extra; the
    # ImportError names the onnx extra, before anything is written.
    import re
    import sys

    monkeypatch.setitem(sys.modules, "onnx", None)
    out = tmp_path / "missing_onnx.onnx"
    with pytest.raises(ImportError, match=re.escape("pip install thekaveh-nnx[onnx]")):
        netron_export(tiny_feedfwd, str(out), torch.randn(1, 4))
    assert not out.exists()


def test_netron_export_casts_a_numpy_float64_example_to_the_net_dtype(tmp_path):
    import numpy as np

    path = netron_export(nn.Linear(3, 2), str(tmp_path / "linear.onnx"), np.random.default_rng(0).random((4, 3)))
    assert os.path.exists(path)


def test_netron_export_keeps_integer_token_inputs(tmp_path):
    import torch

    net = nn.Sequential(nn.Embedding(10, 4), nn.Linear(4, 2))
    path = netron_export(net, str(tmp_path / "tokens.onnx"), torch.tensor([[1, 2, 3]]))
    assert os.path.exists(path)


def test_a_failed_export_leaves_the_previous_file_intact(tmp_path, tiny_feedfwd, monkeypatch):
    """FIX-184: torch's exporter opens its target with "wb", so a failure part-way truncated the earlier
    export; the export is staged beside the target and moved onto it only once complete."""
    out = tmp_path / "model.onnx"
    netron_export(tiny_feedfwd, str(out), torch.randn(1, 4))
    previous = out.read_bytes()

    def interrupted_export(model, args, f, *more, **kwargs):
        with open(f, "wb") as handle:  # a partial write, then the failure
            handle.write(b"truncated")
        raise RuntimeError("export failed")

    monkeypatch.setattr(torch.onnx, "export", interrupted_export)
    with pytest.raises(RuntimeError, match="export failed"):
        netron_export(tiny_feedfwd, str(out), torch.randn(1, 4))
    assert out.read_bytes() == previous
    assert os.listdir(tmp_path) == ["model.onnx"]  # no staging directory left behind
    assert tiny_feedfwd.net.training  # the training mode is restored after a failure too


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
def test_a_re_export_keeps_the_files_mode(tmp_path, tiny_feedfwd):
    out = tmp_path / "model.onnx"
    netron_export(tiny_feedfwd, str(out), torch.randn(1, 4))
    os.chmod(out, 0o600)
    netron_export(tiny_feedfwd, str(out), torch.randn(1, 4))
    assert os.stat(out).st_mode & 0o777 == 0o600
    assert os.listdir(tmp_path) == ["model.onnx"]


def test_a_merged_lora_net_exports(tmp_path):
    """FIX-217: netron_export always uses the TorchScript exporter, which calls state_dict(), and a merged
    LoRALinear refuses that, so a merged net that NNModel.to_onnx exports (#1426) failed here. The export
    runs with each merged layer's state read as its base layer's: the file holds the merged weights and
    computes the merged net's outputs, and the layers refuse state_dict() again afterwards."""
    import numpy as np
    import onnx
    from onnx.reference import ReferenceEvaluator

    from tests.test_peft_lora_merge import _merged_model

    model = _merged_model()  # a FeedFwdNN 8-16-3 whose two LoRA layers are merged
    out = tmp_path / "merged.onnx"
    assert netron_export(model, str(out), torch.randn(2, 8)) == str(out)
    proto = onnx.load(str(out))
    onnx.checker.check_model(proto)
    assert {"layers.0.base.weight", "layers.1.base.weight"} <= {tensor.name for tensor in proto.graph.initializer}
    x = torch.randn(5, 8, generator=torch.Generator().manual_seed(1))
    (got,) = ReferenceEvaluator(proto).run(None, {"input_0": x.numpy()})
    model.net.eval()
    with torch.no_grad():
        np.testing.assert_allclose(got, model.net(x).numpy(), rtol=1e-4, atol=1e-5)
    with pytest.raises(RuntimeError, match="is merged into its base weight"):
        model.net.state_dict()
    assert os.listdir(tmp_path) == ["merged.onnx"]
