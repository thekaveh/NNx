"""FEAT-178: ``NNModel.to_pt2`` compiles a network with ``torch.export`` and AOTInductor, and the
package computes the network's logits at every batch size."""

from __future__ import annotations

import os

import numpy as np
import pytest
import torch
import torch._inductor

from nnx import NNModel
from nnx.export_conformance import CONV_MODEL, MODEL, TRANSFORMER_MODEL, build_model

needs_aoti = pytest.mark.skipif(
    not hasattr(torch._inductor, "aoti_compile_and_package"), reason="to_pt2 needs torch>=2.6 (AOTInductor packages)"
)


def _inputs(config, batch: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    if config["net"] == "transformer":  # int64 token ids
        return torch.randint(0, config["vocab_size"], (batch, config["max_seq_len"]), generator=generator)
    return torch.randn(batch, config["input_dim"], generator=generator)


def _modes(net: torch.nn.Module) -> list[tuple[str, bool]]:
    return [(name, module.training) for name, module in net.named_modules()]


@needs_aoti
@pytest.mark.parametrize("config", [MODEL, TRANSFORMER_MODEL, CONV_MODEL], ids=["feedfwd", "transformer", "conv"])
def test_a_pt2_package_computes_the_networks_logits_at_every_batch(tmp_path, config):
    model = build_model(config)
    model.net.train()
    next(module for module in model.net.modules() if module is not model.net).eval()  # a mixed mode to restore
    modes = _modes(model.net)
    path = model.to_pt2(tmp_path / "out" / "model.pt2", _inputs(config, 2, 7))
    assert path == str(tmp_path / "out" / "model.pt2")
    assert sorted(os.listdir(tmp_path / "out")) == ["model.pt2"]
    assert _modes(model.net) == modes
    runner = torch._inductor.aoti_load_package(path)
    for batch in (1, 2, 3, 7):
        x = _inputs(config, batch, 1000 + batch)
        got = runner(x)
        expected = np.asarray(model.predict(x).logits)
        np.testing.assert_allclose(got.detach().numpy(), expected, rtol=1e-4, atol=1e-5)


@needs_aoti
def test_a_fixed_batch_package_accepts_a_one_row_example(tmp_path):
    model = build_model(MODEL)
    path = model.to_pt2(tmp_path / "model.pt2", _inputs(MODEL, 1, 7), dynamic_batch=False)
    x = _inputs(MODEL, 1, 1001)
    got = torch._inductor.aoti_load_package(path)(x)
    np.testing.assert_allclose(got.detach().numpy(), np.asarray(model.predict(x).logits), rtol=1e-4, atol=1e-5)
    # FIX-177: with dynamic_batch=False the recorded shape includes the example's batch.
    runner = NNModel.load_pt2(path)
    np.testing.assert_allclose(runner(x).detach().numpy(), got.detach().numpy())
    with pytest.raises(ValueError, match=r"tensor of shape \(1, 4\); got torch\.float32 \(2, 4\)$"):
        runner(_inputs(MODEL, 2, 1002))


@needs_aoti
def test_refused_exports_write_nothing(tmp_path):
    model = build_model(MODEL)
    out = tmp_path / "out"
    with pytest.raises(ValueError, match=r"to_pt2\(\) writes a \.pt2 package; got path '.*model\.bin'"):
        model.to_pt2(out / "model.bin", torch.randn(2, 4))
    with pytest.raises(ValueError, match=r"to_pt2\(dynamic_batch=True\) needs an example batch of 2 or more rows"):
        model.to_pt2(out / "model.pt2", torch.randn(1, 4))
    with pytest.raises(TypeError, match=r"to_pt2\(\) passes positional tensor inputs only"):
        model.to_pt2(out / "model.pt2", {"x": torch.randn(2, 4)})
    assert not out.exists()


def test_a_torch_without_aotinductor_packages_is_refused_before_anything_is_written(tmp_path, monkeypatch):
    monkeypatch.delattr(torch._inductor, "aoti_compile_and_package", raising=False)
    with pytest.raises(RuntimeError, match=r"to_pt2\(\) requires torch>=2\.6"):
        build_model(MODEL).to_pt2(tmp_path / "out" / "model.pt2", torch.randn(2, 4))
    assert not (tmp_path / "out").exists()


def test_a_failed_compile_keeps_the_previous_package(tmp_path, monkeypatch):
    target = tmp_path / "model.pt2"
    target.write_bytes(b"previous")

    def failing_compile(program, package_path, inductor_configs=None):
        with open(package_path, "wb") as handle:
            handle.write(b"half")
        raise RuntimeError("compiler failed")

    monkeypatch.setattr(torch._inductor, "aoti_compile_and_package", failing_compile, raising=False)
    with pytest.raises(RuntimeError, match="compiler failed"):
        build_model(MODEL).to_pt2(target, torch.randn(2, 4))
    assert target.read_bytes() == b"previous"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["model.pt2"]


# --- FIX-177: NNModel.load_pt2 checks every call's inputs against the ones to_pt2 recorded ---


@needs_aoti
def test_load_pt2_checks_every_call_against_the_recorded_inputs(tmp_path):
    """FIX-177: AOTInductor reads each input with the compiled shape and layout and checks nothing unless the
    process sets AOTI_RUNTIME_CHECK_INPUTS=1, so a ConvNN package returned finite numbers for widths 63, 65 and
    48, and wrong ones for a transposed view. to_pt2 now records each input's dtype and shape in the package's
    metadata, and the NNModel.load_pt2 callable refuses a mismatch before running the package, passes each input
    in contiguous layout, and still runs any batch size."""
    model = build_model(CONV_MODEL)
    path = model.to_pt2(tmp_path / "conv.pt2", _inputs(CONV_MODEL, 2, 7))
    metadata = torch._inductor.aoti_load_package(path).get_metadata()
    assert metadata["nnx.inputs"] == '[{"dtype": "float32", "shape": [null, 64]}]'
    runner = NNModel.load_pt2(path)
    transposed = torch.randn(64, 3, generator=torch.Generator().manual_seed(5)).T
    for x in (_inputs(CONV_MODEL, 1, 1001), _inputs(CONV_MODEL, 3, 1003), transposed):
        expected = np.asarray(model.predict(x.contiguous()).logits)
        np.testing.assert_allclose(runner(x).detach().numpy(), expected, rtol=1e-4, atol=1e-5)
    for width in (63, 65, 48):
        message = (
            rf"^input 0 of .*conv\.pt2 must be a torch\.float32 tensor of shape \(batch, 64\); "
            rf"got torch\.float32 \(3, {width}\)$"
        )
        with pytest.raises(ValueError, match=message):
            runner(torch.randn(3, width))
    with pytest.raises(ValueError, match=r"tensor of shape \(batch, 64\); got torch\.float64 \(3, 64\)$"):
        runner(torch.randn(3, 64, dtype=torch.float64))
    with pytest.raises(ValueError, match=r"tensor of shape \(batch, 64\); got torch\.float32 \(64,\)$"):
        runner(torch.randn(64))
    with pytest.raises(ValueError, match=r"tensor of shape \(batch, 64\); got ndarray$"):
        runner(np.zeros((3, 64), dtype=np.float32))
    with pytest.raises(ValueError, match=r"conv\.pt2 takes 1 input tensor\(s\), got 2$"):
        runner(torch.randn(3, 64), torch.randn(3, 64))


def test_load_pt2_refuses_a_package_without_an_input_record(tmp_path, monkeypatch):
    """FIX-177: a package that to_pt2 did not write, or wrote before the record existed, has nothing to check
    its inputs against; a torch without AOTInductor packages is refused."""

    class _Unrecorded:
        def get_metadata(self) -> dict[str, str]:
            return {"AOTI_DEVICE_KEY": "cpu"}

    monkeypatch.setattr(torch._inductor, "aoti_load_package", lambda path: _Unrecorded(), raising=False)
    with pytest.raises(ValueError, match=r"other\.pt2 has no input record from NNModel\.to_pt2"):
        NNModel.load_pt2(tmp_path / "other.pt2")
    monkeypatch.delattr(torch._inductor, "aoti_load_package")
    with pytest.raises(RuntimeError, match=r"load_pt2\(\) requires torch>=2\.6"):
        NNModel.load_pt2(tmp_path / "other.pt2")
