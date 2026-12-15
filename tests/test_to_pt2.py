"""FEAT-178: ``NNModel.to_pt2`` compiles a network with ``torch.export`` and AOTInductor, and the
package computes the network's logits at every batch size."""

from __future__ import annotations

import os

import numpy as np
import pytest
import torch
import torch._inductor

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

    def failing_compile(program, package_path):
        with open(package_path, "wb") as handle:
            handle.write(b"half")
        raise RuntimeError("compiler failed")

    monkeypatch.setattr(torch._inductor, "aoti_compile_and_package", failing_compile, raising=False)
    with pytest.raises(RuntimeError, match="compiler failed"):
        build_model(MODEL).to_pt2(target, torch.randn(2, 4))
    assert target.read_bytes() == b"previous"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["model.pt2"]
