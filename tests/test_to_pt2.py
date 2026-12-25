"""FEAT-178: ``NNModel.to_pt2`` compiles a network with ``torch.export`` and AOTInductor, and the
package computes the network's logits at every batch size."""

from __future__ import annotations

import os

import numpy as np
import pytest
import torch
import torch._inductor

from nnx import Devices, Losses, NNModel, NNModelParams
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
    from torch._inductor import config

    target = tmp_path / "model.pt2"
    target.write_bytes(b"previous")
    folders = []

    def failing_compile(program, package_path, inductor_configs=None):
        folders.append(config.aot_inductor.output_path)
        assert os.path.isdir(folders[0])
        with open(package_path, "wb") as handle:
            handle.write(b"half")
        raise RuntimeError("compiler failed")

    monkeypatch.setattr(torch._inductor, "aoti_compile_and_package", failing_compile, raising=False)
    with pytest.raises(RuntimeError, match="compiler failed"):
        build_model(MODEL).to_pt2(target, torch.randn(2, 4))
    assert target.read_bytes() == b"previous"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["model.pt2"]
    assert not os.path.exists(folders[0])
    assert config.aot_inductor.output_path == ""


@needs_aoti
def test_exports_of_one_architecture_at_the_same_time_keep_their_own_weights(tmp_path, monkeypatch):
    """AOTInductor names its output folder after a hash of the model's code, which leaves out the weights. Two
    exports of one architecture that overlapped therefore wrote the same files: a package could hold the other
    model's weights and load without an error, or hold an emptied metadata file and not load. Here the second
    export runs in full between the first one's compile and its packaging."""
    import torch._inductor.package as packaging

    first, second = build_model(MODEL), build_model(MODEL)
    with torch.no_grad():
        for parameter in second.net.parameters():
            parameter.add_(1.0)
    x = _inputs(MODEL, 2, 7)
    package_aoti = packaging.package_aoti
    packaged = []

    def overlapped(package_path, files):
        packaged.append({file for file in files if isinstance(file, str)})
        if len(packaged) == 1:
            second.to_pt2(tmp_path / "second.pt2", x)
        return package_aoti(package_path, files)

    monkeypatch.setattr(packaging, "package_aoti", overlapped)
    first.to_pt2(tmp_path / "first.pt2", x)
    for model, name in ((first, "first.pt2"), (second, "second.pt2")):
        got = NNModel.load_pt2(tmp_path / name)(x).detach().numpy()
        np.testing.assert_allclose(got, np.asarray(model.predict(x).logits), rtol=1e-4, atol=1e-4, err_msg=name)
    # Each package was built from files of its own, and those are gone.
    first_files, second_files = packaged
    assert first_files and second_files and not first_files & second_files
    assert [file for file in first_files | second_files if os.path.exists(file)] == []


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
    (tmp_path / "other.pt2").write_bytes(b"")  # FIX-214: load_pt2 refuses a missing file before it loads anything
    with pytest.raises(ValueError, match=r"other\.pt2 has no input record from NNModel\.to_pt2"):
        NNModel.load_pt2(tmp_path / "other.pt2")
    monkeypatch.delattr(torch._inductor, "aoti_load_package")
    with pytest.raises(RuntimeError, match=r"load_pt2\(\) requires torch>=2\.6"):
        NNModel.load_pt2(tmp_path / "other.pt2")


# --- FIX-214: one batch size for every input, the contiguous compile, and a missing or unreadable package ---


class _TwoInputs(torch.nn.Module):
    """Two inputs that share the batch: ``a`` is (batch, 4) and ``b`` is (batch, 3); the output is (batch, 2)."""

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.a, self.b = torch.nn.Linear(4, 2), torch.nn.Linear(3, 2)

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return self.a(a) + self.b(b)


@needs_aoti
def test_load_pt2_refuses_inputs_whose_batch_sizes_differ(tmp_path):
    """FIX-214: to_pt2(dynamic_batch=True) gives every input the same symbolic batch, so the package reads every
    input with the first one's batch size. A shorter second input was read past its end and a longer one was
    truncated, both without an error. The load_pt2 callable refuses inputs whose batch sizes differ."""
    model = NNModel(module=_TwoInputs(), params=NNModelParams(device=Devices.CPU, loss=Losses.MEAN_SQUARED_ERROR))
    path = model.to_pt2(tmp_path / "two.pt2", (torch.randn(2, 4), torch.randn(2, 3)))
    runner = NNModel.load_pt2(path)
    a, b = torch.randn(3, 4), torch.randn(3, 3)
    with torch.no_grad():
        np.testing.assert_allclose(runner(a, b).numpy(), model.net(a, b).numpy(), rtol=1e-5, atol=1e-6)
    for rows_a, rows_b in ((5, 3), (3, 5)):
        message = rf"^the inputs of .*two\.pt2 share one batch dimension; got batch sizes {rows_a}, {rows_b}$"
        with pytest.raises(ValueError, match=message):
            runner(torch.randn(rows_a, 4), torch.randn(rows_b, 3))


@needs_aoti
def test_a_package_compiled_from_a_transposed_example_runs_contiguous_rows(tmp_path):
    """FIX-214, pinning the contiguous compile of #1428: to_pt2 compiles for contiguous inputs whatever the
    example's layout, so a package compiled from a transposed view computes the network's logits on ordinary
    rows, through load_pt2 and through AOTInductor's own loader."""
    model = build_model(CONV_MODEL)
    example = torch.randn(64, 2, generator=torch.Generator().manual_seed(7)).T  # (2, 64) with strides (1, 2)
    assert not example.is_contiguous()
    path = model.to_pt2(tmp_path / "conv.pt2", example)
    x = _inputs(CONV_MODEL, 3, 1003)
    expected = np.asarray(model.predict(x).logits)
    for runner in (NNModel.load_pt2(path), torch._inductor.aoti_load_package(path)):
        np.testing.assert_allclose(runner(x).detach().numpy(), expected, rtol=1e-4, atol=1e-5)


@needs_aoti
def test_load_pt2_names_a_missing_or_unreadable_package(tmp_path):
    """FIX-214: a wrong path, or a file that is not a package, raised torch's "Failed to initialize zip
    archive" RuntimeError, which names no path. Neither case compiles anything."""
    with pytest.raises(FileNotFoundError, match=r"^load_pt2\(\): no \.pt2 package at .*missing\.pt2$"):
        NNModel.load_pt2(tmp_path / "missing.pt2")
    (tmp_path / "folder.pt2").mkdir()
    with pytest.raises(FileNotFoundError, match=r"^load_pt2\(\): no \.pt2 package at .*folder\.pt2$"):
        NNModel.load_pt2(tmp_path / "folder.pt2")
    (tmp_path / "model.pt2").write_bytes(b"not a zip")
    with pytest.raises(ValueError, match=r"model\.pt2 is not a \.pt2 package that AOTInductor can load: \S"):
        NNModel.load_pt2(tmp_path / "model.pt2")
