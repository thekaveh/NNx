"""``NNModel.to_onnx`` names the attached tensors its forward pass never reads, once the export is in place."""

from __future__ import annotations

import os
import warnings

import pytest
import torch

pytest.importorskip("onnx")

from nnx import Activations, Devices, Losses, Nets, NNModel, NNModelParams, NNParams, NNTransformerParams  # noqa: E402


def _feed_forward() -> NNModel:
    return NNModel(
        net_params=NNParams(input_dim=4, output_dim=2, hidden_dims=[8], dropout_prob=0.0, activation=Activations.RELU),
        params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )


def _export(model: NNModel, tmp_path) -> None:
    model.to_onnx(str(tmp_path / "model.onnx"), torch.randn(2, 4), dynamic_batch=False)


def test_an_attached_buffer_the_forward_pass_never_reads_is_named_in_a_warning(tmp_path):
    model = _feed_forward()
    model.net.register_buffer("class_prior", torch.tensor([0.25, 0.75]))
    with pytest.warns(UserWarning, match=r"1 tensor\(s\) the forward pass never reads \(class_prior\)"):
        _export(model, tmp_path)


def test_an_attached_weight_the_forward_pass_never_reads_is_named_in_a_warning(tmp_path):
    model = _feed_forward()
    model.net.register_parameter("unused_scale", torch.nn.Parameter(torch.randn(3)))
    with pytest.warns(UserWarning, match="unused_scale"):
        _export(model, tmp_path)


def test_a_plain_export_names_no_dropped_tensor(tmp_path):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _export(_feed_forward(), tmp_path)
    assert not [w for w in caught if "never reads" in str(w.message)]


def test_a_transformer_export_names_no_tensor_it_carries(tmp_path):
    """The legacy exporter renames the transposed MatMul weights and shares the tied embedding:
    those tensors are carried, so the check reports nothing for them."""
    model = NNModel(
        net_params=NNTransformerParams(
            input_dim=64,
            output_dim=64,
            dropout_prob=0.0,
            vocab_size=64,
            n_layers=1,
            n_heads=2,
            d_model=16,
            ffn_mult=2,
            max_seq_len=16,
        ),
        params=NNModelParams(net=Nets.TRANSFORMER, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.to_onnx(str(tmp_path / "lm.onnx"), torch.randint(0, 64, (2, 8)), dynamic_batch=False)
    assert not [w for w in caught if "never reads" in str(w.message)]


def test_a_conv_batchnorm_export_names_no_tensor(tmp_path):
    """The legacy exporter folds an eval-mode BatchNorm into the convolution before it (new initializers, new
    values), so a check of the graph's initializers named the conv weight and every BatchNorm tensor, and a
    warnings-as-errors filter discarded the file. The forward pass reads all of them: nothing is named."""
    import onnx
    from torch import nn

    net = nn.Sequential(nn.Conv2d(3, 4, 3, bias=False), nn.BatchNorm2d(4), nn.ReLU(), nn.Flatten(), nn.Linear(144, 2))
    with torch.no_grad():
        net[1].running_mean.uniform_(-1.0, 1.0)
        net[1].running_var.uniform_(0.5, 2.0)
        net[1].weight.uniform_(0.5, 2.0)
        net[1].bias.uniform_(-1.0, 1.0)
    model = NNModel(module=net, params=NNModelParams(device=Devices.CPU, loss=Losses.CROSS_ENTROPY))
    path = tmp_path / "conv.onnx"
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=r"to_onnx\(\)", category=UserWarning)
        model.to_onnx(str(path), torch.randn(2, 3, 8, 8), dynamic_batch=False)
    assert path.exists()
    names = {init.name for init in onnx.load(str(path)).graph.initializer}
    assert "1.running_mean" not in names  # the exporter folded the BatchNorm into the convolution


def test_under_warnings_as_errors_the_export_is_kept(tmp_path):
    """The warning is raised after the file is in place: a warnings-as-errors filter raises it, and the correct
    export stays on disk with no partial file beside it."""
    model = _feed_forward()
    model.net.register_buffer("class_prior", torch.tensor([0.25, 0.75]))
    model.net.train()
    path = tmp_path / "model.onnx"
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=r"to_onnx\(\)", category=UserWarning)
        with pytest.raises(UserWarning, match="class_prior"):
            model.to_onnx(str(path), torch.randn(2, 4), dynamic_batch=False)
    assert path.exists() and sorted(os.listdir(tmp_path)) in (["model.onnx"], ["model.onnx", "model.onnx.data"])
    assert model.net.training  # the training modes were given back before the warning


def test_a_dynamo_export_names_an_unread_buffer_shaped_like_a_weight(tmp_path, skip_on_dynamo_dispatch_error):
    """The old check skipped every external-data candidate, so on the dynamo path a 64x64 buffer that the forward
    pass never reads, shaped like the first weight, was never named."""
    pytest.importorskip("onnxscript")
    model = NNModel(
        net_params=NNParams(
            input_dim=64, output_dim=2, hidden_dims=[64], dropout_prob=0.0, activation=Activations.RELU
        ),
        params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )
    model.net.register_buffer("unused_matrix", torch.randn(64, 64))
    with pytest.warns(UserWarning, match=r"1 tensor\(s\) the forward pass never reads \(unused_matrix\)"):
        try:
            model.to_onnx(str(tmp_path / "model.onnx"), torch.randn(2, 64), dynamic_batch=False, dynamo=True)
        except Exception as error:
            skip_on_dynamo_dispatch_error(error)
            raise


@pytest.mark.parametrize("compile_with", ["script", "trace"])
def test_a_torchscript_export_names_no_tensor(tmp_path, compile_with):
    """TorchScript runs a scripted or traced net's forward in its own interpreter, which the read check's
    function mode does not see: the weights the file carries were named as never read."""
    from torch import nn

    eager = nn.Sequential(nn.Linear(4, 2))
    example = torch.randn(2, 4)
    net = torch.jit.script(eager) if compile_with == "script" else torch.jit.trace(eager, example)
    assert isinstance(net, torch.jit.ScriptModule)  # a TracedModule is one too
    model = NNModel(module=net, params=NNModelParams(device=Devices.CPU, loss=Losses.CROSS_ENTROPY))
    path = tmp_path / "scripted.onnx"
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=r"to_onnx\(\)", category=UserWarning)
        # torch.export cannot take a ScriptModule, so this selects the TorchScript exporter explicitly.
        model.to_onnx(str(path), example, dynamic_batch=False, dynamo=False)
    assert path.exists()


def test_an_eager_net_around_a_scripted_submodule_still_names_its_own_unread_state():
    """Only the state a TorchScript module holds counts as read: the eager part is still checked."""
    from torch import nn

    from nnx.nn.nn_model import _unread_state_keys

    class _Wrapper(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.inner = torch.jit.script(nn.Linear(4, 2))
            self.head = nn.Linear(2, 2)
            self.unused = nn.Parameter(torch.ones(3))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.head(self.inner(x))

    assert _unread_state_keys(_Wrapper().eval(), (torch.randn(2, 4),)) == ["unused"]


def test_the_dropped_tensor_warning_is_given_on_every_export_at_the_callers_line(tmp_path):
    """FEAT-084: one warning per export under the default filter, each at this file's line."""
    model = _feed_forward()
    model.net.register_buffer("class_prior", torch.tensor([0.25, 0.75]))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("default")
        for _ in range(2):
            model.to_onnx(str(tmp_path / "model.onnx"), torch.randn(2, 4), dynamic_batch=False)
    dropped = [w for w in caught if "class_prior" in str(w.message)]
    assert len(dropped) == 2 and all(w.filename == __file__ for w in dropped)
