"""Tests for nnx.viz.activation_map — forward-hook activation capture.

Contracts:
- 4D conv activation -> Plotly Figure with one Heatmap per channel (capped
  at max_channels).
- 2D dense activation -> single-Heatmap Figure of shape (N, F).
- Unknown layer name -> ValueError naming the candidates.
- Accepts NNModel (unwraps to .net) and raw nn.Module.
- Eval mode is restored to whatever it was on entry (training-state
  invariant — a debug helper shouldn't silently flip the model into
  eval-mode-forever).
"""

from __future__ import annotations

import plotly.graph_objects as go
import pytest
import torch
from torch import nn

from nnx import (
    Activations,
    Devices,
    Losses,
    Nets,
    NNModel,
    NNModelParams,
    NNParams,
)
from nnx.viz import activation_map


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


class _TinyConv(nn.Module):
    """Hand-built conv net for the 4D activation path.

    NNx ships a feed-forward / GNN / transformer factory but no
    Conv2d-flavored Net enum yet; this fixture stands in until that
    exists.
    """

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 6, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(6, 4, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(4, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.pool(x).flatten(1)
        return self.fc(x)


def test_activation_map_4d_conv_returns_per_channel_heatmaps():
    model = _TinyConv()
    x = torch.randn(2, 3, 8, 8)
    fig = activation_map(model, x, "conv1")
    assert isinstance(fig, go.Figure)
    # conv1 has 6 output channels; we should get exactly 6 heatmap traces
    # (under the default max_channels=16).
    assert len(fig.data) == 6
    for trace in fig.data:
        assert isinstance(trace, go.Heatmap)
        # First sample, single channel -> (H, W) = (8, 8).
        assert trace.z.shape == (8, 8)


def test_activation_map_4d_respects_max_channels():
    model = _TinyConv()
    x = torch.randn(1, 3, 8, 8)
    fig = activation_map(model, x, "conv1", max_channels=3)
    assert len(fig.data) == 3


def test_activation_map_2d_dense_returns_single_heatmap(tiny_feedfwd):
    # `layers.0` is the first Linear in the FeedFwd Sequential -> 2D output.
    x = torch.randn(5, 4)
    fig = activation_map(tiny_feedfwd, x, "layers.0")
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 1
    assert isinstance(fig.data[0], go.Heatmap)
    # Shape is (batch, hidden_dim) = (5, 8).
    assert fig.data[0].z.shape == (5, 8)


class _Returns(nn.Module):
    """A layer returning its activation as a tensor, in a tuple, in a dict or as an array."""

    def __init__(self, form: str) -> None:
        super().__init__()
        self.form = form

    def forward(self, x: torch.Tensor):
        return {"tensor": x, "tuple": (x,), "mapping": {"h": x}, "array": x.numpy()}[self.form]


class _InplaceAfter(nn.Module):
    def __init__(self, form: str) -> None:
        super().__init__()
        self.layer = _Returns(form)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.layer(x)
        return x.relu_()


@pytest.mark.parametrize("form", ["tensor", "tuple", "mapping", "array"])
def test_activation_map_keeps_the_layers_values_before_an_inplace_module(form):
    """On the CPU the capture shared memory with the output, so an in-place
    ReLU after the layer changed the figure."""
    x = torch.tensor([[-1.5, 2.0], [0.5, -0.25]])
    fig = activation_map(_InplaceAfter(form), x.clone(), "layer")
    assert torch.equal(torch.as_tensor(fig.data[0].z, dtype=torch.float32), x)


def test_activation_map_unknown_layer_raises_valueerror(tiny_feedfwd):
    x = torch.randn(1, 4)
    with pytest.raises(ValueError, match="not found in model.named_modules"):
        activation_map(tiny_feedfwd, x, "nope.does.not.exist")


def test_activation_map_accepts_raw_nn_module(tiny_feedfwd):
    fig = activation_map(tiny_feedfwd.net, torch.randn(3, 4), "layers.0")
    assert isinstance(fig, go.Figure)


def test_activation_map_restores_training_state():
    model = _TinyConv()
    model.train()
    activation_map(model, torch.randn(1, 3, 4, 4), "conv1")
    assert model.training is True


def test_activation_map_leaves_eval_mode_alone():
    model = _TinyConv()
    model.eval()
    activation_map(model, torch.randn(1, 3, 4, 4), "conv1")
    assert model.training is False


def test_activation_map_renders_a_bfloat16_activation():
    """NumPy has no bfloat16: a bf16 module's activation renders in float32."""
    net = nn.Sequential(nn.Linear(4, 3), nn.ReLU()).to(torch.bfloat16)
    fig = activation_map(net, torch.randn(2, 4, dtype=torch.bfloat16), "0")
    assert isinstance(fig, go.Figure) and len(fig.data) == 1


def test_activation_map_renders_many_channels_in_a_wide_grid():
    """Plotly caps subplot spacing: 128 channels (or 30 columns) used to
    raise after the forward pass had run."""
    model = nn.Sequential(nn.Conv2d(1, 128, 1))
    x = torch.randn(1, 1, 2, 2)
    assert len(activation_map(model, x, "0", max_channels=128).data) == 128
    assert len(activation_map(model, x, "0", max_channels=30, cols=30).data) == 30


@pytest.mark.parametrize("bad", [{"cols": 0}, {"max_channels": 0}])
def test_activation_map_validates_its_grid_arguments(bad):
    with pytest.raises(ValueError, match="positive integer"):
        activation_map(nn.Sequential(nn.Conv2d(1, 2, 1)), torch.randn(1, 1, 2, 2), "0", **bad)


def test_activation_map_passes_numpy_grid_arguments_on_as_ints():
    """#544: NumPy integers are grid sizes (a regression: plotly's
    make_subplots(cols=) refuses a numpy.int64, so a plain int is passed on)."""
    import numpy as np

    model = nn.Sequential(nn.Conv2d(1, 4, 1))
    x = torch.randn(1, 1, 2, 2)
    plain = activation_map(model, x, "0", max_channels=3, cols=2)
    fig = activation_map(model, x, "0", max_channels=np.int64(3), cols=np.int32(2))
    assert len(fig.data) == len(plain.data) == 3 and fig.layout == plain.layout
    for bad in ({"max_channels": 2.0}, {"cols": True}):
        with pytest.raises(ValueError, match="positive integer"):
            activation_map(model, x, "0", **bad)


def test_activation_map_captures_a_dora_layer_and_refuses_its_base(tiny_feedfwd):
    # DoRA never calls its base, so a hook on the base cannot fire: the map
    # refuses it with DoRA's own reason (#523), not "did not fire".
    from nnx.peft import apply_dora_to

    apply_dora_to(tiny_feedfwd.net, "layers.0", r=2)
    x = torch.randn(3, 4)
    assert isinstance(activation_map(tiny_feedfwd, x, "layers.0"), go.Figure)
    with pytest.raises(TypeError, match="DoRA's base now has a forward hook.*use LoRA"):
        activation_map(tiny_feedfwd, x, "layers.0.base")
    assert not tiny_feedfwd.net.layers[0].base._forward_hooks
