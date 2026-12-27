"""Tests for nnx.viz.attribute — Captum attribution wrapper.

Five contracts:
- Unknown method strings raise ValueError listing the supported keys.
- Integrated-gradients call returns (Tensor, plotly.Figure) and the
  attribution tensor's shape matches the input shape (Captum's standard
  return contract for the gradient-family methods).
- Saliency works through the same call site (no baseline required).
- Missing-captum path raises a clear ImportError pointing the user at
  `pip install thekaveh-nnx[viz]` first, then the quoted fallback
  `pip install 'captum>=0.7.0'` (a shell never reads `>` as a redirect).
- All six supported method strings are individually callable end-to-end
  (parametrized to lock the public method list down).
"""

from __future__ import annotations

import sys

import plotly.graph_objects as go
import pytest

# Same optional-extra convention every other gated test file follows:
# skip gracefully when the [viz] extra isn't installed. (The
# missing-captum ImportError test below simulates absence via
# sys.modules, so it still runs when captum IS installed.)
pytest.importorskip("captum")
import torch

from nnx import (
    Activations,
    Devices,
    Losses,
    Nets,
    NNModel,
    NNModelParams,
    NNParams,
)
from nnx.viz import attribute
from nnx.viz.attribute import SUPPORTED_METHODS


@pytest.fixture
def tiny_model() -> NNModel:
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


@pytest.fixture
def tiny_input() -> torch.Tensor:
    # (B=2, D=4) tabular input matching the tiny_model's input_dim.
    torch.manual_seed(0)
    return torch.randn(2, 4)


def test_attribute_unknown_method_raises(tiny_model, tiny_input):
    with pytest.raises(ValueError, match="unknown method 'not_real'"):
        attribute(tiny_model, tiny_input, method="not_real", target=0)


def test_attribute_integrated_gradients_returns_tensor_and_figure(tiny_model, tiny_input):
    attr, fig = attribute(tiny_model, tiny_input, method="integrated_gradients", target=0)
    assert isinstance(attr, torch.Tensor)
    assert isinstance(fig, go.Figure)
    # Captum's gradient-family methods return an attribution tensor
    # whose shape matches the input tensor's shape.
    assert attr.shape == tiny_input.shape


def test_attribute_saliency_works(tiny_model, tiny_input):
    attr, fig = attribute(tiny_model, tiny_input, method="saliency", target=0)
    assert isinstance(attr, torch.Tensor)
    assert isinstance(fig, go.Figure)
    assert attr.shape == tiny_input.shape


def test_attribute_missing_captum_raises_importerror(tiny_model, tiny_input, monkeypatch):
    # Force the lazy `from captum.attr import ...` inside `_build_attributor`
    # to fail by stubbing out the parent `captum` module entry to None.
    # This is the standard way to simulate a missing optional dep
    # without uninstalling the package from the test environment.
    monkeypatch.setitem(sys.modules, "captum", None)
    monkeypatch.setitem(sys.modules, "captum.attr", None)
    with pytest.raises(ImportError, match=r"thekaveh-nnx\[viz\].*pip install 'captum"):
        attribute(tiny_model, tiny_input, method="saliency", target=0)


def test_attribute_with_a_broken_captum_keeps_its_own_error(tiny_model, tiny_input, monkeypatch):
    pytest.importorskip("captum")
    monkeypatch.setitem(sys.modules, "captum.attr", None)  # captum is installed; its attr module fails
    with pytest.raises(ModuleNotFoundError) as raised:
        attribute(tiny_model, tiny_input, method="saliency", target=0)
    assert "thekaveh-nnx" not in str(raised.value)


@pytest.mark.parametrize("method", SUPPORTED_METHODS)
def test_attribute_each_supported_method_callable(method, tiny_model, tiny_input):
    # Each method should run end-to-end with the wrapper's per-method
    # default kwargs (the wrapper supplies `baselines` for gradient_shap
    # and `sliding_window_shapes` for occlusion). Locks the public method
    # list down — adding a new key without wiring it through will fail
    # here loudly.
    attr, fig = attribute(tiny_model, tiny_input, method=method, target=0)
    assert isinstance(attr, torch.Tensor)
    assert isinstance(fig, go.Figure)
    assert attr.shape == tiny_input.shape


def test_a_three_dimensional_attribution_renders_its_first_sample():
    """A 3-D attribution is batched (B, H, W): the figure shows sample 0,
    never the mean over the batch."""
    from nnx.viz.attribute import _attribution_to_figure

    attr = torch.stack([torch.zeros(2, 3), torch.ones(2, 3)])
    fig = _attribution_to_figure(attr)
    assert torch.equal(torch.tensor(fig.data[0].z), torch.zeros(2, 3, dtype=torch.float64))


@pytest.mark.parametrize(("shape", "autorange"), [((1, 3, 4, 4), "reversed"), ((1, 4, 4), "reversed"), ((2, 4), None)])
def test_an_image_attribution_is_drawn_upright(shape, autorange):
    """Row 0 of an image is at the top, as in activation_map; Plotly's default is the bottom."""
    from nnx.viz.attribute import _attribution_to_figure

    assert _attribution_to_figure(torch.ones(shape)).layout.yaxis.autorange == autorange


@pytest.mark.parametrize("method", SUPPORTED_METHODS)
def test_attribute_runs_on_a_dora_net(method, tiny_model, tiny_input):
    # DeepLift hooks the net's nonlinearities only, never DoRA's base, which
    # DoRA refuses a hook on at forward (#523).
    from nnx.peft import apply_dora_to

    apply_dora_to(tiny_model.net, "layers.*", r=2)
    attr, _ = attribute(tiny_model, tiny_input, method=method, target=0)
    assert attr.shape == tiny_input.shape
