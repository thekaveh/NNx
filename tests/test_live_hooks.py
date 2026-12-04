"""FIX-160: a net carrying live forward hooks or pre-hooks is refused before it is saved."""

from __future__ import annotations

import warnings

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

# Same optional-extra convention every other gated test file follows:
# skip gracefully when the required extras aren't installed (the
# shipped sdist's suite must not hard-fail without them).
pytest.importorskip("huggingface_hub")
pytest.importorskip("safetensors")

from nnx import Activations, Devices, Losses, Nets, NNModel, NNModelParams, NNParams  # noqa: E402
from nnx.models import ModelSpec, register_model_factory, unregister_model_factory  # noqa: E402
from nnx.nn.enum.optims import Optims  # noqa: E402
from nnx.nn.params.nn_optim_params import NNOptimParams  # noqa: E402
from nnx.nn.params.nn_train_params import NNTrainParams  # noqa: E402


def hadamard_pre_hook(module, args):
    """A stand-in for the study's online Hadamard: changes the layer's input."""
    (x,) = args
    return (x.flip(-1),)


@pytest.fixture(autouse=True)
def _quiet(monkeypatch, tmp_path):
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    monkeypatch.chdir(tmp_path)


def _model() -> NNModel:
    torch.manual_seed(0)
    return NNModel(
        net_params=NNParams(input_dim=6, output_dim=3, hidden_dims=[16], dropout_prob=0.0, activation=Activations.RELU),
        params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )


def _train(model: NNModel):
    data = TensorDataset(torch.randn(32, 6), torch.randint(0, 3, (32,)))
    params = NNTrainParams(
        n_epochs=1,
        seed=0,
        train_loader=DataLoader(data, batch_size=8),
        val_loader=DataLoader(data, batch_size=8),
        optim=NNOptimParams(name=Optims.ADAM, max_lr=1e-2, momentum=(0.9, 0.999), weight_decay=0.0),
    )
    return model.train(params)


def test_save_pretrained_refuses_a_forward_pre_hook(tmp_path):
    model = _model()
    model.net.layers[1].register_forward_pre_hook(hadamard_pre_hook)
    with pytest.raises(
        ValueError,
        match=r"save_pretrained refused before writing anything: .*layers\.1 has a forward pre-hook \(hadamard_pre_hook\)",
    ):
        model.save_pretrained(str(tmp_path / "artifact"))
    assert not (tmp_path / "artifact").exists()


def test_train_warns_about_forward_hooks_of_every_flavour(tmp_path):
    model = _model()
    model.net.layers[0].register_forward_hook(lambda m, a, out: out * 2, always_call=True)
    model.net.layers[1].register_forward_pre_hook(lambda m, a, kw: (a, kw), with_kwargs=True)
    with pytest.warns(
        RuntimeWarning,
        match=r"layers\.0 has a forward hook .*; layers\.1 has a forward pre-hook .*this run's checkpoints do not store them",
    ):
        _train(model)
    with pytest.raises(
        ValueError, match=r"save_pretrained refused before writing anything: .*layers\.0 has a forward hook"
    ):
        model.save_pretrained(str(tmp_path / "artifact"))


def test_hooks_the_factory_registers_are_rebuilt_and_allowed(tmp_path):
    def factory(config):
        net = nn.Sequential(nn.Linear(6, 8), nn.ReLU(), nn.Linear(8, 3))
        net[2].register_forward_pre_hook(hadamard_pre_hook)
        return net

    register_model_factory("tests.hooked_factory", 1, factory)
    try:
        params = NNModelParams(net=ModelSpec("tests.hooked_factory", 1), device=Devices.CPU, loss=Losses.CROSS_ENTROPY)
        model = NNModel(params=params)
        assert model._live_hook_problems() is None
        model.save_pretrained(str(tmp_path / "artifact"))
        model.net[0].register_forward_hook(lambda m, a, out: out)
        with pytest.raises(ValueError, match=r"0 has a forward hook"):
            model.save_pretrained(str(tmp_path / "other"))
    finally:
        unregister_model_factory("tests.hooked_factory", 1)


def test_a_lazy_layers_shape_inference_hook_is_not_counted():
    from nnx.nn.nn_model import _live_hooks

    assert _live_hooks(nn.Sequential(nn.LazyLinear(3)), frozenset()) == []


def test_a_prune_mask_keeps_its_own_message():
    from torch.nn.utils import prune

    model = _model()
    prune.l1_unstructured(model.net.layers[0], "weight", amount=0.5)
    with pytest.raises(ValueError, match=r"carry a pruning reparameterization"):
        _train(model)


def test_a_patched_forward_is_refused(tmp_path):
    model = _model()
    layer = model.net.layers[0]
    layer.forward = lambda x: nn.functional.linear(x, layer.weight.sign(), layer.bias)
    with pytest.raises(ValueError, match=r"layers\.0 has an instance-level forward"):
        model.save_pretrained(str(tmp_path / "artifact"))


def test_a_removed_hook_neither_warns_nor_refuses(tmp_path):
    model = _model()
    handle = model.net.layers[1].register_forward_pre_hook(hadamard_pre_hook)
    handle.remove()
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        model._warn_live_hooks()
    model.save_pretrained(str(tmp_path / "artifact"))
