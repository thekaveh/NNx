"""FIX-159: a net whose module classes differ from a fresh build is refused."""

from __future__ import annotations

import copy

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from nnx import Activations, Devices, Losses, Nets, NNModel, NNModelParams, NNParams
from nnx.nn.enum.optims import Optims
from nnx.nn.net.feed_fwd_nn import FeedFwdNN
from nnx.nn.params.nn_optim_params import NNOptimParams
from nnx.nn.params.nn_train_params import NNTrainParams
from nnx.peft import apply_lora_to
from nnx.surgery._utils import set_module
from nnx.transforms import TransformRecipe, lora

_OPTIM = NNOptimParams(name=Optims.ADAM, max_lr=1e-2, momentum=(0.9, 0.999), weight_decay=0.0)


class SignLinear(nn.Linear):
    """A parameter-free swap: the same tensors as nn.Linear, a different forward."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return nn.functional.linear(x, self.weight.sign(), self.bias)


class NormedLinear(nn.Linear):
    """The study's faithful BitLinear shape: a swap that adds a tensor (norm.weight)."""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__(in_features, out_features)
        self.norm = nn.LayerNorm(in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(self.norm(x))


class OtherNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.head = nn.Linear(6, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)


@pytest.fixture(autouse=True)
def _quiet(monkeypatch, tmp_path):
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    monkeypatch.chdir(tmp_path)


def _model() -> NNModel:
    torch.manual_seed(0)
    return NNModel(
        net_params=NNParams(
            input_dim=6, output_dim=3, hidden_dims=[16, 12], dropout_prob=0.0, activation=Activations.RELU
        ),
        params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )


def _swap(model: NNModel, path: str = "layers.0") -> None:
    old = model.net.get_submodule(path)
    new = SignLinear(old.in_features, old.out_features)
    new.load_state_dict(old.state_dict())
    set_module(model.net, path, new)


def _loader() -> DataLoader:
    generator = torch.Generator().manual_seed(2)
    features = torch.randn(24, 6, generator=generator)
    labels = torch.randint(0, 3, (24,), generator=generator)
    return DataLoader(TensorDataset(features, labels), batch_size=8)


def _train(model: NNModel):
    params = NNTrainParams(n_epochs=1, seed=0, train_loader=_loader(), val_loader=_loader(), optim=_OPTIM)
    return model.train(params)


def test_train_refuses_a_parameter_free_layer_swap(tmp_path):
    model = _model()
    _swap(model)
    assert set(model.net.state_dict()) == set(_model().net.state_dict())  # only the class differs
    with pytest.raises(ValueError, match=r"layers\.0 is a SignLinear, a fresh build has a Linear"):
        _train(model)
    assert not (tmp_path / "runs").exists() or not any((tmp_path / "runs").iterdir())


def test_save_pretrained_refuses_a_parameter_free_layer_swap(tmp_path):
    model = _model()
    _swap(model)
    with pytest.raises(
        ValueError, match=r"save_pretrained refused before writing anything: .*layers\.0 is a SignLinear"
    ):
        model.save_pretrained(str(tmp_path / "artifact"))
    assert not (tmp_path / "artifact").exists()


def test_train_refuses_a_swap_that_adds_tensors():
    model = _model()
    old = model.net.get_submodule("layers.0")
    set_module(model.net, "layers.0", NormedLinear(old.in_features, old.out_features))
    with pytest.raises(
        ValueError,
        match=r"layers\.0 is a NormedLinear, a fresh build has a Linear; layers\.0\.norm is a LayerNorm a fresh build does not have",
    ):
        _train(model)


def test_recipe_model_refuses_a_swap_beside_its_recipe():
    model = TransformRecipe([lora("layers.1", r=2, alpha=4.0)]).materialize(_model())
    _swap(model, "layers.0")
    with pytest.raises(ValueError, match=r"layers\.0 is a SignLinear"):
        _train(model)


class _HeadedFeedFwdNN(FeedFwdNN):
    """A FeedFwdNN subclass: the descriptor's tensors, plus a top-level head its forward uses."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.refine(super().forward(x))


def test_save_pretrained_refuses_a_replaced_root_class_that_keeps_the_tensors(tmp_path, monkeypatch):
    from unittest import mock

    api = mock.MagicMock()
    monkeypatch.setattr("huggingface_hub.hub_mixin.HfApi", mock.MagicMock(return_value=api))
    model = _model()
    net = copy.deepcopy(model.net)
    net.__class__ = _HeadedFeedFwdNN
    net.refine = nn.Linear(3, 3)
    model.net = net
    with pytest.raises(
        ValueError,
        match=r"save_pretrained refused before writing anything: the root module is a _HeadedFeedFwdNN, "
        r"a fresh build has a FeedFwdNN.*register a model factory that builds it "
        r"\(nnx\.models\.register_model_factory\) and build the model from its ModelSpec",
    ):
        model.save_pretrained(str(tmp_path / "artifact"))
    assert not (tmp_path / "artifact").exists()
    with pytest.raises(ValueError, match=r"the root module is a _HeadedFeedFwdNN, a fresh build has a FeedFwdNN"):
        model.push_to_hub("owner/repo")  # the mocked hub: refused before any repository is created
    api.create_repo.assert_not_called()


def test_untouched_and_recipe_models_still_train():
    _train(_model())
    _train(TransformRecipe([lora("layers.0", r=2, alpha=4.0)]).materialize(_model()))


def test_untracked_lora_still_trains():
    model = _model()
    apply_lora_to(model.net, "layers.0", r=2)
    _train(model)


def test_a_whole_net_replacement_with_other_tensor_names_is_not_a_type_drift():
    model = _model()
    model.net = OtherNet()  # the GAN-composite idiom: loading refuses it by tensor name
    assert model._module_type_drift() is None


def test_untracked_ia3_still_trains():
    from nnx.peft import apply_ia3_to

    model = _model()
    apply_ia3_to(model.net, "layers.0")
    _train(model)
