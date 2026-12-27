"""FEAT-198: nnx.prune.prune (Wanda and per-row magnitude, N:M, keep_mask)."""

from __future__ import annotations

import copy

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from nnx import (
    Activations,
    Devices,
    Losses,
    Nets,
    NNModel,
    NNModelParams,
    NNOptimParams,
    NNParams,
    NNTrainParams,
)
from nnx.capture import capture
from nnx.prune import MaskedLinear, magnitude_prune, prune
from nnx.transforms import RecipeError


def _mlp(seed: int = 0) -> NNModel:
    torch.manual_seed(seed)
    return NNModel(
        net_params=NNParams(
            input_dim=32, output_dim=4, hidden_dims=[128, 128], dropout_prob=0.0, activation=Activations.RELU
        ),
        params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )


def _outlier_inputs(seed: int = 0) -> torch.Tensor:
    """Inputs whose first four features are six times larger: the case Wanda is built for."""
    g = torch.Generator().manual_seed(seed)
    mix = torch.randn(32, 32, generator=g) * 0.3 + torch.eye(32)
    mix[:, :4] *= 6
    return torch.randn(1024, 32, generator=g) @ mix


def _kl_to_dense(dense: NNModel, pruned: NNModel, X: torch.Tensor) -> float:
    dense.net.eval()
    pruned.net.eval()
    with torch.no_grad():
        ref = F.log_softmax(dense.net(X), -1)
        out = F.log_softmax(pruned.net(X), -1)
    return float(F.kl_div(out, ref, log_target=True, reduction="batchmean"))


def test_the_reference_layer_reproduces_the_study():
    """The roadmap study's single-layer test (14_wanda.py, same seed and setup):
    output MSE 0.049 for Wanda vs 0.814 for per-row magnitude."""
    torch.manual_seed(0)
    lin = nn.Linear(64, 32)
    X = torch.randn(512, 64)
    X[:, :3] *= 20
    dense = lin.weight.detach().clone()
    wanda, magnitude = copy.deepcopy(lin), copy.deepcopy(lin)
    assert prune(wanda, 0.5, "*", data=[X[:256], X[256:]]) == 1
    prune(magnitude, 0.5, "*", method="magnitude")
    error = {
        name: float((X @ (m.weight.detach() - dense).T).pow(2).mean()) for name, m in (("w", wanda), ("m", magnitude))
    }
    assert error["w"] == pytest.approx(0.049, abs=1e-3)
    assert error["m"] == pytest.approx(0.814, abs=1e-3)
    assert int((wanda.weight == 0).sum(1).min()) == 32  # every row loses exactly half


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_wanda_stays_closer_to_the_dense_model_than_magnitude(seed):
    dense, X = _mlp(seed), _outlier_inputs(seed)
    wanda, per_row, per_layer = copy.deepcopy(dense), copy.deepcopy(dense), copy.deepcopy(dense)
    prune(wanda, 0.5, "layers.*", data=X[:512])
    prune(per_row, 0.5, "layers.*", method="magnitude")
    magnitude_prune(per_layer.net, 0.5, "layers.*")
    kl = {name: _kl_to_dense(dense, m, X[512:]) for name, m in (("w", wanda), ("r", per_row), ("l", per_layer))}
    assert kl["w"] < kl["r"] and kl["w"] < kl["l"]


def test_sequential_calibrates_each_layer_on_the_pruned_ones_before_it():
    model, X = _mlp(), _outlier_inputs()
    expected = copy.deepcopy(model)
    for path in ("layers.0", "layers.1", "layers.2"):
        layer = expected.net.get_submodule(path)
        sq = capture(expected, X[:256], targets=path, stats=("input_sq_sum",))[path].input_sq_sum
        score = layer.weight.detach().abs() * sq.sqrt().unsqueeze(0)
        k = int(layer.in_features * 0.5)
        with torch.no_grad():
            layer.weight.scatter_(1, torch.sort(score, dim=1, stable=True).indices[:, :k], 0.0)
    prune(model, 0.5, "layers.*", data=X[:256])
    for path in ("layers.0", "layers.1", "layers.2"):
        assert torch.equal(model.net.get_submodule(path).weight, expected.net.get_submodule(path).weight)
    one_pass = _mlp()
    prune(one_pass, 0.5, "layers.*", data=X[:256], sequential=False)
    assert torch.equal(one_pass.net.get_submodule("layers.0").weight, model.net.get_submodule("layers.0").weight)


def test_n_m_gives_a_valid_two_four_pattern():
    model, X = _mlp(), _outlier_inputs()
    loader = DataLoader(TensorDataset(X[:256], torch.zeros(256, dtype=torch.long)), batch_size=64)
    prune(model, 0.5, "layers.*", data=loader, n_m=(2, 4), max_batches=2)
    for path in ("layers.0", "layers.1", "layers.2"):
        weight = model.net.get_submodule(path).weight
        groups = (weight.reshape(weight.shape[0], -1, 4) != 0).sum(-1)
        assert int(groups.max()) <= 2 and float((weight == 0).float().mean()) == 0.5


def test_keep_mask_keeps_the_wanda_zeros_through_training(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    model, X = _mlp(), _outlier_inputs()
    prune(model, 0.5, "layers.*", data=X[:256], keep_mask=True)
    assert [t.name for t in model._topology_transforms] == ["prune_mask"]
    model.train(
        NNTrainParams(
            n_epochs=1,
            train_loader=DataLoader(TensorDataset(X[:256], torch.randint(0, 4, (256,))), batch_size=64),
            optim=NNOptimParams.builder().adamw(max_lr=1e-2).build(),
            overwrite_existing=True,
        )
    )
    for path in ("layers.0", "layers.1", "layers.2"):
        layer = model.net.get_submodule(path)
        assert isinstance(layer, MaskedLinear) and float((layer.weight == 0).float().mean()) == 0.5


def _weight_normed() -> NNModel:
    model = _mlp()
    torch.nn.utils.parametrizations.weight_norm(model.net.get_submodule("layers.1"))
    return model


@pytest.mark.parametrize(
    ("make", "kwargs", "error", "match"),
    [
        (_mlp, {"method": "sparsegpt"}, ValueError, r"method must be one of \['wanda', 'magnitude'\]"),
        (_mlp, {"data": None}, ValueError, r"\(method='wanda'\) needs calibration data"),
        (_mlp, {"method": "magnitude"}, ValueError, "reads no calibration data"),
        (_mlp, {"data": (x for x in [torch.zeros(2, 32)])}, TypeError, "one-shot iterator"),
        (_mlp, {"n_m": (4, 2)}, ValueError, r"n_m must be a tuple \(n, m\)"),
        (_mlp, {"n_m": (1, 4)}, ValueError, "so sparsity must be 0.75"),
        (_mlp, {"sparsity": 1.0}, ValueError, r"sparsity must be in \[0, 1\)"),
        (_mlp, {"targets": "blocks.*"}, ValueError, "no nn.Linear of the net matches"),
        (_mlp, {"keep_mask": 1}, TypeError, "keep_mask must be a bool"),
        (_weight_normed, {}, ValueError, r"layers\.1 \(parametrized by _WeightNorm\) has a computed weight"),
    ],
)
def test_refusals_change_nothing(make, kwargs, error, match):
    model = make()
    before = {k: v.clone() for k, v in model.net.state_dict().items()}
    call = {"sparsity": 0.5, "targets": "layers.*", "data": _outlier_inputs()[:64]} | kwargs
    with pytest.raises(error, match=match):
        prune(model, **call)
    assert all(torch.equal(v, before[k]) for k, v in model.net.state_dict().items())


def test_uneven_n_m_and_keep_mask_on_a_net_are_refused():
    net = nn.Sequential(nn.Linear(6, 4), nn.ReLU(), nn.Linear(4, 2))
    with pytest.raises(ValueError, match=r"needs in_features divisible by 4; 0 is not"):
        prune(net, 0.5, "*", method="magnitude", n_m=(2, 4))
    with pytest.raises(TypeError, match="pass the model, not its net"):
        prune(net, 0.5, "*", method="magnitude", keep_mask=True)
    model = _mlp()
    model.net.get_submodule("layers.0").register_forward_hook(lambda m, i, o: o)
    with pytest.raises(RecipeError, match="forward hook"):
        prune(model, 0.5, "layers.*", method="magnitude", keep_mask=True)


@pytest.mark.parametrize("kind", ["lazy", "int8"])
def test_magnitude_refuses_a_weight_it_cannot_zero_before_any_layer_is_pruned(kind):
    """The Linear before it used to be pruned already."""
    net = _second_unmaskable(kind)
    first = net[0].weight.detach().clone()
    with pytest.raises(
        ValueError, match=r"nnx\.prune\.prune: 1 (is an uninitialized|has a quantized).*Nothing was modified"
    ):
        prune(net, 0.5, "*", method="magnitude")
    assert torch.equal(net[0].weight, first)


@pytest.mark.parametrize("sequential", [True, False])
def test_wanda_refuses_a_quantized_weight_but_prunes_a_lazy_layer(sequential):
    """A sequential run calibrates the Linear before the lazy one first, which gives it its weight."""
    data = torch.randn(16, 8, generator=torch.Generator().manual_seed(0))
    net = _second_unmaskable("int8")
    first = net[0].weight.detach().clone()
    with pytest.raises(ValueError, match="1 has a quantized weight"):
        prune(net, 0.5, "*", data=data, sequential=sequential)
    assert torch.equal(net[0].weight, first)
    lazy = _second_unmaskable("lazy")
    assert prune(lazy, 0.5, "*", data=data, sequential=sequential) == 2
    assert [float((layer.weight == 0).float().mean()) for layer in lazy] == [0.5, 0.5]


def _second_unmaskable(kind: str) -> nn.Sequential:
    torch.manual_seed(0)
    if kind == "lazy":
        return nn.Sequential(nn.Linear(8, 8), nn.LazyLinear(8))
    ao = pytest.importorskip("torchao.quantization")
    net = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 8))
    ao.quantize_(net, ao.Int8WeightOnlyConfig(), filter_fn=lambda _, name: name == "1")
    return net


@pytest.mark.parametrize("sequential", [True, False])
def test_wanda_prunes_a_lazy_layer_first(sequential):
    """A lazy layer's width comes from its first input, which its own pre-hook sets up before capture reads it."""
    data = torch.randn(16, 8, generator=torch.Generator().manual_seed(0))
    torch.manual_seed(0)
    net = nn.Sequential(nn.LazyLinear(8), nn.Linear(8, 8))
    assert prune(net, 0.5, "*", method="wanda", data=data, sequential=sequential) == 2
    assert [float((layer.weight == 0).float().mean()) for layer in net] == [0.5, 0.5]


@pytest.mark.parametrize("sequential", [True, False])
def test_wanda_prunes_a_lazy_layer_under_n_m_once_its_width_is_known(sequential):
    """A forward pass gives the lazy layer its width before the n_m check, so no layer is pruned by mistake."""
    data = torch.randn(16, 8, generator=torch.Generator().manual_seed(0))
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(8, 8), nn.LazyLinear(8))
    assert prune(net, 0.5, "*", method="wanda", data=data, n_m=(2, 4), sequential=sequential) == 2
    assert [float((layer.weight == 0).float().mean()) for layer in net] == [0.5, 0.5]


def test_wanda_refuses_a_lazy_layer_whose_width_breaks_n_m_before_anything_is_pruned():
    data = torch.randn(16, 8, generator=torch.Generator().manual_seed(0))
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(8, 6), nn.LazyLinear(6))
    first = net[0].weight.detach().clone()
    with pytest.raises(ValueError, match=r"needs in_features divisible by 4; 1 is not\. No weight was pruned"):
        prune(net, 0.5, "*", method="wanda", data=data, n_m=(2, 4))
    assert torch.equal(net[0].weight, first)


@pytest.mark.parametrize("max_batches", [0, -1, 1.0, True])
def test_wanda_n_m_refuses_a_bad_max_batches_before_a_lazy_layer_is_initialized(max_batches):
    from torch.nn.parameter import is_lazy

    data = torch.randn(16, 8, generator=torch.Generator().manual_seed(0))
    net = nn.Sequential(nn.Linear(8, 8), nn.LazyLinear(8))
    with pytest.raises((TypeError, ValueError), match="max_batches"):
        prune(net, 0.5, "*", method="wanda", data=data, n_m=(2, 4), max_batches=max_batches)
    assert is_lazy(net[1].weight)
