"""FEAT-194: nnx.capture.capture records the inputs of named Linears."""

from __future__ import annotations

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import nnx
from nnx import Activations, Devices, Losses, Nets, NNModel, NNModelParams, NNParams, NNTransformerParams
from nnx.capture import STATS, InputStats, capture
from nnx.prune._select import _matched_linears


def _mlp() -> NNModel:
    torch.manual_seed(0)
    return NNModel(
        net_params=NNParams(
            input_dim=6, output_dim=3, hidden_dims=[8, 5], dropout_prob=0.0, activation=Activations.RELU
        ),
        params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )


def _lm() -> NNModel:
    torch.manual_seed(0)
    return NNModel(
        net_params=NNTransformerParams(
            input_dim=32,
            output_dim=32,
            vocab_size=32,
            n_layers=2,
            d_model=16,
            n_heads=2,
            max_seq_len=8,
            hidden_dims=None,
            dropout_prob=0.0,
        ),
        params=NNModelParams(net=Nets.TRANSFORMER, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )


def _inputs(n: int = 40) -> torch.Tensor:
    return torch.randn(n, 6, generator=torch.Generator().manual_seed(1))


def test_capture_is_a_public_module():
    assert nnx.capture.capture is capture and "capture" in nnx.__all__
    assert STATS == ("inputs", "input_sq_sum", "hessian")


def test_statistics_equal_the_hand_computed_ones():
    model, X = _mlp(), _inputs()
    out = capture(model, X, targets="layers.0")
    assert list(out) == ["layers.0"]
    got = out["layers.0"]
    assert isinstance(got, InputStats) and got.n_rows == 40
    assert torch.equal(got.inputs, X)
    torch.testing.assert_close(got.input_sq_sum, X.pow(2).sum(0))
    torch.testing.assert_close(got.hessian, 2 * X.T @ X / 40)


def test_a_loader_is_reduced_batch_by_batch_and_max_batches_stops_it():
    model, X = _mlp(), _inputs()
    loader = DataLoader(TensorDataset(X, torch.zeros(40, dtype=torch.long)), batch_size=16)
    whole = capture(model, X, targets=("layers.*",), stats=("hessian", "input_sq_sum"))
    streamed = capture(model, loader, targets=("layers.*",), stats=("hessian", "input_sq_sum"))
    for path in whole:
        assert streamed[path].inputs is None and streamed[path].n_rows == 40
        torch.testing.assert_close(streamed[path].hessian, whole[path].hessian)
        torch.testing.assert_close(streamed[path].input_sq_sum, whole[path].input_sq_sum)
    assert capture(model, loader, targets="layers.0", stats=("inputs",), max_batches=2)["layers.0"].n_rows == 32


def test_a_later_layer_sees_what_the_net_feeds_it():
    model, X = _mlp(), _inputs()
    seen = []
    handle = model.net.get_submodule("layers.1").register_forward_pre_hook(lambda m, a: seen.append(a[0].clone()))
    model.net.eval()
    with torch.no_grad():
        model.net(X)
    handle.remove()
    torch.testing.assert_close(capture(model, X, targets="layers.1", stats=("inputs",))["layers.1"].inputs, seen[0])


def test_transformer_rows_are_tokens_and_qkv_sees_norm1():
    model = _lm()
    ids = torch.randint(0, 32, (3, 8), generator=torch.Generator().manual_seed(2))
    out = capture(model, ids, stats=("inputs",))
    assert "lm_head" not in out and "blocks.0.attn.w_qkv" in out
    normed = []
    handle = model.net.get_submodule("blocks.0.norm1").register_forward_hook(lambda m, a, o: normed.append(o))
    with torch.no_grad():
        model.net.eval()
        model.net(ids)
    handle.remove()
    assert out["blocks.0.attn.w_qkv"].n_rows == 24
    torch.testing.assert_close(out["blocks.0.attn.w_qkv"].inputs, normed[0].reshape(24, 16))


def test_the_selection_is_magnitude_prunes():
    model = _lm()
    ids = torch.randint(0, 32, (2, 8))
    assert list(capture(model, ids, targets="blocks.1.*", stats=("input_sq_sum",))) == [
        path for path, _ in _matched_linears(model.net, ("blocks.1.*",))
    ]


def test_hooks_are_removed_and_modes_restored_even_on_error():
    model, X = _mlp(), _inputs()
    model.net.train()
    model.net.get_submodule("layers.1").eval()
    bad = X.clone()
    bad[3, 2] = float("nan")
    with pytest.raises(ValueError, match=r"the input of layers\.0 in batch 0 is not finite"):
        capture(model, bad, targets="layers.*")
    assert all(not m._forward_pre_hooks for m in model.net.modules())
    assert model.net.training and not model.net.get_submodule("layers.1").training
    capture(model, X, targets="layers.*")
    assert all(not m._forward_pre_hooks for m in model.net.modules())
    assert model.net.training and not model.net.get_submodule("layers.1").training


def test_a_bare_module_takes_tensors_and_input_target_tuples():
    net = nn.Sequential(nn.Linear(6, 4), nn.ReLU(), nn.Linear(4, 2))
    X = _inputs()
    by_tensor = capture(net, X, targets="*", stats=("hessian",))
    by_tuple = capture(net, [(X, torch.zeros(40))], targets="*", stats=("hessian",))
    assert list(by_tensor) == ["0", "2"]
    torch.testing.assert_close(by_tensor["2"].hessian, by_tuple["2"].hessian)
    with pytest.raises(TypeError, match="a bare nn.Module takes tensor batches"):
        capture(net, [{"x": X}], targets="*")


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"stats": ("hessians",)}, ValueError, "stats must be distinct names"),
        ({"stats": ()}, ValueError, "stats must be distinct names"),
        ({"stats": ("inputs", "inputs")}, ValueError, "stats must be distinct names"),
        ({"targets": ("blocks.*",)}, ValueError, r"no nn.Linear of the net matches \['blocks.\*'\]"),
        ({"targets": (1,)}, TypeError, "targets must be a glob string"),
        ({"max_batches": 0}, ValueError, "requires max_batches >= 1, got 0"),
        ({"max_batches": 1.0}, ValueError, "requires max_batches to be an integer"),
        ({"data": []}, ValueError, "data held no batch"),
        ({"data": 3}, TypeError, "takes a tensor"),
        ({"model": "net"}, TypeError, "takes an NNModel or an nn.Module, got str"),
    ],
)
def test_refusals(kwargs, error, match):
    call = {"model": _mlp(), "data": _inputs(), "targets": "layers.*"} | kwargs
    with pytest.raises(error, match=match):
        capture(**call)


def test_a_linear_the_forward_never_calls_is_refused():
    net = nn.ModuleDict({"used": nn.Linear(6, 2), "idle": nn.Linear(6, 2)})
    net.forward = lambda x: net["used"](x)  # type: ignore[method-assign]
    with pytest.raises(ValueError, match=r"\['idle'\] never ran in the forward"):
        capture(net, _inputs(), targets="*")
