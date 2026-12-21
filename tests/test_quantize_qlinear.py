"""FEAT-195: QuantizedLinear, a plain-tensor quantized layer, and the quant_linear recipe operation."""

from __future__ import annotations

import pytest
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from nnx import Activations, Devices, Losses, Nets, NNModel, NNModelParams, NNParams
from nnx.nn.enum.checkpoints import Checkpoints
from nnx.nn.enum.optims import Optims
from nnx.nn.params.nn_checkpoint import NNCheckpoint
from nnx.nn.params.nn_optim_params import NNOptimParams
from nnx.nn.params.nn_train_params import NNTrainParams
from nnx.quantize import QuantizedLinear
from nnx.quantize.qlinear import _pack, _unpack
from nnx.transforms import RecipeError, TransformRecipe, quant_linear


@pytest.fixture(autouse=True)
def _quiet(monkeypatch, tmp_path):
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    monkeypatch.chdir(tmp_path)


# ---- the roadmap study's round-to-nearest reference (code/post_b/09_gptq.py), verbatim
def _qparams(w, maxq):  # asymmetric min-max per output row
    lo, hi = w.amin(1).clamp(max=0), w.amax(1).clamp(min=0)
    scale = ((hi - lo) / maxq).clamp(min=1e-8)
    return scale, torch.round(-lo / scale)


def _q(w, scale, zero, maxq):
    return (torch.clamp(torch.round(w / scale) + zero, 0, maxq) - zero) * scale


def rtn_quantize(W, bits=4, group_size=128, qparams=_qparams):  # round-to-nearest baseline
    maxq, out = 2**bits - 1, torch.empty_like(W)
    for c in range(0, W.shape[1], group_size):
        s, z = qparams(W[:, c : c + group_size], maxq)
        out[:, c : c + group_size] = _q(W[:, c : c + group_size], s.unsqueeze(1), z.unsqueeze(1), maxq)
    return out


# ---- end reference


def _linear(in_features: int = 64, out_features: int = 24, bias: bool = True) -> nn.Linear:
    torch.manual_seed(0)
    return nn.Linear(in_features, out_features, bias=bias)


@pytest.mark.parametrize("bits", [2, 3, 4, 8])
@pytest.mark.parametrize("group_size", [16, 64])
def test_from_float_matches_the_reference_round_to_nearest(bits, group_size):
    linear = _linear()
    layer = QuantizedLinear.from_float(linear, bits=bits, group_size=group_size)
    assert torch.equal(layer.dequantize(), rtn_quantize(linear.weight.detach(), bits, group_size))
    assert torch.equal(layer.bias, linear.bias.detach())


@pytest.mark.parametrize(("bits", "columns"), [(2, 16), (3, 64), (4, 32), (8, 64)])
def test_codes_pack_into_bytes(bits, columns):
    torch.manual_seed(1)
    codes = torch.randint(0, 2**bits, (5, 64))
    packed = _pack(codes, bits)
    assert packed.dtype == torch.uint8 and tuple(packed.shape) == (5, columns)
    assert torch.equal(_unpack(packed, bits), codes.to(torch.int32))
    if bits == 4:  # the low nibble holds the even column
        assert torch.equal(packed[:, 0], (codes[:, 0] | (codes[:, 1] << 4)).to(torch.uint8))


def test_forward_applies_the_dequantized_weight():
    linear = _linear()
    layer = QuantizedLinear.from_float(linear, bits=4, group_size=32)
    x = torch.randn(7, 64)
    assert torch.equal(layer(x), F.linear(x, layer.dequantize(), layer.bias))
    assert torch.allclose(QuantizedLinear.from_float(linear, bits=8, group_size=32)(x), linear(x), atol=1e-2)
    assert layer(x.double()).dtype == torch.float64


def test_from_codes_stores_a_computed_result_exactly():
    torch.manual_seed(2)
    codes = torch.randint(0, 8, (4, 32)).float()  # 3-bit codes as a float tensor, as GPTQ produces them
    scales, zeros = torch.rand(4, 2) + 0.1, torch.randint(0, 8, (4, 2)).float()
    layer = QuantizedLinear.from_codes(codes, scales, zeros, bits=3, group_size=16)
    expected = ((codes.reshape(4, 2, 16) - zeros.unsqueeze(-1)) * scales.unsqueeze(-1)).reshape(4, 32)
    assert torch.equal(layer.dequantize(), expected)
    assert layer.bias is None and "bias" not in layer.state_dict()


def test_the_state_is_plain_tensors_and_reloads_into_an_empty_layer(tmp_path):
    layer = QuantizedLinear.from_float(_linear(), bits=4, group_size=32)
    assert list(layer.parameters()) == []
    state = layer.state_dict()
    assert list(state) == ["codes", "scales", "zeros", "bias"]
    assert all(type(t) is torch.Tensor for t in state.values())
    assert [state[k].dtype for k in state] == [torch.uint8, torch.float32, torch.float32, torch.float32]
    torch.save(state, tmp_path / "q.pt")
    empty = QuantizedLinear(64, 24, bits=4, group_size=32)
    empty.load_state_dict(torch.load(tmp_path / "q.pt", weights_only=True))
    assert torch.equal(empty.dequantize(), layer.dequantize())


@pytest.mark.parametrize(
    ("build", "error", "message"),
    [
        (
            lambda: QuantizedLinear.from_float(_linear(), bits=5),
            ValueError,
            r"bits must be one of \[2, 3, 4, 8\], got 5",
        ),
        (lambda: QuantizedLinear.from_float(_linear(), group_size=0), ValueError, "group_size must be a positive"),
        (lambda: QuantizedLinear.from_float(_linear(), group_size=48), ValueError, "in_features 64 is not a multiple"),
        (
            lambda: QuantizedLinear(3, 2, bits=4, group_size=3),
            ValueError,
            "in_features 3 is not a multiple of 2, the number of 4-bit codes one byte holds",
        ),
        (lambda: QuantizedLinear.from_float(nn.Conv1d(4, 4, 1)), TypeError, "takes an nn.Linear, got a Conv1d"),
        (
            lambda: QuantizedLinear.from_codes(
                torch.full((2, 16), 16.0), torch.ones(2, 1), torch.zeros(2, 1), bits=4, group_size=16
            ),
            ValueError,
            r"codes must be whole numbers in \[0, 15\] for bits=4",
        ),
        (
            lambda: QuantizedLinear.from_codes(
                torch.zeros(2, 16), torch.ones(2, 2), torch.zeros(2, 1), bits=4, group_size=16
            ),
            ValueError,
            r"scales must have shape \(2, 1\), got \(2, 2\)",
        ),
        (
            lambda: QuantizedLinear.from_codes(
                torch.zeros(2, 16), torch.full((2, 1), float("nan")), torch.zeros(2, 1), bits=4, group_size=16
            ),
            ValueError,
            "scales must be finite and positive",
        ),
    ],
)
def test_layouts_and_values_it_cannot_store_are_refused(build, error, message):
    with pytest.raises(error, match=message):
        build()


def test_a_non_finite_weight_is_refused():
    linear = _linear()
    with torch.no_grad():
        linear.weight[0, 0] = float("inf")
    with pytest.raises(ValueError, match="the weight has non-finite values"):
        QuantizedLinear.from_float(linear, group_size=32)


# ---- the recipe operation


def _model() -> NNModel:
    torch.manual_seed(0)
    return NNModel(
        net_params=NNParams(
            input_dim=32, output_dim=3, hidden_dims=[16], dropout_prob=0.0, activation=Activations.RELU
        ),
        params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )


def _train(model: NNModel):
    generator = torch.Generator().manual_seed(0)
    data = TensorDataset(torch.randn(24, 32, generator=generator), torch.randint(0, 3, (24,), generator=generator))
    optim = NNOptimParams(name=Optims.ADAM, max_lr=1e-2, momentum=(0.9, 0.999), weight_decay=0.0)
    params = NNTrainParams(n_epochs=2, seed=0, train_loader=DataLoader(data, batch_size=8), optim=optim)
    return model.train(params)


def test_a_quantized_model_reloads_bit_exactly_from_its_checkpoints_and_the_hub_format(tmp_path):
    pytest.importorskip("huggingface_hub")  # the floor-deps lane installs no hub extra
    model = TransformRecipe([quant_linear("layers.0", bits=4, group_size=16)]).materialize(_model())
    assert type(model.net.layers[0]) is QuantizedLinear
    codes = model.net.layers[0].codes.clone()
    run = _train(model)  # the QuantizedLinear has no parameters: training changes only layers.1
    assert torch.equal(model.net.layers[0].codes, codes)
    x = torch.randn(5, 32)
    model.net.eval()
    expected = model.net(x)
    rebuilt = NNModel.from_checkpoint(NNCheckpoint.load(run=run.id, type=Checkpoints.LAST))
    model.save_pretrained(str(tmp_path / "hub"))
    reloaded = NNModel.from_pretrained(str(tmp_path / "hub"))
    for other in (rebuilt, reloaded):
        assert type(other.net.layers[0]) is QuantizedLinear and other.net.layers[0].bits == 4
        assert other._topology_transforms == model._topology_transforms
        other.net.eval()
        assert torch.equal(other.net(x), expected)


def test_the_recipe_refuses_what_it_cannot_quantize():
    with pytest.raises(RecipeError, match=r"recipe operation 0 \(quant_linear\): bits must be one of"):
        TransformRecipe([quant_linear("layers.0", bits=6)])
    model = _model()
    model.net.layers[1].register_forward_pre_hook(lambda module, args: None)
    recipe = TransformRecipe([quant_linear("layers.0", group_size=12), quant_linear("layers.1", group_size=16)])
    with pytest.raises(RecipeError) as refused:
        recipe.validate(model)
    reasons = str(refused.value)
    assert "target 'layers.0': in_features 32 is not a multiple of group_size 12" in reasons
    assert "target 'layers.1'" in reasons and "the QuantizedLinear" in reasons


def test_an_unrecorded_quantized_layer_is_refused_at_save_pretrained(tmp_path):
    model = _model()
    model.net.layers[0] = QuantizedLinear.from_float(model.net.layers[0], group_size=16)
    with pytest.raises(ValueError, match="save_pretrained refused before writing anything"):
        model.save_pretrained(str(tmp_path / "hub"))


def test_a_quantized_model_exports_to_onnx(tmp_path):
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    model = TransformRecipe([quant_linear("layers.0", bits=4, group_size=16)]).materialize(_model())
    model.net.eval()
    x = torch.randn(2, 32)
    path = model.to_onnx(str(tmp_path / "q.onnx"), example_input=x)
    session = ort.InferenceSession(path)
    (exported,) = session.run(None, {session.get_inputs()[0].name: x.numpy()})
    assert torch.allclose(torch.from_numpy(exported), model.net(x), atol=1e-5)
