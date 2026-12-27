"""FEAT-197: nnx.quantize.quantize (GPTQ and round-to-nearest)."""

from __future__ import annotations

from typing import cast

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
    NNParams,
    NNTransformerParams,
)
from nnx.capture import capture
from nnx.peft import DoRALinear, LoRALinear
from nnx.prune import MaskedLinear
from nnx.quantize import QuantizedLinear, quantize
from nnx.quantize.gptq import _dequantized, _gptq


def _reference_gptq(W, X, bits=4, group_size=128, blocksize=128, percdamp=0.01):
    """The roadmap study's GPTQ core (code/post_b/09_gptq.py L113-L152), verbatim but for names."""

    def qparams(w, maxq):
        lo, hi = w.amin(1).clamp(max=0), w.amax(1).clamp(min=0)
        scale = ((hi - lo) / maxq).clamp(min=1e-8)
        return scale, torch.round(-lo / scale)

    def q(w, scale, zero, maxq):
        return (torch.clamp(torch.round(w / scale) + zero, 0, maxq) - zero) * scale

    W = W.clone().float()
    n = W.shape[1]
    maxq = 2**bits - 1
    H = 2 * X.T.float() @ X.float() / X.shape[0]
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    H += percdamp * torch.diag(H).mean() * torch.eye(n)
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    Q = torch.zeros_like(W)
    for i1 in range(0, n, blocksize):
        i2 = min(i1 + blocksize, n)
        W1, Hinv1 = W[:, i1:i2].clone(), Hinv[i1:i2, i1:i2]
        Err1 = torch.zeros_like(W1)
        for i in range(i2 - i1):
            col = i1 + i
            if col % group_size == 0:
                scale, zero = qparams(W[:, col : col + group_size], maxq)
            w = W1[:, i]
            qw = q(w, scale, zero, maxq)
            Q[:, col] = qw
            err = (w - qw) / Hinv1[i, i]
            W1[:, i:] -= err.unsqueeze(1) @ Hinv1[i, i:].unsqueeze(0)
            Err1[:, i] = err
        W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
    return Q


def _study_layer() -> tuple[nn.Linear, torch.Tensor]:
    """The study's reference test (09_gptq.py L171-L176): same seed and shapes."""
    torch.manual_seed(0)
    X = torch.randn(2048, 256) @ (torch.randn(256, 256) * 0.2 + torch.eye(256))
    W = torch.randn(128, 256)
    layer = nn.Linear(256, 128, bias=False)
    with torch.no_grad():
        layer.weight.copy_(W)
    return layer, X


def _mlp(seed: int = 0) -> NNModel:
    torch.manual_seed(seed)
    return NNModel(
        net_params=NNParams(
            input_dim=64, output_dim=4, hidden_dims=[128, 128], dropout_prob=0.0, activation=Activations.RELU
        ),
        params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )


def _inputs(seed: int = 0, n: int = 1024) -> torch.Tensor:
    """Correlated inputs with a few large channels, where GPTQ's error feedback matters."""
    g = torch.Generator().manual_seed(seed)
    mix = torch.randn(64, 64, generator=g) * 0.3 + torch.eye(64)
    mix[:, :4] *= 6
    return torch.randn(n, 64, generator=g) @ mix


def _kl_to(reference: nn.Module, quantized: nn.Module, X: torch.Tensor) -> float:
    with torch.no_grad():
        p, q = F.log_softmax(reference(X), -1), F.log_softmax(quantized(X), -1)
    return float(F.kl_div(q, p, log_target=True, reduction="batchmean"))


def test_the_reference_layer_reproduces_the_study():
    """Output MSE 69.92 for GPTQ and 132.46 for round-to-nearest (3 bits, groups of 128)."""
    layer, X = _study_layer()
    gptq, rtn = quantize(layer, "*", data=X, bits=3), quantize(layer, "*", method="rtn", bits=3)
    W = layer.weight.detach()
    error = {name: float((X @ (q.dequantize() - W).T).pow(2).mean()) for name, q in (("g", gptq), ("r", rtn))}
    assert error["g"] == pytest.approx(69.92, abs=0.01)
    assert error["r"] == pytest.approx(132.46, abs=0.01)
    assert isinstance(gptq, QuantizedLinear) and isinstance(rtn, QuantizedLinear)


def test_gptq_equals_the_studys_core_bit_for_bit():
    layer, X = _study_layer()
    for bits, group_size in ((3, 128), (4, 32)):
        H = 2 * X.T @ X / X.shape[0]
        codes, scales, zeros = _gptq(layer.weight, H, bits=bits, group_size=group_size, percdamp=0.01)
        expected = _reference_gptq(layer.weight, X, bits=bits, group_size=group_size)
        assert torch.equal(_dequantized(codes, scales, zeros, group_size), expected)
        assert codes.min() >= 0 and codes.max() <= 2**bits - 1 and torch.equal(codes, codes.round())


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_gptq_stays_closer_to_the_float_model_than_round_to_nearest(seed):
    model, X = _mlp(seed), _inputs(seed)
    gptq = quantize(model, "layers.*", data=X[:512], bits=3, group_size=32)
    rtn = quantize(model, "layers.*", method="rtn", bits=3, group_size=32)
    assert _kl_to(model.net, gptq.net, X[512:]) < _kl_to(model.net, rtn.net, X[512:])
    hessians = capture(model, X[:512], targets="layers.*", stats=("hessian",))
    one_pass = quantize(model, "layers.*", data=X[:512], bits=3, group_size=32, sequential=False)
    for path, stats in hessians.items():
        W, H = model.net.get_submodule(path).weight.detach(), stats.hessian

        def error(q, path=path, W=W, H=H):
            delta = q.net.get_submodule(path).dequantize() - W
            return float(torch.einsum("oi,ij,oj->", delta, H, delta))

        assert error(one_pass) < error(rtn), path


def test_sequential_calibrates_each_layer_on_the_quantized_ones_before_it():
    model, X = _mlp(), _inputs()
    expected = _mlp()
    for path in ("layers.0", "layers.1", "layers.2"):
        layer = expected.net.get_submodule(path)
        H = capture(expected, X[:256], targets=path, stats=("hessian",))[path].hessian
        codes, scales, zeros = _gptq(layer.weight, H, bits=4, group_size=32, percdamp=0.01)
        with torch.no_grad():
            layer.weight.copy_(_dequantized(codes, scales, zeros, 32))
    quantized = quantize(model, "layers.*", data=X[:256], group_size=32)
    for path in ("layers.0", "layers.1", "layers.2"):
        got = quantized.net.get_submodule(path).dequantize()
        assert torch.equal(got, expected.net.get_submodule(path).weight)


def test_the_original_is_untouched_and_the_copy_keeps_its_class():
    model, X = _mlp(), _inputs()
    before = {key: value.clone() for key, value in model.net.state_dict().items()}
    loader = DataLoader(TensorDataset(X[:256], torch.zeros(256, dtype=torch.long)), batch_size=64)
    quantized = quantize(model, ["layers.0", "layers.1"], data=loader, max_batches=2, group_size=64)
    assert type(quantized) is type(model) and quantized.params is model.params and quantized.net is not model.net
    assert all(torch.equal(value, before[key]) for key, value in model.net.state_dict().items())
    assert not model._topology_transforms
    assert [type(quantized.net.get_submodule(p)).__name__ for p in ("layers.0", "layers.1", "layers.2")] == [
        "QuantizedLinear",
        "QuantizedLinear",
        "Linear",
    ]
    assert [t.name for t in quantized._topology_transforms] == ["quant_linear"]


@pytest.mark.parametrize("training", [True, False])
def test_quantized_layers_keep_the_mode_of_the_layers_they_replace(training):
    """Of a bare module and of a recorded recipe alike: an eval net stays an eval net."""
    model = _mlp()
    model.net.train(training)
    for quantized in (
        quantize(model, "*", method="rtn", group_size=64).net,
        quantize(model.net, "*", method="rtn", group_size=64),
    ):
        assert any(type(module).__name__ == "QuantizedLinear" for module in quantized.modules())
        assert {module.training for module in quantized.modules()} == {training}


def test_an_uninitialized_lazy_linear_is_told_to_run_a_forward_first():
    """The hook check named torch's own materialization hook, whose removal breaks the layer."""
    net = nn.Sequential(nn.LazyLinear(8), nn.ReLU(), nn.Linear(8, 2))
    with pytest.raises(ValueError, match="0 is an uninitialized lazy layer: run one forward pass"):
        quantize(net, "0", method="rtn", bits=8, group_size=8)


def test_a_quantized_model_saves_and_reloads(tmp_path):
    pytest.importorskip("huggingface_hub")  # the floor-deps lane installs no hub extra
    model, X = _mlp(), _inputs()
    quantized = quantize(model, "layers.*", data=X[:256], group_size=32)
    quantized.save_pretrained(str(tmp_path / "hub"))
    rebuilt = NNModel.from_pretrained(str(tmp_path / "hub"))
    assert rebuilt._topology_transforms == quantized._topology_transforms
    quantized.net.eval(), rebuilt.net.eval()
    with torch.no_grad():
        assert torch.equal(rebuilt.net(X[:8]), quantized.net(X[:8]))


def test_a_transformer_quantizes_its_blocks_and_keeps_its_head():
    torch.manual_seed(0)
    model = NNModel(
        net_params=NNTransformerParams(
            input_dim=32,
            output_dim=32,
            vocab_size=32,
            n_layers=2,
            d_model=32,
            n_heads=2,
            ffn_mult=3,  # SwiGLU hidden int(2 * 3 * 32 / 3) = 64, which group_size=32 divides
            max_seq_len=8,
            hidden_dims=None,
            dropout_prob=0.0,
        ),
        params=NNModelParams(net=Nets.TRANSFORMER, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )
    ids = torch.randint(0, 32, (16, 8), generator=torch.Generator().manual_seed(1))
    quantized = quantize(model, "blocks.*", data=ids, group_size=32)
    kinds = {path: type(module).__name__ for path, module in quantized.net.named_modules()}
    assert kinds["lm_head"] == "Linear" and kinds["blocks.0.attn.w_qkv"] == "QuantizedLinear"
    assert not [path for path, kind in kinds.items() if path.startswith("blocks.") and kind == "Linear"]
    model.net.eval(), quantized.net.eval()
    assert _kl_to(model.net, quantized.net, ids) < 0.05


def _weight_normed() -> NNModel:
    model = _mlp()
    torch.nn.utils.parametrizations.weight_norm(model.net.get_submodule("layers.1"))
    return model


def _tied() -> NNModel:
    torch.manual_seed(0)
    return NNModel(
        net_params=NNTransformerParams(
            input_dim=32,
            output_dim=32,
            vocab_size=32,
            n_layers=1,
            d_model=32,
            n_heads=2,
            max_seq_len=8,
            hidden_dims=None,
            dropout_prob=0.0,
            tie_embeddings=True,
        ),
        params=NNModelParams(net=Nets.TRANSFORMER, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )


@pytest.mark.parametrize(
    ("make", "kwargs", "error", "match"),
    [
        (_mlp, {"method": "awq"}, ValueError, r"method must be one of \['gptq', 'rtn'\]"),
        (_mlp, {"data": None}, ValueError, r"\(method='gptq'\) needs calibration data"),
        (_mlp, {"method": "rtn"}, ValueError, "reads no calibration data"),
        (_mlp, {"data": (x for x in [torch.zeros(2, 64)])}, TypeError, "one-shot iterator"),
        (_mlp, {"bits": 1}, ValueError, r"requires bits >= 2 and <= 8, got 1"),
        (_mlp, {"bits": 9}, ValueError, r"requires bits >= 2 and <= 8, got 9"),
        (_mlp, {"bits": 5}, ValueError, r"bits must be one of \[2, 3, 4, 8\], got 5"),
        (_mlp, {"group_size": 0}, ValueError, r"requires group_size >= 1, got 0"),
        (_mlp, {"group_size": 48}, ValueError, "in_features=64, which group_size=48 does not divide"),
        (_mlp, {"percdamp": 0.0}, ValueError, r"percdamp must be in \(0, 1\]"),
        (_mlp, {"sequential": 1}, TypeError, "sequential must be a bool"),
        (_mlp, {"targets": "blocks.*"}, ValueError, "no nn.Linear of the net matches"),
        (_weight_normed, {}, ValueError, r"layers\.1 \(parametrized by _WeightNorm\) has a computed weight"),
        (_tied, {"targets": "lm_head", "data": torch.zeros(2, 8, dtype=torch.long)}, ValueError, "tied weights"),
    ],
)
def test_refusals_change_nothing(make, kwargs, error, match):
    model = make()
    before = {key: value.clone() for key, value in model.net.state_dict().items()}
    call = {"targets": "layers.*", "data": _inputs()[:64], "group_size": 32} | kwargs
    with pytest.raises(error, match=match):
        quantize(model, **call)
    assert all(torch.equal(value, before[key]) for key, value in model.net.state_dict().items())


def test_an_aliased_or_already_quantized_linear_is_refused():
    shared = nn.Linear(64, 64)
    net = nn.Sequential(shared, nn.ReLU(), shared)
    with pytest.raises(ValueError, match=r"is registered under \['0', '2'\]"):
        quantize(net, "*", method="rtn", group_size=32)
    pytest.importorskip("torchao")
    from nnx import quantize_int8

    with pytest.raises(ValueError, match="already quantized"):
        quantize(quantize_int8(_mlp()), "layers.*", method="rtn", group_size=32)


class _ScaledLinear(nn.Linear):
    def forward(self, input):
        return 3 * super().forward(input)


class _NamedLinear(nn.Linear):
    """A subclass that keeps ``nn.Linear.forward``."""


def _bare(kind: str) -> nn.Module:
    """A bare net whose Linear ``1`` a QuantizedLinear could not stand in for."""
    torch.manual_seed(0)
    layer: nn.Module = nn.Linear(64, 64)
    if kind == "masked":
        layer = MaskedLinear.from_linear(cast(nn.Linear, layer))
    elif kind == "subclass":
        layer = _ScaledLinear(64, 64)
    elif kind == "hook":
        layer.register_forward_hook(lambda module, args, out: out * 3)
    elif kind == "bias_parametrized":
        torch.nn.utils.parametrize.register_parametrization(layer, "bias", nn.Identity())
    elif kind == "attention":
        layer = nn.MultiheadAttention(64, 4)
    elif kind == "encoder":
        layer = nn.TransformerEncoderLayer(64, 4, dim_feedforward=64, batch_first=True)
    elif kind == "dora":
        layer = DoRALinear(cast(nn.Linear, layer), r=2)
    elif kind == "nan":
        with torch.no_grad():
            cast(nn.Linear, layer).weight[0, 0] = float("nan")
    return nn.Sequential(nn.Linear(64, 64), layer)


@pytest.mark.parametrize("data", [None, "calibration"])
@pytest.mark.parametrize(
    ("kind", "targets", "match"),
    [
        ("masked", "*", r"1 carries a kept prune mask \(MaskedLinear\).*bake_masks\(model\)"),
        ("subclass", "*", "1 is a _ScaledLinear with its own forward"),
        ("hook", "*", "1 has a forward hook, which quantize would drop"),
        ("bias_parametrized", "*", r"1 carries a parametrization \(\['bias'\]\); quantize would drop it"),
        ("attention", "*", r"1\.out_proj is read by its parent MultiheadAttention"),
        ("encoder", "1.linear1", r"1\.linear1 is read by its parent TransformerEncoderLayer"),
        ("dora", "1.base", r"1\.base is read by its parent DoRALinear"),
        ("nan", "*", "1 has non-finite weights"),
    ],
)
def test_a_bare_module_refuses_what_the_quantized_layer_would_drop(kind, targets, match, data):
    """The recipe of an NNModel refuses these; a bare module returned a copy
    without the mask, hook or forward, or one whose forward failed."""
    net = _bare(kind)
    call = {"method": "rtn"} if data is None else {"data": _inputs()[:64]}
    with pytest.raises(ValueError, match=match) as refusal:
        quantize(net, targets, bits=8, group_size=32, **call)
    assert str(refusal.value).endswith("Nothing was quantized.")


def test_a_bare_module_refuses_an_unpackable_width_before_calibrating():
    """5 inputs do not fill whole bytes of 4-bit codes; it failed after the calibration pass."""
    calls: list[int] = []
    net = nn.Sequential(nn.Identity(), nn.Linear(5, 3))
    net[0].register_forward_hook(lambda module, args, out: calls.append(1))
    with pytest.raises(ValueError, match="1: in_features 5 is not a multiple of 2, the number of 4-bit codes"):
        quantize(net, "1", data=torch.randn(8, 5), bits=4, group_size=5)
    assert not calls


def test_a_bare_module_still_quantizes_layers_its_parents_call():
    """A subclass with nn.Linear's own forward, a LoRA base and a decoder
    layer's linear1 are called, so the quantized copy runs."""
    torch.manual_seed(0)
    net = nn.Sequential(_NamedLinear(64, 64), LoRALinear(nn.Linear(64, 64), r=2))
    x = _inputs()[:16]
    quantized = quantize(net, "*", method="rtn", bits=8, group_size=32)
    assert isinstance(quantized[0], QuantizedLinear) and isinstance(quantized[1].base, QuantizedLinear)
    assert torch.allclose(quantized(x), net(x), atol=0.05)
    decoder = nn.TransformerDecoderLayer(64, 4, dim_feedforward=64, batch_first=True).eval()
    copy = quantize(decoder, "linear*", method="rtn", bits=8, group_size=32)
    tokens = torch.randn(2, 5, 64)
    assert torch.allclose(copy(tokens, tokens), decoder(tokens, tokens), atol=0.05)
