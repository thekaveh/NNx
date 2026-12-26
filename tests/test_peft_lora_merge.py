"""Tests for merge_lora, unmerge_lora and disable_adapters (FEAT-183)."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import torch
from torch import nn

import nnx
from nnx import (
    apply_dora_to,
    apply_lora_to,
    disable_adapters,
    load_lora_weights,
    merge_lora,
    save_lora_weights,
    unmerge_lora,
)
from nnx._onnx import export_accepts_dynamo


def _net() -> nn.Sequential:
    return nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 8), nn.ReLU(), nn.Linear(8, 3))


def _trained_lora(seed: int = 0) -> tuple[nn.Sequential, dict[str, torch.Tensor]]:
    torch.manual_seed(seed)
    net = _net().eval()
    base = {k: v.clone() for k, v in net.state_dict().items()}
    apply_lora_to(net, "*", r=4, alpha=8.0)
    with torch.no_grad():
        for name, p in net.named_parameters():
            if name.endswith("lora_B"):
                p.normal_(0, 0.1)
    return net, base


def test_merge_api_is_public():
    for name in ("merge_lora", "unmerge_lora", "disable_adapters"):
        assert name in nnx.__all__ and name in nnx.peft.__all__


def test_merge_matches_the_adapted_output_and_unmerge_restores_the_base():
    net, base = _trained_lora()
    x = torch.randn(32, 8)
    adapted = net(x)
    assert merge_lora(net) == 3
    assert all(layer.merged for layer in (net[0], net[2], net[4]))
    assert (net(x) - adapted).abs().max().item() <= 1e-6
    assert merge_lora(net) == 0  # already merged: skipped
    assert unmerge_lora(net) == 3
    assert unmerge_lora(net) == 0
    for i in (0, 2, 4):
        assert (net[i].base.weight - base[f"{i}.weight"]).abs().max().item() <= 1e-6
    assert (net(x) - adapted).abs().max().item() <= 1e-6


def test_disable_adapters_gives_the_base_output_and_restores_flags():
    torch.manual_seed(0)
    plain = _net().eval()
    x = torch.randn(32, 8)
    expected = plain(x)
    net, _ = _trained_lora()
    net.load_state_dict(
        {**net.state_dict(), **{f"{i}.base.{k}": v for i in (0, 2, 4) for k, v in plain[i].state_dict().items()}}
    )
    adapted = net(x)
    assert not torch.equal(adapted, expected)
    with disable_adapters(net) as count:
        assert count == 3
        assert torch.equal(net(x), expected)
        with disable_adapters(net):
            assert torch.equal(net(x), expected)
        assert torch.equal(net(x), expected)  # the inner block restored "disabled", not "enabled"
    assert torch.equal(net(x), adapted)
    with pytest.raises(KeyError), disable_adapters(net):
        raise KeyError("boom")
    assert torch.equal(net(x), adapted)


def test_disable_adapters_covers_dora():
    torch.manual_seed(0)
    net = _net().eval()
    x = torch.randn(4, 8)
    expected = net(x)
    apply_dora_to(net, "*", r=2)
    with torch.no_grad():
        net[0].lora_B.fill_(0.3)
    assert not torch.allclose(net(x), expected)
    with disable_adapters(net):
        assert torch.equal(net(x), expected)


def test_merge_refuses_dora_before_changing_anything():
    torch.manual_seed(0)
    net = _net()
    apply_lora_to(net, "0", r=2)
    apply_dora_to(net, "2", r=2)
    before = {k: v.clone() for k, v in net.state_dict().items()}
    with pytest.raises(TypeError, match=r"merge_lora cannot merge the DoRALinear layer\(s\) 2: DoRA rescales"):
        merge_lora(net)
    assert not net[0].merged
    assert all(torch.equal(v, before[k]) for k, v in net.state_dict().items())


def test_merge_refuses_a_tied_base_weight():
    net = _net()
    apply_lora_to(net, "0", r=2)
    holder = nn.Module()
    holder.lora = net[0]
    holder.other = nn.Linear(8, 16)
    holder.other.weight = net[0].base.weight
    with pytest.raises(
        ValueError, match=r"cannot rewrite the base weight of lora: the tensor is also registered as other\.weight"
    ):
        merge_lora(holder)
    assert not holder.lora.merged


def test_merge_refuses_a_parametrized_or_masked_base():
    net = _net()
    apply_lora_to(net, "0", r=2)
    torch.nn.utils.prune.l1_unstructured(net[0].base, "weight", amount=0.5)
    with pytest.raises(ValueError, match="prune mask"):
        merge_lora(net)
    net = _net()
    apply_lora_to(net, "0", r=2)
    torch.nn.utils.parametrizations.orthogonal(net[0].base)
    with pytest.raises(ValueError, match="parametrized"):
        merge_lora(net)


@pytest.mark.parametrize("kind", ["forward hook", "forward pre-hook"])
def test_merge_refuses_a_hooked_base(kind):
    """The hook ran on the base's output or input alone; merged, it would act on the adapter's part too."""
    net, _ = _trained_lora()
    base = net[0].base
    if kind == "forward hook":
        handle = base.register_forward_hook(lambda module, args, out: out.clamp(-0.1, 0.1))
    else:
        handle = base.register_forward_pre_hook(lambda module, args: (args[0] * 2,))
    weight = base.weight.clone()
    with pytest.raises(ValueError, match=rf"merge_lora cannot rewrite the base weight of 0: .*a {kind}, which"):
        merge_lora(net)
    assert torch.equal(base.weight, weight) and not any(layer.merged for layer in net if hasattr(layer, "merged"))
    handle.remove()
    assert merge_lora(net) >= 1


def test_merge_keeps_hooks_that_do_not_touch_the_output():
    """A hook on the LoRA wrapper sees the same output, and a backward hook on the base runs on no forward."""
    net, _ = _trained_lora()
    seen: list[torch.Tensor] = []
    net[0].register_forward_hook(lambda module, args, out: seen.append(out.detach()))
    net[0].base.register_full_backward_hook(lambda module, grad_in, grad_out: None)
    x = torch.randn(4, 8)
    before = net(x)
    assert merge_lora(net) >= 1
    assert torch.allclose(net(x), before, atol=1e-5)
    assert len(seen) == 2 and torch.allclose(seen[0], seen[1], atol=1e-5)


def test_merged_layers_refuse_state_dict_and_adapter_io(tmp_path):
    net, _ = _trained_lora()
    path = save_lora_weights(net, tmp_path / "a.pt")
    saved = net.state_dict()
    merge_lora(net)
    with pytest.raises(RuntimeError, match=r"LoRALinear 0 is merged into its base weight.*unmerge_lora"):
        net.state_dict()
    with pytest.raises(RuntimeError, match=r"LoRALinear 0 is merged.*loading state.*would count the adapter twice"):
        net.load_state_dict(saved)
    with pytest.raises(RuntimeError, match="unmerge_lora"):
        save_lora_weights(net, tmp_path / "b.pt")
    with pytest.raises(RuntimeError, match=r"load_lora_weights: 0, 2, 4 merged into the base weight"):
        load_lora_weights(net, path)
    with pytest.raises(RuntimeError, match="disable_adapters: 0, 2, 4 merged"), disable_adapters(net):
        pass
    unmerge_lora(net)
    assert load_lora_weights(net, path) == 6


def test_merge_refuses_inside_disable_adapters():
    net, _ = _trained_lora()
    with disable_adapters(net), pytest.raises(RuntimeError, match="disabled by disable_adapters"):
        merge_lora(net)


@pytest.mark.parametrize("dtype", [torch.float64, torch.bfloat16])
def test_merge_keeps_the_weight_dtype(dtype):
    net, _ = _trained_lora()
    net = net.to(dtype)
    x = torch.randn(8, 8, dtype=dtype)
    adapted = net(x)
    merge_lora(net)
    assert net[0].base.weight.dtype == dtype
    tol = 1e-12 if dtype == torch.float64 else 5e-2
    assert (net(x) - adapted).abs().max().item() <= tol


def test_merge_of_a_module_without_lora_returns_zero():
    assert merge_lora(_net()) == 0
    assert unmerge_lora(_net()) == 0
    with disable_adapters(_net()) as count:
        assert count == 0


# --- FIX-175: a net with merged LoRA layers exports to ONNX ---


def _merged_model() -> nnx.NNModel:
    """A FeedFwdNN 8-16-3 with LoRA (r=2) on both Linears, nonzero adapters, merged."""
    torch.manual_seed(0)
    model = nnx.NNModel(
        net_params=nnx.NNParams(
            input_dim=8, output_dim=3, hidden_dims=[16], dropout_prob=0.0, activation=nnx.Activations.RELU
        ),
        params=nnx.NNModelParams(net=nnx.Nets.FEED_FWD, device=nnx.Devices.CPU, loss=nnx.Losses.CROSS_ENTROPY),
    )
    apply_lora_to(model.net, "*", r=2, alpha=4.0)
    with torch.no_grad():
        for name, p in model.net.named_parameters():
            if name.endswith("lora_B"):
                p.normal_(0, 0.1)
    assert merge_lora(model.net) == 2
    return model


def test_a_merged_layer_reads_as_its_base_only_inside_the_export_block():
    """FIX-175: inside `_merged_state_as_base` a merged layer's state is its base layer's (the merged weight
    and the bias); on exit, normal or by an exception, it refuses state_dict() again. An unmerged layer is
    not affected."""
    from nnx.peft.lora import _merged_state_as_base

    net, _ = _trained_lora()
    merge_lora(net)
    with _merged_state_as_base(net):
        state = net.state_dict()
    assert sorted(state) == [f"{i}.base.{name}" for i in (0, 2, 4) for name in ("bias", "weight")]
    assert torch.equal(state["0.base.weight"], net[0].base.weight)
    with _merged_state_as_base(net):
        with _merged_state_as_base(net):
            pass
        assert sorted(net.state_dict()) == sorted(state)  # a nested block leaves the flags to the outer one
    with pytest.raises(RuntimeError, match="LoRALinear 0 is merged into its base weight"):
        net.state_dict()
    with pytest.raises(KeyError), _merged_state_as_base(net):
        raise KeyError("export failed")
    with pytest.raises(RuntimeError, match="LoRALinear 0 is merged into its base weight"):
        net.state_dict()
    unmerge_lora(net)
    with _merged_state_as_base(net):
        assert "0.lora_A" in net.state_dict()


@pytest.mark.parametrize("dynamo", [True, False], ids=["torch-export", "torchscript"])
def test_a_merged_net_exports_to_onnx_and_matches_in_onnx_runtime(tmp_path, dynamo, skip_on_dynamo_dispatch_error):
    """FIX-175: `to_onnx`'s unread-state check, and the TorchScript exporter itself, call state_dict(), which a
    merged LoRALinear refuses, so the export of a merged net failed under both exporters (the torch.export one
    after writing a correct file). It now writes the merged one-matmul graph, warns about no unread tensor,
    and the file matches the merged net in ONNX Runtime. The layers refuse state_dict() again afterwards."""
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    if dynamo:
        pytest.importorskip("onnxscript")
        if not export_accepts_dynamo():
            pytest.skip("dynamo=True needs torch>=2.5")
    model = _merged_model()
    path = tmp_path / "merged.onnx"
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=r"to_onnx\(\)", category=UserWarning)
        try:
            model.to_onnx(str(path), example_input=torch.randn(2, 8), dynamo=dynamo)
        except Exception as error:
            skip_on_dynamo_dispatch_error(error)
            raise
    initializers = {tensor.name for tensor in onnx.load(str(path)).graph.initializer}
    assert {"layers.0.base.weight", "layers.1.base.weight"} <= initializers
    assert not any("lora" in name for name in initializers)  # one matmul per layer: the merged weight only
    X = torch.randn(5, 8, generator=torch.Generator().manual_seed(1))
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    (out,) = session.run(None, {session.get_inputs()[0].name: X.numpy()})
    model.net.eval()
    with torch.no_grad():
        expected = model.net(X).numpy()
    np.testing.assert_allclose(out, expected, rtol=1e-4, atol=1e-5)
    with pytest.raises(RuntimeError, match="is merged into its base weight"):
        model.net.state_dict()
