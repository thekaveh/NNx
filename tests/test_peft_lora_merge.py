"""Tests for merge_lora, unmerge_lora and disable_adapters (FEAT-183)."""

from __future__ import annotations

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


def test_merged_layers_refuse_state_dict_and_adapter_io(tmp_path):
    net, _ = _trained_lora()
    path = save_lora_weights(net, tmp_path / "a.pt")
    merge_lora(net)
    with pytest.raises(RuntimeError, match=r"LoRALinear 0 is merged into its base weight.*unmerge_lora"):
        net.state_dict()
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
