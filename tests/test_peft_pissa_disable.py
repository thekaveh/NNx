"""FIX-178: disable_adapters on a PiSSA layer computes the layer as it was
before apply_lora_to(init="pissa"), not the residual PiSSA left in the base."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from nnx import apply_lora_to, disable_adapters


def _net(dtype: torch.dtype = torch.float32) -> nn.Sequential:
    return nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4)).to(dtype).eval()


def _train_adapters(net: nn.Module) -> None:
    """Move every lora_A / lora_B away from its PiSSA init, as training would."""
    with torch.no_grad():
        for name, param in net.named_parameters():
            if name.endswith(("lora_A", "lora_B")):
                param.add_(torch.randn_like(param) * 0.1)


@pytest.mark.parametrize(("dtype", "tolerance"), [(torch.float32, 1e-5), (torch.float64, 1e-12)])
def test_disabled_pissa_layers_compute_the_model_before_apply_lora_to(dtype, tolerance):
    torch.manual_seed(0)
    net = _net(dtype)
    x = torch.randn(5, 8, dtype=dtype)
    original = net(x)
    assert apply_lora_to(net, "*", r=2, alpha=4.0, init="pissa") == 2
    _train_adapters(net)
    adapted = net(x)
    assert (adapted - original).abs().max().item() > 1e-3
    with disable_adapters(net) as count:
        assert count == 2
        assert (net(x) - original).abs().max().item() <= tolerance
        with disable_adapters(net):
            assert (net(x) - original).abs().max().item() <= tolerance
    assert torch.equal(net(x), adapted)


def test_disable_adapters_leaves_pissa_weights_untouched_also_on_exception():
    torch.manual_seed(0)
    net = _net()
    apply_lora_to(net, "*", r=2, alpha=4.0, init="pissa")
    _train_adapters(net)
    before = {name: tensor.clone() for name, tensor in (*net.named_parameters(), *net.named_buffers())}
    with pytest.raises(KeyError), disable_adapters(net):
        raise KeyError("boom")
    after = dict((*net.named_parameters(), *net.named_buffers()))
    assert after.keys() == before.keys()
    assert all(torch.equal(after[name], tensor) for name, tensor in before.items())
    assert not net[0].disabled and not net[2].disabled


def test_a_graph_built_before_the_block_still_backpropagates():
    torch.manual_seed(0)
    net = _net().train()
    x = torch.randn(5, 8)
    apply_lora_to(net, "*", r=2, alpha=4.0, init="pissa")
    policy = net(x)
    with torch.no_grad(), disable_adapters(net):
        reference = net(x)
    (policy - reference).pow(2).sum().backward()
    assert net[0].lora_A.grad is not None and net[2].lora_B.grad is not None


def test_pissa_initial_factors_are_buffers_outside_the_state_dict():
    torch.manual_seed(0)
    plain = _net()
    apply_lora_to(plain, "*", r=2, alpha=4.0)
    torch.manual_seed(0)
    net = _net()
    apply_lora_to(net, "*", r=2, alpha=4.0, init="pissa")
    assert net.state_dict().keys() == plain.state_dict().keys()
    assert torch.equal(net[0].pissa_A, net[0].lora_A) and torch.equal(net[0].pissa_B, net[0].lora_B)
    assert {name for name, _ in net.named_buffers()} == {"0.pissa_A", "0.pissa_B", "2.pissa_A", "2.pissa_B"}
    net.to(torch.float64)
    assert net[2].pissa_A.dtype == torch.float64


def test_a_full_state_dict_reloaded_into_a_fresh_pissa_wrap_disables_to_the_original():
    torch.manual_seed(0)
    pretrained = _net()
    x = torch.randn(5, 8)
    original = pretrained(x)
    trained = _net()
    trained.load_state_dict(pretrained.state_dict())
    apply_lora_to(trained, "*", r=2, alpha=4.0, init="pissa")
    _train_adapters(trained)
    restored = _net()
    restored.load_state_dict(pretrained.state_dict())
    apply_lora_to(restored, "*", r=2, alpha=4.0, init="pissa")
    restored.load_state_dict(trained.state_dict())
    assert torch.equal(restored(x), trained(x))
    with disable_adapters(restored):
        assert (restored(x) - original).abs().max().item() <= 1e-5
