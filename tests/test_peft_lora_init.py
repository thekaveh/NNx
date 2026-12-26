"""Tests for apply_lora_to's use_rslora, init='pissa' and freeze_others (FEAT-184)."""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from nnx import LoRALinear, apply_dora_to, apply_lora_to, load_lora_weights, merge_lora, save_lora_weights


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(10, 8)
        self.norm = nn.LayerNorm(8)
        self.q = nn.Linear(8, 8)
        self.out = nn.Linear(8, 4)

    def forward(self, tokens):
        return self.out(torch.relu(self.q(self.norm(self.embed(tokens)))))


def test_rslora_scales_by_the_square_root_of_r():
    net = _Block()
    apply_lora_to(net, "q", r=4, alpha=8.0, use_rslora=True)
    apply_lora_to(net, "out", r=4, alpha=8.0)
    assert net.q.scaling == 8.0 / math.sqrt(4) == 4.0
    assert net.out.scaling == 2.0
    assert net.q.use_rslora and not net.out.use_rslora
    assert "use_rslora=True" in repr(net.q) and "use_rslora" not in repr(net.out)


def test_rslora_adapter_refuses_a_plain_lora_target(tmp_path):
    source = _Block()
    apply_lora_to(source, "q", r=4, alpha=8.0, use_rslora=True)
    path = save_lora_weights(source, tmp_path / "a.pt")
    target = _Block()
    apply_lora_to(target, "q", r=4, alpha=8.0)
    with pytest.raises(ValueError, match=r"saved r=4, alpha=8\.0, scaling=4\.0; here r=4, alpha=8\.0, scaling=2\.0"):
        load_lora_weights(target, path)


@pytest.mark.parametrize("use_rslora", [False, True])
def test_pissa_keeps_the_output_and_moves_the_top_directions(use_rslora):
    torch.manual_seed(0)
    net = _Block().eval()
    tokens = torch.randint(0, 10, (16, 5))
    before = net(tokens)
    weight = net.q.weight.detach().clone()
    assert apply_lora_to(net, "q", "out", r=2, alpha=4.0, use_rslora=use_rslora, init="pissa") == 2
    assert (net(tokens) - before).abs().max().item() <= 1e-5
    assert net.q.init == "pissa" and "init=pissa" in repr(net.q)
    U, S, Vh = torch.linalg.svd(weight, full_matrices=False)
    top = U[:, :2] @ torch.diag(S[:2]) @ Vh[:2]
    assert torch.allclose(net.q.scaling * net.q.lora_B @ net.q.lora_A, top, atol=1e-5)
    assert torch.allclose(net.q.base.weight, weight - top, atol=1e-5)


@pytest.mark.parametrize("saved_rslora", [True, False])
def test_a_load_that_differs_only_in_the_scaling_rule_names_use_rslora(tmp_path, saved_rslora):
    source = _Block()
    apply_lora_to(source, "q", "out", r=4, alpha=8.0, use_rslora=saved_rslora)
    path = save_lora_weights(source, tmp_path / "a.pt")
    target = _Block()
    apply_lora_to(target, "q", "out", r=4, alpha=8.0, use_rslora=not saved_rslora)
    with pytest.raises(ValueError) as caught:
        load_lora_weights(target, path)
    assert str(caught.value).endswith(
        "The saved r and alpha match; only the scaling rule differs: wrap the module with "
        f"use_rslora={saved_rslora} before loading."
    )


def test_a_load_with_another_alpha_keeps_the_r_and_alpha_remedy(tmp_path):
    source = _Block()
    apply_lora_to(source, "q", r=4, alpha=8.0, use_rslora=True)
    path = save_lora_weights(source, tmp_path / "a.pt")
    target = _Block()
    apply_lora_to(target, "q", r=4, alpha=4.0)
    with pytest.raises(ValueError) as caught:
        load_lora_weights(target, path)
    assert str(caught.value).endswith("Wrap the module with the saved r and alpha before loading.")
    assert "use_rslora" not in str(caught.value)


def _wrapped(*calls: tuple[str, float, bool]) -> _Block:
    """A ``_Block`` with one ``apply_lora_to`` call per ``(layer, alpha, use_rslora)``, each with ``r=4``."""
    net = _Block()
    for layer, alpha, use_rslora in calls:
        apply_lora_to(net, layer, r=4, alpha=alpha, use_rslora=use_rslora)
    return net


_MIXED = (("q", 8.0, True), ("out", 8.0, False))  # q saved with rsLoRA (scaling 4.0), out plain (scaling 2.0)
_Q_TRUE = "q with use_rslora=True (apply_lora_to(module, 'q', ..., use_rslora=True))"
_OUT_FALSE = "out with use_rslora=False (apply_lora_to(module, 'out', ..., use_rslora=False))"


@pytest.mark.parametrize(
    ("source", "target", "named", "as_told"),
    [
        (_MIXED, (("q", 8.0, False), ("out", 8.0, False)), _Q_TRUE, _MIXED),
        (_MIXED, (("q", 8.0, True), ("out", 8.0, True)), _OUT_FALSE, _MIXED),
        (_MIXED, (("q", 8.0, False), ("out", 8.0, True)), f"{_Q_TRUE} and {_OUT_FALSE}", _MIXED),
        # out matches by its scaling alone (saved rsLoRA alpha=4.0, here plain alpha=8.0: both 2.0), so
        # one use_rslora=True for the whole module would break it.
        (
            (("q", 8.0, True), ("out", 4.0, True)),
            (("q", 8.0, False), ("out", 8.0, False)),
            _Q_TRUE,
            (("q", 8.0, True), ("out", 8.0, False)),
        ),
    ],
    ids=["one-layer-rslora", "one-layer-plain", "both-rules", "a-match-with-another-alpha"],
)
def test_a_mixed_rule_source_names_the_layers_to_rewrap(tmp_path, source, target, named, as_told):
    path = save_lora_weights(_wrapped(*source), tmp_path / "a.pt")
    with pytest.raises(ValueError) as caught:
        load_lora_weights(_wrapped(*target), path)
    message = str(caught.value)
    assert message.endswith(
        "The saved r and alpha match; only the scaling rule differs, for these layers only: wrap "
        f"{named} before loading, and wrap the other layers as they are now."
    )
    assert "wrap the module with use_rslora" not in message
    assert load_lora_weights(_wrapped(*as_told), path) == 4  # the module the message describes loads


def test_the_rewrap_remedy_names_at_most_five_layers_per_rule(tmp_path):
    def stack() -> nn.Module:
        net = nn.Module()
        net.blocks = nn.ModuleList(nn.Linear(8, 8) for _ in range(7))
        net.head = nn.Linear(8, 8)
        return net

    source = stack()
    apply_lora_to(source, "blocks.*", r=4, alpha=8.0, use_rslora=True)
    apply_lora_to(source, "head", r=4, alpha=8.0)
    path = save_lora_weights(source, tmp_path / "a.pt")
    target = stack()
    apply_lora_to(target, "*", r=4, alpha=8.0)
    with pytest.raises(ValueError) as caught:
        load_lora_weights(target, path)
    assert str(caught.value).endswith(
        "for these layers only: wrap blocks.0, blocks.1, blocks.2, blocks.3, blocks.4 and 2 more with "
        "use_rslora=True (apply_lora_to(module, 'blocks.0', 'blocks.1', 'blocks.2', 'blocks.3', 'blocks.4', ..., "
        "use_rslora=True)) before loading, and wrap the other layers as they are now."
    )


def test_pissa_refuses_before_changing_anything():
    torch.manual_seed(0)
    net = _Block()
    before = {k: v.clone() for k, v in net.state_dict().items()}
    with pytest.raises(
        ValueError, match=r"init='pissa'\) cannot initialize out: r=5 exceeds min\(out_features, in_features\)=4"
    ):
        apply_lora_to(net, "q", "out", r=5, init="pissa")
    assert isinstance(net.q, nn.Linear) and isinstance(net.out, nn.Linear)
    assert all(torch.equal(v, before[k]) for k, v in net.state_dict().items())
    tied = _Block()
    tied.extra = nn.Linear(8, 4)
    tied.extra.weight = tied.out.weight
    with pytest.raises(ValueError, match=r"also registered as extra\.weight \(tied weights\)"):
        apply_lora_to(tied, "out", r=2, init="pissa")


def test_pissa_refuses_a_hooked_base_but_default_lora_wraps_it():
    """PiSSA moves part of the weight outside the hook, so the output changed at step 0."""
    torch.manual_seed(0)
    net = _Block()
    net.q.register_forward_hook(lambda module, args, out: out.clamp(-0.1, 0.1))
    layer, weight = net.q, net.q.weight.clone()
    with pytest.raises(ValueError, match=r"init='pissa'\) cannot initialize q: .*a forward hook, which"):
        apply_lora_to(net, "q", r=2, init="pissa")
    assert net.q is layer and torch.equal(layer.weight, weight) and layer.weight.requires_grad
    x = torch.randn(3, layer.in_features)
    before = layer(x)
    apply_lora_to(net, "q", r=2)
    assert torch.equal(net.q(x), before)


def test_pissa_layers_refuse_an_adapter_only_save(tmp_path):
    net = _Block()
    apply_lora_to(net, "q", r=2, init="pissa")
    with pytest.raises(ValueError, match=r"save_lora_weights cannot save q adapter-only: PiSSA moved"):
        save_lora_weights(net, tmp_path / "a.pt")
    assert not (tmp_path / "a.pt").exists()


def test_pissa_layers_merge_back_to_the_original_weight():
    torch.manual_seed(0)
    net = _Block()
    weight = net.q.weight.detach().clone()
    apply_lora_to(net, "q", r=2, init="pissa")
    merge_lora(net)
    assert (net.q.base.weight - weight).abs().max().item() <= 1e-5


def test_freeze_others_leaves_only_adapter_parameters_trainable():
    net = _Block()
    apply_lora_to(net, "q", r=2)
    assert {n for n, p in net.named_parameters() if p.requires_grad} == {
        "embed.weight",
        "norm.weight",
        "norm.bias",
        "q.lora_A",
        "q.lora_B",
        "out.weight",
        "out.bias",
    }
    apply_dora_to(net, "out", r=2)
    apply_lora_to(net, "q", r=2, freeze_others=True)  # matches nothing new; still freezes
    assert {n for n, p in net.named_parameters() if p.requires_grad} == {
        "q.lora_A",
        "q.lora_B",
        "out.lora_A",
        "out.lora_B",
        "out.magnitude",
    }


def test_freeze_others_refuses_a_module_without_lora():
    net = _Block()
    with pytest.raises(ValueError, match=r"freeze_others=True\): the module has no LoRA layer"):
        apply_lora_to(net, "nothing*", freeze_others=True)
    assert all(p.requires_grad for p in net.parameters())


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"use_rslora": 1}, "use_rslora must be True or False, got 1"),
        ({"freeze_others": "yes"}, "freeze_others must be True or False"),
        ({"init": "gaussian"}, "init must be 'default' or 'pissa', got 'gaussian'"),
    ],
)
def test_new_options_are_refused_before_matching(kwargs, message):
    with pytest.raises(ValueError, match=message):
        apply_lora_to(_Block(), "nothing*", **kwargs)
    with pytest.raises(ValueError, match="use_rslora must be True or False"):
        LoRALinear(nn.Linear(2, 2), use_rslora=None)


def test_default_options_keep_the_seeded_init():
    torch.manual_seed(3)
    a = _Block()
    apply_lora_to(a, "q", r=2)
    torch.manual_seed(3)
    b = _Block()
    apply_lora_to(b, "q", r=2, use_rslora=False, init="default", freeze_others=False)
    assert all(torch.equal(v, b.state_dict()[k]) for k, v in a.state_dict().items())


def test_an_adapter_file_refuses_a_pissa_target_and_loads_into_a_default_one(tmp_path):
    """PiSSA moved the top directions out of the base, so the file's factors give another model there."""
    torch.manual_seed(0)
    source = _Block().eval()
    pretrained = {key: value.clone() for key, value in source.state_dict().items()}
    apply_lora_to(source, "q", "out", r=2, alpha=4.0)
    nn.init.normal_(source.q.lora_B)
    path = save_lora_weights(source, tmp_path / "a.pt")
    tokens = torch.randint(0, 10, (4, 5))
    target = _Block().eval()
    target.load_state_dict(pretrained)
    apply_lora_to(target, "q", r=2, alpha=4.0, init="pissa")
    apply_lora_to(target, "out", r=2, alpha=4.0)
    before = {key: value.clone() for key, value in target.state_dict().items()}
    for given in (path, torch.load(path, weights_only=True)):
        with pytest.raises(
            ValueError, match=r"load_lora_weights: q .*init='pissa'.*nothing was loaded.*init='default'"
        ):
            load_lora_weights(target, given)
    assert all(torch.equal(before[key], value) for key, value in target.state_dict().items())
    plain = _Block().eval()
    plain.load_state_dict(pretrained)
    apply_lora_to(plain, "q", "out", r=2, alpha=4.0)
    assert load_lora_weights(plain, path) == 4
    assert torch.equal(plain(tokens), source(tokens))


def test_an_adapter_file_without_the_pissa_layer_still_loads(tmp_path):
    source = _Block()
    apply_lora_to(source, "out", r=2, alpha=4.0)
    path = save_lora_weights(source, tmp_path / "a.pt")
    target = _Block()
    apply_lora_to(target, "q", r=2, alpha=4.0, init="pissa")
    apply_lora_to(target, "out", r=2, alpha=4.0)
    assert load_lora_weights(target, path) == 2


@pytest.mark.filterwarnings("ignore:load_lora_weights")
@pytest.mark.parametrize("as_file", [False, True])
def test_a_pissa_state_dict_loads_into_the_same_pissa_base(tmp_path, as_file):
    torch.manual_seed(0)
    source = _Block().eval()
    target = _Block().eval()
    target.load_state_dict(source.state_dict())
    for net in (source, target):
        apply_lora_to(net, "q", "out", r=2, alpha=4.0, init="pissa")
    with torch.no_grad():
        source.q.lora_B.add_(1.0)
    state = source.state_dict()
    if as_file:
        torch.save(state, tmp_path / "full.pt")
    assert load_lora_weights(target, tmp_path / "full.pt" if as_file else state) == 4
    tokens = torch.randint(0, 10, (4, 5))
    assert torch.equal(target(tokens), source(tokens))
