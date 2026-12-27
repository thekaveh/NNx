"""FIX-014: PEFT injection preflight for shared-module aliases.

``named_modules()`` deduplicates repeated module objects, so a ``Linear``
registered under two names used to be wrapped at one path only (the
aliases stopped being one layer), and selecting the non-first alias was a
silent no-op. The ``apply_*_to`` helpers now see every registration and
reject a selected ``Linear`` registered in more than one slot *before*
building any wrapper (construction freezes the base). A ``Linear`` inside
a shared *container* has a single slot, so it is wrapped once and every
path observes the same wrapper.
"""

from __future__ import annotations

from collections import OrderedDict

import pytest
import torch
from torch import nn

import nnx
import nnx.peft
from nnx import LoRALinear, NNParamGroupSpec
from nnx.finetune import build_param_groups

_HELPERS = {
    "lora": lambda m, *p: nnx.peft.apply_lora_to(m, *p, r=2, alpha=4.0),
    "dora": lambda m, *p: nnx.peft.apply_dora_to(m, *p, r=2, alpha=4.0),
    "ia3": lambda m, *p: nnx.peft.apply_ia3_to(m, *p),
}


def _aliased_model() -> nn.Module:
    """``first`` (independent) precedes ``a`` / ``b`` (one shared Linear);
    ``c`` is another independent Linear."""
    torch.manual_seed(0)
    shared = nn.Linear(4, 4)
    return nn.ModuleDict(
        OrderedDict([("first", nn.Linear(4, 4)), ("a", shared), ("b", shared), ("c", nn.Linear(4, 4))])
    )


def _snapshot(model: nn.Module):
    return (
        {name: id(m) for name, m in model.named_modules(remove_duplicate=False)},
        {k: v.detach().clone() for k, v in model.state_dict().items()},
        {name: p.requires_grad for name, p in model.named_parameters(remove_duplicate=False)},
    )


def _assert_unchanged(model: nn.Module, before) -> None:
    ids, state, flags = before
    assert {name: id(m) for name, m in model.named_modules(remove_duplicate=False)} == ids
    after = model.state_dict()
    assert after.keys() == state.keys()
    assert all(torch.equal(after[k], state[k]) for k in state)
    assert {name: p.requires_grad for name, p in model.named_parameters(remove_duplicate=False)} == flags


@pytest.mark.parametrize("kind", sorted(_HELPERS))
@pytest.mark.parametrize("pattern", ["*", "b", "a"])
def test_peft_rejects_selected_shared_alias_before_mutation(kind, pattern):
    model = _aliased_model()
    before = _snapshot(model)
    with pytest.raises(ValueError, match=r"registered under more than one name \(a, b\)"):
        _HELPERS[kind](model, pattern)
    _assert_unchanged(model, before)
    assert model["a"] is model["b"] and isinstance(model["a"], nn.Linear)


@pytest.mark.parametrize("kind", sorted(_HELPERS))
def test_peft_alias_preflight_is_transactional(kind):
    """The whole matched set is validated before the first wrapper is built:
    a valid target ordered *before* the aliased one stays untouched."""
    model = _aliased_model()
    before = _snapshot(model)
    with pytest.raises(ValueError, match="Nothing was modified"):
        _HELPERS[kind](model, "first", "b")
    _assert_unchanged(model, before)
    assert type(model["first"]) is nn.Linear
    assert all(p.requires_grad for p in model["first"].parameters())


@pytest.mark.parametrize("kind", sorted(_HELPERS))
def test_unselected_alias_does_not_block_unaliased_target(kind):
    model = _aliased_model()
    assert _HELPERS[kind](model, "c", "first") == 2
    assert type(model["c"]) is not nn.Linear and type(model["first"]) is not nn.Linear
    assert model["a"] is model["b"] and type(model["a"]) is nn.Linear
    assert all(p.requires_grad for p in model["a"].parameters())
    assert _HELPERS[kind](model, "c", "first") == 0  # idempotent: no double wrap of .base


@pytest.mark.parametrize("kind", sorted(_HELPERS))
@pytest.mark.parametrize("pattern", ["*", "enc.*", "dec.*"])
def test_shared_container_is_wrapped_once_for_every_path(kind, pattern):
    """A Linear inside a *shared container* has one registration slot: it is
    wrapped once (count 1), selecting it through the non-first path works,
    and both paths observe the same wrapper."""
    block = nn.Sequential(nn.Linear(4, 4))
    model = nn.ModuleDict({"enc": block, "dec": block})
    assert _HELPERS[kind](model, pattern) == 1
    assert model["enc"][0] is model["dec"][0]
    assert type(model["enc"][0]) is not nn.Linear


def test_alias_of_an_existing_wrapper_base_is_rejected():
    """A Linear already wrapped in one slot and still registered raw in
    another would get a second, independent adapter."""
    shared = nn.Linear(4, 4)
    model = nn.ModuleDict({"a": LoRALinear(shared, r=2), "b": shared})
    with pytest.raises(ValueError, match=r"\(a\.base, b\)"):
        nnx.peft.apply_lora_to(model, "b", r=2)
    assert model["b"] is shared


def test_cyclic_registration_does_not_recurse_forever():
    root = nn.Module()
    root.child = nn.Module()
    root.child.back = root  # cycle
    root.lin = nn.Linear(4, 4)
    assert nnx.peft.apply_lora_to(root, "*", r=2) == 1
    assert isinstance(root.lin, LoRALinear)


def test_alias_rejection_keeps_param_groups_and_allows_retry():
    model = _aliased_model()
    specs = [NNParamGroupSpec(name_pattern="c.*", lr_multiplier=0.1)]

    def membership():
        groups = build_param_groups(model, specs, default_lr=1e-3, default_weight_decay=0.0)
        return [sorted(id(p) for p in g["params"]) for g in groups]

    before = membership()
    with pytest.raises(ValueError):
        nnx.peft.apply_lora_to(model, "*", r=2)
    assert membership() == before
    assert nnx.peft.apply_lora_to(model, "c", r=2) == 1
    trainable = {id(p) for p in model.parameters() if p.requires_grad}
    assert {id(model["c"].lora_A), id(model["c"].lora_B)} <= trainable


@pytest.mark.parametrize("name", ["apply_lora_to", "apply_dora_to", "apply_ia3_to"])
def test_facades_raise_the_same_alias_error(name):
    assert getattr(nnx, name) is getattr(nnx.peft, name)
    messages = []
    for facade in (nnx, nnx.peft):
        model = _aliased_model()
        with pytest.raises(ValueError) as info:
            getattr(facade, name)(model, "*")
        messages.append(str(info.value))
    assert messages[0] == messages[1]
    assert name in messages[0] and "Tied" in messages[0]


def test_alias_error_lists_a_bounded_number_of_paths():
    """A heavily shared alias is named without an unbounded message."""
    shared = nn.Linear(4, 4)
    blocks = nn.ModuleList([nn.ModuleDict({"x": shared, "y": shared}) for _ in range(12)])
    with pytest.raises(ValueError, match=r"… and \d+ more\)") as info:
        nnx.peft.apply_lora_to(nn.ModuleDict({"blocks": blocks}), "*", r=2)
    assert len(str(info.value)) < 1000


def test_tied_output_head_is_not_an_alias_but_shares_its_tensor():
    """Documented boundary: the tied embedding / output head are distinct
    modules (no alias error), but wrapping the head freezes the tensor
    they share."""
    from nnx import NNTransformerParams, TransformerNN

    net = TransformerNN(
        NNTransformerParams(
            input_dim=32,
            output_dim=32,
            dropout_prob=0.0,
            vocab_size=32,
            n_layers=1,
            n_heads=2,
            d_model=16,
            ffn_mult=2,
            max_seq_len=16,
            tie_embeddings=True,
        )
    )
    assert net.lm_head.weight is net.tok_embed.weight
    assert nnx.peft.apply_lora_to(net, "*", r=2) > 0
    assert isinstance(net.lm_head, LoRALinear)
    assert net.tok_embed.weight.requires_grad is False


@pytest.mark.parametrize("kind", ["lora", "dora"])
def test_bad_options_are_refused_before_the_alias_preflight(kind):
    """#555: options are checked before matching, so an invalid ``r`` is
    reported (not the alias) and nothing is modified."""
    apply = {"lora": nnx.peft.apply_lora_to, "dora": nnx.peft.apply_dora_to}[kind]
    model = _aliased_model()
    before = _snapshot(model)
    with pytest.raises(ValueError, match="rank r must be positive, got 0"):
        apply(model, "*", r=0)
    _assert_unchanged(model, before)


@pytest.mark.parametrize("kind", sorted(_HELPERS))
def test_a_wrap_failing_after_the_first_wrapper_restores_the_rng_for_every_helper(kind, monkeypatch):
    """#555: ``wrap_selected_linears`` restores the global random streams
    on any build failure, for each ``apply_*_to`` helper (IA3 draws
    nothing of its own; the failing wrap below does)."""
    import importlib

    module = importlib.import_module(f"nnx.peft.{kind}")
    real = module.wrap_selected_linears

    def failing(root, name_patterns, *, wrap, **kwargs):
        built = []

        def wrap_then_fail(base):
            if built:
                torch.rand(1)
                raise RuntimeError("interrupted mid-build")
            built.append(wrap(base))
            return built[-1]

        return real(root, name_patterns, wrap=wrap_then_fail, **kwargs)

    monkeypatch.setattr(module, "wrap_selected_linears", failing)
    model = _aliased_model()
    before, rng = _snapshot(model), torch.get_rng_state()
    with pytest.raises(RuntimeError, match="mid-build"):
        _HELPERS[kind](model, "first", "c")
    assert torch.equal(torch.get_rng_state(), rng)
    _assert_unchanged(model, before)


_LAZY_HELPERS = {
    "lora": _HELPERS["lora"],
    "dora": _HELPERS["dora"],
    "pissa": lambda m, *p: nnx.peft.apply_lora_to(m, *p, r=2, alpha=4.0, init="pissa"),
}


@pytest.mark.parametrize("kind", sorted(_LAZY_HELPERS))
def test_an_uninitialized_lazy_linear_is_refused_before_anything_is_wrapped(kind):
    """LoRA used to wrap it with a zero-width lora_A, and the first forward failed."""
    net = nn.Sequential(nn.Linear(4, 4), nn.LazyLinear(4), nn.LazyLinear(4))
    with pytest.raises(ValueError, match=r"\(1, 2\) .*uninitialized.*run one forward pass.*Nothing was modified"):
        _LAZY_HELPERS[kind](net, "*")
    assert type(net[0]) is nn.Linear and net[0].weight.requires_grad
    assert _LAZY_HELPERS[kind](net, "0") == 1
    x = torch.randn(2, 4)
    net(x)
    assert _LAZY_HELPERS[kind](net, "*") == 2
    assert net(x).shape == (2, 4)


@pytest.mark.parametrize("wrapper", [nnx.LoRALinear, nnx.DoRALinear])
def test_a_wrapper_refuses_an_uninitialized_lazy_base(wrapper):
    base = nn.LazyLinear(4)
    with pytest.raises(ValueError, match="uninitialized.*run one forward pass"):
        wrapper(base, r=2)
    assert base.weight.requires_grad


def test_ia3_still_wraps_an_uninitialized_lazy_linear():
    net = nn.Sequential(nn.LazyLinear(4))
    assert nnx.peft.apply_ia3_to(net, "*") == 1
    assert net(torch.randn(2, 3)).shape == (2, 4)
