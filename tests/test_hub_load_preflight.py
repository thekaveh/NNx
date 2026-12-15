"""A Hub artifact whose config declares tensors its weights do not hold is refused before any network is allocated."""

from __future__ import annotations

import json

import pytest
import torch

from nnx import NNModel
from nnx.nn.enum import nets as nets_module
from tests.test_hub_mixin import _resign, _tiny_model  # skips this module when the hub extra is absent


def _declare_huge_feed_forward(directory) -> None:
    config_path = directory / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["net_params"]["input_dim"] = 100_000
    config["net_params"]["hidden_dims"] = "[100000]"  # the state stores the list's repr
    config_path.write_text(json.dumps(config, sort_keys=True, indent=2), encoding="utf-8")
    _resign(directory)


def test_a_config_declaring_huge_dimensions_is_refused_before_the_network_is_allocated(tmp_path, monkeypatch):
    _tiny_model().save_pretrained(str(tmp_path))
    _declare_huge_feed_forward(tmp_path)

    # The real constructor is a guard: a build on any real device fails here, before a 100k x 100k
    # tensor is ever allocated, so a regression fails fast instead of exhausting memory.
    constructed_on: list[str] = []
    real_feed_forward = nets_module.FeedFwdNN

    def guarded_feed_forward(params):
        device = torch.get_default_device().type
        constructed_on.append(device)
        if device != "meta":
            raise AssertionError("the network was constructed on a real device before the weights were checked")
        return real_feed_forward(params=params)

    monkeypatch.setattr(nets_module, "FeedFwdNN", guarded_feed_forward)
    with pytest.raises(RuntimeError, match="refused before the network was built") as caught:
        NNModel.from_pretrained(str(tmp_path))
    assert "layers.0.weight" in str(caught.value)
    assert constructed_on == ["meta"]


def test_a_mismatch_is_refused_before_the_network_is_built_on_a_real_device(tmp_path, monkeypatch):
    """A mismatch the config declares on a small net is named before the weights load."""
    _tiny_model().save_pretrained(str(tmp_path))
    config_path = tmp_path / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["net_params"]["hidden_dims"] = "[9]"
    config_path.write_text(json.dumps(config, sort_keys=True, indent=2), encoding="utf-8")
    _resign(tmp_path)

    constructed_on: list[str] = []
    real_feed_forward = nets_module.FeedFwdNN

    def recording_feed_forward(params):
        constructed_on.append(torch.get_default_device().type)
        return real_feed_forward(params=params)

    monkeypatch.setattr(nets_module, "FeedFwdNN", recording_feed_forward)
    with pytest.raises(RuntimeError, match="size mismatch for layers.0.weight"):
        NNModel.from_pretrained(str(tmp_path))
    assert constructed_on == ["meta"]


def test_a_normal_save_and_load_round_trip_still_loads(tmp_path):
    model = _tiny_model()
    model.save_pretrained(str(tmp_path))
    restored = NNModel.from_pretrained(str(tmp_path))
    for key, value in model.net.state_dict().items():
        assert torch.equal(restored.net.state_dict()[key], value), key


def test_a_registered_factory_runs_once_per_load(tmp_path):
    """The preflight built a ModelSpec on the meta device and then the load built it again: every load ran the
    user's factory twice, side effects included."""
    from nnx import Losses, ModelSpec, NNModelParams, register_model_factory, unregister_model_factory
    from tests.test_hub_mixin import _HubEncoder

    built_on: list[str] = []

    def factory(config):
        built_on.append(torch.get_default_device().type)
        return _HubEncoder(**config)

    register_model_factory("tests.hub_counted", 1, factory)
    try:
        model = NNModel(
            params=NNModelParams(net=ModelSpec("tests.hub_counted", 1, {"width": 6}), loss=Losses.CROSS_ENTROPY)
        )
        model.save_pretrained(str(tmp_path))
        built_on.clear()
        loaded = NNModel.from_pretrained(str(tmp_path))
        assert len(built_on) == 1 and built_on[0] != "meta"
        assert isinstance(loaded.net, _HubEncoder)
    finally:
        unregister_model_factory("tests.hub_counted", 1)


def test_a_registered_factory_whose_topology_changed_is_refused_before_any_weight_loads(tmp_path, monkeypatch):
    """#216: a changed topology raises before weights load. Without the meta build, the post-build check refuses it."""
    from nnx import Losses, ModelSpec, NNModelParams, register_model_factory, unregister_model_factory
    from tests.test_hub_mixin import _HubEncoder

    register_model_factory("tests.hub_reshaped", 1, lambda config: _HubEncoder(**config))
    try:
        model = NNModel(
            params=NNModelParams(net=ModelSpec("tests.hub_reshaped", 1, {"width": 6}), loss=Losses.CROSS_ENTROPY)
        )
        model.save_pretrained(str(tmp_path))
        register_model_factory("tests.hub_reshaped", 1, lambda config: _HubEncoder(width=12), replace=True)
        loads: list[str] = []
        original = torch.nn.Module.load_state_dict

        def recording_load(self, *args, **kwargs):
            loads.append(type(self).__name__)
            return original(self, *args, **kwargs)

        monkeypatch.setattr(torch.nn.Module, "load_state_dict", recording_load)
        with pytest.raises(ValueError, match="topology does not match the saved weights") as caught:
            NNModel.from_pretrained(str(tmp_path))
        # the post-build check refuses it, not the preflight
        assert "refused before the network was built" not in str(caught.value)
        assert loads == []
    finally:
        unregister_model_factory("tests.hub_reshaped", 1)


def test_the_preflight_prefixes_the_strict_load_refusal_and_chains_the_original(tmp_path):
    _tiny_model().save_pretrained(str(tmp_path))
    config_path = tmp_path / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["net_params"]["hidden_dims"] = "[9]"
    config_path.write_text(json.dumps(config, sort_keys=True, indent=2), encoding="utf-8")
    _resign(tmp_path)
    with pytest.raises(RuntimeError) as caught:
        NNModel.from_pretrained(str(tmp_path))
    assert str(caught.value).startswith("refused before the network was built: ")
    assert type(caught.value.__cause__) is RuntimeError
    assert not str(caught.value.__cause__).startswith("refused before")


def test_the_no_recipe_refusal_is_not_prefixed(tmp_path):
    from nnx.transforms import TransformRecipe, lora

    model = _tiny_model()
    linear = next(name for name, module in model.net.named_modules() if type(module) is torch.nn.Linear)
    TransformRecipe([lora(linear, r=2, alpha=4.0)]).materialize(model)
    model.save_pretrained(str(tmp_path))
    config_path = tmp_path / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config_path.write_text(json.dumps({key: value for key, value in config.items() if key != "transforms"}))
    _resign(tmp_path)
    with pytest.raises(ValueError, match="record no transformation recipe") as caught:
        NNModel.from_pretrained(str(tmp_path))
    assert str(caught.value).startswith("the weights come from a transformed topology")
