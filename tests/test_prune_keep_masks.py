"""FIX-163: magnitude_prune(keep_mask=True), keep_masks and bake_masks."""

from __future__ import annotations

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from nnx import (
    Activations,
    Checkpoints,
    Devices,
    Losses,
    Nets,
    NNCheckpoint,
    NNModel,
    NNModelParams,
    NNOptimParams,
    NNParams,
    NNTrainParams,
)
from nnx import prune as nnx_prune
from nnx.prune import MaskedLinear, bake_masks, keep_masks
from nnx.transforms import RecipeError, TransformRecipe, lora, prune_mask


def _model() -> NNModel:
    torch.manual_seed(0)
    return NNModel(
        net_params=NNParams(
            input_dim=8, output_dim=3, hidden_dims=[16, 16], dropout_prob=0.0, activation=Activations.RELU
        ),
        params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )


def _loader() -> DataLoader:
    g = torch.Generator().manual_seed(0)
    return DataLoader(
        TensorDataset(torch.randn(64, 8, generator=g), torch.randint(0, 3, (64,), generator=g)), batch_size=16
    )


def _fit(model: NNModel, salt: str = "fit"):
    return model.train(
        NNTrainParams(
            n_epochs=2,
            train_loader=_loader(),
            optim=NNOptimParams.builder().adamw(max_lr=1e-2).build(),
            overwrite_existing=True,
        ),
        salt=salt,
    )


def _zero_fraction(model: NNModel, path: str) -> float:
    return float((model.net.get_submodule(path).weight == 0).float().mean())


def test_keep_mask_keeps_the_zeros_through_training(tmp_path, monkeypatch):
    """FIX-163: today the baked zeros regrow (0.5 -> 0.0 after one epoch)."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    model = _model()
    assert nnx_prune.magnitude_prune(model, 0.5, "layers.*", keep_mask=True) == 3
    assert [t.name for t in model._topology_transforms] == ["prune_mask"]
    _fit(model)
    for path in ("layers.0", "layers.1", "layers.2"):
        assert isinstance(model.net.get_submodule(path), MaskedLinear)
        assert _zero_fraction(model, path) == 0.5


def test_without_keep_mask_the_zeros_regrow(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    model = _model()
    nnx_prune.magnitude_prune(model.net, 0.5, "layers.*")
    _fit(model, salt="regrow")
    assert _zero_fraction(model, "layers.0") < 0.1


def test_checkpoint_and_hub_reload_keep_the_mask(tmp_path, monkeypatch):
    pytest.importorskip("huggingface_hub")
    pytest.importorskip("safetensors")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    model = _model()
    nnx_prune.magnitude_prune(model, 0.5, "layers.*", keep_mask=True)
    run = _fit(model, salt="reload")
    probe = torch.randn(5, 8, generator=torch.Generator().manual_seed(3))
    model.net.eval()
    with torch.no_grad():
        expected = model.net(probe)
    rebuilt = NNModel.from_checkpoint(NNCheckpoint.load(run=run.id, type=Checkpoints.LAST))
    model.save_pretrained(str(tmp_path / "hub"))
    hub = NNModel.from_pretrained(str(tmp_path / "hub"))
    for other in (rebuilt, hub):
        other.net.eval()
        assert isinstance(other.net.get_submodule("layers.1"), MaskedLinear)
        assert torch.equal(other.net.get_submodule("layers.1").mask, model.net.get_submodule("layers.1").mask)
        with torch.no_grad():
            assert torch.equal(other.net(probe), expected)
        assert [t.name for t in other._topology_transforms] == ["prune_mask"]


def test_keep_masks_narrows_a_recorded_mask_in_place():
    model = _model()
    nnx_prune.magnitude_prune(model, 0.5, "layers.0", keep_mask=True)
    first = model.net.get_submodule("layers.0").mask.clone()
    assert nnx_prune.magnitude_prune(model, 0.75, "layers.0", keep_mask=True) == 1
    second = model.net.get_submodule("layers.0").mask
    assert int(second.sum()) == round(0.25 * second.numel())
    assert not (second & ~first).any()
    assert len(model._topology_transforms) == 1


def test_bake_masks_returns_plain_linears_and_drops_the_operation():
    model = _model()
    nnx_prune.magnitude_prune(model, 0.5, "layers.*", keep_mask=True)
    probe = torch.randn(4, 8)
    with torch.no_grad():
        expected = model.net(probe)
    assert bake_masks(model) == 3
    assert type(model.net.get_submodule("layers.0")) is torch.nn.Linear
    assert model._topology_transforms == ()
    with torch.no_grad():
        assert torch.equal(model.net(probe), expected)
    assert model._topology_drift() is None


def test_keep_mask_refusals_change_nothing():
    model = _model()
    before = {k: v.clone() for k, v in model.net.state_dict().items()}
    with pytest.raises(TypeError, match="pass the model, not its net"):
        nnx_prune.magnitude_prune(model.net, 0.5, keep_mask=True)
    with pytest.raises(ValueError, match="cannot be combined with bake=False"):
        nnx_prune.magnitude_prune(model, 0.5, keep_mask=True, bake=False)
    model.net.get_submodule("layers.0").register_forward_hook(lambda m, i, o: o)
    with pytest.raises(RecipeError, match="forward hook"):
        nnx_prune.magnitude_prune(model, 0.5, "layers.*", keep_mask=True)
    assert all(torch.equal(v, before[k]) for k, v in model.net.state_dict().items())
    assert model._topology_transforms == ()


def test_a_lora_targets_base_is_refused():
    model = _model()
    TransformRecipe([lora("layers.0", r=2)]).materialize(model)
    with pytest.raises(RecipeError, match="inside the subtree"):
        keep_masks(model, "layers.0.base")


def test_prune_mask_validation_names_problems():
    model = _model()
    with pytest.raises(RecipeError, match="config must have exactly"):
        from nnx.transforms import TransformOp

        TransformRecipe([TransformOp(id="prune_mask", targets=("layers.0",), config={"x": 1})])
    with pytest.raises(RecipeError, match="no such module"):
        TransformRecipe([prune_mask("layers.9")]).validate(model)


def test_masked_linear_grad_is_zero_where_masked():
    lin = torch.nn.Linear(4, 3)
    with torch.no_grad():
        lin.weight[0, :2] = 0
    masked = MaskedLinear.from_linear(lin)
    assert masked.weight is lin.weight
    masked(torch.randn(2, 4)).sum().backward()
    assert (lin.weight.grad[0, :2] == 0).all()


def test_train_refusal_names_keep_masks():
    model = _model()
    nnx_prune.magnitude_prune(model.net, 0.5, bake=False)
    with pytest.raises(ValueError, match="nnx.prune.keep_masks"):
        model._assert_reconstructible_topology()


def test_an_optimizer_built_before_keep_masks_still_fits():
    from nnx.transforms import check_optimizer

    model = _model()
    optimizer = torch.optim.SGD(model.net.parameters(), lr=0.1)
    nnx_prune.magnitude_prune(model, 0.5, "layers.*", keep_mask=True)
    check_optimizer(model, optimizer)
    assert {id(p) for p in model.net.parameters()} == {id(p) for g in optimizer.param_groups for p in g["params"]}


def test_a_second_prune_ranks_the_masked_weight():
    model = _model()
    nnx_prune.magnitude_prune(model, 0.5, "layers.0", keep_mask=True)
    layer = model.net.get_submodule("layers.0")
    with torch.no_grad():
        layer.weight[~layer.mask] = 100.0  # moved by an optimizer built before the mask
    nnx_prune.magnitude_prune(model, 0.75, "layers.0", keep_mask=True)
    assert int(layer.mask.sum()) == round(0.25 * layer.mask.numel())
    assert int((layer.weight != 0).sum()) == int(layer.mask.sum())
