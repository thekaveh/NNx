"""FEAT-196: recipe operations registered with nnx.transforms.register_transform_op."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from nnx import Activations, Devices, Losses, Nets, NNModel, NNModelParams, NNParams
from nnx.nn.enum.checkpoints import Checkpoints
from nnx.nn.enum.optims import Optims
from nnx.nn.params.nn_checkpoint import NNCheckpoint
from nnx.nn.params.nn_optim_params import NNOptimParams
from nnx.nn.params.nn_train_params import NNTrainParams
from nnx.transforms import (
    RecipeError,
    TransformOp,
    TransformRecipe,
    low_rank,
    register_transform_op,
    registered_transform_ops,
    unregister_transform_op,
)


@pytest.fixture(autouse=True)
def _quiet(monkeypatch, tmp_path):
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    monkeypatch.chdir(tmp_path)


def random_hadamard(n: int, seed: int = 0) -> torch.Tensor:  # the roadmap study's code/post_b/11_rotation.py
    H = torch.ones(1, 1)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    g = torch.Generator().manual_seed(seed)
    signs = torch.randint(0, 2, (n,), generator=g).float() * 2 - 1
    return H * signs / n**0.5


class HadamardInput(nn.Module):
    """QuaRot's online Hadamard as a module: ``linear(x @ hadamard)``, where
    the wrapped weight is ``W @ hadamard``, so the output is unchanged."""

    def __init__(self, linear: nn.Linear, hadamard: torch.Tensor) -> None:
        super().__init__()
        self.linear = linear
        self.register_buffer("hadamard", hadamard)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x @ self.hadamard)


def online_hadamard(linear: nn.Linear, config: Mapping[str, Any], *, allocate_only: bool) -> nn.Module:
    n, device = linear.in_features, linear.weight.device
    if n & (n - 1):
        raise ValueError(f"in_features {n} is not a power of two")
    inner = nn.Linear(n, linear.out_features, bias=linear.bias is not None, device=device)
    if allocate_only:  # the saved tensors replace these values
        return HadamardInput(inner, torch.empty(n, n, device=device))
    hadamard = random_hadamard(n, config["seed"]).to(device=device, dtype=linear.weight.dtype)
    with torch.no_grad():
        inner.weight.copy_(linear.weight @ hadamard)
        if linear.bias is not None:
            inner.bias.copy_(linear.bias)
    return HadamardInput(inner, hadamard)


def seed_problems(config: Mapping[str, Any]) -> list[str]:
    if set(config) != {"seed"} or isinstance(config["seed"], bool) or not isinstance(config["seed"], int):
        return [f"config must be {{'seed': <int>}}, got {dict(config)}"]
    return []


@pytest.fixture
def registered():
    register_transform_op("online_hadamard", 1, online_hadamard, check_config=seed_problems)
    yield
    unregister_transform_op("online_hadamard", 1)
    unregister_transform_op("online_hadamard", 2)


def hadamard_op(*targets: str, seed: int = 0, version: int = 1) -> TransformOp:
    return TransformOp(id="online_hadamard", targets=targets, config={"seed": seed}, version=version)


def _model(hidden_dims: tuple[int, ...] = (16,)) -> NNModel:
    torch.manual_seed(0)
    return NNModel(
        net_params=NNParams(
            input_dim=32, output_dim=3, hidden_dims=list(hidden_dims), dropout_prob=0.0, activation=Activations.RELU
        ),
        params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )


def _train(model: NNModel):
    generator = torch.Generator().manual_seed(0)
    data = TensorDataset(torch.randn(24, 32, generator=generator), torch.randint(0, 3, (24,), generator=generator))
    optim = NNOptimParams(name=Optims.ADAM, max_lr=1e-2, momentum=(0.9, 0.999), weight_decay=0.0)
    params = NNTrainParams(n_epochs=2, seed=0, train_loader=DataLoader(data, batch_size=8), optim=optim)
    return model.train(params)


def test_a_registered_operation_materializes_trains_and_reloads_bit_exactly(registered, tmp_path):
    pytest.importorskip("huggingface_hub")  # the floor-deps lane installs no hub extra
    model = _model()
    x = torch.randn(5, 32)
    model.net.eval()
    before = model.net(x)
    model = TransformRecipe([hadamard_op("layers.0", seed=3)]).materialize(model)
    assert type(model.net.layers[0]) is HadamardInput
    assert torch.allclose(model.net(x), before, atol=1e-5)  # the Hadamard is orthogonal: same function
    run = _train(model)
    model.net.eval()
    expected = model.net(x)
    rebuilt = NNModel.from_checkpoint(NNCheckpoint.load(run=run.id, type=Checkpoints.LAST))
    model.save_pretrained(str(tmp_path / "hub"))
    reloaded = NNModel.from_pretrained(str(tmp_path / "hub"))
    for other in (rebuilt, reloaded):
        assert type(other.net.layers[0]) is HadamardInput
        assert other._topology_transforms == model._topology_transforms
        other.net.eval()
        assert torch.equal(other.net(x), expected)


def test_a_run_bundle_carries_a_registered_operation(registered):
    from nnx.bundles import export_bundle, reconstruct_bundle

    model = TransformRecipe([hadamard_op("layers.0")]).materialize(_model())
    run = _train(model)
    export_bundle(run.id, "bundle")
    x = torch.randn(3, 32)
    model.net.eval()
    rebuilt = reconstruct_bundle("bundle").model
    rebuilt.net.eval()
    assert type(rebuilt.net.layers[0]) is HadamardInput and torch.equal(rebuilt.net(x), model.net(x))
    unregister_transform_op("online_hadamard", 1)
    with pytest.raises(ValueError, match="register_transform_op"):
        reconstruct_bundle("bundle")


def test_a_replay_draws_nothing_from_the_global_random_streams(registered, tmp_path):
    pytest.importorskip("huggingface_hub")  # the floor-deps lane installs no hub extra
    _model().save_pretrained(str(tmp_path / "plain"))
    TransformRecipe([hadamard_op("layers.0")]).materialize(_model()).save_pretrained(str(tmp_path / "hadamard"))
    torch.manual_seed(7)
    NNModel.from_pretrained(str(tmp_path / "plain"))  # building the base draws; the replay must not draw more
    expected = torch.rand(4)
    torch.manual_seed(7)
    NNModel.from_pretrained(str(tmp_path / "hadamard"))
    assert torch.equal(torch.rand(4), expected)


def test_a_process_that_has_not_registered_the_operation_refuses_it(registered, tmp_path):
    pytest.importorskip("huggingface_hub")  # the floor-deps lane installs no hub extra
    model = TransformRecipe([hadamard_op("layers.0")]).materialize(_model())
    run = _train(model)
    model.save_pretrained(str(tmp_path / "hub"))
    unregister_transform_op("online_hadamard", 1)
    with pytest.raises(RecipeError, match=r"unknown operation; .*register_transform_op"):
        TransformRecipe([hadamard_op("layers.0")])
    with pytest.raises(ValueError, match=r"unsupported checkpoint transform 'online_hadamard'.*register_transform_op"):
        NNModel.from_pretrained(str(tmp_path / "hub"))
    with pytest.raises(ValueError, match=r"unsupported checkpoint transform 'online_hadamard'.*register_transform_op"):
        NNModel.from_checkpoint(NNCheckpoint.load(run=run.id, type=Checkpoints.LAST))
    with pytest.raises(ValueError, match=r"'online_hadamard' version 1\) is not an operation NNx can replay"):
        model.save_pretrained(str(tmp_path / "again"))


def test_a_version_this_process_has_not_registered_is_refused(registered, tmp_path):
    pytest.importorskip("huggingface_hub")  # the floor-deps lane installs no hub extra
    register_transform_op("online_hadamard", 2, online_hadamard, check_config=seed_problems)
    model = TransformRecipe([hadamard_op("layers.0", version=2)]).materialize(_model())
    model.save_pretrained(str(tmp_path / "hub"))
    unregister_transform_op("online_hadamard", 2)
    with pytest.raises(ValueError, match=r"online_hadamard@v2 is not registered in this process"):
        _train(model)
    with pytest.raises(RecipeError, match=r"unknown version 2; this NNx replays versions \[1\]"):
        TransformRecipe([hadamard_op("layers.0", version=2)])
    with pytest.raises(ValueError, match=r"'online_hadamard' version 2\) cannot be replayed: .*unknown version 2"):
        NNModel.from_pretrained(str(tmp_path / "hub"))


def test_registration_refuses_what_it_cannot_record():
    with pytest.raises(ValueError, match="'lora' is a built-in operation"):
        register_transform_op("lora", 2, online_hadamard)
    with pytest.raises(ValueError, match="'torchao_qat' is a built-in operation"):
        register_transform_op("torchao_qat", 2, online_hadamard)
    with pytest.raises(ValueError, match="requires id to be a non-empty string"):
        register_transform_op("online hadamard", 1, online_hadamard)
    with pytest.raises(ValueError, match="version"):
        register_transform_op("online_hadamard", 0, online_hadamard)
    with pytest.raises(TypeError, match="requires a callable apply_fn, got str"):
        register_transform_op("online_hadamard", 1, "online_hadamard")  # type: ignore[arg-type]
    assert registered_transform_ops() == ()


def test_registering_twice_needs_replace(registered):
    with pytest.raises(ValueError, match=r"online_hadamard@v1 is already registered; pass replace=True"):
        register_transform_op("online_hadamard", 1, online_hadamard)
    register_transform_op("online_hadamard", 1, online_hadamard, replace=True)
    assert registered_transform_ops() == (("online_hadamard", 1),)
    assert unregister_transform_op("online_hadamard", 1) is True
    assert unregister_transform_op("online_hadamard", 1) is False


def test_numpy_numbers_in_a_config_record_as_plain_numbers(registered):
    op = TransformOp(
        id="online_hadamard", targets=("layers.0",), config={"seed": np.int64(3), "scale": [np.float32(0.5)]}
    )
    assert op == TransformOp(id="online_hadamard", targets=("layers.0",), config={"seed": 3, "scale": [0.5]})
    assert type(op.state()["seed"]) is int and type(op.state()["scale"][0]) is float


@pytest.mark.parametrize(
    ("config", "message"),
    [
        ({"seed": torch.tensor(1)}, r"config\['seed'\] is a Tensor, which a checkpoint cannot record"),
        ({"seed": 1, "targets": ["layers.1"]}, "config must not have a 'targets' key"),
        ({"seed": float("nan")}, r"config\['seed'\] is not a finite number"),
        ({"seed": "one"}, r"config must be \{'seed': <int>\}"),
    ],
)
def test_a_config_a_checkpoint_cannot_record_is_refused(registered, config, message):
    with pytest.raises(RecipeError, match=message):
        TransformRecipe([TransformOp(id="online_hadamard", targets=("layers.0",), config=config)])


def test_validate_reports_what_the_operation_refuses_before_anything_changes(registered):
    model = _model(hidden_dims=(15, 8))  # layers.0 32 -> 15, layers.1 15 -> 8, layers.2 8 -> 3
    layers = list(model.net.layers)
    model.net.layers[2].register_forward_pre_hook(lambda module, args: None)
    recipe = TransformRecipe([low_rank("layers.0", rank=4), hadamard_op("layers.1", "layers.2")])
    with pytest.raises(RecipeError) as refused:
        recipe.materialize(model)
    reasons = str(refused.value)
    assert "target 'layers.1': online_hadamard@v1 refuses it: in_features 15 is not a power of two" in reasons
    assert "target 'layers.2'" in reasons and "the module the registered operation builds" in reasons
    assert "layers.0" not in reasons
    assert list(model.net.layers) == layers


def test_an_operation_that_does_not_build_a_module_is_refused(registered):
    register_transform_op("broken", 1, lambda linear, config, *, allocate_only: linear.weight)
    try:
        with pytest.raises(RecipeError, match=r"broken@v1 refuses it: .*returned a Parameter, not an nn.Module"):
            TransformRecipe([TransformOp(id="broken", targets=("layers.0",), config={})]).validate(_model())
    finally:
        unregister_transform_op("broken", 1)


class _Aliased(nn.Module):
    """One inner layer registered under two names, as a module that ties two paths does."""

    def __init__(self, inner: nn.Linear) -> None:
        super().__init__()
        self.linear = inner
        self.alias = inner

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


def aliased_copy(linear: nn.Linear, config: Mapping[str, Any], *, allocate_only: bool) -> nn.Module:
    inner = nn.Linear(
        linear.in_features, linear.out_features, bias=linear.bias is not None, device=linear.weight.device
    )
    if not allocate_only:
        with torch.no_grad():
            inner.weight.copy_(linear.weight)
            if linear.bias is not None:
                inner.bias.copy_(linear.bias)
    return _Aliased(inner)


def test_a_registered_module_with_an_aliased_submodule_saves_and_reloads(tmp_path):
    """The expected module classes of a registered operation count every name of a
    submodule, as the live check does; counting one name refused the save as an
    unrecorded layer swap."""
    pytest.importorskip("huggingface_hub")  # the floor-deps lane installs no hub extra
    register_transform_op("aliased_copy", 1, aliased_copy)
    try:
        model = TransformRecipe([TransformOp(id="aliased_copy", targets=("layers.0",), config={})]).materialize(
            _model()
        )
        assert model._module_type_drift() is None
        x = torch.randn(4, 32)
        model.net.eval()
        expected = model.net(x)
        model.save_pretrained(str(tmp_path / "hub"))
        reloaded = NNModel.from_pretrained(str(tmp_path / "hub"))
        reloaded.net.eval()
        assert type(reloaded.net.layers[0]) is _Aliased
        assert reloaded.net.layers[0].alias is reloaded.net.layers[0].linear
        assert torch.equal(reloaded.net(x), expected)
    finally:
        unregister_transform_op("aliased_copy", 1)
