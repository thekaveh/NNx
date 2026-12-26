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
    NNTransformerParams,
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


@pytest.mark.parametrize("keep_mask", [False, True])
def test_a_run_trained_after_a_baked_prune_resumes_from_its_checkpoint(keep_mask, tmp_path, monkeypatch):
    """The prune moved each weight behind its bias, so the resume refused the optimizer state."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    model = _model()
    nnx_prune.magnitude_prune(model, 0.25, keep_mask=keep_mask)
    nnx_prune.magnitude_prune(model, 0.5, keep_mask=keep_mask)  # with keep_mask, this narrows the masks
    run = _fit(model, salt="pruned")
    rebuilt = NNModel.from_checkpoint(NNCheckpoint.load(run=run.id, type=Checkpoints.LAST))
    resumed = rebuilt.train(
        NNTrainParams(
            n_epochs=1,
            train_loader=_loader(),
            optim=NNOptimParams.builder().adamw(max_lr=1e-2).build(),
            resume_from_run_id=run.id,
            resume_from_checkpoint="last",
        ),
        salt="resumed",
    )
    assert resumed.resume_status.mode == "stateful"


def _tied(tie: bool = True) -> NNModel:
    torch.manual_seed(0)
    return NNModel(
        net_params=NNTransformerParams(
            input_dim=20,
            output_dim=20,
            dropout_prob=0.0,
            n_heads=2,
            vocab_size=20,
            n_layers=1,
            d_model=8,
            max_seq_len=16,
            tie_embeddings=tie,
        ),
        params=NNModelParams(net=Nets.TRANSFORMER, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )


def _regrow(model: NNModel, tokens: torch.Tensor) -> None:
    optimizer = torch.optim.SGD(model.net.parameters(), lr=0.5)
    for _ in range(3):
        optimizer.zero_grad()
        torch.nn.functional.cross_entropy(model.net(tokens).flatten(0, 1), tokens.flatten()).backward()
        optimizer.step()


def test_bake_masks_refuses_a_tied_weight_that_regrew_through_the_embedding():
    """The masked head leaves the shared tensor's pruned entries to the embedding, which trains them."""
    model = _tied()
    tokens = torch.randint(0, 20, (2, 6), generator=torch.Generator().manual_seed(0))
    nnx_prune.magnitude_prune(model, 0.5, keep_mask=True)
    _regrow(model, tokens)
    before = {key: value.clone() for key, value in model.net.state_dict().items()}
    with pytest.raises(
        ValueError, match=r"bake_masks: lm_head shares its weight with tok_embed\.weight.*nothing was baked"
    ):
        bake_masks(model)
    assert all(torch.equal(before[key], value) for key, value in model.net.state_dict().items())
    assert [t.name for t in model._topology_transforms] == ["prune_mask"]
    # The remedy the message gives: accept the change of the embedding first.
    head = model.net.get_submodule("lm_head")
    with torch.no_grad():
        head.weight.mul_(head.mask)
        expected = model.net(tokens)
        bake_masks(model)
        assert torch.equal(model.net(tokens), expected)


@pytest.mark.parametrize("case", ["tied, not trained", "tied, embedding frozen", "untied"])
def test_bake_masks_bakes_a_net_whose_outputs_stay_the_same(case):
    model = _tied(tie=case != "untied")
    tokens = torch.randint(0, 20, (2, 6), generator=torch.Generator().manual_seed(0))
    nnx_prune.magnitude_prune(model, 0.5, keep_mask=True)
    if case == "tied, embedding frozen":
        model.net.get_submodule("lm_head").weight.requires_grad_(False)
    if case != "tied, not trained":
        _regrow(model, tokens)
    with torch.no_grad():
        expected = model.net(tokens)
        assert bake_masks(model) == 6
        assert torch.equal(model.net(tokens), expected)


def test_bake_masks_compares_two_masked_layers_that_share_a_weight():
    """Each layer's own mask hides its entries; baking applies both masks to both layers."""
    model = NNModel(
        net_params=NNParams(input_dim=8, output_dim=8, hidden_dims=[8], dropout_prob=0.0, activation=Activations.RELU),
        params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )
    first, second = model.net.get_submodule("layers.0"), model.net.get_submodule("layers.1")
    second.weight = first.weight
    nnx_prune.magnitude_prune(model, 0.5, keep_mask=True)
    probe = torch.randn(4, 8)
    masks = [model.net.get_submodule(f"layers.{i}").mask for i in range(2)]
    assert torch.equal(*masks)
    with torch.no_grad():
        model.net.get_submodule("layers.0").weight.add_(1.0)  # regrown, but hidden by both masks
        expected = model.net(probe)
    kept = masks[1].nonzero()[0]
    masks[1][tuple(kept)] = False  # layers.0 still reads this entry
    with pytest.raises(ValueError, match="shares its weight with"):
        bake_masks(model)
    masks[1][tuple(kept)] = True
    assert bake_masks(model) == 2
    with torch.no_grad():
        assert torch.equal(model.net(probe), expected)


@pytest.mark.parametrize(
    ("register", "kind"),
    [
        (lambda layer: layer.register_forward_hook(lambda m, i, o: o * 2), "forward hook"),
        (lambda layer: layer.register_forward_pre_hook(lambda m, i: (i[0] * 2,)), "forward pre-hook"),
        (lambda layer: layer.register_full_backward_hook(lambda m, i, o: None), "backward hook"),
    ],
)
def test_bake_masks_refuses_a_hooked_layer_before_anything_is_baked(register, kind):
    model = _model()
    nnx_prune.magnitude_prune(model, 0.5, keep_mask=True)
    handle = register(model.net.get_submodule("layers.1"))
    with pytest.raises(ValueError, match=f"layers\\.1 has a {kind}, which bake_masks would drop"):
        bake_masks(model)
    assert all(isinstance(model.net.get_submodule(f"layers.{i}"), MaskedLinear) for i in range(3))
    handle.remove()
    assert bake_masks(model) == 3


def test_keep_masks_refuses_a_quantized_layer_before_anything_changes():
    ao = pytest.importorskip("torchao.quantization")
    model = _model()
    ao.quantize_(model.net, ao.Int8WeightOnlyConfig(), filter_fn=lambda _, name: name == "layers.0")
    with pytest.raises(RecipeError, match="quantized torchao weight"):
        keep_masks(model, "layers.*")
    assert not isinstance(model.net.get_submodule("layers.0"), MaskedLinear)


def test_a_quantized_recorded_layer_is_refused_before_anything_changes():
    ao = pytest.importorskip("torchao.quantization")
    model = _model()
    keep_masks(model, "layers.0", "layers.1")  # both recorded; layers.1 is quantized below, layers.2 is fresh
    first = model.net.get_submodule("layers.0")
    with torch.no_grad():  # a new zero in a kept entry: narrowing layers.0 would change its mask
        first.weight[tuple(first.mask.nonzero()[0].tolist())] = 0.0
    mask_before = first.mask.clone()
    ao.quantize_(model.net, ao.Int8WeightOnlyConfig(), filter_fn=lambda _, name: name == "layers.1")
    recorded = len(model._topology_transforms)
    with pytest.raises(RecipeError, match="quantized torchao weight"):
        keep_masks(model, "layers.*")
    assert type(model.net.get_submodule("layers.2")) is torch.nn.Linear  # no fresh layer was swapped first
    assert torch.equal(model.net.get_submodule("layers.0").mask, mask_before)  # the narrowing never ran
    with pytest.raises(ValueError, match="quantized torchao weight"):
        bake_masks(model)
    assert isinstance(model.net.get_submodule("layers.0"), MaskedLinear)  # nothing was baked before the refusal
    assert len(model._topology_transforms) == recorded


@pytest.mark.parametrize("op", ["low_rank", "quant_linear"])
def test_low_rank_and_quant_linear_refuse_a_quantized_weight_as_a_recipe_error(op):
    from nnx.transforms import low_rank, quant_linear

    ao = pytest.importorskip("torchao.quantization")
    model = _model()
    ao.quantize_(model.net, ao.Int8WeightOnlyConfig(), filter_fn=lambda _, name: name == "layers.0")
    operation = low_rank("layers.0", rank=2) if op == "low_rank" else quant_linear("layers.0", bits=4, group_size=8)
    with pytest.raises(RecipeError, match="quantized torchao weight"):
        TransformRecipe((operation,)).validate(model)


@pytest.mark.parametrize("config", ["Int8WeightOnlyConfig", "IntxWeightOnlyConfig"])
def test_the_low_rank_and_quantize_primitives_name_a_torchao_weight_they_cannot_read(config):
    from nnx.quantize.qlinear import QuantizedLinear
    from nnx.surgery.low_rank import low_rank_factorize

    ao = pytest.importorskip("torchao.quantization")
    net = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.Linear(8, 8))
    ao.quantize_(net, getattr(ao, config)())
    with pytest.raises(ValueError, match="cannot read the weight"):
        low_rank_factorize(net[0], rank=2)
    with pytest.raises(ValueError, match="quantize the float model"):
        QuantizedLinear.from_float(net[0], bits=4, group_size=8)
    from nnx.prune import MaskedLinear
    from nnx.surgery.widen import widen

    with pytest.raises(ValueError, match="cannot read the weight"):
        MaskedLinear.from_linear(net[0])
    with pytest.raises(ValueError, match="cannot read the weight"):
        widen(net, layer_name="0", new_width=12)


def test_a_complex_weight_factors_exactly_at_full_rank():
    from nnx.surgery.low_rank import low_rank_factorize

    linear = torch.nn.Linear(4, 3)
    linear.weight = torch.nn.Parameter(torch.randn(3, 4, dtype=torch.complex64))
    linear.bias = torch.nn.Parameter(torch.randn(3, dtype=torch.complex64))
    x = torch.randn(5, 4, dtype=torch.complex64)
    assert torch.allclose(low_rank_factorize(linear, rank=3)(x), linear(x), atol=1e-5)


def test_from_float_refuses_a_complex_weight():
    from nnx.quantize.qlinear import QuantizedLinear

    linear = torch.nn.Linear(8, 8)
    linear.weight = torch.nn.Parameter(torch.randn(8, 8, dtype=torch.complex64))
    linear.bias = torch.nn.Parameter(torch.zeros(8, dtype=torch.complex64))
    with pytest.raises(ValueError, match="complex"):
        QuantizedLinear.from_float(linear, bits=4, group_size=8)


def test_widen_refuses_a_quantized_downstream_linear_before_anything_is_copied(monkeypatch):
    import copy

    from nnx.surgery.widen import widen

    def no_copy(*args, **kwargs):
        raise AssertionError("widen copied the model before refusing it")

    ao = pytest.importorskip("torchao.quantization")
    net = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.Linear(8, 4))
    ao.quantize_(net, ao.Int8WeightOnlyConfig(), filter_fn=lambda _, name: name == "1")
    monkeypatch.setattr(copy, "deepcopy", no_copy)
    with pytest.raises(ValueError, match="downstream Linear '1'"):
        widen(net, layer_name="0", new_width=12)


def test_quant_linear_refuses_a_complex_weight_as_a_recipe_problem():
    from nnx.transforms import quant_linear

    model = _model()
    model.net.get_submodule("layers.0").weight = torch.nn.Parameter(torch.randn(16, 8, dtype=torch.complex64))
    with pytest.raises(RecipeError, match="complex weight"):
        TransformRecipe((quant_linear("layers.0", bits=4, group_size=8),)).validate(model)


@pytest.mark.parametrize("method", ["rtn", "gptq"])
def test_quantize_refuses_a_complex_bare_linear(method):
    from nnx.quantize import quantize

    net = torch.nn.Sequential(torch.nn.Linear(8, 8))
    net[0].weight = torch.nn.Parameter(torch.randn(8, 8, dtype=torch.complex64))
    net[0].bias = torch.nn.Parameter(torch.zeros(8, dtype=torch.complex64))
    data = torch.randn(16, 8) if method == "gptq" else None
    with pytest.raises(ValueError, match="complex"):
        quantize(net, "*", method=method, data=data, bits=4, group_size=8)


def test_widen_refuses_a_mis_wired_consumer_before_anything_is_copied(monkeypatch):
    import copy

    from nnx.surgery.widen import widen

    def no_copy(*args, **kwargs):
        raise AssertionError("widen copied the model before refusing it")

    net = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(6, 2))
    monkeypatch.setattr(copy, "deepcopy", no_copy)
    with pytest.raises(ValueError, match="has in_features=6"):
        widen(net, layer_name="0", new_width=10)


@pytest.mark.parametrize("config", ["Int8WeightOnlyConfig", "IntxWeightOnlyConfig"])
def test_expand_embedding_refuses_a_quantized_table_before_allocating(config, monkeypatch):
    import importlib

    from nnx.surgery.embedding import expand_embedding

    ao = pytest.importorskip("torchao.quantization")
    net = torch.nn.Sequential(torch.nn.Embedding(10, 4))
    ao.quantize_(net, getattr(ao, config)(), filter_fn=lambda m, _: isinstance(m, torch.nn.Embedding))

    def allocated(*args, **kwargs):
        raise AssertionError("expand_embedding allocated the new table before refusing")

    monkeypatch.setattr(importlib.import_module("nnx.surgery.embedding"), "skip_init", allocated)
    with pytest.raises(ValueError, match="cannot read the weight"):
        expand_embedding(net[0], new_num_embeddings=12)


def test_expand_embedding_keeps_the_type_error_for_a_quantized_linear():
    from nnx.surgery.embedding import expand_embedding

    ao = pytest.importorskip("torchao.quantization")
    net = torch.nn.Sequential(torch.nn.Linear(8, 8))
    ao.quantize_(net, ao.Int8WeightOnlyConfig())
    with pytest.raises(TypeError, match="requires an nn.Embedding"):
        expand_embedding(net[0], new_num_embeddings=12)


def test_widen_refuses_a_zero_width_target_before_anything_is_copied(monkeypatch):
    import copy

    from nnx.surgery.widen import widen

    def no_copy(*args, **kwargs):
        raise AssertionError("widen copied the model before refusing it")

    net = torch.nn.Sequential(torch.nn.Linear(4, 0), torch.nn.Linear(0, 2))
    monkeypatch.setattr(copy, "deepcopy", no_copy)
    with pytest.raises(ValueError, match="no output units"):
        widen(net, layer_name="0", new_width=3)


def test_expand_embedding_refuses_copy_mean_over_a_table_with_no_rows():
    from nnx.surgery.embedding import expand_embedding

    with pytest.raises(ValueError, match="copy_mean"):
        expand_embedding(torch.nn.Embedding(0, 4), new_num_embeddings=2, init="copy_mean")


def test_expand_embedding_refuses_copy_mean_before_allocating(monkeypatch):
    import importlib

    from nnx.surgery.embedding import expand_embedding

    def allocated(*args, **kwargs):
        raise AssertionError("expand_embedding allocated the new table before refusing")

    monkeypatch.setattr(importlib.import_module("nnx.surgery.embedding"), "skip_init", allocated)
    with pytest.raises(ValueError, match="copy_mean"):
        expand_embedding(torch.nn.Embedding(0, 4), new_num_embeddings=2, init="copy_mean")


def test_expand_embedding_keeps_zeros_over_a_table_with_no_rows():
    from nnx.surgery.embedding import expand_embedding

    grown, _ = expand_embedding(torch.nn.Embedding(0, 4), new_num_embeddings=2)
    assert grown.weight.shape == (2, 4) and not grown.weight.detach().any()


def test_widen_counts_duplicates_past_a_low_precision_range():
    """A bfloat16 unit copied 599 times used to keep a count of 256, so the consumer's columns were mis-scaled."""
    from nnx.surgery.widen import widen

    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(4, 1), torch.nn.Identity(), torch.nn.Linear(1, 2)).to(torch.bfloat16)
    wide = widen(net, layer_name="0", new_width=600)
    x = torch.randn(3, 4, dtype=torch.bfloat16)
    with torch.no_grad():
        before, after = net(x).float(), wide(x).float()
    assert torch.allclose(before, after, atol=0.05, rtol=0.05)


def test_expand_embedding_zero_fills_new_rows_even_from_a_dirty_allocation(monkeypatch):
    import importlib

    from nnx.surgery.embedding import expand_embedding

    embedding = importlib.import_module("nnx.surgery.embedding")
    real_skip_init = embedding.skip_init

    def dirty(*args, **kwargs):
        module = real_skip_init(*args, **kwargs)
        with torch.no_grad():
            module.weight.fill_(float("nan"))
        return module

    monkeypatch.setattr(embedding, "skip_init", dirty)
    source = torch.nn.Embedding(3, 4)
    grown, _ = expand_embedding(source, new_num_embeddings=4096)
    assert not grown.weight[3:].detach().any()
    assert torch.equal(grown.weight[:3].detach(), source.weight.detach())
