"""FEAT-200: nnx.merge.merge (task arithmetic, TIES, DARE) and its merge record."""

from __future__ import annotations

import json
import math
from typing import Optional

import pytest
import torch

from nnx import (
    Activations,
    Devices,
    GenerativeNNModel,
    Losses,
    Nets,
    NNModel,
    NNModelParams,
    NNParams,
    NNTransformerParams,
    TaskSpec,
)
from nnx.benchmarking import _weights_digest
from nnx.merge import METHODS, MergeRecord, merge
from nnx.provenance import ExperimentManifest
from nnx.transforms import TransformRecipe, lora


# ---- the roadmap study's merge core (15_merge.py), verbatim
def _trim_topk(t, density):
    k = int(density * t.numel())
    mask = torch.zeros(t.numel(), dtype=t.dtype)
    mask[t.abs().reshape(-1).topk(k).indices] = 1
    return t * mask.reshape(t.shape)


def _dare(t, density, generator=None):
    keep = torch.bernoulli(torch.full_like(t, density), generator=generator)
    return t * keep / density


def merge_tensor(base, finetuned, weights, method="ties", density=0.5, generator=None):
    taus = [ft - base for ft in finetuned]
    if method in ("ties", "magnitude"):
        taus = [_trim_topk(t, density) for t in taus]
    elif method in ("dare_linear", "dare_ties"):
        taus = [_dare(t, density, generator) for t in taus]
    T = torch.stack(taus) * torch.tensor(weights, dtype=base.dtype).view(-1, *[1] * base.dim())
    if method in ("ties", "dare_ties"):
        sign = torch.where(T.sum(0) >= 0, 1.0, -1.0)
        agree = (T.sign() == sign).to(T.dtype)
        merged = (T * agree).sum(0) / agree.sum(0).clamp(min=1.0)
    else:
        merged = T.sum(0)
    return base + merged


# ---- end of the study core


def _mlp(*, hidden: int = 16, task: Optional[TaskSpec] = None) -> NNModel:
    torch.manual_seed(0)
    return NNModel(
        net_params=NNParams(
            input_dim=8, output_dim=3, hidden_dims=[hidden], dropout_prob=0.0, activation=Activations.RELU
        ),
        params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY, task=task),
    )


def _finetune(base: NNModel, seed: int, scale: float = 0.1, **kwargs) -> NNModel:
    """A model built as ``base`` is, its weights moved from ``base``'s by seeded noise."""
    model = _mlp(**kwargs)
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter, origin in zip(model.net.parameters(), base.net.parameters(), strict=True):
            parameter.copy_(origin + torch.randn(origin.shape, generator=generator) * scale)
    return model


def _state(model: NNModel) -> dict[str, torch.Tensor]:
    return {name: tensor.clone() for name, tensor in model.net.state_dict().items()}


def test_ties_returns_one_fine_tune_merged_with_itself_at_weight_one_only():
    """The study's reference test: TIES over three copies of one fine-tune at
    density 1 gives that fine-tune back at w=1. At w=1/3 the agreeing
    entries are averaged after scaling, so the result is a third of the way."""
    base = _mlp()
    tuned = _finetune(base, seed=1)
    at_one = merge(base, [tuned] * 3, method="ties", weights=[1.0] * 3)
    at_third = merge(base, [tuned] * 3, method="ties", weights=[1 / 3] * 3)
    for name, origin in base.net.state_dict().items():
        target = tuned.net.state_dict()[name]
        assert torch.allclose(at_one.net.state_dict()[name], target, atol=1e-6)
        assert not torch.allclose(at_third.net.state_dict()[name], target, atol=1e-6)
        assert torch.allclose(at_third.net.state_dict()[name], origin + (target - origin) / 3, atol=1e-6)


def test_task_arithmetic_with_weights_of_one_over_n_is_the_uniform_soup():
    base = _mlp()
    tuned = [_finetune(base, seed=s) for s in (1, 2, 3)]
    soup = merge(base, tuned, weights=[1 / 3] * 3)
    for name, tensor in soup.net.state_dict().items():
        mean = torch.stack([model.net.state_dict()[name] for model in tuned]).mean(0)
        assert torch.allclose(tensor, mean, atol=1e-6)


@pytest.mark.parametrize("method", METHODS)
def test_every_method_matches_the_study_core_bit_for_bit(method):
    base = _mlp()
    tuned = [_finetune(base, seed=s) for s in (1, 2, 3)]
    weights = [0.5, 0.3, 0.2]
    density = 1.0 if method == "task_arithmetic" else 0.5
    merged = merge(base, tuned, method=method, weights=weights, density=density, seed=7)
    generator = torch.Generator().manual_seed(7)
    for name, tensor in base.net.state_dict().items():
        expected = merge_tensor(tensor, [m.net.state_dict()[name] for m in tuned], weights, method, density, generator)
        assert torch.equal(merged.net.state_dict()[name], expected), name


def test_dare_is_reproducible_from_its_seed():
    base = _mlp()
    tuned = [_finetune(base, seed=s) for s in (1, 2)]
    first = merge(base, tuned, method="dare_ties", weights=[1.0, 1.0], density=0.5, seed=3)
    again = merge(base, tuned, method="dare_ties", weights=[1.0, 1.0], density=0.5, seed=3)
    other = merge(base, tuned, method="dare_ties", weights=[1.0, 1.0], density=0.5, seed=4)
    assert all(torch.equal(a, b) for a, b in zip(_state(first).values(), _state(again).values(), strict=True))
    assert not all(torch.equal(a, b) for a, b in zip(_state(first).values(), _state(other).values(), strict=True))
    assert first.merge_record is not None and first.merge_record.seed == 3
    ties = merge(base, tuned, method="ties", weights=[1.0, 1.0], density=0.5, seed=3)
    assert ties.merge_record is not None and ties.merge_record.seed is None


def test_the_inputs_stay_untouched_and_the_copy_keeps_class_and_params():
    base = _mlp()
    tuned = [_finetune(base, seed=s) for s in (1, 2)]
    before = [_weights_digest(model.net) for model in (base, *tuned)]
    merged = merge(base, tuned, method="ties", weights=[1.0, 1.0], density=0.5)
    assert [_weights_digest(model.net) for model in (base, *tuned)] == before
    assert type(merged) is NNModel and merged.params is base.params and merged.net is not base.net
    assert base.merge_record is None
    assert merged.merge_record == MergeRecord(
        method="ties",
        weights=(1.0, 1.0),
        density=0.5,
        seed=None,
        base=f"sha256:{before[0]}",
        parents=(f"sha256:{before[1]}", f"sha256:{before[2]}"),
    )


def test_tensors_that_are_not_floating_point_keep_the_base_values():
    base = _mlp()
    tuned = [_finetune(base, seed=s) for s in (1, 2)]
    base.net.register_buffer("steps", torch.tensor(5))
    for count, model in zip((9, 11), tuned, strict=True):
        model.net.register_buffer("steps", torch.tensor(count))
    merged = merge(base, tuned, weights=[0.5, 0.5])
    assert int(merged.net.steps) == 5


def test_a_tied_weight_is_merged_once_and_stays_tied():
    def lm() -> NNModel:
        torch.manual_seed(0)
        return NNModel(
            net_params=NNTransformerParams(
                input_dim=16,
                output_dim=16,
                vocab_size=16,
                n_layers=1,
                d_model=8,
                n_heads=2,
                max_seq_len=8,
                hidden_dims=None,
                dropout_prob=0.0,
            ),
            params=NNModelParams(net=Nets.TRANSFORMER, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
        )

    base, tuned = lm(), [lm(), lm()]
    for seed, model in enumerate(tuned):
        generator = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for parameter in model.net.parameters():
                parameter.add_(torch.randn(parameter.shape, generator=generator) * 0.1)
    merged = merge(base, tuned, weights=[0.5, 0.5])
    assert merged.net.lm_head.weight is merged.net.tok_embed.weight
    mean = (tuned[0].net.tok_embed.weight + tuned[1].net.tok_embed.weight) / 2
    assert torch.allclose(merged.net.tok_embed.weight, mean, atol=1e-6)


def test_the_record_reaches_the_manifest_and_survives_the_hub_round_trip(tmp_path):
    pytest.importorskip("huggingface_hub")
    pytest.importorskip("safetensors")
    base = _mlp()
    merged = merge(
        base, [_finetune(base, seed=s) for s in (1, 2)], method="dare_linear", weights=[0.5, 0.5], density=0.5, seed=1
    )
    record = merged.merge_record
    assert record is not None
    manifest = ExperimentManifest.for_model(merged)
    assert manifest.state()["model"]["merge"] == record.state()
    assert "merge" not in ExperimentManifest.for_model(base).model
    assert manifest.fingerprint() != ExperimentManifest.for_model(base).fingerprint()

    merged.save_pretrained(str(tmp_path / "merged"))
    base.save_pretrained(str(tmp_path / "base"))
    assert json.loads((tmp_path / "merged" / "config.json").read_text())["merge"] == record.state()
    assert "merge" not in json.loads((tmp_path / "base" / "config.json").read_text())
    rebuilt = NNModel.from_pretrained(str(tmp_path / "merged"))
    assert rebuilt.merge_record == record
    assert NNModel.from_pretrained(str(tmp_path / "base")).merge_record is None
    for name, tensor in merged.net.state_dict().items():
        assert torch.equal(rebuilt.net.state_dict()[name], tensor)


_RECORD = {
    "method": "ties",
    "weights": [1.0, 1.0],
    "density": 0.5,
    "seed": None,
    "base": "sha256:" + "0" * 64,
    "parents": ["sha256:" + "1" * 64, "sha256:" + "2" * 64],
}


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"extra": 1}, "exactly the keys"),
        ({"weights": [1.0]}, "weights has 1 entries for 2"),
        ({"parents": "sha256:" + "1" * 64}, "parents are a list"),
        ({"base": "md5:00"}, "'sha256:' and 64 hex digits"),
        ({"seed": True}, "seed is an int or null"),
        ({"method": "slerp"}, "method must be one of"),
        ({"density": 0.0}, "density must be in"),
    ],
)
def test_a_malformed_record_is_refused(change, message):
    assert MergeRecord.from_state(_RECORD).state() == _RECORD
    with pytest.raises(ValueError, match=message):
        MergeRecord.from_state({**_RECORD, **change})


class _Other(NNModel):
    pass


@pytest.mark.parametrize(
    ("call", "error", "message"),
    [
        (lambda b, t: merge(b, [], weights=[]), ValueError, "finetuned is empty"),
        (lambda b, t: merge(b, t[0], weights=[1.0]), TypeError, "finetuned must be a sequence"),
        (lambda b, t: merge(b, t, weights=[1.0]), ValueError, "weights has 1 entries for 2"),
        (lambda b, t: merge(b, t, weights=[1.0, math.nan]), ValueError, "finite numbers"),
        (lambda b, t: merge(b, t, method="ties", weights=[1, 1], density=0.0), ValueError, "density must be in"),
        (lambda b, t: merge(b, t, method="ties", weights=[1, 1], density=1.5), ValueError, "density must be in"),
        (lambda b, t: merge(b, t, weights=[1, 1], density=0.5), ValueError, "task_arithmetic keeps whole"),
        (lambda b, t: merge(b, t, method="slerp", weights=[1, 1]), ValueError, "method must be one of"),
        (lambda b, t: merge(b, t, weights=[1, 1], seed=1.5), ValueError, "seed must be an int"),
        (
            lambda b, t: merge(b, [*t, _mlp(hidden=32)], weights=[1] * 3),
            ValueError,
            r"finetuned\[2\] has other net_params",
        ),
        (
            lambda b, t: merge(b, [*t, _mlp(task=TaskSpec.categorical(3))], weights=[1] * 3),
            ValueError,
            r"finetuned\[2\] declares another task",
        ),
    ],
)
def test_bad_arguments_and_other_architectures_are_refused(call, error, message):
    base = _mlp()
    tuned = [_finetune(base, seed=s) for s in (1, 2)]
    before = [_weights_digest(model.net) for model in (base, *tuned)]
    with pytest.raises(error, match=message):
        call(base, tuned)
    assert [_weights_digest(model.net) for model in (base, *tuned)] == before


def test_another_class_other_state_and_recorded_transforms_are_refused():
    base = _mlp()
    tuned = _finetune(base, seed=1)
    other = _Other(net_params=base.net_params, params=base.params)
    with pytest.raises(TypeError, match=r"finetuned\[0\] is a _Other, the base a NNModel"):
        merge(base, [other], weights=[1.0])

    extra = _finetune(base, seed=2)
    extra.net.register_buffer("extra", torch.zeros(2))
    with pytest.raises(ValueError, match=r"finetuned\[1\] has 1 state entries whose name or shape .*\['extra'\]"):
        merge(base, [tuned, extra], weights=[1.0, 1.0])

    adapted = _finetune(base, seed=3)
    first = next(name for name, module in adapted.net.named_modules() if type(module) is torch.nn.Linear)
    TransformRecipe([lora(first, r=2, alpha=4.0)]).materialize(adapted)
    with pytest.raises(ValueError, match=r"finetuned\[1\] carries the recorded transforms \['lora'\]"):
        merge(base, [tuned, adapted], weights=[1.0, 1.0])
    with pytest.raises(ValueError, match=r"the base carries the recorded transforms \['lora'\]"):
        merge(adapted, [tuned], weights=[1.0])


def test_language_models_with_other_tokenizers_are_refused(tmp_path):
    pytest.importorskip("tokenizers")
    from nnx.nn.params.nn_tokenizer_params import NNTokenizerParams, train_bpe

    def lm(text: str, name: str) -> GenerativeNNModel:
        torch.manual_seed(0)
        tokenizer = train_bpe(files=None, texts=[text], vocab_size=64, special_tokens=["<unk>", "<pad>"])
        return GenerativeNNModel(
            net_params=NNTransformerParams(
                input_dim=64,
                output_dim=64,
                vocab_size=64,
                n_layers=1,
                d_model=8,
                n_heads=2,
                max_seq_len=8,
                dropout_prob=0.0,
            ),
            params=NNModelParams(net=Nets.TRANSFORMER, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
            tokenizer=NNTokenizerParams.of(tokenizer=tokenizer, path=str(tmp_path / f"{name}.json")),
        )

    base = lm("the cat sat on the mat", "base")
    same = lm("the cat sat on the mat", "same")
    other = lm("a dog ran in the park", "other")
    merged = merge(base, [same], weights=[1.0])
    assert type(merged) is GenerativeNNModel and merged.tokenizer is base.tokenizer
    with pytest.raises(ValueError, match=r"finetuned\[1\] has another tokenizer than the base"):
        merge(base, [same, other], weights=[1.0, 1.0])
