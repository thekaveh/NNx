"""FEAT-182: KTO on unpaired desirable / undesirable completions."""

from __future__ import annotations

import copy
import os

import numpy as np
import pytest
import torch

pytest.importorskip("tokenizers")

from nnx import (  # noqa: E402
    Devices,
    GenerativeNNModel,
    Losses,
    Nets,
    NNModelParams,
    NNOptimParams,
    NNTrainParams,
    NNUnpairedPreferenceDataset,
    Optims,
    PrecisionPolicy,
    kto_objective,
    set_seed,
)
from nnx.objectives import ObjectiveContext  # noqa: E402
from nnx.paradigms.dpo import _response_logprobs  # noqa: E402
from tests.test_paradigms_dpo import _BIDIRECTIONAL, _bidirectional, _make_model, _make_tokenizer  # noqa: E402

_PROMPTS = ["the cat", "the dog", "the world", "hello there", "good morning", "the cat", "the dog", "the world"]
_COMPLETIONS = ["is happy", "is loud", "is round", "friend", "sunshine", "sat on the mat", "ran", "is full of pain"]
_LABELS = [True, False, True, True, True, False, False, False]


def _dataset(tokenizer, **changes):
    arguments = dict(
        prompts=_PROMPTS,
        completions=_COMPLETIONS,
        labels=_LABELS,
        tokenizer=tokenizer,
        max_prompt_len=8,
        max_completion_len=8,
        pad_token_id=1,
        batch_sizes=(4, None, None),
        val_proportion=0.0,
        test_proportion=0.0,
        seed=0,
    )
    return NNUnpairedPreferenceDataset(**(arguments | changes))


def _fit(policy, loader, objective, *, accumulate=1):
    return policy.train(
        params=NNTrainParams(
            n_epochs=2,
            seed=0,
            overwrite_existing=True,
            train_loader=loader,
            optim=NNOptimParams(
                name=Optims.SGD, max_lr=0.05, momentum=0.0, weight_decay=0.0, accumulate_grad_batches=accumulate
            ),
        ),
        objective=objective,
    )


def _c02_kto_loss(logp, ref_logp, desirable, kl_logp, kl_ref_logp, beta=0.1, w_d=1.0, w_u=1.0):
    """The roadmap study's KTO core (TRL 1.19 KTOTrainer's formulas), written out independently."""
    z0 = (kl_logp - kl_ref_logp).mean().detach().clamp(min=0)
    lr = logp - ref_logp
    loss = torch.where(
        desirable, w_d * (1 - torch.sigmoid(beta * (lr - z0))), w_u * (1 - torch.sigmoid(beta * (z0 - lr)))
    )
    return loss.mean()


def test_the_dataset_yields_unpaired_rows_and_counts_the_labels(tmp_path):
    tokenizer = _make_tokenizer(tmp_path)
    data = _dataset(tokenizer, labels=[bool(v) for v in np.array(_LABELS)])
    prompts, completions, labels = next(iter(data.train_loader))
    assert prompts.dtype == completions.dtype == torch.long and labels.dtype == torch.bool
    assert prompts.shape == (4, 8) and completions.shape == (4, 8) and labels.shape == (4,)
    assert (data.n_desirable, data.n_undesirable) == (4, 4)
    assert _dataset(tokenizer, labels=list(np.array(_LABELS))).n_desirable == 4  # numpy.bool_ labels


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        (
            {"labels": [1, 0, 1, 1, 1, 0, 0, 0]},
            r"labels must be bools \(True = desirable\), got 1 of type int at index 0",
        ),
        ({"labels": _LABELS[:7]}, r"prompts, completions, labels must align — got 8 / 8 / 7"),
        ({"batch_sizes": (7, None, None)}, r"the training split of 8 rows in batches of 7 leaves a batch of one row"),
        ({"batch_sizes": (1, None, None)}, r"the training split of 8 rows in batches of 1 leaves a batch of one row"),
        ({"max_completion_len": 0}, r"max_completion_len"),
    ],
    ids=["int-labels", "misaligned", "one-row-tail", "batch-of-one", "length"],
)
def test_the_dataset_refuses_bad_rows(changes, message, tmp_path):
    with pytest.raises(ValueError, match=message):
        _dataset(_make_tokenizer(tmp_path), **changes)


@pytest.mark.parametrize("weights", [(1.0, 1.0), (1.0, 0.4)])
def test_kto_objective_loss_follows_the_formula(weights, tmp_path):
    tokenizer = _make_tokenizer(tmp_path)
    set_seed(0)
    policy, ref_model = _make_model(tokenizer), _make_model(tokenizer)
    P, Y, labels = next(iter(_dataset(tokenizer, batch_sizes=(8, None, None)).train_loader))
    objective = kto_objective(ref_model, desirable_weight=weights[0], undesirable_weight=weights[1], pad_token_id=1)
    objective.check_run(policy, optimizers={}, callbacks=[])
    result = objective(ObjectiveContext(model=policy, batch=(P, Y, labels), epoch_idx=0, batch_idx=0))

    score = lambda net, C: _response_logprobs(net, P, C, pad_token_id=1, prompt_packing=True)  # noqa: E731
    with torch.no_grad():
        policy.net.eval()
        expected = _c02_kto_loss(
            score(policy.net, Y),
            score(ref_model.net, Y),
            labels,
            score(policy.net, Y.roll(1, 0)),
            score(ref_model.net, Y.roll(1, 0)),
            w_d=weights[0],
            w_u=weights[1],
        )
    torch.testing.assert_close(torch.tensor(result.loss()), expected, rtol=0.0, atol=1e-6)
    assert set(result.record.extra) == {"kl", "reward_desirable", "reward_undesirable"}


def test_kto_objective_trains_the_policy_and_keeps_the_reference(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    tokenizer = _make_tokenizer(tmp_path)
    set_seed(0)
    policy = _make_model(tokenizer)
    ref_model = copy.deepcopy(policy)
    before = {k: v.clone() for k, v in policy.net.state_dict().items()}
    run = _fit(policy, _dataset(tokenizer).train_loader, kto_objective(ref_model, pad_token_id=1))
    assert any(not torch.equal(v, before[k]) for k, v in policy.net.state_dict().items())
    assert all(torch.equal(v, before[k]) for k, v in ref_model.net.state_dict().items())
    assert not any(p.requires_grad for p in ref_model.net.parameters())
    assert os.path.isfile(os.path.join("runs", run.id, "components", "kto.reference.pt"))


def test_kto_objective_trains_under_bfloat16_with_accumulation(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    tokenizer = _make_tokenizer(tmp_path)
    set_seed(0)
    ref_model = _make_model(tokenizer)
    policy = GenerativeNNModel(
        net_params=ref_model.net_params,
        params=NNModelParams(
            net=Nets.TRANSFORMER, device=Devices.CPU, loss=Losses.CROSS_ENTROPY, precision=PrecisionPolicy("bf16")
        ),
        tokenizer=tokenizer,
    )
    assert _fit(
        policy,
        _dataset(tokenizer, batch_sizes=(2, None, None)).train_loader,
        kto_objective(ref_model, pad_token_id=1),
        accumulate=2,
    )


@pytest.mark.parametrize(
    ("batch", "message"),
    [
        (
            (torch.tensor([[5, 6], [5, 6]]), torch.tensor([[7, 8], [9, 10]]), torch.tensor([[7, 8], [9, 10]])),
            r"labels is a 2-D torch\.int64 tensor of shape \(2, 2\); a 2-D third entry is a paired \(prompt, chosen, "
            r"rejected\) batch: train it with dpo_objective",
        ),
        (
            (torch.tensor([[5, 6], [5, 6]]), torch.tensor([[7, 8], [9, 10]]), torch.tensor([1, 0])),
            r"labels is a 1-D torch\.int64 tensor of shape \(2,\)$",
        ),
        (
            (torch.tensor([[5, 6]]), torch.tensor([[7, 8]]), torch.tensor([True])),
            r"kto_objective needs at least 2 rows per microbatch, got 1",
        ),
        (
            (torch.tensor([[5, 6], [5, 6]]), torch.tensor([[7, 8]]), torch.tensor([True, False])),
            r"same number of rows in prompt_ids, completion_ids and labels; got 2, 1 and 2",
        ),
    ],
    ids=["paired", "int-labels", "one-row", "rows"],
)
def test_kto_objective_refuses_a_malformed_batch_before_any_forward(batch, message, tmp_path):
    tokenizer = _make_tokenizer(tmp_path)
    policy, ref_model = _make_model(tokenizer), _make_model(tokenizer)
    calls = []
    policy.net.register_forward_hook(lambda *args: calls.append(1))
    objective = kto_objective(ref_model, pad_token_id=1)
    with pytest.raises(ValueError, match=message):
        objective(ObjectiveContext(model=policy, batch=batch, epoch_idx=0, batch_idx=0))
    assert calls == []


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        (
            {"ref_model": None},
            TypeError,
            r"kto_objective needs an NNModel reference \(a model with a net\), got NoneType",
        ),
        ({"beta": 0}, ValueError, r"beta must be a finite positive number, got 0"),
        ({"desirable_weight": 0.0}, ValueError, r"desirable_weight must be a finite positive number, got 0\.0"),
        ({"undesirable_weight": -1.0}, ValueError, r"undesirable_weight must be a finite positive number, got -1\.0"),
        ({"prompt_packing": "yes"}, ValueError, r"kto_objective requires prompt_packing to be a bool"),
    ],
    ids=["no-ref", "beta", "desirable", "undesirable", "packing"],
)
def test_kto_objective_refuses_bad_arguments(kwargs, error, message, tmp_path):
    arguments = {"ref_model": _make_model(_make_tokenizer(tmp_path))} | kwargs
    with pytest.raises(error, match=message):
        kto_objective(**arguments)


def test_kto_names_are_exported():
    import nnx

    assert nnx.kto_objective is nnx.paradigms.kto_objective
    assert nnx.KTOObjective is nnx.paradigms.KTOObjective
    assert {"kto_objective", "KTOObjective", "NNUnpairedPreferenceDataset"} <= set(nnx.__all__)


def test_kto_objective_spec_omits_defaults(tmp_path):
    """FEAT-182: the spec FIX-161 (#1180) records in the run id names beta, and any
    other hyperparameter only when it is not at its default."""
    ref_model = _make_model(_make_tokenizer(tmp_path))
    assert kto_objective(ref_model).spec() == {"beta": 0.1}
    assert kto_objective(ref_model, beta=0.2, undesirable_weight=0.4, pad_token_id=1).spec() == {
        "beta": 0.2,
        "undesirable_weight": 0.4,
        "pad_token_id": 1,
    }


def test_dpo_objective_points_an_unpaired_batch_to_kto(tmp_path):
    """FEAT-182: the DPO batch check (FIX-164 (#1183)) names kto_objective for a KTO batch."""
    from nnx import dpo_objective

    tokenizer = _make_tokenizer(tmp_path)
    policy, ref_model = _make_model(tokenizer), _make_model(tokenizer)
    batch = (torch.tensor([[5, 6], [5, 6]]), torch.tensor([[7, 8], [9, 10]]), torch.tensor([True, False]))
    with pytest.raises(
        ValueError,
        match=r"which DPO cannot train: every row needs a chosen and a rejected response; train it with kto_objective$",
    ):
        dpo_objective(ref_model, pad_token_id=1)(ObjectiveContext(model=policy, batch=batch, epoch_idx=0, batch_idx=0))


@pytest.mark.parametrize("role", ["policy", "reference"])
def test_kto_objective_refuses_a_bidirectional_policy_or_reference(role, tmp_path, monkeypatch):
    """FIX-218: KTO scores completions as DPO scores responses, so it needs causal nets too."""
    monkeypatch.chdir(tmp_path)
    tokenizer = _make_tokenizer(tmp_path)
    causal, bidirectional = _make_model(tokenizer), _bidirectional(tokenizer)
    policy, reference = (bidirectional, causal) if role == "policy" else (causal, bidirectional)
    named = "the policy" if role == "policy" else "the reference model"
    with pytest.raises(ValueError, match=_BIDIRECTIONAL.format(owner="kto_objective", role=named)):
        _fit(policy, _dataset(tokenizer).train_loader, kto_objective(reference, pad_token_id=1))
    assert all(p.requires_grad for p in reference.net.parameters())  # refused before the reference is frozen
    assert not (tmp_path / "runs").exists()
