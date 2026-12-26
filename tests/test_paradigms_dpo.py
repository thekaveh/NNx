"""Tests for nnx.paradigms.dpo — Direct Preference Optimization."""

from __future__ import annotations

import copy
import dataclasses
import math

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

pytest.importorskip("tokenizers")

from nnx import (  # noqa: E402
    Devices,
    GenerativeNNModel,
    Losses,
    Nets,
    NNModel,
    NNModelParams,
    NNOptimParams,
    NNPreferenceDataset,
    NNSchedulerParams,
    NNTokenizerParams,
    NNTrainParams,
    NNTransformerParams,
    Optims,
    dpo_train_step_factory,
    set_seed,
    train_bpe,
)
from tests._frozen_modes import TrainModeAtEpochStart, record_forward_modes, record_mode_switches  # noqa: E402

# ---------- helpers ----------


def _make_tokenizer(tmp_path):
    """Train a tiny BPE on a small synthetic corpus. Wide enough for
    'good' vs 'bad' continuations to share substrings with real BPE
    units."""
    corpus = [
        "the cat sat on the mat",
        "the cat is happy and warm",
        "the dog ran in the park",
        "the dog is loud and chaotic",
        "the world is round and gentle",
        "the world is full of pain",
        "hello there friend",
        "hello there enemy",
        "good morning sunshine",
        "bad morning thunderstorm",
    ]
    tk = train_bpe(
        files=None,
        texts=corpus,
        vocab_size=80,
        special_tokens=["<unk>", "<pad>", "<bos>", "<eos>"],
    )
    path = tmp_path / "tok.json"
    return NNTokenizerParams.of(tokenizer=tk, path=str(path))


def _make_model(tokenizer: NNTokenizerParams, resid_dropout: float = 0.0) -> GenerativeNNModel:
    net_params = NNTransformerParams(
        input_dim=tokenizer.vocab_size,
        output_dim=tokenizer.vocab_size,
        dropout_prob=0.0,
        vocab_size=tokenizer.vocab_size,
        n_layers=2,
        n_heads=2,
        d_model=16,
        ffn_mult=2,
        max_seq_len=64,
        resid_dropout=resid_dropout,
    )
    model_params = NNModelParams(net=Nets.TRANSFORMER, device=Devices.CPU, loss=Losses.CROSS_ENTROPY)
    return GenerativeNNModel(net_params=net_params, params=model_params, tokenizer=tokenizer)


def _preference_loader(tokenizer: NNTokenizerParams, n_pairs: int = 8, batch_size: int = 4):
    prompts = ["the cat", "the dog", "the world", "hello there", "good morning"] * (n_pairs // 5 + 1)
    chosen = ["is happy and warm", "is in the park", "is round and gentle", "friend", "sunshine"] * (n_pairs // 5 + 1)
    rejected = ["sat on the mat", "is loud and chaotic", "is full of pain", "enemy", "thunderstorm"] * (
        n_pairs // 5 + 1
    )
    prompts, chosen, rejected = prompts[:n_pairs], chosen[:n_pairs], rejected[:n_pairs]
    ds = NNPreferenceDataset(
        prompts=prompts,
        chosen=chosen,
        rejected=rejected,
        tokenizer=tokenizer,
        max_prompt_len=8,
        max_response_len=8,
        pad_token_id=1,  # "<pad>" lives at id 1 in our trainer's special token list
        batch_sizes=(batch_size, batch_size, batch_size),
        val_proportion=0.0,
        test_proportion=0.0,
        seed=0,
    )
    return ds.train_loader


# ---------- factory validation ----------


def test_dpo_factory_validates_beta(tmp_path):
    tokenizer = _make_tokenizer(tmp_path)
    ref_model = _make_model(tokenizer)
    with pytest.raises(ValueError, match="beta"):
        dpo_train_step_factory(ref_model, beta=0.0)
    with pytest.raises(ValueError, match="beta"):
        dpo_train_step_factory(ref_model, beta=-0.5)


# ---------- dataset shape ----------


def test_nn_preference_dataset_yields_correct_shape(tmp_path):
    tokenizer = _make_tokenizer(tmp_path)
    loader = _preference_loader(tokenizer, n_pairs=8, batch_size=4)
    batch = next(iter(loader))
    assert isinstance(batch, (list, tuple))
    assert len(batch) == 3
    prompt_ids, chosen_ids, rejected_ids = batch
    assert isinstance(prompt_ids, torch.Tensor)
    assert isinstance(chosen_ids, torch.Tensor)
    assert isinstance(rejected_ids, torch.Tensor)
    assert prompt_ids.dtype == torch.long
    assert chosen_ids.dtype == torch.long
    assert rejected_ids.dtype == torch.long
    # Batched 2D shape (B, T_*) — dataset padded/truncated to max_*_len.
    assert prompt_ids.dim() == 2
    assert chosen_ids.dim() == 2
    assert rejected_ids.dim() == 2
    assert prompt_ids.shape[0] == 4
    assert prompt_ids.shape[1] == 8  # max_prompt_len
    assert chosen_ids.shape[1] == 8
    assert rejected_ids.shape[1] == 8


def test_nn_preference_dataset_validates_inputs(tmp_path):
    tokenizer = _make_tokenizer(tmp_path)
    with pytest.raises(ValueError, match="align"):
        NNPreferenceDataset(
            prompts=["a", "b"],
            chosen=["c"],
            rejected=["d", "e"],
            tokenizer=tokenizer,
            val_proportion=0.0,
            test_proportion=0.0,
        )
    with pytest.raises(ValueError, match="non-empty"):
        NNPreferenceDataset(
            prompts=[],
            chosen=[],
            rejected=[],
            tokenizer=tokenizer,
            val_proportion=0.0,
            test_proportion=0.0,
        )


# ---------- end-to-end training ----------


def test_dpo_step_reduces_chosen_rejected_logprob_gap(tmp_path, monkeypatch):
    """After a few DPO steps, the policy should assign higher log-prob
    to chosen than to rejected responses across the training set,
    relative to the starting (= reference) gap."""
    monkeypatch.chdir(tmp_path)
    set_seed(0)
    tokenizer = _make_tokenizer(tmp_path)

    # The reference policy is the SFT checkpoint. To exercise DPO end-
    # to-end we use the same architecture for policy and reference and
    # snapshot the reference's weights so policy and reference start
    # identical.
    ref_model = _make_model(tokenizer)
    policy = _make_model(tokenizer)
    policy.net.load_state_dict(ref_model.net.state_dict())

    loader = _preference_loader(tokenizer, n_pairs=8, batch_size=2)

    # Measure the gap (chosen − rejected log-prob) BEFORE training,
    # under the policy (which == reference at this point).
    def _logp(net, seq, prompt_len):
        logits = net(seq)
        log_probs = torch.log_softmax(logits, dim=-1)
        resp_logits = log_probs[:, prompt_len - 1 : -1, :]
        resp_targets = seq[:, prompt_len:]
        return resp_logits.gather(dim=-1, index=resp_targets.unsqueeze(-1)).squeeze(-1).sum(dim=-1)

    def _compute_gap(net: torch.nn.Module) -> float:
        net.eval()
        gaps = []
        with torch.no_grad():
            for prompt_ids, chosen_ids, rejected_ids in loader:
                prompt_len = prompt_ids.shape[1]
                chosen_seq = torch.cat([prompt_ids, chosen_ids], dim=1)
                rejected_seq = torch.cat([prompt_ids, rejected_ids], dim=1)
                chosen_lp = _logp(net, chosen_seq, prompt_len)
                rejected_lp = _logp(net, rejected_seq, prompt_len)
                gaps.append((chosen_lp - rejected_lp).mean().item())
        return sum(gaps) / len(gaps)

    initial_gap = _compute_gap(policy.net)

    # pad_token_id=1 matches _preference_loader's padding - exercises
    # the 4-site masking threading (policy/ref x chosen/rejected).
    step_fn = dpo_train_step_factory(ref_model, beta=0.1, pad_token_id=1)
    policy.train(
        params=NNTrainParams(
            n_epochs=8,
            train_loader=loader,
            optim=NNOptimParams(
                name=Optims.ADAM,
                max_lr=5e-3,
                momentum=(0.9, 0.999),
                weight_decay=0.0,
            ),
            scheduler=NNSchedulerParams(
                min_lr=1e-7,
                factor=0.5,
                patience=10,
                cooldown=1,
                threshold=1e-3,
            ),
        ),
        train_step_fn=step_fn,
    )

    final_gap = _compute_gap(policy.net)
    # The chosen-minus-rejected gap must strictly increase under the
    # trained policy — that's the contract DPO trains toward.
    assert final_gap > initial_gap, (
        f"DPO did not increase the chosen−rejected log-prob gap: initial {initial_gap:.4f} vs final {final_gap:.4f}"
    )


def test_dpo_ref_model_stays_frozen(tmp_path, monkeypatch):
    """The reference model's parameters must NEVER receive a gradient
    update during policy training — snapshot weights before and check
    bit-for-bit equality after."""
    monkeypatch.chdir(tmp_path)
    set_seed(0)
    tokenizer = _make_tokenizer(tmp_path)
    ref_model = _make_model(tokenizer)
    policy = _make_model(tokenizer)
    policy.net.load_state_dict(ref_model.net.state_dict())

    ref_snapshot = copy.deepcopy({k: v.clone() for k, v in ref_model.net.state_dict().items()})

    loader = _preference_loader(tokenizer, n_pairs=6, batch_size=2)
    # pad_token_id=1 matches _preference_loader's padding - exercises
    # the 4-site masking threading (policy/ref x chosen/rejected).
    step_fn = dpo_train_step_factory(ref_model, beta=0.1, pad_token_id=1)
    policy.train(
        params=NNTrainParams(
            n_epochs=4,
            train_loader=loader,
            optim=NNOptimParams(
                name=Optims.ADAM,
                max_lr=5e-3,
                momentum=(0.9, 0.999),
                weight_decay=0.0,
            ),
            scheduler=NNSchedulerParams(
                min_lr=1e-7,
                factor=0.5,
                patience=10,
                cooldown=1,
                threshold=1e-3,
            ),
        ),
        train_step_fn=step_fn,
    )
    # Reference weights are unchanged bit-for-bit.
    for k, v in ref_model.net.state_dict().items():
        assert torch.equal(v, ref_snapshot[k]), (
            f"reference param {k!r} drifted during policy training — "
            "dpo_train_step_factory must keep the reference frozen"
        )
    # And requires_grad stays cleared.
    assert all(not p.requires_grad for p in ref_model.net.parameters())


def test_response_logprob_excludes_pad_positions():
    """Right-padded responses must not be scored on their padding:
    extending a response with extra pad tokens leaves its log-prob
    unchanged when pad_token_id is passed. Pre-fix, every pad position
    was summed in — the terms don't cancel between policy/reference or
    chosen/rejected, biasing the DPO objective and training the policy
    to emit pads after short responses."""
    from torch import nn

    from nnx.paradigms.dpo import _response_logprob

    torch.manual_seed(0)
    vocab = 11
    net = nn.Embedding(vocab, vocab)  # (B, T) -> (B, T, vocab) logits stub
    prompt = torch.tensor([[3, 4]])
    resp = torch.tensor([[5, 6]])
    pads = torch.full((1, 3), 7)
    short = torch.cat([prompt, resp], dim=1)
    padded = torch.cat([prompt, resp, pads], dim=1)

    lp_short = _response_logprob(net, short, 2, pad_token_id=7)
    lp_padded = _response_logprob(net, padded, 2, pad_token_id=7)
    assert torch.allclose(lp_short, lp_padded, atol=1e-6)

    # Without the mask, the pads ARE scored and the totals differ.
    lp_unmasked = _response_logprob(net, padded, 2)
    assert not torch.allclose(lp_short, lp_unmasked, atol=1e-4)


# ---------- reward-accuracy extras ----------


def test_dpo_step_emits_reward_metrics_in_extra(tmp_path, monkeypatch):
    """Every emitted NNEvaluationDataPoint.extra must carry the three
    implicit DPO reward diagnostics — reward_chosen, reward_rejected,
    and reward_accuracy — with reward_accuracy a valid fraction in
    [0, 1]."""
    monkeypatch.chdir(tmp_path)
    set_seed(0)
    tokenizer = _make_tokenizer(tmp_path)
    ref_model = _make_model(tokenizer)
    policy = _make_model(tokenizer)
    policy.net.load_state_dict(ref_model.net.state_dict())

    loader = _preference_loader(tokenizer, n_pairs=8, batch_size=2)
    step_fn = dpo_train_step_factory(ref_model, beta=0.1, pad_token_id=1)
    run = policy.train(
        params=NNTrainParams(
            n_epochs=3,
            train_loader=loader,
            optim=NNOptimParams(
                name=Optims.ADAM,
                max_lr=5e-3,
                momentum=(0.9, 0.999),
                weight_decay=0.0,
            ),
            scheduler=NNSchedulerParams(
                min_lr=1e-7,
                factor=0.5,
                patience=10,
                cooldown=1,
                threshold=1e-3,
            ),
        ),
        train_step_fn=step_fn,
    )

    assert len(run.idps) > 0
    for idp in run.idps:
        extra = idp.train_edp.extra
        assert (idp.train_edp.accuracy, idp.train_edp.f1, idp.train_edp.precision, idp.train_edp.recall) == (
            None,
            None,
            None,
            None,
        )
        assert "reward_chosen" in extra
        assert "reward_rejected" in extra
        assert "reward_accuracy" in extra
        assert isinstance(extra["reward_chosen"], float)
        assert isinstance(extra["reward_rejected"], float)
        assert isinstance(extra["reward_accuracy"], float)
        assert 0.0 <= extra["reward_accuracy"] <= 1.0


def test_dpo_reward_accuracy_increases_with_training(tmp_path, monkeypatch):
    """DPO should learn to rank chosen above rejected: the mean
    reward_accuracy (fraction of the batch whose implicit chosen reward
    exceeds the rejected reward) of the last epoch must exceed that of
    the first epoch. reward_accuracy starts at 0.0 on the very first
    batch (policy==ref -> all implicit rewards are 0 -> strict > yields
    0.0), then climbs as DPO learns to rank chosen above rejected — so
    the first-EPOCH mean is already non-zero by the time epoch 0 ends.
    We assert the last-epoch mean exceeds the first-epoch mean."""
    monkeypatch.chdir(tmp_path)
    set_seed(0)
    tokenizer = _make_tokenizer(tmp_path)
    ref_model = _make_model(tokenizer)
    policy = _make_model(tokenizer)
    policy.net.load_state_dict(ref_model.net.state_dict())

    # Larger pair count + finer batch granularity keeps the per-epoch
    # reward_accuracy mean stable enough for the increase assertion.
    loader = _preference_loader(tokenizer, n_pairs=16, batch_size=4)
    step_fn = dpo_train_step_factory(ref_model, beta=0.1, pad_token_id=1)
    run = policy.train(
        params=NNTrainParams(
            n_epochs=12,
            train_loader=loader,
            optim=NNOptimParams(
                name=Optims.ADAM,
                max_lr=5e-3,
                momentum=(0.9, 0.999),
                weight_decay=0.0,
            ),
            scheduler=NNSchedulerParams(
                min_lr=1e-7,
                factor=0.5,
                patience=10,
                cooldown=1,
                threshold=1e-3,
            ),
        ),
        train_step_fn=step_fn,
    )

    by_epoch: dict[int, list[float]] = {}
    for idp in run.idps:
        by_epoch.setdefault(idp.epoch_idx, []).append(idp.train_edp.extra["reward_accuracy"])

    first_epoch = min(by_epoch)
    last_epoch = max(by_epoch)
    first_mean = sum(by_epoch[first_epoch]) / len(by_epoch[first_epoch])
    last_mean = sum(by_epoch[last_epoch]) / len(by_epoch[last_epoch])
    assert last_mean > first_mean, (
        f"DPO reward_accuracy did not increase: epoch {first_epoch} mean {first_mean:.4f} "
        f"vs epoch {last_epoch} mean {last_mean:.4f}"
    )


def test_dpo_reward_chosen_exceeds_rejected_after_training(tmp_path, monkeypatch):
    """The core DPO semantic: after training, the policy assigns a
    higher mean implicit reward to chosen responses than to rejected
    ones. We train long enough for the chosen-minus-rejected margin to
    open up, then assert the mean reward_chosen across the last
    epoch's idps exceeds the mean reward_rejected."""
    monkeypatch.chdir(tmp_path)
    set_seed(0)
    tokenizer = _make_tokenizer(tmp_path)
    ref_model = _make_model(tokenizer)
    policy = _make_model(tokenizer)
    policy.net.load_state_dict(ref_model.net.state_dict())

    loader = _preference_loader(tokenizer, n_pairs=16, batch_size=4)
    step_fn = dpo_train_step_factory(ref_model, beta=0.1, pad_token_id=1)
    run = policy.train(
        params=NNTrainParams(
            n_epochs=12,
            train_loader=loader,
            optim=NNOptimParams(
                name=Optims.ADAM,
                max_lr=5e-3,
                momentum=(0.9, 0.999),
                weight_decay=0.0,
            ),
            scheduler=NNSchedulerParams(
                min_lr=1e-7,
                factor=0.5,
                patience=10,
                cooldown=1,
                threshold=1e-3,
            ),
        ),
        train_step_fn=step_fn,
    )

    by_epoch: dict[int, list[tuple[float, float]]] = {}
    for idp in run.idps:
        extra = idp.train_edp.extra
        by_epoch.setdefault(idp.epoch_idx, []).append((extra["reward_chosen"], extra["reward_rejected"]))

    last_epoch = max(by_epoch)
    last_pairs = by_epoch[last_epoch]
    mean_chosen = sum(rc for rc, _ in last_pairs) / len(last_pairs)
    mean_rejected = sum(rr for _, rr in last_pairs) / len(last_pairs)
    assert mean_chosen > mean_rejected, (
        f"DPO did not learn to prefer chosen over rejected: last-epoch mean reward_chosen "
        f"{mean_chosen:.4f} vs mean reward_rejected {mean_rejected:.4f}"
    )


def test_dpo_reward_accuracy_matches_manual_computation(tmp_path, monkeypatch):
    """The reward_accuracy emitted in extra must equal a manual
    computation of β·(logπ_θ − logπ_ref) ranked chosen vs rejected,
    using the policy's PRE-step weights — the step computes its policy
    log-probs before finalize_step mutates the weights, so the emitted
    metric reflects the same pre-step state."""
    from nnx.nn.nn_model import TrainStepContext
    from nnx.paradigms.dpo import _response_logprob

    monkeypatch.chdir(tmp_path)
    set_seed(0)
    tokenizer = _make_tokenizer(tmp_path)
    ref_model = _make_model(tokenizer)
    policy = _make_model(tokenizer)
    policy.net.load_state_dict(ref_model.net.state_dict())

    beta = 0.1
    pad_token_id = 1
    loader = _preference_loader(tokenizer, n_pairs=4, batch_size=4)
    prompt_ids, chosen_ids, rejected_ids = next(iter(loader))

    prompt_len = prompt_ids.shape[1]
    chosen_seq = torch.cat([prompt_ids, chosen_ids], dim=1)
    rejected_seq = torch.cat([prompt_ids, rejected_ids], dim=1)

    # The factory freezes the reference and pins it to eval — call it
    # first so the manual ref log-probs are computed under the same
    # (eval, no-grad) state the step uses.
    step_fn = dpo_train_step_factory(ref_model, beta=beta, pad_token_id=pad_token_id)

    # Mirror the step's exact log-prob computation under the PRE-step
    # policy weights (policy.net.train() + zero_grad, matching step()).
    policy.net.train()
    policy.net.zero_grad()
    policy_chosen_logp = _response_logprob(policy.net, chosen_seq, prompt_len, pad_token_id=pad_token_id)
    policy_rejected_logp = _response_logprob(policy.net, rejected_seq, prompt_len, pad_token_id=pad_token_id)
    with torch.no_grad():
        ref_chosen_logp = _response_logprob(ref_model.net, chosen_seq, prompt_len, pad_token_id=pad_token_id)
        ref_rejected_logp = _response_logprob(ref_model.net, rejected_seq, prompt_len, pad_token_id=pad_token_id)

    reward_chosen = beta * (policy_chosen_logp.detach() - ref_chosen_logp)
    reward_rejected = beta * (policy_rejected_logp.detach() - ref_rejected_logp)
    expected_reward_accuracy = float((reward_chosen > reward_rejected).float().mean())

    # Run the actual step on the same batch. The step mutates the policy
    # via optimizer.step, but its emitted reward_accuracy was computed
    # from the PRE-step policy log-probs above.
    optimizer = torch.optim.Adam(policy.net.parameters(), lr=5e-3)
    ctx = TrainStepContext(
        model=policy,
        batch=(prompt_ids, chosen_ids, rejected_ids),
        optimizer=optimizer,
        scaler=None,
        grad_clip_norm=None,
        extra_metrics=None,
        accumulate_grad_batches=1,
        batch_idx=0,
        epoch_idx=0,
    )
    edp = step_fn(ctx)

    assert edp.extra["reward_accuracy"] == pytest.approx(expected_reward_accuracy)
    # reward_chosen/rejected are batch means of the same manual tensors.
    assert edp.extra["reward_chosen"] == pytest.approx(float(reward_chosen.mean()))
    assert edp.extra["reward_rejected"] == pytest.approx(float(reward_rejected.mean()))


# ---------- the reference runs in eval mode at every step ----------


def _dpo_fit(policy: GenerativeNNModel, loader, step_fn, callbacks=()) -> None:
    policy.train(
        params=NNTrainParams(
            n_epochs=2,
            train_loader=loader,
            optim=NNOptimParams(name=Optims.SGD, max_lr=0.05, momentum=0.0, weight_decay=0.0),
        ),
        callbacks=list(callbacks),
        train_step_fn=step_fn,
    )


def test_every_reference_forward_runs_in_eval_mode(tmp_path, monkeypatch):
    """A dropout reference that a callback switches to train mode is put
    back in eval mode before every forward: its log-probs equal its
    eval-mode ones at every step. (A reference under the policy's net,
    which its ``net.train()`` would reach, is refused: see below.)"""
    monkeypatch.chdir(tmp_path)
    set_seed(0)
    tokenizer = _make_tokenizer(tmp_path)
    ref_model = _make_model(tokenizer, resid_dropout=0.5)
    policy = _make_model(tokenizer)
    step_fn = dpo_train_step_factory(ref_model, beta=0.1, pad_token_id=1)
    seen = record_forward_modes(ref_model.net)
    loader = _preference_loader(tokenizer, n_pairs=4, batch_size=2)
    _dpo_fit(policy, loader, step_fn, [TrainModeAtEpochStart(ref_model.net)])
    assert seen == [(False, True)] * 8  # 2 epochs x 2 batches x (chosen, rejected)


def test_a_reference_left_in_eval_mode_is_not_switched_again(tmp_path, monkeypatch):
    """The per-step re-pin only acts on a reference that left eval mode."""
    monkeypatch.chdir(tmp_path)
    set_seed(0)
    tokenizer = _make_tokenizer(tmp_path)
    ref_model = _make_model(tokenizer, resid_dropout=0.5)
    ref_model.net.eval()  # building the step leaves the reference's mode alone
    policy = _make_model(tokenizer)
    step_fn = dpo_train_step_factory(ref_model, beta=0.1, pad_token_id=1)
    switches = record_mode_switches(monkeypatch, ref_model.net)
    _dpo_fit(policy, _preference_loader(tokenizer, n_pairs=4, batch_size=2), step_fn)
    assert switches == [] and not ref_model.net.training


# ---------- the reference stays apart from the policy's net ----------


def test_the_run_freezes_the_reference_not_building_the_step(tmp_path, monkeypatch):
    """Building the step leaves the reference alone (it cannot yet tell it
    apart from the policy's net); the run freezes it and puts it in eval
    mode once it has checked that."""
    monkeypatch.chdir(tmp_path)
    set_seed(0)
    tokenizer = _make_tokenizer(tmp_path)
    ref_model = _make_model(tokenizer, resid_dropout=0.5)
    policy = _make_model(tokenizer)
    step_fn = dpo_train_step_factory(ref_model, beta=0.1, pad_token_id=1)
    assert all(p.requires_grad for p in ref_model.net.parameters()) and ref_model.net.training
    _dpo_fit(policy, _preference_loader(tokenizer, n_pairs=4, batch_size=2), step_fn)
    # The freeze stays; the reference's train mode is given back after each forward (it was training before).
    assert not any(p.requires_grad for p in ref_model.net.parameters()) and ref_model.net.training


def test_a_run_gives_the_reference_back_its_mixed_modes(tmp_path, monkeypatch):
    """The reference is in eval mode around its forwards only: a reference
    with mixed modes before the run has the same modes after it."""
    monkeypatch.chdir(tmp_path)
    set_seed(0)
    tokenizer = _make_tokenizer(tmp_path)
    ref_model = _make_model(tokenizer, resid_dropout=0.5)
    ref_model.net.train()
    list(ref_model.net.modules())[3].eval()  # a mixed tree
    modes = [m.training for m in ref_model.net.modules()]
    assert True in modes and False in modes
    policy = _make_model(tokenizer)
    step_fn = dpo_train_step_factory(ref_model, beta=0.1, pad_token_id=1)
    _dpo_fit(policy, _preference_loader(tokenizer, n_pairs=4, batch_size=2), step_fn)
    assert [m.training for m in ref_model.net.modules()] == modes


def test_a_separate_reference_trains_as_one_frozen_before_the_step_was_built(tmp_path):
    """A reference apart from the policy trains bit-for-bit as one frozen
    and put in eval mode before the step was built (the factory's old
    state)."""
    tokenizer = _make_tokenizer(tmp_path)
    trained = []
    for by_hand in (False, True):
        set_seed(0)
        policy = _make_model(tokenizer, resid_dropout=0.3)
        ref_model = copy.deepcopy(policy)
        if by_hand:
            ref_model.net.eval().requires_grad_(False)
        step_fn = dpo_train_step_factory(ref_model, beta=0.1, pad_token_id=1)
        (tmp_path / str(by_hand)).mkdir()
        with pytest.MonkeyPatch.context() as mp:
            mp.chdir(tmp_path / str(by_hand))
            _dpo_fit(policy, _preference_loader(tokenizer, n_pairs=4, batch_size=2), step_fn)
        # Frozen, and in the mode it came with (train for the fresh reference, eval for the hand-set one).
        assert not any(p.requires_grad for p in ref_model.net.parameters()) and ref_model.net.training is not by_hand
        trained.append({**policy.net.state_dict(), **{f"r.{k}": v for k, v in ref_model.net.state_dict().items()}})
    assert trained[0].keys() == trained[1].keys()
    assert all(torch.equal(trained[0][k], trained[1][k]) for k in trained[0])


# How the reference sits against the policy's net, and what the refusal says.
_MISPLACED_REFERENCE = {
    "is_policy": r"DPO reference model must not be part of model\.net \(it is model\.net itself\): freezing it "
    r"would freeze the network being trained",
    "nested": r"DPO reference model must not be part of model\.net \(it is model\.net\._dpo_reference\): the "
    r"optimizer would train it with the net",
    "shares_one": r"DPO reference model shares parameters with model\.net \(e\.g\. norm_out\.weight\): it must be "
    r"kept apart",
}


@pytest.mark.parametrize("layout", list(_MISPLACED_REFERENCE))
def test_a_reference_in_or_sharing_the_policys_net_is_refused_before_any_freeze(layout, tmp_path, monkeypatch):
    """A reference that is the policy, lies inside its net or shares one of
    its parameters is refused before anything is frozen or run: freezing it
    would freeze (part of) the policy, so ``train()`` blamed ``freeze('*')``
    or silently trained fewer parameters."""
    monkeypatch.chdir(tmp_path)
    set_seed(0)
    tokenizer = _make_tokenizer(tmp_path)
    policy = _make_model(tokenizer)
    ref_model = policy if layout == "is_policy" else _make_model(tokenizer)
    if layout == "nested":
        policy.net.add_module("_dpo_reference", ref_model.net)
    elif layout == "shares_one":
        ref_model.net.norm_out.weight = policy.net.norm_out.weight
    before = {k: v.clone() for k, v in policy.net.state_dict().items()}
    step_fn = dpo_train_step_factory(ref_model, beta=0.1, pad_token_id=1)
    assert all(p.requires_grad for p in policy.net.parameters()) and policy.net.training  # building froze nothing
    forwards: list[int] = []
    ref_model.net.register_forward_hook(lambda *_: forwards.append(1))
    with pytest.raises(ValueError, match=_MISPLACED_REFERENCE[layout]) as caught:
        _dpo_fit(policy, _preference_loader(tokenizer, n_pairs=4, batch_size=2), step_fn)
    assert "copy.deepcopy" in str(caught.value)
    assert all(p.requires_grad for p in policy.net.parameters())
    assert all(torch.equal(v, before[k]) for k, v in policy.net.state_dict().items())
    assert forwards == []


def test_the_factory_refuses_a_reference_that_is_not_a_model():
    """The reference is left alone until the first step, but a value with no
    ``net`` module is still refused when the step is built."""
    with pytest.raises(TypeError, match="dpo_train_step_factory needs an NNModel reference"):
        dpo_train_step_factory(torch.nn.Linear(2, 2), beta=0.1)  # type: ignore[arg-type]


# ---------- a response with no valid token is refused before any update ----------


@pytest.mark.parametrize("side", ["chosen", "rejected"])
def test_a_fully_padded_response_is_refused_before_any_update(side, tmp_path, monkeypatch):
    """A response whose every position is the pad id scores exactly 0 with no
    gradient, yet it entered the batch mean as a preference pair. The batch
    is refused, naming its row, before the policy changes."""
    monkeypatch.chdir(tmp_path)
    set_seed(0)
    tokenizer = _make_tokenizer(tmp_path)
    ref_model = _make_model(tokenizer)
    policy = _make_model(tokenizer)
    step_fn = dpo_train_step_factory(ref_model, beta=0.1, pad_token_id=1)
    prompts = torch.tensor([[5, 6], [5, 6]])
    chosen = torch.tensor([[7, 8], [1, 1]]) if side == "chosen" else torch.tensor([[7, 8], [9, 10]])
    rejected = torch.tensor([[9, 10], [11, 12]]) if side == "chosen" else torch.tensor([[9, 10], [1, 1]])
    loader = DataLoader(TensorDataset(prompts, chosen, rejected), batch_size=2, shuffle=False)
    before = {k: v.clone() for k, v in policy.net.state_dict().items()}

    with pytest.raises(ValueError, match=rf"DPO {side} response of batch row 1 has no valid tokens"):
        _dpo_fit(policy, loader, step_fn)

    assert all(torch.equal(v, before[k]) for k, v in policy.net.state_dict().items())


def test_a_response_with_one_valid_token_still_trains(tmp_path, monkeypatch):
    """The refusal is for a response with no valid token at all: a single
    valid token is scored and the step runs."""
    monkeypatch.chdir(tmp_path)
    set_seed(0)
    tokenizer = _make_tokenizer(tmp_path)
    ref_model = _make_model(tokenizer)
    policy = _make_model(tokenizer)
    step_fn = dpo_train_step_factory(ref_model, beta=0.1, pad_token_id=1)
    prompts = torch.tensor([[5, 6], [5, 6]])
    chosen = torch.tensor([[7, 8], [9, 1]])
    rejected = torch.tensor([[9, 10], [11, 1]])
    loader = DataLoader(TensorDataset(prompts, chosen, rejected), batch_size=2, shuffle=False)
    _dpo_fit(policy, loader, step_fn)


# ---------- prompt packing: the response follows the valid prompt ----------


def _pair_step(policy, ref_model, batch, **factory_kwargs):
    """One DPO step on ``batch`` (lr 0, so the policy does not move); returns the
    emitted :class:`NNEvaluationDataPoint`. Callers pass copies of the models."""
    from nnx.nn.nn_model import TrainStepContext

    step_fn = dpo_train_step_factory(ref_model, beta=0.1, pad_token_id=1, **factory_kwargs)
    ctx = TrainStepContext(
        model=policy,
        batch=batch,
        optimizer=torch.optim.SGD(policy.net.parameters(), lr=0.0),
        scaler=None,
        grad_clip_norm=None,
        extra_metrics=None,
        accumulate_grad_batches=1,
        batch_idx=0,
        epoch_idx=0,
    )
    return step_fn(ctx)


def test_prompt_packing_matches_an_unpadded_prompt(tmp_path, monkeypatch):
    """With prompt_packing=True a right-padded prompt scores its response exactly
    as the same row built with no padding: the response follows the valid prompt
    and the trailing pads cannot reach it. The default layout does not match,
    since the prompt's pads sit between prompt and response."""
    monkeypatch.chdir(tmp_path)
    tokenizer = _make_tokenizer(tmp_path)
    set_seed(0)
    policy = _make_model(tokenizer)
    set_seed(1)
    ref_model = _make_model(tokenizer)  # a different reference, so the rewards are not all zero
    # pad id 1 ("<pad>"); the responses are right-padded as the dataset pads them.
    padded = (torch.tensor([[5, 6, 1, 1]]), torch.tensor([[7, 8, 1]]), torch.tensor([[9, 10, 1]]))
    unpadded = (torch.tensor([[5, 6]]), torch.tensor([[7, 8]]), torch.tensor([[9, 10]]))

    def rewards(batch, **factory_kwargs):
        edp = _pair_step(copy.deepcopy(policy), copy.deepcopy(ref_model), batch, **factory_kwargs)
        return edp.extra["reward_chosen"], edp.extra["reward_rejected"]

    reference = rewards(unpadded, prompt_packing=True)
    assert rewards(padded, prompt_packing=True) == pytest.approx(reference, abs=1e-5)
    # Sensitivity: the padded layout, the default, scores the pads and does not match.
    assert rewards(padded, prompt_packing=False) != pytest.approx(reference, abs=1e-3)


def test_prompt_packing_is_the_default_and_false_keeps_the_legacy_layout(tmp_path, monkeypatch):
    """The default is the packed layout (keyword omitted == True); False keeps the legacy padded
    layout, whose loss and implicit rewards equal the _response_logprob values computed by hand."""
    from nnx.paradigms.dpo import _response_logprob

    monkeypatch.chdir(tmp_path)
    tokenizer = _make_tokenizer(tmp_path)
    set_seed(0)
    policy = _make_model(tokenizer)
    set_seed(1)
    ref_model = _make_model(tokenizer)
    loader = _preference_loader(tokenizer, n_pairs=4, batch_size=4)
    prompt_ids, chosen_ids, rejected_ids = next(iter(loader))
    prompt_len, beta = prompt_ids.shape[1], 0.1

    with torch.no_grad():
        pol = [
            _response_logprob(policy.net, torch.cat([prompt_ids, r], dim=1), prompt_len, pad_token_id=1)
            for r in (chosen_ids, rejected_ids)
        ]
        ref = [
            _response_logprob(ref_model.net, torch.cat([prompt_ids, r], dim=1), prompt_len, pad_token_id=1)
            for r in (chosen_ids, rejected_ids)
        ]
    expected_loss = -torch.nn.functional.logsigmoid(beta * ((pol[0] - pol[1]) - (ref[0] - ref[1]))).mean()
    expected_rewards = (float((beta * (pol[0] - ref[0])).mean()), float((beta * (pol[1] - ref[1])).mean()))

    batch = (prompt_ids, chosen_ids, rejected_ids)
    omitted = _pair_step(copy.deepcopy(policy), copy.deepcopy(ref_model), batch)
    packed = _pair_step(copy.deepcopy(policy), copy.deepcopy(ref_model), batch, prompt_packing=True)
    legacy = _pair_step(copy.deepcopy(policy), copy.deepcopy(ref_model), batch, prompt_packing=False)
    assert (omitted.loss, omitted.extra) == (packed.loss, packed.extra)  # the default is the packed layout
    assert legacy.loss == pytest.approx(float(expected_loss), abs=1e-6)
    assert (legacy.extra["reward_chosen"], legacy.extra["reward_rejected"]) == pytest.approx(expected_rewards, abs=1e-6)


@pytest.mark.parametrize("flag", [1, 0, "yes", None])
def test_dpo_refuses_a_prompt_packing_that_is_not_a_bool(flag, tmp_path):
    """prompt_packing selects the layout, so anything but a bool is refused when
    the step is built, before a truthy 1 or a string silently picks one."""
    ref_model = _make_model(_make_tokenizer(tmp_path))
    with pytest.raises(ValueError, match="prompt_packing"):
        dpo_train_step_factory(ref_model, pad_token_id=1, prompt_packing=flag)  # type: ignore[arg-type]


def test_prompt_packing_refuses_a_prompt_with_no_valid_token(tmp_path, monkeypatch):
    """Packed, a row whose prompt is all pad would start its response at position 0
    with nothing to predict it from. The batch is refused, naming the row, before
    any freeze or update."""
    monkeypatch.chdir(tmp_path)
    set_seed(0)
    tokenizer = _make_tokenizer(tmp_path)
    ref_model = _make_model(tokenizer)
    policy = _make_model(tokenizer)
    prompts = torch.tensor([[5, 6], [1, 1]])
    chosen = torch.tensor([[7, 8], [9, 1]])
    rejected = torch.tensor([[9, 10], [11, 1]])
    loader = DataLoader(TensorDataset(prompts, chosen, rejected), batch_size=2, shuffle=False)
    before = {k: v.clone() for k, v in policy.net.state_dict().items()}
    step_fn = dpo_train_step_factory(ref_model, beta=0.1, pad_token_id=1, prompt_packing=True)

    with pytest.raises(ValueError, match=r"DPO prompt of batch row 1 has no valid tokens"):
        _dpo_fit(policy, loader, step_fn)

    assert all(torch.equal(v, before[k]) for k, v in policy.net.state_dict().items())
    assert all(p.requires_grad for p in ref_model.net.parameters())


def test_the_unpacked_layout_trains_on_a_prompt_with_no_valid_token(tmp_path, monkeypatch):
    """docs/dpo.md says only packed prompts refuse an all-pad prompt. With
    prompt_packing=False the same batch trains: the row keeps its pad-only prompt
    columns and the policy weights change."""
    monkeypatch.chdir(tmp_path)
    set_seed(0)
    tokenizer = _make_tokenizer(tmp_path)
    ref_model = _make_model(tokenizer)
    policy = _make_model(tokenizer)
    prompts = torch.tensor([[5, 6], [1, 1]])
    chosen = torch.tensor([[7, 8], [9, 1]])
    rejected = torch.tensor([[9, 10], [11, 1]])
    loader = DataLoader(TensorDataset(prompts, chosen, rejected), batch_size=2, shuffle=False)
    before = {k: v.clone() for k, v in policy.net.state_dict().items()}
    step_fn = dpo_train_step_factory(ref_model, beta=0.1, pad_token_id=1, prompt_packing=False)

    _dpo_fit(policy, loader, step_fn)

    assert any(not torch.equal(v, before[k]) for k, v in policy.net.state_dict().items())


# ---------- a batch that is not (prompt, chosen, rejected) is refused before any forward (FIX-164) ----------


def test_an_unpaired_batch_is_refused_before_any_freeze_or_forward(tmp_path, monkeypatch):
    """FIX-164: a (prompt, completion, label) batch passed the 3-tuple check and
    then failed inside torch.cat with a RuntimeError. It is refused, naming the
    1-D third entry, before the reference is frozen or the policy runs."""
    monkeypatch.chdir(tmp_path)
    set_seed(0)
    tokenizer = _make_tokenizer(tmp_path)
    ref_model = _make_model(tokenizer)
    policy = _make_model(tokenizer)
    batch = (torch.tensor([[5, 6], [5, 6]]), torch.tensor([[7, 8], [9, 10]]), torch.tensor([True, False]))
    before = {k: v.clone() for k, v in policy.net.state_dict().items()}

    with pytest.raises(
        ValueError,
        match=r"rejected_ids is a 1-D torch\.bool tensor of shape \(2,\); a 1-D third entry is an unpaired "
        r"\(prompt, completion, label\) batch",
    ):
        _pair_step(policy, ref_model, batch)

    assert all(torch.equal(v, before[k]) for k, v in policy.net.state_dict().items())
    assert all(p.requires_grad for p in ref_model.net.parameters())


@pytest.mark.parametrize(
    ("batch", "message"),
    [
        (
            (torch.tensor([[5.0, 6.0]]), torch.tensor([[7, 8]]), torch.tensor([[9, 10]])),
            r"prompt_ids is a 2-D torch\.float32 tensor of shape \(1, 2\)$",
        ),
        (
            (torch.tensor([[5, 6]]), torch.tensor([[[7, 8]]]), torch.tensor([[9, 10]])),
            r"chosen_ids is a 3-D torch\.int64 tensor of shape \(1, 1, 2\)$",
        ),
        (
            (torch.tensor([[5, 6]]), torch.tensor([[7, 8]]), torch.tensor([[9, 10]], dtype=torch.int32)),
            r"rejected_ids is a 2-D torch\.int32 tensor of shape \(1, 2\)$",
        ),
        (
            (torch.tensor([[5, 6], [5, 6]]), torch.tensor([[7, 8]]), torch.tensor([[9, 10], [11, 12]])),
            r"same number of rows in prompt_ids, chosen_ids and rejected_ids; got 2, 1 and 2$",
        ),
    ],
    ids=["float-prompt", "3d-chosen", "int32-rejected", "row-mismatch"],
)
def test_a_malformed_preference_batch_is_refused_by_name(batch, message, tmp_path, monkeypatch):
    """FIX-164: each entry must be a 2-D torch.long tensor and the three must
    have the same number of rows; anything else is refused with ValueError."""
    monkeypatch.chdir(tmp_path)
    tokenizer = _make_tokenizer(tmp_path)
    with pytest.raises(ValueError, match=message):
        _pair_step(_make_model(tokenizer), _make_model(tokenizer), batch)


# ---------- the public response log-prob helper (FEAT-180) ----------

# Row 0 has no padding; row 1 a padded prompt and a padded response; row 2 a pad inside its response.
_LP_PROMPTS = torch.tensor([[5, 6, 7], [5, 1, 1], [8, 9, 10]])
_LP_RESPONSES = torch.tensor([[11, 12, 13], [14, 1, 1], [15, 1, 16]])


@pytest.mark.parametrize("prompt_packing", [True, False])
@pytest.mark.parametrize("pad_token_id", [1, None])
def test_response_logprobs_equals_the_private_helper(prompt_packing, pad_token_id, tmp_path):
    """FEAT-180: the public helper returns exactly what the DPO step computes."""
    from nnx.paradigms.dpo import _response_logprobs, response_logprobs

    set_seed(0)
    net = _make_model(_make_tokenizer(tmp_path)).net.eval()
    prompts = _LP_PROMPTS if pad_token_id is not None or not prompt_packing else _LP_PROMPTS[:1]
    responses = _LP_RESPONSES[: prompts.shape[0]]
    with torch.no_grad():
        public = response_logprobs(net, prompts, responses, pad_token_id, prompt_packing=prompt_packing)
        private = _response_logprobs(net, prompts, responses, pad_token_id=pad_token_id, prompt_packing=prompt_packing)
    assert public.shape == (prompts.shape[0],)
    assert torch.equal(public, private)


@pytest.mark.parametrize("prompt_packing", [True, False])
def test_per_token_response_logprobs_are_masked_and_sum_to_the_summed_ones(prompt_packing, tmp_path):
    """FEAT-180: per_token=True returns (B, T_r) log-probs aligned with the
    response columns, 0 on pads, whose row sums equal the summed output."""
    from nnx.paradigms.dpo import response_logprobs

    set_seed(0)
    net = _make_model(_make_tokenizer(tmp_path)).net.eval()
    with torch.no_grad():
        token_logps, mask = response_logprobs(
            net, _LP_PROMPTS, _LP_RESPONSES, 1, prompt_packing=prompt_packing, per_token=True
        )
        summed = response_logprobs(net, _LP_PROMPTS, _LP_RESPONSES, 1, prompt_packing=prompt_packing)
        # Row 0 is unpadded: score it by hand on [prompt | response].
        log_probs = torch.log_softmax(net(torch.cat([_LP_PROMPTS[:1], _LP_RESPONSES[:1]], dim=1)), dim=-1)
    by_hand = log_probs[0, 2:5].gather(-1, _LP_RESPONSES[0].unsqueeze(-1)).squeeze(-1)

    assert token_logps.shape == mask.shape == _LP_RESPONSES.shape
    assert torch.equal(mask, _LP_RESPONSES != 1)
    assert torch.all(token_logps[~mask] == 0)
    torch.testing.assert_close(token_logps.sum(dim=1), summed, rtol=0.0, atol=1e-6)
    torch.testing.assert_close(token_logps[0], by_hand, rtol=0.0, atol=1e-6)


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"net": torch.nn.Linear(2, 2).weight}, TypeError, r"needs a torch\.nn\.Module net"),
        (
            {"response_ids": torch.tensor([True, False])},
            ValueError,
            r"response_ids to be a 2-D torch\.long tensor of token ids, got a 1-D torch\.bool tensor of shape \(2,\)",
        ),
        (
            {"prompt_ids": torch.tensor([[5.0, 6.0], [5.0, 6.0]])},
            ValueError,
            r"prompt_ids to be a 2-D torch\.long tensor",
        ),
        ({"prompt_ids": torch.tensor([[5, 6]])}, ValueError, r"same number of rows, got 1 and 2"),
        ({"prompt_ids": torch.zeros(2, 0, dtype=torch.long)}, ValueError, r"at least one prompt column"),
        ({"pad_token_id": -1}, ValueError, r"pad_token_id"),
        ({"per_token": 1}, ValueError, r"per_token to be a bool"),
        ({"prompt_packing": "yes"}, ValueError, r"prompt_packing to be a bool"),
        ({"prompt_ids": torch.tensor([[5, 6], [1, 1]])}, ValueError, r"DPO prompt of batch row 1 has no valid tokens"),
    ],
    ids=[
        "net",
        "1d-response",
        "float-prompt",
        "rows",
        "no-prompt-column",
        "pad",
        "per-token",
        "packing",
        "empty-prompt",
    ],
)
def test_response_logprobs_refuses_malformed_arguments(kwargs, error, message, tmp_path):
    """FEAT-180: every argument is checked before the forward."""
    from nnx.paradigms.dpo import response_logprobs

    arguments = {
        "net": _make_model(_make_tokenizer(tmp_path)).net,
        "prompt_ids": torch.tensor([[5, 6], [5, 6]]),
        "response_ids": torch.tensor([[7, 8], [9, 1]]),
        "pad_token_id": 1,
        "prompt_packing": True,
        "per_token": False,
    }
    arguments.update(kwargs)
    with pytest.raises(error, match=message):
        response_logprobs(**arguments)


def test_response_logprobs_is_exported():
    """FEAT-180: one function behind the three import paths."""
    import nnx
    import nnx.paradigms
    from nnx.paradigms.dpo import response_logprobs

    assert nnx.response_logprobs is nnx.paradigms.response_logprobs is response_logprobs
    assert "response_logprobs" in nnx.__all__ and "response_logprobs" in nnx.paradigms.__all__


# ---------- the DPO loss family as an objective (FEAT-181) ----------


def _objective_fit(policy, loader, objective, *, n_epochs=2, accumulate=1, lr=0.05):
    return policy.train(
        params=NNTrainParams(
            n_epochs=n_epochs,
            seed=0,
            overwrite_existing=True,
            train_loader=loader,
            optim=NNOptimParams(
                name=Optims.SGD, max_lr=lr, momentum=0.0, weight_decay=0.0, accumulate_grad_batches=accumulate
            ),
        ),
        objective=objective,
    )


def _objective_result(objective, policy, batch):
    from nnx.objectives import ObjectiveContext

    return objective(ObjectiveContext(model=policy, batch=batch, epoch_idx=0, batch_idx=0))


def _formula_losses(pc, pr, rc, rr, lc, lr, *, loss_type, beta=0.1, eps=0.0, gamma=0.5, alpha=0.0):
    """The per-row losses of the roadmap study's preference core, written out
    independently of nnx (TRL 1.19's formulas; cDPO and RPO as in their papers)."""
    import torch.nn.functional as F

    nll_c = -pc / lc
    if loss_type == "simpo":
        return -F.logsigmoid(beta * (pc / lc - pr / lr) - gamma)
    if loss_type == "orpo":
        ac, ar = pc / lc, pr / lr
        log1mexp = lambda x: torch.log(-torch.expm1(x.clamp(max=-1e-7)))  # noqa: E731
        return nll_c - beta * F.logsigmoid((ac - ar) - (log1mexp(ac) - log1mexp(ar)))
    cl, rl = pc - rc, pr - rr
    if loss_type in ("ipo", "sigmoid_norm"):
        cl, rl = cl / lc, rl / lr
    h = beta * (cl - rl)
    loss = {
        "sigmoid": lambda: -(1 - eps) * F.logsigmoid(h) - eps * F.logsigmoid(-h),
        "sigmoid_norm": lambda: -F.logsigmoid(h),
        "robust": lambda: (-(1 - eps) * F.logsigmoid(h) + eps * F.logsigmoid(-h)) / (1 - 2 * eps),
        "ipo": lambda: ((cl - rl) - 1 / (2 * beta)) ** 2,
        "hinge": lambda: torch.relu(1 - h),
    }[loss_type]()
    return loss + alpha * nll_c


def test_dpo_objective_sigmoid_trains_exactly_like_the_factory(tmp_path, monkeypatch):
    """FEAT-181: the default objective follows dpo_train_step_factory's
    trajectory: same weights after 2 epochs, within 1e-6."""
    from nnx import dpo_objective

    monkeypatch.chdir(tmp_path)
    tokenizer = _make_tokenizer(tmp_path)
    set_seed(0)
    base = _make_model(tokenizer)
    loader = _preference_loader(tokenizer, n_pairs=8, batch_size=4)

    by_factory, by_objective = copy.deepcopy(base), copy.deepcopy(base)
    factory_ref, objective_ref = copy.deepcopy(base), copy.deepcopy(base)
    by_factory.train(
        params=NNTrainParams(
            n_epochs=2,
            seed=0,
            overwrite_existing=True,
            train_loader=loader,
            optim=NNOptimParams(name=Optims.SGD, max_lr=0.05, momentum=0.0, weight_decay=0.0),
        ),
        train_step_fn=dpo_train_step_factory(factory_ref, beta=0.1, pad_token_id=1),
    )
    _objective_fit(by_objective, loader, dpo_objective(objective_ref, beta=0.1, pad_token_id=1))
    moved = False
    for key, value in by_factory.net.state_dict().items():
        torch.testing.assert_close(by_objective.net.state_dict()[key], value, rtol=0.0, atol=1e-6)
        moved = moved or not torch.equal(value, base.net.state_dict()[key])
    assert moved


@pytest.mark.parametrize(
    ("loss_type", "kwargs"),
    [
        ("sigmoid", {}),
        ("sigmoid", {"label_smoothing": 0.2}),
        ("hinge", {}),
        ("ipo", {}),
        ("robust", {"label_smoothing": 0.2}),
        ("sigmoid_norm", {}),
        ("sigmoid", {"rpo_alpha": 0.5}),
        ("simpo", {"beta": 2.0, "simpo_gamma": 0.5}),
        ("orpo", {}),
    ],
    ids=["sigmoid", "cdpo", "hinge", "ipo", "robust", "sigmoid_norm", "rpo", "simpo", "orpo"],
)
def test_dpo_objective_losses_follow_the_formulas(loss_type, kwargs, tmp_path):
    """FEAT-181: every loss type equals its formula, computed from separate
    chosen and rejected forwards (the objective stacks them in one)."""
    from nnx import dpo_objective
    from nnx.paradigms.dpo import _response_logprobs

    tokenizer = _make_tokenizer(tmp_path)
    set_seed(0)
    policy, ref_model = _make_model(tokenizer), _make_model(tokenizer)
    P, C, R = next(iter(_preference_loader(tokenizer, n_pairs=8, batch_size=8)))
    C = C[:, :5]  # chosen and rejected of different widths: the objective pads the narrower one
    reference_free = loss_type in ("simpo", "orpo")
    objective = dpo_objective(None if reference_free else ref_model, loss_type=loss_type, pad_token_id=1, **kwargs)
    objective.check_run(policy, optimizers={}, callbacks=[])
    result = _objective_result(objective, policy, (P, C, R))

    score = lambda net, Y: _response_logprobs(net, P, Y, pad_token_id=1, prompt_packing=True)  # noqa: E731
    with torch.no_grad():
        pc, pr = score(policy.net.eval(), C), score(policy.net, R)
        rc, rr = (None, None) if reference_free else (score(ref_model.net, C), score(ref_model.net, R))
    lc, lr = (C != 1).sum(1).float(), (R != 1).sum(1).float()
    beta = kwargs.get("beta", 0.1)
    expected = _formula_losses(
        pc,
        pr,
        rc,
        rr,
        lc,
        lr,
        loss_type=loss_type,
        beta=beta,
        eps=kwargs.get("label_smoothing", 0.0),
        gamma=kwargs.get("simpo_gamma", 0.5),
        alpha=kwargs.get("rpo_alpha", 0.0),
    ).mean()
    torch.testing.assert_close(torch.tensor(result.loss()), expected, rtol=0.0, atol=1e-6)
    assert [term.name for term in result.terms] == (
        ["preference", "rpo_nll"] if "rpo_alpha" in kwargs else ["preference"]
    )
    assert set(result.record.extra) == {"reward_chosen", "reward_rejected", "reward_accuracy", "reward_margin"}


def test_dpo_objective_runs_one_forward_per_model(tmp_path):
    """FEAT-181: the chosen and rejected responses are scored in one
    policy forward and one reference forward (the factory runs four)."""
    from nnx import dpo_objective

    tokenizer = _make_tokenizer(tmp_path)
    set_seed(0)
    policy, ref_model = _make_model(tokenizer), _make_model(tokenizer)
    calls = {"policy": [], "reference": []}
    policy.net.register_forward_hook(lambda m, i, o: calls["policy"].append(tuple(i[0].shape)))
    ref_model.net.register_forward_hook(lambda m, i, o: calls["reference"].append(tuple(i[0].shape)))
    objective = dpo_objective(ref_model, pad_token_id=1)
    objective.check_run(policy, optimizers={}, callbacks=[])
    _objective_result(objective, policy, next(iter(_preference_loader(tokenizer, n_pairs=4, batch_size=4))))
    assert calls == {"policy": [(8, 16)], "reference": [(8, 16)]}


def test_dpo_objective_accumulates_exactly(tmp_path, monkeypatch):
    """FEAT-181: two microbatches of 4 pairs under accumulate_grad_batches=2
    train exactly like one batch of 8 (the factory refuses accumulation)."""
    from nnx import dpo_objective

    monkeypatch.chdir(tmp_path)
    tokenizer = _make_tokenizer(tmp_path)
    set_seed(0)
    base = _make_model(tokenizer)
    P, C, R = next(iter(_preference_loader(tokenizer, n_pairs=8, batch_size=8)))
    split, whole = copy.deepcopy(base), copy.deepcopy(base)
    _objective_fit(
        split,
        DataLoader(TensorDataset(P, C, R), batch_size=4),
        dpo_objective(copy.deepcopy(base), pad_token_id=1),
        n_epochs=1,
        accumulate=2,
    )
    _objective_fit(
        whole,
        DataLoader(TensorDataset(P, C, R), batch_size=8),
        dpo_objective(copy.deepcopy(base), pad_token_id=1),
        n_epochs=1,
    )
    for key, value in whole.net.state_dict().items():
        torch.testing.assert_close(split.net.state_dict()[key], value, rtol=0.0, atol=1e-6)


def test_dpo_objective_trains_under_bfloat16(tmp_path, monkeypatch):
    """FEAT-181: a bf16 policy trains (the factory raises PrecisionUnsupportedError);
    the reference runs in its own precision and stays unchanged."""
    from nnx import PrecisionPolicy, dpo_objective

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
    before = {k: v.clone() for k, v in ref_model.net.state_dict().items()}
    run = _objective_fit(
        policy,
        _preference_loader(tokenizer, n_pairs=8, batch_size=4),
        dpo_objective(ref_model, pad_token_id=1),
        accumulate=2,
    )
    assert run is not None
    for key, value in ref_model.net.state_dict().items():
        assert torch.equal(value, before[key]), key
    assert not any(p.requires_grad for p in ref_model.net.parameters())


def test_dpo_objective_checkpoints_its_reference_once(tmp_path, monkeypatch):
    """FEAT-181: the reference is the component "dpo.reference", written once
    per run (FEAT-185 (#1233)); a reference-free loss registers none."""
    import os

    from nnx import ComponentRegistry, dpo_objective

    monkeypatch.chdir(tmp_path)
    tokenizer = _make_tokenizer(tmp_path)
    set_seed(0)
    policy, ref_model = _make_model(tokenizer), _make_model(tokenizer)
    objective = dpo_objective(ref_model, pad_token_id=1)
    assert ComponentRegistry.discover(objective).names == ("dpo.reference",)
    assert ComponentRegistry.discover(dpo_objective(loss_type="simpo", pad_token_id=1)).names == ()
    run = _objective_fit(policy, _preference_loader(tokenizer, n_pairs=4, batch_size=4), objective, n_epochs=1)
    assert os.path.isfile(os.path.join("runs", run.id, "components", "dpo.reference.pt"))


def test_a_reused_dpo_objective_records_each_rounds_reference(tmp_path, monkeypatch):
    """FIX-179: iterative DPO reuses one objective and sets reference := policy
    between rounds. Round 2's weights file holds round 2's digest, and a
    resume of round 2 with that reference is accepted."""
    import os

    from nnx import dpo_objective
    from nnx.reference_models import _state_digest

    monkeypatch.chdir(tmp_path)
    tokenizer = _make_tokenizer(tmp_path)
    set_seed(0)
    policy, ref_model = _make_model(tokenizer), _make_model(tokenizer)
    objective = dpo_objective(ref_model, pad_token_id=1)
    loader = _preference_loader(tokenizer, n_pairs=4, batch_size=4)
    round_1 = _state_digest(ref_model.net.state_dict())
    _objective_fit(policy, loader, objective, n_epochs=1)
    with torch.no_grad():
        ref_model.net.load_state_dict(policy.net.state_dict())
    run = _objective_fit(policy, loader, objective, n_epochs=1)
    round_2 = _state_digest(ref_model.net.state_dict())
    payload = torch.load(os.path.join("runs", run.id, "components", "dpo.reference.pt"), weights_only=True)
    assert round_2 != round_1
    assert payload["digest"] == _state_digest(payload["state_dict"]) == round_2
    resumed = policy.train(
        params=NNTrainParams(
            n_epochs=2,
            seed=0,
            overwrite_existing=True,
            train_loader=loader,
            resume_from_run_id=run.id,
            optim=NNOptimParams(name=Optims.SGD, max_lr=0.05, momentum=0.0, weight_decay=0.0),
        ),
        objective=dpo_objective(copy.deepcopy(ref_model), pad_token_id=1),
    )
    assert resumed.resume_status is not None and "dpo.reference" in resumed.resume_status.restored_components


def test_dpo_objective_refuses_a_reference_inside_the_policy_before_any_run(tmp_path, monkeypatch):
    from nnx import dpo_objective

    monkeypatch.chdir(tmp_path)
    tokenizer = _make_tokenizer(tmp_path)
    policy = _make_model(tokenizer)
    with pytest.raises(
        ValueError, match=r"the reference model must not be part of model\.net \(it is model\.net itself\)"
    ):
        _objective_fit(
            policy, _preference_loader(tokenizer, n_pairs=4, batch_size=4), dpo_objective(policy, pad_token_id=1)
        )
    assert all(p.requires_grad for p in policy.net.parameters())
    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        (
            {"loss_type": "kto"},
            ValueError,
            r"loss_type must be one of sigmoid, hinge, ipo, robust, sigmoid_norm, simpo, orpo, got 'kto'",
        ),
        (
            {"ref_model": None},
            TypeError,
            r"loss_type='sigmoid' needs an NNModel reference \(a model with a net\), got NoneType",
        ),
        ({"loss_type": "simpo"}, ValueError, r"loss_type='simpo' uses no reference model: pass ref_model=None"),
        ({"beta": 0.0}, ValueError, r"beta must be a finite positive number, got 0\.0"),
        ({"label_smoothing": 0.5}, ValueError, r"label_smoothing must be in \[0, 0\.5\), got 0\.5"),
        (
            {"loss_type": "ipo", "label_smoothing": 0.1},
            ValueError,
            r"label_smoothing applies to loss_type 'sigmoid' or 'robust' only, got 'ipo'",
        ),
        ({"rpo_alpha": -1.0}, ValueError, r"rpo_alpha must be a finite non-negative number, got -1\.0"),
        (
            {"ref_model": None, "loss_type": "orpo", "rpo_alpha": 1.0},
            ValueError,
            r"rpo_alpha does not apply to loss_type 'orpo'",
        ),
        ({"simpo_gamma": float("nan")}, ValueError, r"dpo_objective requires simpo_gamma to be finite >= 0, got nan"),
        ({"pad_token_id": -1}, ValueError, r"pad_token_id"),
        ({"prompt_packing": 1}, ValueError, r"prompt_packing to be a bool, got 1 of type int"),
    ],
    ids=[
        "loss",
        "no-ref",
        "ref-free",
        "beta",
        "smoothing",
        "smoothing-loss",
        "rpo",
        "rpo-orpo",
        "gamma",
        "pad",
        "packing",
    ],
)
def test_dpo_objective_refuses_bad_arguments(kwargs, error, message, tmp_path):
    from nnx import dpo_objective

    arguments = {"ref_model": _make_model(_make_tokenizer(tmp_path))} | kwargs
    with pytest.raises(error, match=message):
        dpo_objective(**arguments)


def test_dpo_objective_refuses_unequal_widths_without_a_pad_id(tmp_path):
    from nnx import dpo_objective

    tokenizer = _make_tokenizer(tmp_path)
    policy, ref_model = _make_model(tokenizer), _make_model(tokenizer)
    objective = dpo_objective(ref_model, prompt_packing=False)
    batch = (torch.tensor([[5, 6]]), torch.tensor([[7, 8, 9]]), torch.tensor([[7, 8]]))
    with pytest.raises(
        ValueError, match=r"needs pad_token_id when chosen_ids and rejected_ids have different widths \(3 and 2\)"
    ):
        _objective_result(objective, policy, batch)


def test_dpo_objective_spec_omits_defaults():
    """FEAT-181: the spec FIX-161 (#1180) records in the run id names loss_type and
    beta, and any other hyperparameter only when it is not at its default."""
    from nnx import dpo_objective

    assert dpo_objective(loss_type="simpo").spec() == {"loss_type": "simpo", "beta": 0.1}
    assert dpo_objective(loss_type="orpo", beta=0.2, pad_token_id=1, prompt_packing=False).spec() == {
        "loss_type": "orpo",
        "beta": 0.2,
        "pad_token_id": 1,
        "prompt_packing": False,
    }


def test_first_empty_row_names_the_row_and_the_reason():
    from nnx.paradigms.dpo import _first_empty_row

    assert _first_empty_row(torch.tensor([[2, 3], [1, 1]]), 1) == (1, "every position is the pad id 1")
    assert _first_empty_row(torch.tensor([[2, 3]]), 1) is None
    assert _first_empty_row(torch.zeros(2, 0, dtype=torch.long), None) == (0, "it is empty")


# --- FIX-218: a bidirectional net is refused wherever response tokens are scored ---


def _bidirectional(tokenizer: NNTokenizerParams) -> NNModel:
    """An ``NNModel`` whose TransformerNN is bidirectional (``GenerativeNNModel`` refuses to build one)."""
    net_params = dataclasses.replace(_make_model(tokenizer).net_params, causal=False)
    model_params = NNModelParams(net=Nets.TRANSFORMER, device=Devices.CPU, loss=Losses.CROSS_ENTROPY)
    return NNModel(net_params=net_params, params=model_params)


_BIDIRECTIONAL = (
    r"^{owner} scores each token from the tokens before it, which needs a causal net: {role} is bidirectional"
)


@pytest.mark.parametrize("role", ["policy", "reference"])
def test_dpo_objective_refuses_a_bidirectional_policy_or_reference(role, tmp_path, monkeypatch):
    from nnx import dpo_objective

    monkeypatch.chdir(tmp_path)
    tokenizer = _make_tokenizer(tmp_path)
    causal, bidirectional = _make_model(tokenizer), _bidirectional(tokenizer)
    policy, reference = (bidirectional, causal) if role == "policy" else (causal, bidirectional)
    named = "the policy" if role == "policy" else "the reference model"
    with pytest.raises(ValueError, match=_BIDIRECTIONAL.format(owner="dpo_objective", role=named)):
        _objective_fit(
            policy, _preference_loader(tokenizer, n_pairs=4, batch_size=4), dpo_objective(reference, pad_token_id=1)
        )
    assert all(p.requires_grad for p in reference.net.parameters())  # refused before the reference is frozen
    assert not (tmp_path / "runs").exists()


def test_the_dpo_factory_refuses_a_bidirectional_reference_and_policy(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    tokenizer = _make_tokenizer(tmp_path)
    owner = "dpo_train_step_factory"
    with pytest.raises(ValueError, match=_BIDIRECTIONAL.format(owner=owner, role="the reference model")):
        dpo_train_step_factory(_bidirectional(tokenizer), pad_token_id=1)  # when the step is built
    reference = _make_model(tokenizer)
    with pytest.raises(ValueError, match=_BIDIRECTIONAL.format(owner=owner, role="the policy")):
        _dpo_fit(  # at the first step, where the reference's placement is checked too
            _bidirectional(tokenizer),  # type: ignore[arg-type]
            _preference_loader(tokenizer, n_pairs=4, batch_size=4),
            dpo_train_step_factory(reference, pad_token_id=1),
        )
    assert all(p.requires_grad for p in reference.net.parameters())  # refused before the reference is frozen


def test_response_logprobs_refuses_a_bidirectional_net(tmp_path):
    from nnx import PromptTuner
    from nnx.paradigms.dpo import response_logprobs

    net = _bidirectional(_make_tokenizer(tmp_path)).net
    ids = torch.tensor([[2, 3, 4]])
    for scored in (net, PromptTuner(net, n_prompt_tokens=2)):
        with pytest.raises(ValueError, match=_BIDIRECTIONAL.format(owner="response_logprobs", role="net")):
            response_logprobs(scored, ids, ids, None)


class _LogitsDict(torch.nn.Module):
    """A language model whose forward returns ``{"logits": ...}``, not a tensor."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def forward(self, ids):
        return {"logits": self.inner(ids)}


def _dict_model(tokenizer):
    """``_make_model``'s net behind ``_LogitsDict``, read through a batch adapter's ``output()``."""
    from tests._adapter_outputs import Extract

    return NNModel(
        module=_LogitsDict(_make_model(tokenizer).net),
        params=NNModelParams(loss=Losses.CROSS_ENTROPY),
        batch_adapter=Extract("logits"),
    )


@pytest.mark.parametrize("mode", ["factory", "dpo_objective", "kto_objective"])
def test_the_policy_and_the_reference_are_scored_through_their_batch_adapters(mode, tmp_path, monkeypatch):
    from nnx import dpo_objective, kto_objective

    monkeypatch.chdir(tmp_path)
    tokenizer = _make_tokenizer(tmp_path)
    loader = _preference_loader(tokenizer, n_pairs=8, batch_size=4)
    if mode == "kto_objective":
        loader = [(prompt, chosen, torch.tensor([True, False, True, False])) for prompt, chosen, _ in loader]
    weights = []
    for make in (_make_model, _dict_model):
        set_seed(0)
        policy = make(tokenizer)
        set_seed(1)
        reference = make(tokenizer)
        fit = {"objective": None, "train_step_fn": None}
        if mode == "factory":
            fit["train_step_fn"] = dpo_train_step_factory(reference, pad_token_id=1)
        else:
            build = dpo_objective if mode == "dpo_objective" else kto_objective
            fit["objective"] = build(reference, pad_token_id=1)
        policy.train(
            params=NNTrainParams(
                n_epochs=1,
                seed=0,
                overwrite_existing=True,
                train_loader=loader,
                optim=NNOptimParams(name=Optims.SGD, max_lr=0.05, momentum=0.0, weight_decay=0.0),
            ),
            **fit,
        )
        weights.append(getattr(policy.net, "inner", policy.net).state_dict())
    plain, adapted = weights
    for key, value in plain.items():
        torch.testing.assert_close(adapted[key], value, rtol=0.0, atol=1e-6)


@pytest.mark.parametrize("prompt_packing", [True, False])
def test_a_net_that_bans_its_pad_token_scores_padded_rows(prompt_packing, tmp_path):
    """A pad logit of -inf leaves the scored tokens finite: unscored positions are replaced, not multiplied by 0."""
    from nnx import dpo_objective
    from nnx.paradigms.dpo import response_logprobs

    set_seed(0)
    policy = _make_model(_make_tokenizer(tmp_path))
    reference = copy.deepcopy(policy)
    ban = torch.zeros(policy.net_params.vocab_size).index_fill(0, torch.tensor([1]), float("-inf"))
    for model in (policy, reference):
        model.net.register_forward_hook(lambda module, args, out: out + ban)
    token_logps, mask = response_logprobs(
        policy.net, _LP_PROMPTS, _LP_RESPONSES, 1, prompt_packing=prompt_packing, per_token=True
    )
    summed = response_logprobs(policy.net, _LP_PROMPTS, _LP_RESPONSES, 1, prompt_packing=prompt_packing)
    assert torch.all(token_logps[~mask] == 0) and torch.isfinite(token_logps).all()
    torch.testing.assert_close(token_logps.sum(dim=1), summed, rtol=0.0, atol=1e-5)

    objective = dpo_objective(reference, pad_token_id=1, prompt_packing=prompt_packing)
    result = _objective_result(objective, policy, (_LP_PROMPTS, _LP_RESPONSES, _LP_RESPONSES.flip(0)))
    result.terms[0].numerator.backward()
    assert result.loss() == pytest.approx(math.log(2), abs=1e-5)  # the reference is the policy: every margin is 0
    assert all(torch.isfinite(p.grad).all() for p in policy.net.parameters() if p.grad is not None)


def test_extra_metrics_of_a_dpo_objective_run_score_the_validation_split_only(tmp_path, monkeypatch):
    from nnx import dpo_objective

    monkeypatch.chdir(tmp_path)
    tokenizer = _make_tokenizer(tmp_path)
    set_seed(0)
    policy = _make_model(tokenizer)
    tokens = torch.randint(2, 40, (4, 9))
    run = policy.train(
        params=NNTrainParams(
            n_epochs=1,
            seed=0,
            overwrite_existing=True,
            train_loader=_preference_loader(tokenizer, n_pairs=4, batch_size=4),
            val_loader=[(tokens[:, :-1], tokens[:, 1:])],
            optim=NNOptimParams(name=Optims.SGD, max_lr=0.05, momentum=0.0, weight_decay=0.0),
            extra_metrics={"rows": lambda y_true, y_pred: float(len(y_true))},
        ),
        objective=dpo_objective(copy.deepcopy(policy), pad_token_id=1),
    )
    record = run.idps[-1]
    assert "rows" not in record.train_edp.extra
    assert record.val_edp.extra == {"rows": 32.0}
