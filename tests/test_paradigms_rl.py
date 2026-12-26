"""Tests for nnx.paradigms.rl: the GRPO family as an objective (FEAT-186)."""

from __future__ import annotations

import contextlib
import dataclasses
import io
import math

import pytest
import torch

from nnx import (
    GenerativeNNModel,
    Losses,
    Nets,
    NNModel,
    NNModelParams,
    NNOptimParams,
    NNTrainParams,
    NNTransformerParams,
    PrecisionPolicy,
    set_seed,
)
from nnx.objectives import LossTerm
from nnx.paradigms.rl import GRPOObjective, group_advantages, grpo_loss_term, grpo_objective, grpo_token_loss

# ---------- the study's reference core ----------
# Lifted from research_notes/NNx research and ecosystem roadmap/code/post_a/02_grpo_variants.py,
# lines 92-125 at commit 173f95b. Only the names changed (group_advantages -> ref_group_advantages,
# policy_loss -> ref_policy_loss); the bodies are the study's.


def ref_group_advantages(rewards, group_size, scale="group", estimator="grpo", eps=1e-4):
    r = rewards.view(-1, group_size)
    if estimator == "rloo":
        adv = r - (r.sum(1, keepdim=True) - r) / (group_size - 1)
    else:
        adv = r - r.mean(1, keepdim=True)
        if scale == "group":
            adv = adv / (r.std(1, keepdim=True) + eps)
        elif scale == "batch":
            adv = adv / (r.std() + eps)
    return adv.reshape(-1)


def ref_policy_loss(
    logp,
    old_logp,
    adv,
    mask,
    *,
    variant="dapo",
    eps_low=0.2,
    eps_high=0.28,
    cispo_max=5.0,
    ref_logp=None,
    kl_beta=0.0,
    max_len=None,
):
    A = adv.unsqueeze(1)
    log_ratio = logp - old_logp
    if variant == "gspo":
        seq = (log_ratio * mask).sum(1) / mask.sum(1).clamp(min=1)
        log_ratio = (logp - logp.detach() + seq.detach().unsqueeze(1)).clamp(max=10.0)
    ratio = torch.exp(log_ratio)
    if variant == "cispo":
        per_tok = -ratio.clamp(max=cispo_max).detach() * A * logp
    else:
        per_tok = -torch.min(ratio * A, ratio.clamp(1 - eps_low, 1 + eps_high) * A)
    if kl_beta > 0:
        d = ref_logp - logp
        per_tok = per_tok + kl_beta * (torch.exp(d) - d - 1)
    m = mask.float()
    if variant in ("grpo", "gspo"):
        return ((per_tok * m).sum(1) / m.sum(1).clamp(min=1)).mean()
    if variant == "dr_grpo":
        return (per_tok * m).sum() / (m.size(0) * max_len)
    return (per_tok * m).sum() / m.sum().clamp(min=1)


# ---------- helpers for the microbatch tests ----------


def _window_value(terms: list[LossTerm]) -> torch.Tensor:
    """The shared engine's value for a window: summed numerators over summed denominators."""
    return sum(t.numerator for t in terms) / sum(t.denominator for t in terms)


def _tensors(seed=0, rows=12, steps=5):
    g = torch.Generator().manual_seed(seed)
    logp = (-torch.rand(rows, steps, generator=g) * 3).requires_grad_()
    old = logp.detach() + 0.3 * torch.randn(rows, steps, generator=g)  # a second use of the rollout: ratio != 1
    ref = logp.detach() + 0.2 * torch.randn(rows, steps, generator=g)
    lengths = torch.randint(1, steps + 1, (rows,), generator=g)
    mask = (torch.arange(steps) < lengths[:, None]).float()
    rewards = torch.randint(0, 2, (rows,), generator=g).float()
    return logp, old, ref, mask, rewards


# loss_type, importance_sampling_level, epsilon, epsilon_high, beta -> the reference core's variant and arguments
VARIANTS = {
    "grpo": ("grpo", "token", 0.2, 0.2, 0.04, dict(variant="grpo", eps_low=0.2, eps_high=0.2, kl_beta=0.04)),
    "dapo": ("dapo", "token", 0.2, 0.28, 0.0, dict(variant="dapo", eps_low=0.2, eps_high=0.28)),
    "dr_grpo": ("dr_grpo", "token", 0.2, 0.2, 0.0, dict(variant="dr_grpo", eps_low=0.2, eps_high=0.2)),
    "gspo": ("grpo", "sequence", 3e-4, 4e-4, 0.0, dict(variant="gspo", eps_low=3e-4, eps_high=4e-4)),
    "cispo": ("cispo", "token", 0.2, 5.0, 0.0, dict(variant="cispo", cispo_max=5.0)),
}


@pytest.mark.parametrize("name", list(VARIANTS))
@pytest.mark.parametrize("scale", ["group", "batch", "none"])
def test_loss_and_gradient_match_the_reference_core(name, scale):
    loss_type, level, eps, eps_high, beta, core = VARIANTS[name]
    logp, old, ref, mask, rewards = _tensors()
    assert not torch.equal(old, logp.detach())  # a reused rollout: the policy has moved since it was sampled
    adv = group_advantages(rewards, 4, scale)
    assert torch.equal(adv, ref_group_advantages(rewards, 4, scale))
    per_token, _ = grpo_token_loss(
        logp,
        old,
        adv,
        mask,
        loss_type=loss_type,
        importance_sampling_level=level,
        epsilon_low=eps,
        epsilon_high=eps_high,
        beta=beta,
        ref_logp=ref,
    )
    ours = _window_value([grpo_loss_term(per_token, mask, loss_type=loss_type, max_new_tokens=5)])
    (g_ours,) = torch.autograd.grad(ours, logp)
    theirs = ref_policy_loss(logp, old, adv, mask, ref_logp=ref, max_len=5, **core)
    (g_theirs,) = torch.autograd.grad(theirs, logp)
    assert abs(float(ours.detach()) - float(theirs.detach())) <= 1e-6
    torch.testing.assert_close(g_ours, g_theirs, rtol=0.0, atol=1e-7)


@pytest.mark.parametrize("loss_type", ["grpo", "dapo", "dr_grpo", "cispo"])
def test_two_microbatches_give_the_full_batch_loss(loss_type):
    """The window value over two halves equals the loss on the whole batch
    (dapo / cispo: tokens of the window; grpo, dr_grpo: equal halves)."""
    logp, old, _, mask, rewards = _tensors(rows=8)
    adv = group_advantages(rewards, 4, "group")
    kw = dict(
        loss_type=loss_type,
        importance_sampling_level="token",
        epsilon_low=0.2,
        epsilon_high=0.28 if loss_type != "cispo" else 5.0,
        beta=0.0,
        ref_logp=None,
    )
    full, _ = grpo_token_loss(logp, old, adv, mask, **kw)
    whole = _window_value([grpo_loss_term(full, mask, loss_type=loss_type, max_new_tokens=5)])
    halves = []
    for s in (slice(0, 4), slice(4, 8)):
        part, _ = grpo_token_loss(logp[s], old[s], adv[s], mask[s], **kw)
        halves.append(grpo_loss_term(part, mask[s], loss_type=loss_type, max_new_tokens=5))
    torch.testing.assert_close(_window_value(halves), whole, rtol=0.0, atol=1e-6)


def test_group_advantages_on_the_studys_example():
    rewards = torch.tensor([0.0, 1.0, 0.0, 0.0])
    torch.testing.assert_close(
        group_advantages(rewards, 4, "none"), torch.tensor([-0.25, 0.75, -0.25, -0.25]), rtol=0.0, atol=1e-6
    )
    # "group" divides by the Bessel-corrected std (0.5) plus 1e-4, so the values sit within 3e-4 of the ideal ones.
    torch.testing.assert_close(
        group_advantages(rewards, 4, "group"), torch.tensor([-0.5, 1.5, -0.5, -0.5]), rtol=0.0, atol=5e-4
    )


def test_grpo_api_is_public():
    import nnx
    import nnx.paradigms

    assert nnx.grpo_objective is nnx.paradigms.grpo_objective is grpo_objective
    assert nnx.GRPOObjective is nnx.paradigms.GRPOObjective is GRPOObjective
    assert {"grpo_objective", "GRPOObjective"} <= set(nnx.__all__)
    assert {"grpo_objective", "GRPOObjective"} <= set(nnx.paradigms.__all__)


# ---------- end to end through NNModel.train ----------

TARGETS = torch.tensor([4, 5, 6, 7])


def _policy(seed: int = 0, **model) -> GenerativeNNModel:
    """A 1-layer transformer over a 16-token vocabulary; no tokenizer is needed to sample from it."""
    set_seed(seed)
    tp = NNTransformerParams(
        input_dim=16,
        output_dim=16,
        vocab_size=16,
        n_layers=1,
        d_model=16,
        n_heads=2,
        max_seq_len=16,
        hidden_dims=None,
        dropout_prob=0.0,
    )
    params = NNModelParams(net=Nets.TRANSFORMER, loss=Losses.CROSS_ENTROPY, **model)
    return GenerativeNNModel(net_params=tp, params=params)


def _reward(samples, batch):
    """1.0 when the first completion token is one of TARGETS, else 0.0."""
    return torch.isin(samples.completion_ids[:, 0], TARGETS).float()


def _train(policy, objective, batches, *, epochs=1, accumulate=1, salt="rl"):
    with contextlib.redirect_stdout(io.StringIO()):
        return policy.train(
            params=NNTrainParams(
                n_epochs=epochs,
                seed=0,
                overwrite_existing=True,
                train_loader=batches,
                optim=NNOptimParams.builder().adamw(max_lr=1e-2).grad_clip(1.0).accumulate_grad(accumulate).build(),
            ),
            objective=objective,
            salt=salt,
        )


def _batches(n=20, b=4, seed=1):
    g = torch.Generator().manual_seed(seed)
    return [(torch.randint(8, 16, (b, 3), generator=g),) for _ in range(n)]


@pytest.mark.parametrize("loss_type", ["grpo", "dapo", "dr_grpo", "cispo"])
def test_grpo_objective_raises_the_reward(loss_type, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    objective = grpo_objective(_reward, num_generations=8, max_new_tokens=2, loss_type=loss_type)
    run = _train(_policy(), objective, _batches(), epochs=2, salt=loss_type)
    rewards = [idp.train_edp.extra["reward"] for idp in run.idps if idp.train_edp is not None]
    assert objective.rollouts == 40
    first, last = sum(rewards[:5]) / 5, sum(rewards[-5:]) / 5
    assert last > first + 0.2, (first, last)


@pytest.mark.parametrize("probe", [False, True], ids=["rollout", "reward_fn_forward"])
def test_every_policy_parameter_gets_a_gradient_in_bf16(probe, tmp_path, monkeypatch):
    """Until torch 2.11 autocast reuses the weights that a no_grad forward cast,
    without their gradient: the rollout, or a reward_fn that runs the policy,
    left every attention and FFN weight untrained."""
    monkeypatch.chdir(tmp_path)
    policy = _policy(precision=PrecisionPolicy("bf16"))

    def reward(samples, batch):
        if probe:
            with torch.no_grad():
                policy.net(samples.prompt_ids)
        return _reward(samples, batch)

    reached = set()
    for name, parameter in policy.net.named_parameters():
        parameter.register_hook(lambda grad, name=name: reached.add(name))
    _train(policy, grpo_objective(reward, num_generations=4, max_new_tokens=2), _batches(n=1))
    assert reached == {name for name, _ in policy.net.named_parameters()}


def test_kl_penalty_uses_the_frozen_reference(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    policy, ref = _policy(), _policy()
    objective = grpo_objective(_reward, ref, num_generations=4, max_new_tokens=2, loss_type="grpo", beta=0.04)
    before = {k: v.clone() for k, v in ref.net.state_dict().items()}
    run = _train(policy, objective, _batches(n=4))
    assert all(torch.equal(v, before[k]) for k, v in ref.net.state_dict().items())
    assert not any(p.requires_grad for p in ref.net.parameters())
    kls = [idp.train_edp.extra["kl"] for idp in run.idps if idp.train_edp is not None]
    assert kls[0] == pytest.approx(0.0, abs=1e-6) and kls[-1] > 0
    state = objective.component_state()
    assert set(state) == {"spec", "rollouts"} and state["rollouts"] == 4 and state["spec"]["beta"] == 0.04
    (frozen,) = objective.__nnx_components__
    assert frozen.name == "grpo.reference" and frozen.save == "once"
    assert (tmp_path / "runs" / run.id / "components" / "grpo.reference.pt").is_file()  # once per run


def test_num_iterations_reuses_each_rollout(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    batches = _batches(n=3)
    objective = grpo_objective(_reward, num_generations=4, max_new_tokens=2, num_iterations=2)
    run = _train(_policy(), objective, [b for b in batches for _ in range(2)])
    assert objective.rollouts == 3
    clips = [idp.train_edp.extra["clip_ratio"] for idp in run.idps if idp.train_edp is not None]
    assert clips[0] == 0.0  # the first use of a rollout is on-policy: ratio 1
    with pytest.raises(RuntimeError, match=r"num_iterations=2\): use 2 of a rollout got another prompt batch"):
        _train(
            _policy(),
            grpo_objective(_reward, num_generations=4, max_new_tokens=2, num_iterations=2),
            batches,
            salt="bad",
        )
    with pytest.raises(ValueError, match=r"num_iterations=2\) needs accumulate_grad_batches=1, got 2"):
        _train(
            _policy(),
            grpo_objective(_reward, num_generations=4, max_new_tokens=2, num_iterations=2),
            batches,
            accumulate=2,
            salt="acc",
        )


def test_a_reused_objective_starts_each_run_afresh(tmp_path, monkeypatch):
    """A reused objective trains as a fresh one: neither the rollout counter nor a half-used rollout of
    another policy's run reaches the next run."""
    monkeypatch.chdir(tmp_path)

    def objective():
        return grpo_objective(_reward, num_generations=4, max_new_tokens=2, num_iterations=2)

    batch = _batches(n=1)
    reused = objective()
    _train(_policy(seed=1), reused, batch, salt="other")  # one of the rollout's two uses: a rollout is left over
    after_reuse, fresh = _policy(), _policy()
    _train(after_reuse, reused, batch, salt="reused")
    _train(fresh, objective(), batch, salt="fresh")
    assert reused.rollouts == 1
    for a, b in zip(after_reuse.net.parameters(), fresh.net.parameters(), strict=True):
        assert torch.equal(a, b)


def test_batch_scaled_rewards_refuse_gradient_accumulation(tmp_path, monkeypatch):
    """FIX-201: "batch" divides by the std of the whole microbatch's rewards, so two half-batches
    scale differently from one full batch; the engine must refuse accumulation."""
    monkeypatch.chdir(tmp_path)
    rewards = torch.tensor([0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0])
    halves = torch.cat([group_advantages(rewards[:4], 4, "batch"), group_advantages(rewards[4:], 4, "batch")])
    assert not torch.allclose(group_advantages(rewards, 4, "batch"), halves, atol=1e-2)
    for scale in ("group", "none"):
        assert grpo_objective(_reward, scale_rewards=scale).batch_coupled is False
        torch.testing.assert_close(
            group_advantages(rewards, 4, scale),
            torch.cat([group_advantages(rewards[:4], 4, scale), group_advantages(rewards[4:], 4, scale)]),
        )
    objective = grpo_objective(_reward, num_generations=4, max_new_tokens=2, scale_rewards="batch")
    assert objective.batch_coupled is True
    with pytest.raises(ValueError, match=r"^GRPOObjective is batch-coupled \(batch_coupled=True\)"):
        _train(_policy(), objective, _batches(n=2), accumulate=2, salt="batch-acc")
    assert objective.rollouts == 0 and not (tmp_path / "runs").exists()  # refused before any run is reserved
    run = _train(_policy(), objective, _batches(n=2), salt="batch-one")
    assert objective.rollouts == 2 and run.idps[-1].update_count == 2
    grouped = grpo_objective(_reward, num_generations=4, max_new_tokens=2, scale_rewards="group")
    run = _train(_policy(), grouped, _batches(n=2), accumulate=2, salt="group-acc")
    assert grouped.rollouts == 2 and run.idps[-1].update_count == 1


def test_mask_truncated_completions_drops_unfinished_rows(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    objective = grpo_objective(
        _reward, num_generations=4, max_new_tokens=2, stop_token_ids=[99], mask_truncated_completions=True
    )
    run = _train(_policy(), objective, _batches(n=2))  # no completion can stop: every row is masked
    assert objective.rollouts == 2
    losses = [idp.train_edp.loss for idp in run.idps]
    assert len(losses) == 2 and all(loss is None for loss in losses)


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        (dict(num_generations=1), ValueError, "num_generations must be at least 2"),
        (dict(loss_type="gspo"), ValueError, "GSPO is loss_type='grpo' with importance_sampling_level='sequence'"),
        (dict(loss_type="dapo", importance_sampling_level="sequence"), ValueError, "needs loss_type='grpo'"),
        (dict(scale_rewards=True), ValueError, "scale_rewards must be 'group', 'batch' or 'none'"),
        (dict(beta=0.1), ValueError, "beta=0.1 needs ref_model"),
        (dict(epsilon=1.0), ValueError, "epsilon"),
        (dict(mask_truncated_completions=1), ValueError, "mask_truncated_completions must be True or False"),
    ],
)
def test_bad_options_are_refused_at_construction(kwargs, error, message):
    with pytest.raises(error, match=message):
        grpo_objective(_reward, **kwargs)


def test_spec_names_every_rollout_and_loss_setting():
    objective = grpo_objective(
        _reward,
        _policy(),
        num_generations=4,
        max_new_tokens=2,
        loss_type="dr_grpo",
        importance_sampling_level="token",
        scale_rewards="batch",
        beta=0.04,
        epsilon=0.1,
        epsilon_high=0.3,
        num_iterations=2,
        mask_truncated_completions=True,
        temperature=0.7,
        top_k=5,
        top_p=0.9,
        stop_token_ids=[3],
        seed=11,
    )
    assert (
        objective.spec()
        == objective._spec()
        == {
            "objective": "grpo",
            "loss_type": "dr_grpo",
            "importance_sampling_level": "token",
            "scale_rewards": "batch",
            "beta": 0.04,
            "epsilon": 0.1,
            "epsilon_high": 0.3,
            "num_generations": 4,
            "max_new_tokens": 2,
            "num_iterations": 2,
            "mask_truncated_completions": True,
            "temperature": 0.7,
            "top_k": 5,
            "top_p": 0.9,
            "stop_token_ids": [3],
            "seed": 11,
        }
    )
    assert grpo_objective(_reward, loss_type="grpo").spec() != grpo_objective(_reward, loss_type="dapo").spec()


def test_epsilon_high_defaults():
    assert grpo_objective(_reward).epsilon_high == 0.2
    assert grpo_objective(_reward, loss_type="cispo").epsilon_high == 5.0
    assert grpo_objective(_reward, epsilon_high=0.28).epsilon_high == 0.28


def test_reward_fn_must_return_one_finite_reward_per_completion(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    bad = grpo_objective(lambda s, b: torch.zeros(3), num_generations=4, max_new_tokens=2)
    with pytest.raises(
        ValueError, match=r"reward_fn must return a \(16,\) tensor, one reward per completion, got shape \(3,\)"
    ):
        _train(_policy(), bad, _batches(n=1))
    nan = grpo_objective(lambda s, b: torch.full((16,), float("nan")), num_generations=4, max_new_tokens=2)
    with pytest.raises(ValueError, match="NaN or infinite rewards"):
        _train(_policy(), nan, _batches(n=1), salt="nan")


def test_reference_inside_the_policy_is_refused(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    policy = _policy()
    objective = grpo_objective(_reward, policy, num_generations=4, max_new_tokens=2, beta=0.1)
    with pytest.raises(ValueError, match="the reference model must not be part of model.net"):
        _train(policy, objective, _batches(n=1))


def test_extra_metrics_are_refused_before_any_update(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    policy = _policy()
    before = {key: value.clone() for key, value in policy.net.state_dict().items()}
    params = NNTrainParams(
        n_epochs=1,
        seed=0,
        overwrite_existing=True,
        train_loader=_batches(n=1),
        optim=NNOptimParams.builder().adamw(max_lr=1e-2).build(),
        extra_metrics={"x": lambda y, p: 0.0},
    )
    objective = grpo_objective(_reward, num_generations=4, max_new_tokens=2)
    with contextlib.redirect_stdout(io.StringIO()), pytest.raises(ValueError, match="drop extra_metrics"):
        policy.train(params=params, objective=objective, salt="metrics")
    assert all(torch.equal(value, before[key]) for key, value in policy.net.state_dict().items())


def test_a_bidirectional_reference_is_refused(tmp_path, monkeypatch):
    """FIX-218: the reference scores each sampled token from the tokens before it."""
    monkeypatch.chdir(tmp_path)
    policy = _policy()
    ref = NNModel(
        net_params=dataclasses.replace(policy.net_params, causal=False),
        params=NNModelParams(net=Nets.TRANSFORMER, loss=Losses.CROSS_ENTROPY),
    )
    objective = grpo_objective(_reward, ref, num_generations=4, max_new_tokens=2, beta=0.1)
    with pytest.raises(
        ValueError,
        match=r"^grpo_objective scores each token from the tokens before it, which needs a causal net: "
        "the reference model is bidirectional",
    ):
        _train(policy, objective, _batches(n=1))
    assert all(p.requires_grad for p in ref.net.parameters())  # refused before the reference is frozen
    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize("loss_type", ["grpo", "dapo", "dr_grpo", "cispo"])
def test_a_net_that_bans_its_pad_token_trains_on_padded_completions(loss_type, tmp_path, monkeypatch):
    """The padding after a row's stop token is replaced, not multiplied by 0: its log-probability is -inf here."""
    monkeypatch.chdir(tmp_path)
    policy, ref = _policy(), _policy()
    ban = torch.zeros(16).index_fill(0, torch.tensor([0]), float("-inf"))  # sample()'s pad id
    for model in (policy, ref):
        model.net.lm_head.register_forward_hook(lambda module, args, out: out + ban)
    lengths = []

    def reward(samples, batch):
        lengths.extend(samples.completion_mask.sum(dim=1).tolist())
        return _reward(samples, batch)

    beta = 0.0 if loss_type == "cispo" else 0.04
    objective = grpo_objective(
        reward,
        ref if beta else None,
        num_generations=4,
        max_new_tokens=3,
        loss_type=loss_type,
        beta=beta,
        stop_token_ids=range(4, 12),
    )
    run = _train(policy, objective, _batches(n=3))
    assert min(lengths) < 3  # some completions stopped early
    for idp in run.idps:
        assert math.isfinite(idp.train_edp.loss) and all(math.isfinite(v) for v in idp.train_edp.extra.values())
