"""Tests for nnx.paradigms.onpolicy_distillation (FEAT-187)."""

from __future__ import annotations

import contextlib
import dataclasses
import io
import math

import pytest
import torch
import torch.nn.functional as F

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
from nnx.paradigms.onpolicy_distillation import generalized_jsd, onpolicy_distill_objective


# ---- reference core, verbatim from the roadmap study's code/post_a/06_onpolicy_distill.py L85-L108 ----
def opd_sampled_reverse_kl_loss(student_logits, teacher_logits, tokens, mask, old_logp=None):
    s_logp = student_logits.log_softmax(-1).gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
    with torch.no_grad():
        t_logp = teacher_logits.log_softmax(-1).gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
        adv = -(s_logp - t_logp)
    old = s_logp.detach() if old_logp is None else old_logp
    ratio = torch.exp(s_logp - old)
    m = mask.float()
    return -(ratio * adv * m).sum() / m.sum().clamp(min=1)


def generalized_jsd_loss(student_logits, teacher_logits, mask, beta=0.5, temperature=1.0):
    s = F.log_softmax(student_logits / temperature, -1)
    t = F.log_softmax(teacher_logits / temperature, -1)
    if beta == 0:
        jsd = F.kl_div(s, t, reduction="none", log_target=True)
    elif beta == 1:
        jsd = F.kl_div(t, s, reduction="none", log_target=True)
    else:
        b = torch.tensor(beta, dtype=s.dtype)
        mix = torch.logsumexp(torch.stack([s + torch.log1p(-b), t + torch.log(b)]), 0)
        jsd = b * F.kl_div(mix, t, reduction="none", log_target=True) + (1 - b) * F.kl_div(
            mix, s, reduction="none", log_target=True
        )
    return jsd.sum(-1)[mask.bool()].mean()


@pytest.mark.parametrize("beta", [0.0, 0.5, 1.0])
def test_generalized_jsd_matches_the_reference_core(beta):
    g = torch.Generator().manual_seed(0)
    student = torch.randn(6, 4, 16, generator=g, requires_grad=True)
    teacher = torch.randn(6, 4, 16, generator=g)
    mask = (torch.arange(4) < torch.tensor([1, 2, 3, 4, 4, 2])[:, None]).float()
    ours = (generalized_jsd(F.log_softmax(student, -1), F.log_softmax(teacher, -1), beta) * mask).sum() / mask.sum()
    theirs = generalized_jsd_loss(student, teacher, mask, beta=beta)
    assert abs(float(ours.detach()) - float(theirs.detach())) <= 1e-6
    (a,) = torch.autograd.grad(ours, student)
    (b,) = torch.autograd.grad(theirs, student)
    assert torch.allclose(a, b, atol=1e-7)


def test_onpolicy_distill_api_is_public():
    import nnx

    assert nnx.onpolicy_distill_objective is onpolicy_distill_objective
    assert nnx.paradigms.OnPolicyDistillObjective is nnx.OnPolicyDistillObjective
    assert {"onpolicy_distill_objective", "OnPolicyDistillObjective"} <= set(nnx.__all__) & set(nnx.paradigms.__all__)


TARGETS = torch.tensor([4, 5, 6, 7])


def _lm(seed, d_model=16, **model):
    set_seed(seed)
    tp = NNTransformerParams(
        input_dim=16,
        output_dim=16,
        vocab_size=16,
        n_layers=1,
        d_model=d_model,
        n_heads=2,
        max_seq_len=16,
        hidden_dims=None,
        dropout_prob=0.0,
    )
    params = NNModelParams(net=Nets.TRANSFORMER, loss=Losses.CROSS_ENTROPY, **model)
    return GenerativeNNModel(net_params=tp, params=params)


def _teacher():
    """A teacher whose next token is always one of TARGETS."""
    teacher = _lm(5, d_model=32)
    bias = torch.full((16,), -20.0)
    bias[TARGETS] = 0.0
    teacher.net.register_forward_hook(lambda module, args, out: out * 0.0 + bias)
    return teacher


def _train(policy, objective, batches, *, epochs=1, salt="opd"):
    with contextlib.redirect_stdout(io.StringIO()):
        return policy.train(
            params=NNTrainParams(
                n_epochs=epochs,
                seed=0,
                overwrite_existing=True,
                train_loader=batches,
                optim=NNOptimParams.builder().adamw(max_lr=1e-2).grad_clip(1.0).build(),
            ),
            objective=objective,
            salt=salt,
        )


def _batches(n=20, b=4, seed=1):
    g = torch.Generator().manual_seed(seed)
    return [(torch.randint(8, 16, (b, 3), generator=g),) for _ in range(n)]


@pytest.fixture(autouse=True)
def _in_tmp_path(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)


@pytest.mark.parametrize(("mode", "beta"), [("reverse_kl", None), ("gkd", None), ("gkd", 0.5)])
def test_the_student_moves_toward_the_teacher(mode, beta, tmp_path):
    student, teacher = _lm(0), _teacher()
    objective = onpolicy_distill_objective(teacher, mode=mode, beta=beta, num_generations=4, max_new_tokens=2)
    run = _train(student, objective, _batches(), epochs=2, salt=f"{mode}{beta}")
    rkl = [i.train_edp.extra["sampled_reverse_kl"] for i in run.idps if i.train_edp is not None]
    assert objective.rollouts == 40
    assert sum(rkl[-5:]) / 5 < 0.5 * sum(rkl[:5]) / 5, rkl
    assert not any(p.requires_grad for p in teacher.net.parameters())
    assert set(objective.component_state()) == {"spec", "rollouts"}
    assert (tmp_path / "runs" / run.id / "components" / "onpolicy_distill.teacher.pt").is_file()  # once per run


def test_every_student_parameter_gets_a_gradient_in_bf16():
    """Until torch 2.11 autocast reuses the weights that the no_grad rollout cast,
    without their gradient: every attention and FFN weight stayed untrained."""
    student = _lm(0, precision=PrecisionPolicy("bf16"))
    reached = set()
    for name, parameter in student.net.named_parameters():
        parameter.register_hook(lambda grad, name=name: reached.add(name))
    _train(student, onpolicy_distill_objective(_teacher(), num_generations=2, max_new_tokens=2), _batches(n=1))
    assert reached == {name for name, _ in student.net.named_parameters()}


def test_a_reused_objective_starts_each_run_afresh():
    objective = onpolicy_distill_objective(_teacher(), num_generations=2, max_new_tokens=2)
    first, second = _lm(0), _lm(0)
    _train(first, objective, _batches(n=2), salt="first")
    _train(second, objective, _batches(n=2), salt="second")
    assert objective.rollouts == 2
    for a, b in zip(first.net.parameters(), second.net.parameters(), strict=True):
        assert torch.equal(a, b)


def test_reverse_kl_loss_matches_the_reference_core():
    """One microbatch of the objective equals opd_sampled_reverse_kl_loss on the same tokens."""
    from nnx.objectives import ObjectiveContext

    student, teacher = _lm(0), _teacher()
    objective = onpolicy_distill_objective(teacher, num_generations=4, max_new_tokens=3)
    objective.check_run(student, optimizers={}, callbacks=[])
    batch = _batches(n=1)[0]
    result = objective(ObjectiveContext(model=student, batch=batch, epoch_idx=0, batch_idx=0))
    samples = student.sample(batch[0], num_generations=4, max_new_tokens=3, seed=0)
    ids = torch.cat([samples.prompt_ids, samples.completion_ids], 1)
    s_logits = student.net(ids)[:, 2:-1]
    t_logits = teacher.net(ids)[:, 2:-1]
    core = opd_sampled_reverse_kl_loss(s_logits, t_logits, samples.completion_ids, samples.completion_mask)
    assert abs(result.terms[0].value - float(core)) <= 1e-6


def test_options_are_refused():
    teacher = _teacher()
    with pytest.raises(ValueError, match="mode must be 'reverse_kl' or 'gkd', got 'forward_kl'"):
        onpolicy_distill_objective(teacher, mode="forward_kl")
    with pytest.raises(ValueError, match="beta applies to mode='gkd' only"):
        onpolicy_distill_objective(teacher, beta=0.5)
    with pytest.raises(ValueError, match="beta"):
        onpolicy_distill_objective(teacher, mode="gkd", beta=1.5)
    assert onpolicy_distill_objective(teacher, mode="gkd").beta == 1.0
    with pytest.raises(TypeError, match="teacher must be a live NNModel"):
        onpolicy_distill_objective(object())


def test_a_teacher_with_another_vocabulary_is_refused():
    student = _lm(0)
    set_seed(1)
    tp = NNTransformerParams(
        input_dim=20,
        output_dim=20,
        vocab_size=20,
        n_layers=1,
        d_model=16,
        n_heads=2,
        max_seq_len=16,
        hidden_dims=None,
        dropout_prob=0.0,
    )
    teacher = GenerativeNNModel(net_params=tp, params=NNModelParams(net=Nets.TRANSFORMER, loss=Losses.CROSS_ENTROPY))
    with pytest.raises(ValueError, match="the teacher scores 20 tokens and the student 16"):
        _train(student, onpolicy_distill_objective(teacher, max_new_tokens=2), _batches(n=1))


def test_spec_names_every_rollout_and_loss_setting():
    objective = onpolicy_distill_objective(_teacher(), mode="gkd", beta=0.5, max_new_tokens=2)
    assert objective.spec() == objective._spec()
    assert objective.spec()["mode"] == "gkd" and objective.spec()["beta"] == 0.5


def test_the_student_itself_is_refused_as_teacher():
    student = _lm(0)
    with pytest.raises(ValueError, match="the on-policy distillation teacher must not be part of model.net"):
        _train(student, onpolicy_distill_objective(student, max_new_tokens=2), _batches(n=1))


def test_extra_metrics_are_refused_before_any_update():
    student = _lm(0)
    before = {key: value.clone() for key, value in student.net.state_dict().items()}
    params = NNTrainParams(
        n_epochs=1,
        seed=0,
        overwrite_existing=True,
        train_loader=_batches(n=1),
        optim=NNOptimParams.builder().adamw(max_lr=1e-2).build(),
        extra_metrics={"x": lambda y, p: 0.0},
    )
    objective = onpolicy_distill_objective(_teacher(), max_new_tokens=2)
    with contextlib.redirect_stdout(io.StringIO()), pytest.raises(ValueError, match="drop extra_metrics"):
        student.train(params=params, objective=objective, salt="metrics")
    assert all(torch.equal(value, before[key]) for key, value in student.net.state_dict().items())


def test_a_bidirectional_teacher_is_refused(tmp_path):
    """FIX-218: the teacher scores each sampled token from the tokens before it."""
    student = _lm(0)
    teacher = NNModel(
        net_params=dataclasses.replace(student.net_params, causal=False),
        params=NNModelParams(net=Nets.TRANSFORMER, loss=Losses.CROSS_ENTROPY),
    )
    objective = onpolicy_distill_objective(teacher, num_generations=2, max_new_tokens=2)
    with pytest.raises(
        ValueError,
        match=r"^onpolicy_distill_objective scores each token from the tokens before it, which needs a causal net: "
        "the teacher is bidirectional",
    ):
        _train(student, objective, _batches(n=1))
    assert all(p.requires_grad for p in teacher.net.parameters())  # refused before the teacher is frozen
    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize("banning", ["both", "student"])
@pytest.mark.parametrize(("mode", "beta"), [("reverse_kl", None), ("gkd", 1.0), ("gkd", 0.5)])
def test_a_net_that_bans_its_pad_token_trains_on_padded_completions(mode, beta, banning):
    """Its log-probability of the padding is -inf: masked positions, and tokens of probability 0, add exactly 0."""
    student, teacher = _lm(0), _lm(5)
    ban = torch.zeros(16).index_fill(0, torch.tensor([0]), float("-inf"))  # sample()'s pad id
    for model in (student, teacher) if banning == "both" else (student,):
        model.net.lm_head.register_forward_hook(lambda module, args, out: out + ban)
    before = [p.detach().clone() for p in student.net.parameters()]
    objective = onpolicy_distill_objective(
        teacher, mode=mode, beta=beta, num_generations=4, max_new_tokens=3, stop_token_ids=range(4, 12)
    )
    run = _train(student, objective, _batches(n=3))
    assert min(idp.train_edp.extra["completion_length"] for idp in run.idps) < 3  # some completions stopped early
    assert all(math.isfinite(idp.train_edp.loss) for idp in run.idps)
    assert all(math.isfinite(idp.train_edp.extra["sampled_reverse_kl"]) for idp in run.idps)
    assert all(torch.isfinite(p).all() for p in student.net.parameters())
    assert any(not torch.equal(p, old) for p, old in zip(student.net.parameters(), before, strict=True))
