"""Tests for the shared finalize_step helper used by paradigm factories.

Verifies the contract: NaN-guard, grad-clip honoring, explicit rejection
of unsupported NNOptimParams knobs (AMP, gradient accumulation).
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from nnx import (
    Activations,
    Devices,
    DiffusionMLP,
    Losses,
    Nets,
    NNModel,
    NNModelParams,
    NNOptimParams,
    NNParams,
    NNSchedulerParams,
    NNTrainParams,
    NoiseSchedulers,
    Optims,
    diffusion_train_step_factory,
    mixup_train_step_factory,
    set_seed,
)
from nnx._step_helpers import finalize_step
from nnx.nn.nn_model import TrainStepContext


def _model_and_optim():
    m = NNModel(
        net_params=NNParams(
            input_dim=4,
            output_dim=2,
            hidden_dims=[8],
            dropout_prob=0.0,
            activation=Activations.RELU,
        ),
        params=NNModelParams(
            net=Nets.FEED_FWD,
            device=Devices.CPU,
            loss=Losses.CROSS_ENTROPY,
        ),
    )
    opt = Optims.ADAM(
        net=m.net,
        lr_start=1e-3,
        momentum=(0.9, 0.999),
        weight_decay=0.0,
    )
    return m, opt


def _ctx(model, optim, *, scaler=None, grad_clip=None, accumulate=1):
    return TrainStepContext(
        model=model,
        batch=None,
        optimizer=optim,
        scaler=scaler,
        grad_clip_norm=grad_clip,
        extra_metrics=None,
        accumulate_grad_batches=accumulate,
        batch_idx=0,
        epoch_idx=0,
    )


def test_finalize_step_raises_on_amp_scaler():
    """ctx.scaler != None → ValueError. Paradigm factories don't handle AMP;
    silently dropping the user's mixed_precision=True setting would be worse."""
    m, opt = _model_and_optim()
    # Build a dummy loss that depends on m.net so backward() has gradients.
    X = torch.randn(2, 4)
    loss = F.cross_entropy(m.net(X), torch.zeros(2, dtype=torch.long))
    fake_scaler = object()  # any non-None sentinel triggers the check
    with pytest.raises(ValueError, match="mixed precision"):
        finalize_step(loss, _ctx(m, opt, scaler=fake_scaler), paradigm="testparadigm")


def test_finalize_step_raises_on_gradient_accumulation():
    """ctx.accumulate_grad_batches != 1 → ValueError."""
    m, opt = _model_and_optim()
    X = torch.randn(2, 4)
    loss = F.cross_entropy(m.net(X), torch.zeros(2, dtype=torch.long))
    with pytest.raises(ValueError, match="gradient accumulation"):
        finalize_step(loss, _ctx(m, opt, accumulate=4), paradigm="testparadigm")


def test_finalize_step_raises_on_non_finite_loss():
    """Non-finite loss must raise loudly — silent divergence corrupts
    checkpoints. finalize_step's finiteness check runs BEFORE backward(),
    so the raise happens cleanly without polluting gradients."""
    m, opt = _model_and_optim()
    X = torch.randn(2, 4, requires_grad=True)
    loss = m.net(X).sum() * float("nan")
    with pytest.raises(FloatingPointError, match="non-finite"):
        finalize_step(loss, _ctx(m, opt), paradigm="testparadigm")


def test_finalize_step_honors_grad_clip_norm():
    """grad_clip_norm in the ctx must actually clip gradients."""
    m, opt = _model_and_optim()
    X = torch.randn(2, 4)
    loss = F.cross_entropy(m.net(X) * 1e6, torch.zeros(2, dtype=torch.long))  # huge gradient
    finalize_step(loss, _ctx(m, opt, grad_clip=1.0), paradigm="testparadigm")
    # After clipping, every parameter's grad norm should be ≤ 1.0 globally.
    total_norm = math.sqrt(sum(float(p.grad.detach().norm(2)) ** 2 for p in m.net.parameters() if p.grad is not None))
    assert total_norm <= 1.0 + 1e-4, f"grad_clip_norm=1.0 not honored; got {total_norm}"


def test_finalize_step_returns_loss_float():
    """Return value should be the detached float for use in EDP."""
    m, opt = _model_and_optim()
    X = torch.randn(2, 4)
    loss = F.cross_entropy(m.net(X), torch.zeros(2, dtype=torch.long))
    val = finalize_step(loss, _ctx(m, opt), paradigm="testparadigm")
    assert isinstance(val, float)
    assert math.isfinite(val)


# -------------------------------------------------------------------------
# End-to-end: paradigm factories surface the helper's error correctly
# -------------------------------------------------------------------------


def test_diffusion_factory_rejects_mixed_precision(tmp_path, monkeypatch):
    """The diffusion step inherits the finalize_step contract — if AMP
    is on, the train() call should fail with the helper's clear error
    rather than silently running un-scaled."""
    monkeypatch.chdir(tmp_path)
    set_seed(0)

    m = NNModel(
        net_params=NNParams(
            input_dim=2,
            output_dim=2,
            hidden_dims=[8],
            dropout_prob=0.0,
            activation=Activations.RELU,
        ),
        # mixed_precision=True forces ctx.scaler to be non-None on CUDA.
        # On CPU, the scaler is None — so we simulate by patching the
        # _build_grad_scaler method to return a sentinel.
        params=NNModelParams(
            net=Nets.FEED_FWD,
            device=Devices.CPU,
            loss=Losses.CROSS_ENTROPY,
        ),
    )
    # Patch _build_grad_scaler to force a non-None scaler so the AMP path
    # fires on CPU (no actual scaling happens; we just want the rejection).
    m._build_grad_scaler = lambda: object()

    m.net = DiffusionMLP(input_dim=2, hidden_dims=[8], time_embed_dim=8).to(m.device)

    loader = DataLoader(
        TensorDataset(torch.randn(8, 2), torch.zeros(8, dtype=torch.long)),
        batch_size=4,
        shuffle=False,
    )
    schedule = NoiseSchedulers.LINEAR(T=10)
    with pytest.raises(ValueError, match="mixed precision"):
        m.train(
            params=NNTrainParams(
                n_epochs=1,
                train_loader=loader,
                optim=NNOptimParams(
                    name=Optims.ADAM,
                    max_lr=1e-3,
                    momentum=(0.9, 0.999),
                    weight_decay=0.0,
                ),
                scheduler=NNSchedulerParams(
                    min_lr=1e-7,
                    factor=0.5,
                    patience=1,
                    cooldown=1,
                    threshold=1e-3,
                ),
            ),
            train_step_fn=diffusion_train_step_factory(schedule),
        )


def test_mixup_factory_rejects_gradient_accumulation(tmp_path, monkeypatch):
    """Setting NNOptimParams.accumulate_grad_batches > 1 with a Mixup
    step must raise rather than silently dropping the knob."""
    monkeypatch.chdir(tmp_path)
    set_seed(0)

    m = NNModel(
        net_params=NNParams(
            input_dim=4,
            output_dim=2,
            hidden_dims=[8],
            dropout_prob=0.0,
            activation=Activations.RELU,
        ),
        params=NNModelParams(
            net=Nets.FEED_FWD,
            device=Devices.CPU,
            loss=Losses.CROSS_ENTROPY,
        ),
    )
    loader = DataLoader(
        TensorDataset(torch.randn(16, 4), torch.randint(0, 2, (16,))),
        batch_size=8,
        shuffle=False,
    )
    with pytest.raises(ValueError, match="gradient accumulation"):
        m.train(
            params=NNTrainParams(
                n_epochs=1,
                train_loader=loader,
                optim=NNOptimParams(
                    name=Optims.ADAM,
                    max_lr=1e-3,
                    momentum=(0.9, 0.999),
                    weight_decay=0.0,
                    accumulate_grad_batches=4,
                ),
                scheduler=NNSchedulerParams(
                    min_lr=1e-7,
                    factor=0.5,
                    patience=1,
                    cooldown=1,
                    threshold=1e-3,
                ),
            ),
            train_step_fn=mixup_train_step_factory(alpha=0.4),
        )


# -------------------------------------------------------------------------
# softened_kl — direct unit tests (previously only transitively covered
# through the distillation trend tests, which a swapped KL direction or a
# dropped T² factor would likely still pass)
# -------------------------------------------------------------------------


def test_softened_kl_matches_hand_computed_value():
    """Pin direction (KL(teacher || student)) and value against an
    independent hand computation at T=1."""
    from nnx._step_helpers import softened_kl

    student = torch.tensor([[0.0, 0.0]])  # uniform
    teacher = torch.tensor([[math.log(3.0), 0.0]])  # probs (0.75, 0.25)

    p = (0.75, 0.25)  # teacher softmax
    q = (0.5, 0.5)  # student softmax
    expected = sum(pi * (math.log(pi) - math.log(qi)) for pi, qi in zip(p, q, strict=True))

    out = softened_kl(student, teacher, temperature=1.0)
    assert out.item() == pytest.approx(expected, rel=1e-5)

    # Direction check: KL is asymmetric, so swapping the args must give
    # a different value for these distributions.
    swapped = softened_kl(teacher, student, temperature=1.0)
    assert abs(swapped.item() - out.item()) > 1e-4


def test_softened_kl_temperature_scaling():
    """At temperature T, the result is KL of the T-softened
    distributions times T² (Hinton 2015 §2) — computed here from raw
    probabilities, independent of F.kl_div."""
    from nnx._step_helpers import softened_kl

    student = torch.tensor([[1.0, -1.0]])
    teacher = torch.tensor([[2.0, 0.0]])
    T = 2.0

    def _softmax2(a, b):
        ea, eb = math.exp(a), math.exp(b)
        return ea / (ea + eb), eb / (ea + eb)

    p = _softmax2(2.0 / T, 0.0 / T)
    q = _softmax2(1.0 / T, -1.0 / T)
    expected = (T**2) * sum(pi * (math.log(pi) - math.log(qi)) for pi, qi in zip(p, q, strict=True))

    out = softened_kl(student, teacher, temperature=T)
    assert out.item() == pytest.approx(expected, rel=1e-5)


# --- FEAT-028: imperative paradigm steps run in full precision ---------------


def test_finalize_step_raises_on_a_reduced_precision_context():
    from dataclasses import replace

    from nnx import PrecisionPolicy

    m, opt = _model_and_optim()
    X = torch.randn(2, 4)
    loss = F.cross_entropy(m.net(X), torch.zeros(2, dtype=torch.long))
    ctx = replace(_ctx(m, opt), precision=PrecisionPolicy("bf16").resolve("cpu"))  # no scaler for bf16
    with pytest.raises(ValueError, match="mixed precision"):
        finalize_step(loss, ctx, paradigm="testparadigm")


@pytest.mark.parametrize(
    "factory",
    [
        lambda: mixup_train_step_factory(alpha=0.2),
        lambda: diffusion_train_step_factory(NoiseSchedulers.LINEAR(T=10)),
    ],
    ids=["mixup", "diffusion"],
)
def test_a_paradigm_step_refuses_a_reduced_policy_before_any_run(factory, tmp_path, monkeypatch):
    from dataclasses import replace

    from nnx import PrecisionPolicy, PrecisionUnsupportedError

    monkeypatch.chdir(tmp_path)
    m, _ = _model_and_optim()
    bf16 = NNModel(net_params=m.net_params, params=replace(m.params, precision=PrecisionPolicy("bf16")))
    batches = [(torch.randn(4, 4), torch.zeros(4, dtype=torch.long))]
    with pytest.raises(PrecisionUnsupportedError, match="runs in full precision only"):
        bf16.train(
            NNTrainParams(
                n_epochs=1,
                train_loader=batches,
                optim=NNOptimParams(name=Optims.SGD, max_lr=0.01, momentum=0.0, weight_decay=0.0),
                scheduler=NNSchedulerParams(min_lr=0.0, factor=0.5, patience=0, cooldown=0, threshold=0.0),
            ),
            train_step_fn=factory(),
        )
    assert not (tmp_path / "runs").exists()  # refused before any partial work


def test_a_wraps_wrapper_of_a_paradigm_step_keeps_the_refusal(tmp_path, monkeypatch):
    import functools
    from dataclasses import replace

    from nnx import PrecisionPolicy, PrecisionUnsupportedError

    monkeypatch.chdir(tmp_path)
    step = mixup_train_step_factory(alpha=0.2)

    @functools.wraps(step)
    def logged(ctx):
        return step(ctx)

    m, _ = _model_and_optim()
    bf16 = NNModel(net_params=m.net_params, params=replace(m.params, precision=PrecisionPolicy("bf16")))
    with pytest.raises(PrecisionUnsupportedError, match="runs in full precision only"):
        bf16.train(
            NNTrainParams(
                n_epochs=1,
                train_loader=[(torch.randn(4, 4), torch.zeros(4, dtype=torch.long))],
                optim=NNOptimParams(name=Optims.SGD, max_lr=0.01, momentum=0.0, weight_decay=0.0),
                scheduler=NNSchedulerParams(min_lr=0.0, factor=0.5, patience=0, cooldown=0, threshold=0.0),
            ),
            train_step_fn=logged,
        )
    assert not (tmp_path / "runs").exists()


# --- #564: a bare-tensor unpack_batch result is one input ------------------------------------------------------


class _BareInput(torch.nn.Module):
    """A net swapped onto a built-in model whose ``unpack_batch`` returns its
    one input as a bare tensor, as ``NNModel._split_batch`` accepts."""

    def __init__(self, n_inputs: int = 1) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(2, 2)
        self.n_inputs = n_inputs

    def forward(self, x):
        return self.linear(x)

    def unpack_batch(self, batch):
        if self.n_inputs == 1:
            return batch[0], None
        return tuple(batch[: self.n_inputs]), None


@pytest.mark.parametrize("rows", [3, 1])
def test_first_input_reads_a_bare_tensor_unpack_batch_result_as_one_input(rows):
    """first_input counted a bare tensor's rows as inputs: a 3-row batch was
    refused ("gave 3") and a 1-row batch lost its batch axis, (1, 2) -> (2,),
    where NNModel._split_batch reads the same tensor as one input (#564)."""
    from nnx._step_helpers import first_input

    m, _ = _model_and_optim()
    m.net = _BareInput()
    assert getattr(m, "_batch_adapter", None) is None  # the adapter-less unpack_batch branch
    batch = (torch.randn(rows, 2),)
    x = first_input(m, batch, who="test")
    args, kwargs, _ = m._split_batch(batch)
    assert x.shape == (rows, 2) == args[0].shape and not kwargs
    assert torch.equal(x, batch[0])


def test_first_input_still_refuses_an_unpack_batch_of_two_inputs():
    from nnx._step_helpers import first_input

    m, _ = _model_and_optim()
    m.net = _BareInput(n_inputs=2)
    with pytest.raises(ValueError, match="test needs batches of exactly one input; the net's unpack_batch gave 2"):
        first_input(m, (torch.randn(3, 2), torch.randn(3, 2)), who="test")


def test_a_class_the_teacher_bans_adds_nothing_even_when_the_student_bans_it_too():
    """A student logit of -inf at a class the teacher also bans made the loss 0 * -inf, which is NaN."""
    from nnx._step_helpers import softened_kl

    loss = softened_kl(torch.tensor([[-math.inf, 0.0, 1.0]]), torch.tensor([[-math.inf, 0.5, 0.2]]), 1.0)
    assert torch.isfinite(loss)
    assert torch.allclose(loss, softened_kl(torch.tensor([[0.0, 1.0]]), torch.tensor([[0.5, 0.2]]), 1.0))
