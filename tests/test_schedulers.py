"""Tests for the Schedulers enum factory."""

from __future__ import annotations

import math

import pytest
import torch
from torch.optim import SGD, lr_scheduler

from nnx.nn.enum.schedulers import Schedulers
from nnx.nn.params.nn_scheduler_params import NNSchedulerParams


def _make_optimizer():
    params = [torch.nn.Parameter(torch.randn(2, 2))]
    return SGD(params, lr=1e-2)


def _base_params(**overrides):
    return NNSchedulerParams(
        min_lr=1e-7,
        factor=0.5,
        patience=5,
        cooldown=2,
        threshold=1e-3,
        **overrides,
    )


def test_reduce_lr_on_plateau():
    opt = _make_optimizer()
    sched = Schedulers.REDUCE_LR_ON_PLATEAU(opt, _base_params(), n_epochs=10)
    assert isinstance(sched, lr_scheduler.ReduceLROnPlateau)


def test_step_scheduler():
    opt = _make_optimizer()
    sched = Schedulers.STEP(opt, _base_params(step_size=3), n_epochs=10)
    assert isinstance(sched, lr_scheduler.StepLR)
    assert sched.step_size == 3


def test_cosine_annealing():
    opt = _make_optimizer()
    sched = Schedulers.COSINE_ANNEALING(opt, _base_params(T_max=10), n_epochs=10)
    assert isinstance(sched, lr_scheduler.CosineAnnealingLR)
    assert sched.T_max == 10


def test_one_cycle():
    opt = _make_optimizer()
    sched = Schedulers.ONE_CYCLE(opt, _base_params(max_lr=1e-1, total_steps=50), n_epochs=50)
    assert isinstance(sched, lr_scheduler.OneCycleLR)


def test_linear_warmup_decay():
    opt = _make_optimizer()
    sched = Schedulers.LINEAR_WARMUP_DECAY(
        opt,
        _base_params(warmup_steps=5, total_steps=20),
        n_epochs=20,
    )
    assert isinstance(sched, lr_scheduler.LambdaLR)
    # PyTorch (since 1.1) wants optimizer.step before lr_scheduler.step.
    # Step optimizer once with a fake loss so the warning doesn't fire.
    opt.zero_grad()
    for p in opt.param_groups[0]["params"]:
        p.grad = torch.zeros_like(p)
    opt.step()

    sched.step()
    lr_after_step1 = opt.param_groups[0]["lr"]
    # After warmup, LR should be at or near base_lr
    for _ in range(5):
        sched.step()
    lr_after_warmup = opt.param_groups[0]["lr"]
    assert lr_after_warmup > lr_after_step1


def test_scheduler_params_state_round_trip():
    """state() → from_state() preserves kind and kind-specific fields."""
    original = NNSchedulerParams(
        min_lr=1e-7,
        factor=0.5,
        patience=5,
        cooldown=2,
        threshold=1e-3,
        kind=Schedulers.COSINE_ANNEALING,
        T_max=100,
    )
    reconstructed = NNSchedulerParams.from_state(original.state())
    assert reconstructed.kind == Schedulers.COSINE_ANNEALING
    assert reconstructed.T_max == 100


def test_scheduler_params_backwards_compat_no_kind():
    """A params object without `kind` set must OMIT `kind` from state()
    so a plain ReduceLROnPlateau NNSchedulerParams hashes to the same
    run.id as before the Schedulers enum existed. Also: from_state
    tolerates either the omitted form (post-audit) or the explicit
    None form (pre-audit on-disk runs) — both deserialize to kind=None."""
    p = NNSchedulerParams(min_lr=1e-7, factor=0.5, patience=5, cooldown=2, threshold=1e-3)
    state = p.state()
    assert "kind" not in state, "kind=None must be omitted from state() to preserve run.id back-compat"
    # Round-trip from the omit-form.
    reconstructed = NNSchedulerParams.from_state(state)
    assert reconstructed.kind is None
    # And from the legacy explicit-None form (older on-disk run.yaml files).
    reconstructed_legacy = NNSchedulerParams.from_state({**state, "kind": None})
    assert reconstructed_legacy.kind is None


def test_linear_warmup_decay_first_epoch_lr_nonzero():
    """The scheduler steps once per EPOCH, so a 0.0 warmup factor at
    step 0 trains the entire first epoch at LR=0 (the pre-fix
    behavior). The ramp is 1-based: epoch 0 runs at base_lr/warmup."""
    opt = _make_optimizer()
    Schedulers.LINEAR_WARMUP_DECAY(
        opt,
        _base_params(warmup_steps=5, total_steps=20),
        n_epochs=20,
    )
    # LambdaLR applies the step-0 factor at construction time — this is
    # the LR epoch 0 actually trains with.
    assert opt.param_groups[0]["lr"] > 0.0


def test_linear_warmup_decay_never_overshoots_base_lr():
    """Across the warmup-to-decay boundary the factor must stay in
    (0, 1] and be non-increasing after warmup - guards the 1-based
    numerator against a future off-by-one overshooting base_lr."""
    opt = _make_optimizer()
    base_lr = opt.param_groups[0]["lr"]
    sched = Schedulers.LINEAR_WARMUP_DECAY(
        opt,
        _base_params(warmup_steps=5, total_steps=20),
        n_epochs=20,
    )
    opt.zero_grad()
    for p in opt.param_groups[0]["params"]:
        p.grad = torch.zeros_like(p)
    opt.step()

    lrs = [opt.param_groups[0]["lr"]]
    for _ in range(20):
        sched.step()
        lrs.append(opt.param_groups[0]["lr"])
    assert all(0.0 <= lr <= base_lr + 1e-12 for lr in lrs), lrs
    # Decay phase (post-warmup) is non-increasing.
    decay = lrs[5:]
    assert all(a >= b - 1e-12 for a, b in zip(decay, decay[1:], strict=False)), decay


def test_schedulers_reject_total_steps_below_n_epochs():
    """NNx steps schedulers once per EPOCH; total_steps < n_epochs is
    always a config error (OneCycle raises mid-train losing an epoch's
    idps; LINEAR_WARMUP_DECAY silently trains the tail at LR=0)."""
    import pytest

    for kind, extra in (
        (Schedulers.ONE_CYCLE, dict(max_lr=1e-2, total_steps=5)),
        (Schedulers.LINEAR_WARMUP_DECAY, dict(warmup_steps=2, total_steps=5)),
    ):
        opt = _make_optimizer()
        with pytest.raises(ValueError, match="once per epoch"):
            kind(opt, _base_params(**extra), n_epochs=10)


def _one_cycle_single_group(optimizer_max_lr: float, scheduler_max_lr: float):
    from nnx import NNOptimParams, Optims
    from nnx.optimizers import build_optimizer

    opt = build_optimizer(
        torch.nn.Linear(2, 2), NNOptimParams(name=Optims.SGD, max_lr=optimizer_max_lr, momentum=0.9, weight_decay=0.0)
    )
    params = NNSchedulerParams(
        min_lr=0.0,
        factor=0.5,
        patience=0,
        cooldown=0,
        threshold=0.0,
        kind=Schedulers.ONE_CYCLE,
        max_lr=scheduler_max_lr,
        total_steps=10,
    )
    return opt, Schedulers.ONE_CYCLE(opt, params, n_epochs=10)


def test_one_cycle_single_group_matches_native_one_cycle_exactly():
    """With the optimizer and scheduler both at max_lr=0.1 the default group
    peaks at exactly 0.1, and the LR trace is bit-identical to torch's own
    OneCycleLR(max_lr=0.1) at every step (#547)."""
    opt, sched = _one_cycle_single_group(0.1, 0.1)
    assert opt.param_groups[0]["max_lr"] == 0.1
    native_opt = SGD(torch.nn.Linear(2, 2).parameters(), lr=0.1, momentum=0.9)
    native = lr_scheduler.OneCycleLR(native_opt, max_lr=0.1, total_steps=10)
    ours, theirs = [], []
    for _ in range(10):
        ours.append(opt.param_groups[0]["lr"])
        theirs.append(native_opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
        native_opt.step()
        native.step()
    assert ours == theirs


def test_one_cycle_single_group_peaks_at_exactly_the_configured_max_lr():
    """Over a fixed-seed sweep of (optimizer max_lr, scheduler max_lr) pairs
    the default group peaks at exactly the scheduler's max_lr, never 1 ulp
    off it (#547)."""
    import random

    rng = random.Random(0)
    pairs = [(0.1, 0.1), (0.01, 0.03), (1e-4, 1e-4), (2e-4, 2e-4), (0.05, 0.05), (0.2, 0.2)]
    pairs += [(round(rng.uniform(1e-4, 1.0), 4) or 1e-4, round(rng.uniform(1e-4, 1.0), 4) or 1e-4) for _ in range(200)]
    off = []
    for optimizer_max_lr, scheduler_max_lr in pairs:
        opt, _ = _one_cycle_single_group(optimizer_max_lr, scheduler_max_lr)
        if opt.param_groups[0]["max_lr"] != scheduler_max_lr:
            off.append((optimizer_max_lr, scheduler_max_lr, opt.param_groups[0]["max_lr"]))
    assert off == []


# --- FEAT-157: warmup-stable-decay and constant -------------------------------------------------------


def _reference_wsd(step: int, *, warmup: int, total: int, fraction: float, shape: str) -> float:
    """Hägele et al.'s WSD with NNx's linear warm-up ((step + 1) / warmup) and a zero final factor."""
    n_anneal = int(fraction * total)
    n_hold = total - n_anneal
    if step < warmup:
        return (step + 1) / warmup
    if step < n_hold:
        return 1.0
    p = min(1.0, (step - n_hold) / n_anneal)
    return {"linear": 1 - p, "cosine": 0.5 * (1 + math.cos(math.pi * p)), "1-sqrt": 1 - math.sqrt(p)}[shape]


@pytest.mark.parametrize("shape", ["linear", "cosine", "1-sqrt"])
def test_wsd_follows_the_reference_formula(shape):
    opt = _make_optimizer()
    params = _base_params(kind=Schedulers.WSD, warmup_steps=3, total_steps=20, decay_fraction=0.25, decay_shape=shape)
    sched = Schedulers.WSD(opt, params, n_epochs=20)
    assert isinstance(sched, lr_scheduler.LambdaLR)
    lrs = [opt.param_groups[0]["lr"]]
    for _ in range(20):
        opt.step()
        sched.step()
        lrs.append(opt.param_groups[0]["lr"])
    for step, lr in enumerate(lrs):
        assert lr == pytest.approx(
            1e-2 * _reference_wsd(step, warmup=3, total=20, fraction=0.25, shape=shape), abs=1e-12
        )
    assert lrs[0] == pytest.approx(1e-2 / 3)
    assert lrs[2] == lrs[14] == lrs[15] == pytest.approx(1e-2)
    assert lrs[16] < 1e-2
    assert lrs[20] == 0.0


def test_constant_keeps_the_optimizer_lr():
    opt = _make_optimizer()
    sched = Schedulers.CONSTANT(opt, _base_params(kind=Schedulers.CONSTANT), n_epochs=5)
    for _ in range(5):
        opt.step()
        sched.step()
        assert opt.param_groups[0]["lr"] == pytest.approx(1e-2)


def _wsd(**overrides):
    return NNSchedulerParams(
        min_lr=1e-7, factor=0.5, patience=5, cooldown=2, threshold=1e-3, kind=Schedulers.WSD, **overrides
    )


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"decay_fraction": 0.25}, "kind=wsd requires decay_fraction and decay_shape"),
        ({"decay_fraction": 0.0, "decay_shape": "linear"}, r"0 < decay_fraction <= 1 when set, got 0\.0"),
        ({"decay_fraction": 1.5, "decay_shape": "linear"}, r"0 < decay_fraction <= 1 when set, got 1\.5"),
        (
            {"decay_fraction": 0.25, "decay_shape": "exp"},
            r"decay_shape must be one of \['1-sqrt', 'cosine', 'linear'\]",
        ),
        (
            {"decay_fraction": 0.01, "decay_shape": "linear", "warmup_steps": 2, "total_steps": 20},
            r"decay_fraction \(0\.01\) leaves the wsd schedule no decay step: int\(0\.01 \* total_steps 20\) = 0",
        ),
        (
            {"decay_fraction": 0.5, "decay_shape": "linear", "warmup_steps": 11, "total_steps": 20},
            r"warmup_steps \(11\) \+ decay steps \(10\) must be <= the wsd schedule's total_steps \(20\)",
        ),
    ],
)
def test_wsd_refuses_an_incomplete_or_impossible_schedule(overrides, message):
    with pytest.raises(ValueError, match=message):
        _wsd(**overrides)


def test_wsd_default_horizon_is_checked_at_build():
    params = _wsd(decay_fraction=0.5, decay_shape="linear", warmup_steps=4)
    with pytest.raises(ValueError, match=r"warmup_steps \(4\) \+ decay steps \(3\)"):
        Schedulers.WSD(_make_optimizer(), params, n_epochs=6)


def test_wsd_and_constant_state_round_trip_and_builder():
    built = (
        NNSchedulerParams.builder()
        .wsd(
            warmup_steps=2,
            total_steps=10,
            decay_fraction=0.2,
            decay_shape="1-sqrt",
            min_lr=0.0,
            factor=0.5,
            patience=0,
            cooldown=0,
            threshold=0.0,
        )
        .build()
    )
    assert built.state() == {
        "min_lr": 0.0,
        "factor": 0.5,
        "cooldown": 0,
        "patience": 0,
        "threshold": 0.0,
        "kind": "wsd",
        "total_steps": 10,
        "warmup_steps": 2,
        "decay_fraction": 0.2,
        "decay_shape": "1-sqrt",
    }
    assert NNSchedulerParams.from_state(built.state()) == built
    constant = (
        NNSchedulerParams.builder().constant(min_lr=0.0, factor=0.5, patience=0, cooldown=0, threshold=0.0).build()
    )
    assert constant.kind == Schedulers.CONSTANT
    assert constant.decay_fraction is None
    assert NNSchedulerParams.from_state(constant.state()) == constant


def test_wsd_trains_on_the_update_clock(tmp_path, monkeypatch):
    from torch.utils.data import DataLoader, TensorDataset

    from nnx import (
        Activations,
        Devices,
        Losses,
        LRMonitor,
        Nets,
        NNModel,
        NNModelParams,
        NNOptimParams,
        NNParams,
        NNTrainParams,
    )

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    torch.manual_seed(0)
    model = NNModel(
        net_params=NNParams(input_dim=4, output_dim=2, hidden_dims=[8], dropout_prob=0.0, activation=Activations.RELU),
        params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )
    loader = DataLoader(TensorDataset(torch.randn(16, 4), torch.randint(0, 2, (16,))), batch_size=4, shuffle=False)
    scheduler = (
        NNSchedulerParams.builder()
        .wsd(
            warmup_steps=2,
            total_steps=8,
            decay_fraction=0.25,
            decay_shape="linear",
            min_lr=0.0,
            factor=0.5,
            patience=0,
            cooldown=0,
            threshold=0.0,
        )
        .clock("optimizer_update")
        .build()
    )
    monitor = LRMonitor()
    model.train(
        params=NNTrainParams(
            n_epochs=2,
            seed=0,
            train_loader=loader,
            optim=NNOptimParams.builder().sgd(max_lr=0.1).build(),
            scheduler=scheduler,
            overwrite_existing=True,
        ),
        callbacks=[monitor],
    )
    expected = [0.1 * _reference_wsd(s, warmup=2, total=8, fraction=0.25, shape="linear") for s in range(1, 9)]
    assert [lr for _, lr in monitor.update_history] == pytest.approx(expected)


@pytest.mark.parametrize(
    ("overrides", "n_epochs", "n_updates"),
    [
        ({}, 1, None),
        ({"total_steps": 1}, 1, None),
        ({"clock": "optimizer_update"}, 5, 1),
        ({"clock": "optimizer_update", "total_steps": 1}, 1, None),
    ],
    ids=["default", "explicit", "update-clock", "update-clock-explicit"],
)
def test_one_cycle_refuses_a_single_step(overrides, n_epochs, n_updates):
    """torch's one-step cycle starts at its end: the whole run trained at max_lr / 250000."""
    params = _base_params(kind=Schedulers.ONE_CYCLE, max_lr=1e-2, **overrides)  # a saved run's params still load
    with pytest.raises(ValueError, match=r"one_cycle needs total_steps >= 2, got 1"):
        Schedulers.ONE_CYCLE(_make_optimizer(), params, n_epochs=n_epochs, n_updates=n_updates)


def test_one_cycle_over_two_steps_trains_near_its_peak():
    opt = _make_optimizer()
    Schedulers.ONE_CYCLE(opt, _base_params(kind=Schedulers.ONE_CYCLE, max_lr=1e-2, total_steps=2), n_epochs=1)
    assert opt.param_groups[0]["lr"] > 5e-3


def test_one_cycle_cycles_momentum_only_where_the_optimizer_has_one():
    """torch's cycle replaces the configured momentum / beta1; an optimizer with neither is built without it."""
    parameter = torch.nn.Parameter(torch.zeros(2))
    config = _base_params(max_lr=0.1, total_steps=4)
    sgd = SGD([parameter], lr=0.1, momentum=0.5)
    Schedulers.ONE_CYCLE(sgd, config, n_epochs=4)
    adam = torch.optim.Adam([parameter], lr=0.1, betas=(0.5, 0.99))
    Schedulers.ONE_CYCLE(adam, config, n_epochs=4)
    assert sgd.param_groups[0]["momentum"] == 0.95 and adam.param_groups[0]["betas"] == (0.95, 0.99)

    adagrad = torch.optim.Adagrad([parameter], lr=0.1)
    scheduler = Schedulers.ONE_CYCLE(adagrad, config, n_epochs=4)
    rates = []
    for _ in range(4):
        rates.append(adagrad.param_groups[0]["lr"])
        adagrad.step()
        scheduler.step()
    assert max(rates) == pytest.approx(0.1, rel=0.2) and "momentum" not in adagrad.param_groups[0]
