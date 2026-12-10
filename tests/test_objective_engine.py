"""FEAT-004: objectives over one shared update engine.

Loss terms carry explicit denominators; the engine combines them per update
window so uneven microbatches, short windows and masks give the full-batch
update, runs autocast → unscale → clip → step, applies a declared
non-finite policy and fires one committed-update event per successful
optimizer update — for NNModel.train and Trainer.train alike.
"""

from __future__ import annotations

import contextlib
import math
import os
import time
from typing import Any

import pytest
import torch
import torch.nn.functional as F

from nnx import (
    Activations,
    Callback,
    Checkpoints,
    Devices,
    Losses,
    Nets,
    NNCheckpoint,
    NNConvParams,
    NNModel,
    NNModelParams,
    NNOptimParams,
    NNParamGroupSpec,
    NNParams,
    NNRun,
    NNTrainerParams,
    NNTrainParams,
    Optims,
    TaskSpec,
    TaskValidationError,
    Trainer,
    set_seed,
)
from nnx._step_helpers import softened_kl
from nnx._update_engine import UpdateEngine, _term_scale
from nnx.nn.nn_model import _objective_microbatch
from nnx.objectives import (
    KDObjective,
    LossTerm,
    Objective,
    ObjectiveResult,
    SupervisedObjective,
    kd_objective,
    supervised_objective,
)
from tests import _task_steps as tasks
from tests._surgery import SURGERY_FORMS, unrecorded_surgery

RTOL, ATOL = 1e-6, 1e-7


# --- terms -------------------------------------------------------------------


def _engine(param: torch.nn.Parameter, **kwargs) -> UpdateEngine:
    return UpdateEngine(optimizers={"default": torch.optim.SGD([param], lr=0.0)}, **kwargs)


def test_summed_and_normalized_terms_keep_explicit_denominators():
    param = torch.nn.Parameter(torch.tensor(1.0))
    engine = _engine(param)
    engine.accumulate([LossTerm("m", param * 8, 2), LossTerm("s", param * 8, reduction="sum")])
    engine.accumulate([LossTerm("m", param * 1, 1), LossTerm("s", param * 1, reduction="sum")])
    values, total = engine.window_values()
    assert values == {"m": pytest.approx(3.0), "s": pytest.approx(9.0)}  # (8 + 1) / (2 + 1) and 8 + 1
    assert total == pytest.approx(12.0)
    (event,) = engine.commit(epoch_idx=0, batch_idx=1)
    assert event.losses == {"m": pytest.approx(3.0), "s": pytest.approx(9.0)} and event.microbatches == 2
    # d/dparam of the window loss: 9/3 + 9 = 12
    assert engine.commits == 1


def test_mixing_summed_and_normalized_terms_fails():
    param = torch.nn.Parameter(torch.tensor(1.0))
    engine = _engine(param)
    engine.accumulate([LossTerm("a", param * 8, 2)])
    with pytest.raises(ValueError, match="mixes 'mean' and 'sum' reductions"):
        engine.accumulate([LossTerm("a", param * 1, reduction="sum")])
    summed = _engine(param)
    summed.accumulate([LossTerm("t", param * 2, reduction="sum")])
    with pytest.raises(ValueError, match="mixes 'sum' and 'mean' reductions"):
        summed.accumulate([LossTerm("t", param * 3, 2)])  # a normalized term with samples is refused too
    with pytest.raises(ValueError, match="takes no denominator"):
        LossTerm("a", param * 1, 2, reduction="sum")
    with pytest.raises(ValueError, match="needs an explicit finite denominator"):
        LossTerm("a", param * 1)
    with pytest.raises(ValueError, match="scalar tensor"):
        LossTerm("a", torch.ones(2), 2)
    with pytest.raises(ValueError, match="duplicate loss terms"):
        _engine(param).accumulate([LossTerm("a", param, 1), LossTerm("a", param, 1)])


# --- parity with a full-batch reference ----------------------------------------


def _linear(output_dim: int = 2, weight=((0.25,), (-0.25,)), **model_kwargs) -> NNModel:
    model = NNModel(
        net_params=NNParams(
            input_dim=1, output_dim=output_dim, hidden_dims=[], dropout_prob=0.0, activation=Activations.RELU
        ),
        params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY, **model_kwargs),
    )
    with torch.no_grad():
        model.net.layers[0].weight.copy_(torch.tensor(weight))
        model.net.layers[0].bias.zero_()
    return model


X = torch.tensor([[1.0], [2.0], [4.0]])
Y = torch.tensor([0, 1, 1])


def _sgd(accumulate: int = 2, clip=None) -> NNOptimParams:
    return NNOptimParams(
        name=Optims.SGD,
        max_lr=0.1,
        momentum=0.0,
        weight_decay=0.0,
        accumulate_grad_batches=accumulate,
        grad_clip_norm=clip,
    )


def _fit(model: NNModel, batches, objective, *, epochs: int = 1, optim=None, callbacks=None, data_id=None) -> NNRun:
    return model.train(
        params=NNTrainParams(
            n_epochs=epochs,
            train_loader=batches,
            optim=optim or _sgd(),
            save_phase_checkpoints=False,
            data_id=data_id,
        ),
        objective=objective,
        callbacks=callbacks,
    )


def _reference_step(model: NNModel, loss_fn, clip=None) -> None:
    optimizer = torch.optim.SGD(model.net.parameters(), lr=0.1)
    optimizer.zero_grad()
    loss = loss_fn(model)
    loss.backward()
    if clip is not None:
        torch.nn.utils.clip_grad_norm_(model.net.parameters(), clip)
    optimizer.step()


def _assert_same_weights(a: NNModel, b: NNModel) -> None:
    for key, value in a.net.state_dict().items():
        torch.testing.assert_close(b.net.state_dict()[key], value, rtol=RTOL, atol=ATOL, msg=key)


@pytest.mark.parametrize(
    ("variant", "targets", "clip"),
    [
        ("evidence", Y, None),
        ("masked", torch.tensor([0, -100, 1]), None),
        ("all-ignored-microbatch", torch.tensor([0, 1, -100]), None),
        ("clipped", Y, 0.05),
    ],
)
def test_supervised_objective_matches_the_full_batch_update(tmp_path, monkeypatch, variant, targets, clip):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    reference = _linear()
    _reference_step(reference, lambda m: F.cross_entropy(m.net(X), targets), clip)
    model = _linear()
    _fit(model, [(X[:2], targets[:2]), (X[2:], targets[2:])], supervised_objective(), optim=_sgd(clip=clip))
    _assert_same_weights(reference, model)


def test_sum_reduction_losses_are_summed_not_normalized(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    reference = _linear()
    _reference_step(reference, lambda m: F.cross_entropy(m.net(X), Y, reduction="sum"))
    model = _linear()
    model.loss_fn = torch.nn.CrossEntropyLoss(reduction="sum")
    _fit(model, [(X[:2], Y[:2]), (X[2:], Y[2:])], supervised_objective())
    _assert_same_weights(reference, model)


def test_short_final_windows_commit_at_the_epoch_end(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    X5 = torch.tensor([[1.0], [2.0], [4.0], [-1.0], [0.5]])
    Y5 = torch.tensor([0, 1, 1, 0, 1])
    reference = _linear()
    _reference_step(reference, lambda m: F.cross_entropy(m.net(X5[:4]), Y5[:4]))  # window of 4 microbatches
    _reference_step(reference, lambda m: F.cross_entropy(m.net(X5[4:]), Y5[4:]))  # short window of 1
    model = _linear()
    run = _fit(model, [(X5[i : i + 1], Y5[i : i + 1]) for i in range(5)], supervised_objective(), optim=_sgd(4))
    _assert_same_weights(reference, model)
    assert [idp.update_count for idp in run.idps] == [0, 0, 0, 1, 2]


def _teacher() -> NNModel:
    return _linear(weight=((0.6,), (-0.3,)))


@pytest.mark.parametrize("targets", [Y, torch.tensor([0, -100, 1])], ids=["labels", "masked"])
def test_kd_objective_matches_the_full_batch_update(tmp_path, monkeypatch, targets):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    alpha, temperature = 0.3, 2.0
    teacher = _teacher()
    teacher_state = {k: v.clone() for k, v in teacher.net.state_dict().items()}
    reference = _linear()
    with torch.no_grad():
        teacher_logits = teacher.net(X)
    _reference_step(
        reference,
        lambda m: (
            alpha * softened_kl(m.net(X), teacher_logits, temperature)
            + (1 - alpha) * F.cross_entropy(m.net(X), targets)
        ),
    )
    model = _linear()
    _fit(
        model,
        [(X[:2], targets[:2]), (X[2:], targets[2:])],
        kd_objective(teacher, alpha=alpha, temperature=temperature),
    )
    _assert_same_weights(reference, model)
    for key, value in teacher.net.state_dict().items():
        assert torch.equal(value, teacher_state[key]), key  # the teacher never moves


# --- ordering and non-finite policy ---------------------------------------------


class _FakeScaler:
    """Records the AMP protocol (CPU stand-in for torch.amp.GradScaler)."""

    def __init__(self, calls: list, params, *, skip: bool = False):
        self.calls, self.params, self.scale_value, self.skip = calls, params, 4.0, skip

    def scale(self, tensor):
        self.calls.append("scale")
        return tensor * self.scale_value

    def unscale_(self, optimizer):
        self.calls.append("unscale")
        for param in self.params:
            if param.grad is not None:
                param.grad /= self.scale_value

    def step(self, optimizer):
        self.calls.append("step")
        if not self.skip:
            optimizer.step()

    def update(self):
        self.calls.append("update")
        if self.skip:
            self.scale_value /= 2  # what GradScaler does after an inf/NaN step

    def get_scale(self):
        return self.scale_value


def _run_window(engine: UpdateEngine, objective, model: NNModel) -> None:
    _objective_microbatch(
        engine, objective, model=model, batch=(X, Y), epoch_idx=0, batch_idx=0, extra_metrics=None, close_window=True
    )


def test_autocast_unscale_clip_and_step_run_in_that_order(monkeypatch):
    calls: list[str] = []
    model = _linear()
    params = list(model.net.parameters())

    @contextlib.contextmanager
    def autocast():
        calls.append("autocast-enter")
        yield
        calls.append("autocast-exit")

    def objective(ctx):
        calls.append("forward")
        return supervised_objective()(ctx)

    real_clip = torch.nn.utils.clip_grad_norm_

    def clip(parameters, max_norm, *args, **kwargs):
        calls.append("clip")
        return real_clip(parameters, max_norm, *args, **kwargs)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", clip)
    events = []
    engine = UpdateEngine(
        optimizers={"default": torch.optim.SGD(params, lr=0.1)},
        scaler=_FakeScaler(calls, params),
        clip_norms={"default": 1.0},
        autocast=autocast,
        listeners=[events.append],
    )
    _run_window(engine, objective, model)
    assert calls == ["autocast-enter", "forward", "autocast-exit", "scale", "unscale", "clip", "step", "update"]
    assert len(events) == 1

    # the reference update: the scaler's scaling cancels out exactly
    reference = _linear()
    _reference_step(reference, lambda m: F.cross_entropy(m.net(X), Y), clip=1.0)
    _assert_same_weights(reference, model)


def test_a_scaler_skipped_step_fires_no_success_hook():
    calls: list[str] = []
    model = _linear()
    before = {k: v.clone() for k, v in model.net.state_dict().items()}
    params = list(model.net.parameters())
    events = []
    engine = UpdateEngine(
        optimizers={"default": torch.optim.SGD(params, lr=0.1)},
        scaler=_FakeScaler(calls, params, skip=True),
        listeners=[events.append],
    )
    _run_window(engine, supervised_objective(), model)
    assert events == [] and engine.skipped == 1 and engine.commits == 0
    for key, value in model.net.state_dict().items():
        assert torch.equal(value, before[key]), key


def test_every_named_optimizer_counts_a_committed_window():
    """A committed window advances every optimizer's update count — one
    whose parameters got no gradient (frozen) is not stepped, but its
    update clock stays aligned with the others."""
    model = _linear()
    weight, bias = model.net.layers[0].weight, model.net.layers[0].bias
    bias.requires_grad_(False)  # frozen for this window
    before = bias.detach().clone()
    events = []
    bias_optimizer = torch.optim.SGD([bias], lr=0.1)
    bias_steps = []
    bias_optimizer.register_step_post_hook(lambda optimizer, args, kwargs: bias_steps.append(1))
    engine = UpdateEngine(
        optimizers={"weight": torch.optim.SGD([weight], lr=0.1), "bias": bias_optimizer},
        listeners=[events.append],
    )
    _run_window(engine, supervised_objective(), model)
    assert sorted((event.optimizer, event.update_idx) for event in events) == [("bias", 1), ("weight", 1)]
    assert engine.commits == 1
    assert torch.equal(bias.detach(), before)  # counted, not changed
    assert bias_steps == []  # not stepped: its step hooks never fire


def _nan_objective(ctx):
    term = supervised_objective()(ctx).terms[0]
    return ObjectiveResult((LossTerm("loss", term.numerator * math.nan, term.denominator),))


def _inf_gradient_objective(ctx):
    weight = ctx.model.net.layers[0].weight
    # finite value (0), infinite gradient (d sqrt(x) / dx at 0)
    numerator = torch.sqrt((weight - weight.detach()).sum())
    return ObjectiveResult((LossTerm("loss", numerator, 1),))


@pytest.mark.parametrize("objective", [_nan_objective, _inf_gradient_objective], ids=["loss", "gradients"])
def test_non_finite_windows_fail_or_skip_as_declared_and_never_step(objective):
    for policy in ("fail", "skip"):
        model = _linear()
        before = {k: v.clone() for k, v in model.net.state_dict().items()}
        events = []
        engine = UpdateEngine(
            optimizers={"default": torch.optim.SGD(model.net.parameters(), lr=0.1)},
            nonfinite=policy,
            listeners=[events.append],
        )
        if policy == "fail":
            with pytest.raises(FloatingPointError, match="nothing was stepped"):
                _run_window(engine, objective, model)
        else:
            _run_window(engine, objective, model)
            assert engine.skipped == 1
        assert events == [] and engine.commits == 0
        for key, value in model.net.state_dict().items():
            assert torch.equal(value, before[key]), (policy, key)
        assert all(p.grad is None for p in model.net.parameters())


# --- committed-update events and counters ---------------------------------------


class _Counter(Callback):
    def __init__(self):
        self.events = []
        self.counts = []

    def on_optimizer_update(self, ctx, event):
        self.events.append(event)
        self.counts.append(ctx.update_count)


def test_one_committed_update_event_per_successful_update(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    X10 = torch.linspace(-1, 1, 10).reshape(10, 1)
    Y10 = (X10[:, 0] > 0).long()
    batches = [(X10[i : i + 2], Y10[i : i + 2]) for i in range(0, 10, 2)]  # five microbatches per epoch
    counter = _Counter()
    run = _fit(_linear(), batches, supervised_objective(), epochs=2, optim=_sgd(2), callbacks=[counter])
    # windows [0, 1], [2, 3], [4] per epoch → three updates per epoch
    assert [e.update_idx for e in counter.events] == [1, 2, 3, 4, 5, 6] == counter.counts
    assert [e.microbatches for e in counter.events] == [2, 2, 1, 2, 2, 1]
    assert [(e.epoch_idx, e.batch_idx) for e in counter.events] == [(0, 1), (0, 3), (0, 4), (1, 1), (1, 3), (1, 4)]
    assert all(isinstance(v, float) for e in counter.events for v in (e.loss, *e.losses.values()))
    # counters stay distinct in the records and survive idps.csv
    assert [(i.iter_idx, i.epoch_idx, i.update_count) for i in run.idps] == [
        (0, 0, 0),
        (1, 0, 1),
        (2, 0, 1),
        (3, 0, 2),
        (4, 0, 3),
        (5, 1, 3),
        (6, 1, 4),
        (7, 1, 4),
        (8, 1, 5),
        (9, 1, 6),
    ]
    assert [i.update_count for i in NNRun.load(run.id).idps] == [i.update_count for i in run.idps]

    # a skipped window takes no update and fires no event
    skip_at = iter(range(100))

    class SkipThird:
        nonfinite = "skip"

        def __call__(self, ctx):
            result = supervised_objective()(ctx)
            if next(skip_at) == 2:
                return _nan_objective(ctx)
            return result

    counter = _Counter()
    _fit(_linear(), batches, SkipThird(), epochs=2, optim=_sgd(2), callbacks=[counter], data_id="skip")
    assert [e.update_idx for e in counter.events] == [1, 2, 3, 4, 5]


def test_step_functions_and_objectives_are_never_both_owners(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    class Exploding:
        def __iter__(self):
            raise AssertionError("the loader must not be iterated")

    class Spy(Callback):
        began = False

        def on_train_begin(self, ctx):
            Spy.began = True

    model = _linear()
    before = {k: v.clone() for k, v in model.net.state_dict().items()}
    with pytest.raises(ValueError, match="train_step_fn or objective, not both"):
        model.train(
            params=NNTrainParams(n_epochs=1, train_loader=Exploding()),
            callbacks=[Spy()],
            train_step_fn=lambda ctx: None,
            objective=supervised_objective(),
        )

    trainer_params = (
        NNTrainerParams.builder()
        .n_epochs(1)
        .train_loader(Exploding())
        .optimizer("main", NNOptimParams.builder().sgd(max_lr=0.1).build())
        .build()
    )
    with pytest.raises(ValueError, match="trainer_step_fn or objective, not both"):
        Trainer(model).train(
            params=trainer_params,
            trainer_step_fn=lambda ctx: None,
            objective=supervised_objective(),
            callbacks=[Spy()],
        )
    with pytest.raises(ValueError, match="trainer_step_fn is required \\(or pass an objective\\)"):
        Trainer(model).train(params=trainer_params, callbacks=[Spy()])
    mismatched = (
        NNTrainerParams.builder()
        .n_epochs(1)
        .train_loader(Exploding())
        .optimizer(
            "a",
            NNOptimParams.builder()
            .sgd(max_lr=0.1)
            .accumulate_grad(2)
            .param_groups([NNParamGroupSpec(name_pattern="layers.0.weight")])
            .build(),
        )
        .optimizer(
            "b",
            NNOptimParams.builder()
            .sgd(max_lr=0.1)
            .param_groups([NNParamGroupSpec(name_pattern="layers.0.bias")])
            .build(),
        )
        .build()
    )
    with pytest.raises(ValueError, match="accumulate_grad_batches must agree"):
        Trainer(model).train(params=mismatched, objective=supervised_objective(), callbacks=[Spy()])
    assert Spy.began is False and not os.path.exists("runs")
    for key, value in model.net.state_dict().items():
        assert torch.equal(value, before[key]), key


def test_trainer_runs_objectives_through_the_same_engine(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    reference = _linear()
    _reference_step(reference, lambda m: F.cross_entropy(m.net(X), Y))
    model = _linear()
    params = (
        NNTrainerParams.builder()
        .n_epochs(1)
        .train_loader([(X[:2], Y[:2]), (X[2:], Y[2:])])
        .optimizer(
            "weight",
            NNOptimParams.builder()
            .sgd(max_lr=0.1, momentum=0.0)
            .accumulate_grad(2)
            .param_groups([NNParamGroupSpec(name_pattern="layers.0.weight")])
            .build(),
        )
        .optimizer(
            "bias",
            NNOptimParams.builder()
            .sgd(max_lr=0.1, momentum=0.0)
            .accumulate_grad(2)
            .param_groups([NNParamGroupSpec(name_pattern="layers.0.bias")])
            .build(),
        )
        .save_phase_checkpoints(False)
        .build()
    )
    counter = _Counter()
    run = Trainer(model).train(params=params, objective=supervised_objective(), callbacks=[counter])
    _assert_same_weights(reference, model)  # both named optimizers stepped once, on the combined window
    assert sorted((e.optimizer, e.update_idx) for e in counter.events) == [("bias", 1), ("weight", 1)]
    assert [i.update_count for i in run.idps] == [0, 1]


# --- review hardening -------------------------------------------------------------


class _FreezeWeightInEpoch(Callback):
    """Gradual (un)freezing: the weight is frozen for epoch 0 only."""

    def __init__(self):
        self.weights = []

    def on_epoch_begin(self, ctx):
        ctx.model.net.layers[0].weight.requires_grad = ctx.epoch != 0

    def on_epoch_end(self, ctx):
        self.weights.append(ctx.model.net.layers[0].weight.detach().clone())


@pytest.mark.parametrize("accumulate", [1, 2], ids=["single-microbatch-window", "accumulated-window"])
def test_parameters_frozen_between_epochs_train_like_the_default_step(tmp_path, monkeypatch, accumulate):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    batches = [(X[:2], Y[:2]), (X[2:], Y[2:])]
    initial = _linear().net.layers[0].weight.detach().clone()
    reference, ref_freeze = _linear(), _FreezeWeightInEpoch()
    reference.train(
        params=NNTrainParams(
            n_epochs=2, train_loader=batches, optim=_sgd(accumulate), save_phase_checkpoints=False, data_id="step"
        ),
        callbacks=[ref_freeze],
    )
    model, freeze = _linear(), _FreezeWeightInEpoch()
    _fit(model, batches, supervised_objective(), epochs=2, optim=_sgd(accumulate), callbacks=[freeze])
    assert torch.equal(freeze.weights[0], initial)  # frozen in epoch 0: never updated, no crash
    assert not torch.equal(freeze.weights[1], initial)  # unfrozen again: trained
    _assert_same_weights(reference, model)


def test_objective_runs_record_the_exact_whole_epoch_training_loss(tmp_path, monkeypatch):
    from nnx.monitors import MonitorSpec

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    targets = torch.tensor([0, -100, 1])  # the first microbatch has one valid target of two
    with torch.no_grad():
        expected = float(F.cross_entropy(_linear().net(X), targets))  # one window: weights fixed in the epoch
    monitor = MonitorSpec(metric="loss", split="train", mode="min")

    def params(batches, data_id):
        return NNTrainParams(
            n_epochs=1,
            train_loader=batches,
            optim=_sgd(2),
            save_phase_checkpoints=False,
            monitor=monitor,
            data_id=data_id,
        )

    run = _linear().train(
        params=params([(X[:2], targets[:2]), (X[2:], targets[2:])], "masked"), objective=supervised_objective()
    )
    summary = run.idps[-1].train_summary
    assert summary is not None and summary.loss == pytest.approx(expected, rel=1e-6)
    assert summary.metrics in (None, {})  # like step functions: declared metrics are validation-only

    summed = _linear()
    summed.loss_fn = torch.nn.CrossEntropyLoss(reduction="sum")
    with torch.no_grad():
        total = float(F.cross_entropy(summed.net(X), Y, reduction="sum"))
    run = summed.train(params=params([(X[:2], Y[:2]), (X[2:], Y[2:])], "summed"), objective=supervised_objective())
    summary = run.idps[-1].train_summary
    assert summary is not None and summary.loss == pytest.approx(total, rel=1e-6)  # a total, not a mean


class _FetchLog:
    def __init__(self, log):
        self.log = log

    def __iter__(self):
        for i in range(3):
            self.log.append(("fetch", i))
            yield X[i : i + 1], Y[i : i + 1]


def test_trainer_step_functions_keep_the_plain_fetch_order(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    log: list[tuple[str, int]] = []

    def step(ctx):
        log.append(("step", ctx.batch_idx))
        from nnx.nn.params.nn_evaluation_data_point import NNEvaluationDataPoint

        return NNEvaluationDataPoint(loss=0.0)

    params = (
        NNTrainerParams.builder()
        .n_epochs(1)
        .train_loader(_FetchLog(log))
        .optimizer("default", NNOptimParams.builder().sgd(max_lr=0.1, momentum=0.0).build())
        .save_phase_checkpoints(False)
        .build()
    )
    Trainer(_linear()).train(params=params, trainer_step_fn=step)
    # each batch is fetched only when its step runs — no lookahead
    assert log == [("fetch", 0), ("step", 0), ("fetch", 1), ("step", 1), ("fetch", 2), ("step", 2)]


def test_single_microbatch_windows_take_one_backward_pass_and_zero_weights_none(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    teacher = _teacher()
    with torch.no_grad():
        teacher_logits = teacher.net(X)
    alpha, temperature = 0.3, 2.0
    reference = _linear()
    _reference_step(
        reference,
        lambda m: (
            alpha * softened_kl(m.net(X), teacher_logits, temperature) + (1 - alpha) * F.cross_entropy(m.net(X), Y)
        ),
    )
    calls = []
    backward = torch.autograd.backward

    def counting_backward(*args, **kwargs):
        calls.append(1)
        return backward(*args, **kwargs)

    # The engine's entry point (#576): each pass back-propagates into the term buffers in place.
    monkeypatch.setattr(torch.autograd, "backward", counting_backward)
    model = _linear()
    _fit(model, [(X, Y)], kd_objective(teacher, alpha=alpha, temperature=temperature), optim=_sgd(1))
    assert len(calls) == 1  # two terms, one window of one microbatch: one backward pass
    _assert_same_weights(reference, model)

    calls.clear()
    _fit(_linear(), [(X[:2], Y[:2]), (X[2:], Y[2:])], kd_objective(teacher, alpha=1.0), optim=_sgd(2), data_id="a1")
    assert len(calls) == 2  # the zero-weight supervised term is never back-propagated


def test_each_term_is_read_from_the_device_once(monkeypatch):
    """FEAT-151: the terms of a microbatch come off the device in one ``tolist``
    transfer, and no term is read with ``float()``."""
    param = torch.nn.Parameter(torch.tensor(1.0))
    engine = _engine(param)
    result = ObjectiveResult((LossTerm("a", param * 2, 1), LossTerm("b", param * 3, reduction="sum")))
    reads = []
    transfers = []
    to_float = torch.Tensor.__float__
    to_list = torch.Tensor.tolist

    def counting_float(self):
        reads.append(1)
        return to_float(self)

    def counting_tolist(self):
        transfers.append(tuple(self.shape))
        return to_list(self)

    monkeypatch.setattr(torch.Tensor, "__float__", counting_float)
    monkeypatch.setattr(torch.Tensor, "tolist", counting_tolist)
    result.loss()
    [term.value for term in result.terms]
    engine.accumulate(result.terms)
    result.loss()
    assert len(reads) == 0
    assert transfers == [(2,)]


# --- term buffers in place (#576) ------------------------------------------------


def _peak_gradient_sets(n_terms: int, accumulate: int = 4) -> tuple[float, float]:
    """Peak live CPU tensor memory above the start, in gradient sets, while
    a window's microbatches back-propagate and while it commits. Eight
    equal layers: one parameter's fresh gradient (the transient of an
    in-place accumulation) is an eighth of a set."""
    from torch.profiler import ProfilerActivity, profile

    torch.manual_seed(0)
    width = 256
    net = torch.nn.Sequential(*(torch.nn.Linear(width, width, bias=False) for _ in range(8)))
    one_set = sum(param.numel() * param.element_size() for param in net.parameters())
    engine = UpdateEngine(optimizers={"default": torch.optim.SGD(net.parameters(), lr=1e-3)})
    inputs = torch.randn(accumulate, 4, width)
    with profile(activities=[ProfilerActivity.CPU], profile_memory=True, record_shapes=True, with_stack=True) as prof:
        for i in range(accumulate):
            output = net(inputs[i])
            # normalized terms over the microbatch's rows: the shape kd_objective returns
            terms = [LossTerm(f"term{k}", (output * (k + 1)).square().sum(), 4) for k in range(n_terms)]
            engine.accumulate(terms, closes_window=i == accumulate - 1)
        commit_at = time.time_ns()
        (event,) = engine.commit(epoch_idx=0, batch_idx=accumulate - 1)
    assert event.microbatches == accumulate
    live = start = 0
    peaks = [0, 0]  # the microbatches, the commit
    for at, action, _, size in sorted(prof._memory_profile().timeline, key=lambda row: row[0]):
        if action.name == "PREEXISTING":
            start += size
        live += size if action.name in ("CREATE", "PREEXISTING") else -size if action.name == "DESTROY" else 0
        phase = int(at >= commit_at)
        peaks[phase] = max(peaks[phase], live)
    return (peaks[0] - start) / one_set, (peaks[1] - start) / one_set


@pytest.mark.parametrize("n_terms", [1, 2], ids=["one-term", "two-terms"])
def test_an_accumulated_window_peaks_at_its_term_buffers(n_terms):
    """#576: with accumulate_grad_batches=4 a window holds one gradient set
    per term and nothing beside them — autograd adds each microbatch into
    the buffers in place, and the commit builds the gradients in them. It
    peaked at 2.13 sets in the microbatches and 2.00 at the commit for one
    term, 4.13 and 3.25 for two."""
    microbatches, commit = _peak_gradient_sets(n_terms)
    assert n_terms <= microbatches <= n_terms + 0.25
    assert commit <= n_terms + 0.25


def test_term_buffers_accumulate_in_place_and_leave_unused_parameters_alone():
    """#576, on every supported torch (the 2.4 floor included): the
    backward into a term's buffers accepts parameters the term never
    reaches, and adds each later microbatch into the same tensors."""
    used = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    other = torch.nn.Parameter(torch.tensor(3.0))
    idle = torch.nn.Parameter(torch.tensor(5.0))  # no term reaches it
    engine = UpdateEngine(optimizers={"default": torch.optim.SGD([used, other, idle], lr=0.5)})
    engine.accumulate([LossTerm("a", (used * used).sum(), 1), LossTerm("b", (used * other).sum(), reduction="sum")])
    first = {name: list(window.grads) for name, window in engine._terms.items()}
    assert first["a"][1] is None and first["a"][2] is None and first["b"][2] is None
    assert used.grad is None and other.grad is None  # the engine holds them between microbatches
    engine.accumulate(
        [LossTerm("a", (3 * used).sum(), 1), LossTerm("b", (2 * used * other).sum(), reduction="sum")],
        closes_window=True,
    )
    for name, window in engine._terms.items():
        for before, after in zip(first[name], window.grads, strict=True):
            assert after is before, name  # None stays None; a buffer is added to in place
    (event,) = engine.commit(epoch_idx=0, batch_idx=1)
    # a: ([2, 4] + [3, 3]) / 2; b: [3, 3] + [6, 6] for `used`, 3 + 6 for `other`
    assert torch.equal(used.detach(), torch.tensor([1.0, 2.0]) - 0.5 * torch.tensor([11.5, 12.5]))
    assert torch.equal(other.detach(), torch.tensor(3.0 - 0.5 * 9.0)) and torch.equal(idle.detach(), torch.tensor(5.0))
    assert event.losses == {"a": 7.0, "b": 27.0}  # (5 + 9) / 2 and 9 + 18


class _ZeroingHookFrom:
    """``inner``, with a post-accumulate-grad hook that zeroes ``.grad`` (the
    optimizer-in-backward pattern's shape) on every parameter from batch
    ``at`` of epoch 0."""

    def __init__(self, inner, at: int):
        self.inner, self.at, self.calls = inner, at, []

    def _hook(self, param):
        self.calls.append(1)
        param.grad.zero_()

    def __call__(self, ctx):
        if (ctx.epoch_idx, ctx.batch_idx) == (0, self.at):
            for param in ctx.model.net.parameters():
                param.register_post_accumulate_grad_hook(self._hook)
        return self.inner(ctx)


@pytest.mark.parametrize(
    ("accumulate", "at"),
    [(1, 0), (2, 0), (2, 1)],
    ids=["one-microbatch-windows", "accumulated-windows", "hooked-mid-window"],
)
def test_post_accumulate_grad_hooks_never_run_in_an_objective_run(tmp_path, monkeypatch, accumulate, at):
    """#576 review: the in-place backward ran such a hook on a term buffer
    in ``.grad``, once per term and microbatch, and a hook zeroing it
    changed the update. A window with one gathers its gradients out of
    place, as before: the hook never runs, and the run is bit for bit the
    unhooked one."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    batches = [(X[:1], Y[:1]), (X[1:2], Y[1:2]), (X[2:], Y[2:])]
    reference, model = _linear(), _linear()
    _fit(reference, batches, kd_objective(_teacher(), alpha=0.3), epochs=2, optim=_sgd(accumulate), data_id="plain")
    hooked = _ZeroingHookFrom(kd_objective(_teacher(), alpha=0.3), at)
    _fit(model, batches, hooked, epochs=2, optim=_sgd(accumulate), data_id="hooked")
    assert hooked.calls == []
    for key, value in reference.net.state_dict().items():
        assert torch.equal(model.net.state_dict()[key], value), key


def test_a_hooked_window_sums_gradients_that_share_memory_out_of_place():
    """``torch.autograd.grad`` may hand two parameters one gradient tensor
    (``a + b``), so a window gathered out of place also sums out of place."""
    a, b = torch.nn.Parameter(torch.zeros(2)), torch.nn.Parameter(torch.zeros(2))
    a.register_post_accumulate_grad_hook(lambda param: None)
    engine = UpdateEngine(optimizers={"default": torch.optim.SGD([a, b], lr=1.0)})
    engine.accumulate([LossTerm("t", (a + b).sum(), 2), LossTerm("u", (3 * a).sum(), reduction="sum")])
    engine.commit(epoch_idx=0, batch_idx=0)
    assert torch.equal(a.detach(), torch.full((2,), -3.5)) and torch.equal(b.detach(), torch.full((2,), -0.5))


def _retyped_window(engine_class, case: str) -> torch.nn.Module:
    """A two-microbatch window whose second layer turns float64 between its
    microbatches: ``"refused"`` back-propagates into its float32 buffers
    again, ``"unlike-buffers"`` gives it a float64 buffer of a second term
    beside a float32 one."""
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Linear(4, 1))
    engine = engine_class(optimizers={"default": torch.optim.SGD(net.parameters(), lr=0.1)})
    x = torch.randn(2, 3, generator=torch.Generator().manual_seed(0))
    engine.accumulate([LossTerm("a", net(x).sum(), 2), LossTerm("b", net[0](x).sum(), reduction="sum")])
    net[1].double()
    out = net[1](net[0](x).double()).sum()
    if case == "refused":
        terms = [LossTerm("a", out, 2), LossTerm("b", net[0](x).sum(), reduction="sum")]
    else:
        terms = [LossTerm("a", out * 0, 0), LossTerm("b", out, reduction="sum")]  # "a" has no samples here
    engine.accumulate(terms, closes_window=True)
    assert all(param.grad is None for param in net.parameters())  # nothing left aliasing a term buffer
    (event,) = engine.commit(epoch_idx=0, batch_idx=1)
    assert event.microbatches == 2
    return net


@pytest.mark.parametrize("case", ["refused", "unlike-buffers"])
def test_a_parameter_retyped_mid_window_finishes_the_window_as_before(case):
    """#576 review: a parameter refusing its term buffer left the parameters
    assigned before it with ``.grad`` aliasing their buffers, and the
    window failed; a float32 and a float64 buffer of one parameter were
    summed into float32, which the parameter refused. The engine hands
    the assigned buffers back and finishes such a window out of place, as
    before: promoted to float64, the same update."""
    reference, net = _retyped_window(_OutOfPlaceEngine, case), _retyped_window(UpdateEngine, case)
    for (name, expected), param in zip(reference.named_parameters(), net.parameters(), strict=True):
        assert param.dtype == expected.dtype and torch.equal(param, expected), name


class _OutOfPlaceEngine(UpdateEngine):
    """The engine's arithmetic before #576, as the bit-identity reference:
    every gradient from ``torch.autograd.grad``, microbatches and terms
    summed out of place. ``contiguous`` stores each gradient row-major, as
    the default step's ``.backward()`` stores a contiguous parameter's."""

    contiguous = False

    def _backward(self, loss, active, grads, *, retain_graph):
        if self.scaler is not None:
            loss = self.scaler.scale(loss)
        fresh = torch.autograd.grad(
            loss, [self._params[j] for j in active], retain_graph=retain_graph, allow_unused=True
        )
        for j, grad in zip(active, fresh, strict=True):
            if grad is not None:
                grad = grad.detach().contiguous() if self.contiguous else grad.detach()
                grads[j] = grad if grads[j] is None else grads[j] + grad

    def _assign_gradients(self):
        for j, param in enumerate(self._params):
            if not param.requires_grad:
                param.grad = None
            elif self._fused is not None:
                param.grad = self._fused[j]
            else:
                combined = None
                for window in self._terms.values():
                    grad = window.grads[j] if window.grads else None
                    if grad is not None:
                        contribution = grad * _term_scale(window.reduction, window.weight, window.denominator)
                        combined = contribution if combined is None else combined + contribution
                param.grad = combined


def _scaled(engine_class):
    """``engine_class`` with a CPU AMP loss scaler (fp16 itself runs on CUDA only)."""

    class Scaled(engine_class):
        def __init__(self, **kwargs):
            super().__init__(**{**kwargs, "scaler": torch.amp.GradScaler("cpu", init_scale=2.0**10)})

    return Scaled


def _two_layers(seed: int = 0) -> NNModel:
    torch.manual_seed(seed)
    return NNModel(
        net_params=NNParams(input_dim=1, output_dim=2, hidden_dims=[3], dropout_prob=0.0, activation=Activations.RELU),
        params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )


def _three_terms(ctx):
    """A normalized term, a summed one only the last layer reaches, and one of weight 0."""
    x, y = ctx.batch
    valid = y != -100
    numerator = F.cross_entropy(ctx.model.net(x), y, reduction="sum")
    last = ctx.model.net.layers[-1].weight
    return ObjectiveResult(
        (
            LossTerm("ce", numerator, int(valid.sum()), weight=0.7),
            LossTerm("l2", (last**2).sum(), reduction="sum", weight=0.01),
            LossTerm("unweighted", 2 * numerator, int(valid.sum()), weight=0.0),
        )
    )


class _FreezeMidWindow:
    """``inner``, with the first layer's bias frozen from microbatch 1 to 3 of each epoch."""

    def __init__(self, inner):
        self.inner = inner

    def __call__(self, ctx):
        ctx.model.net.layers[0].bias.requires_grad_(not 1 <= ctx.batch_idx < 3)
        return self.inner(ctx)


class _FreezeFirstWeightInEpoch0(Callback):
    def on_epoch_begin(self, ctx):
        ctx.model.net.layers[0].weight.requires_grad = ctx.epoch != 0


_BIT_IDENTITY_OBJECTIVES = {
    "one-term": lambda: supervised_objective(),
    "two-terms": lambda: kd_objective(_two_layers(seed=1), alpha=0.3, temperature=2.0),
    "weight-0-and-unreached": lambda: _three_terms,
    "frozen-and-unfrozen": lambda: _FreezeMidWindow(kd_objective(_two_layers(seed=1), alpha=0.6, temperature=3.0)),
}


def _bit_identity_fit(via: str, objective: str, accumulate: int, data_id: str) -> tuple[NNModel, NNRun, list]:
    generator = torch.Generator().manual_seed(4)
    X12 = torch.randn(12, 1, generator=generator)
    Y12 = torch.randint(0, 2, (12,), generator=generator)
    Y12[[1, 5]] = -100
    sizes, batches, start = [3, 1, 2, 4, 2], [], 0  # unequal microbatches
    for size in sizes:
        batches.append((X12[start : start + size], Y12[start : start + size]))
        start += size
    model, counter = _two_layers(), _Counter()
    callbacks = [counter] + ([_FreezeFirstWeightInEpoch0()] if objective == "frozen-and-unfrozen" else [])
    if via == "NNModel.train":
        run = _fit(
            model,
            batches,
            _BIT_IDENTITY_OBJECTIVES[objective](),
            epochs=2,
            optim=NNOptimParams.builder()
            .sgd(max_lr=0.1, momentum=0.9)
            .accumulate_grad(accumulate)
            .grad_clip(0.5)
            .build(),
            callbacks=callbacks,
            data_id=data_id,
        )
    else:
        params = (
            NNTrainerParams.builder()
            .n_epochs(2)
            .train_loader(batches)
            .optimizer(
                "first",
                NNOptimParams.builder()
                .sgd(max_lr=0.1, momentum=0.9)
                .accumulate_grad(accumulate)
                .grad_clip(0.5)
                .param_groups([NNParamGroupSpec(name_pattern="layers.0.*")])
                .build(),
            )
            .optimizer(
                "second",
                NNOptimParams.builder()
                .adam(max_lr=0.01)
                .accumulate_grad(accumulate)
                .param_groups([NNParamGroupSpec(name_pattern="layers.1.*")])
                .build(),
            )
            .save_phase_checkpoints(False)
            .data_id(data_id)
            .build()
        )
        run = Trainer(model).train(params=params, objective=_BIT_IDENTITY_OBJECTIVES[objective](), callbacks=callbacks)
    return model, run, counter.events


@pytest.mark.parametrize("amp", [False, True], ids=["fp32", "grad-scaler"])
@pytest.mark.parametrize("accumulate", [1, 3], ids=["one-microbatch-windows", "accumulated-windows"])
@pytest.mark.parametrize("objective", list(_BIT_IDENTITY_OBJECTIVES))
@pytest.mark.parametrize("via", ["NNModel.train", "Trainer.train"])
def test_objective_runs_match_the_out_of_place_engine_bit_for_bit(
    tmp_path, monkeypatch, via, objective, accumulate, amp
):
    """#576: building the gradients in place changes no bit of the
    parameters, the losses or the committed-update events."""
    import nnx._update_engine as engine_module

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    fits = {}
    for label, engine_class in (("reference", _OutOfPlaceEngine), ("engine", UpdateEngine)):
        monkeypatch.setattr(engine_module, "UpdateEngine", _scaled(engine_class) if amp else engine_class)
        fits[label] = _bit_identity_fit(via, objective, accumulate, data_id=label)
    (reference, reference_run, reference_events), (model, run, events) = fits["reference"], fits["engine"]
    for key, value in reference.net.state_dict().items():
        assert torch.equal(model.net.state_dict()[key], value), key
    assert [i.train_edp.loss for i in run.idps] == [i.train_edp.loss for i in reference_run.idps]
    assert [i.train_summary.loss for i in run.idps if i.train_summary is not None] == [
        i.train_summary.loss for i in reference_run.idps if i.train_summary is not None
    ]
    assert [i.update_count for i in run.idps] == [i.update_count for i in reference_run.idps]
    assert events == reference_events and len(events) > 2


class _ContiguousOutOfPlaceEngine(_OutOfPlaceEngine):
    contiguous = True


def _conv(seed: int = 0) -> NNModel:
    torch.manual_seed(seed)
    return NNModel(
        net_params=NNConvParams(
            input_dim=3 * 16 * 16,
            in_channels=3,
            conv_channels=[8, 16],
            kernel_size=3,
            activation=Activations.RELU,
            output_dim=4,
            hidden_dims=[16],
            dropout_prob=0.0,
        ),
        params=NNModelParams(net=Nets.CONV, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )


@pytest.mark.parametrize("accumulate", [1, 2], ids=["one-microbatch-windows", "accumulated-windows"])
@pytest.mark.parametrize("objective", ["one-term", "two-terms"])
def test_channels_last_conv_runs_store_each_gradient_in_its_parameters_layout(
    tmp_path, monkeypatch, objective, accumulate
):
    """#576 review: a channels_last batch gives a conv weight a channels_last
    gradient. The engine stores it in the parameter's (row-major) layout,
    as the default step's ``.backward()`` does; before #576 it kept
    autograd's. The values are equal, but the clip norm reduces in memory
    order, so a clipped update can differ in the last bits from before. It
    matches the out-of-place engine with row-major buffers bit for bit."""
    import nnx._update_engine as engine_module

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    generator = torch.Generator().manual_seed(1)
    images = torch.randn(24, 3, 16, 16, generator=generator).to(memory_format=torch.channels_last)
    labels = torch.randint(0, 4, (24,), generator=generator)
    batches = [(images[i : i + 4], labels[i : i + 4]) for i in range(0, 24, 4)]
    probe = _conv()
    weight = probe.net.convs[0].weight
    (grad,) = torch.autograd.grad(probe.net(batches[0][0]).sum(), weight)
    assert weight.is_contiguous() and not grad.is_contiguous()  # the layouts the case is about
    fits = {}
    for label, engine_class in (("reference", _ContiguousOutOfPlaceEngine), ("engine", UpdateEngine)):
        monkeypatch.setattr(engine_module, "UpdateEngine", engine_class)
        model, counter = _conv(), _Counter()
        teacher = _conv(seed=1)
        run = _fit(
            model,
            batches,
            supervised_objective() if objective == "one-term" else kd_objective(teacher, alpha=0.3, temperature=2.0),
            epochs=2,
            optim=NNOptimParams.builder()
            .sgd(max_lr=0.05, momentum=0.9)
            .accumulate_grad(accumulate)
            .grad_clip(0.5)
            .build(),
            callbacks=[counter],
            data_id=label,
        )
        fits[label] = model, run, counter.events
    (reference, reference_run, reference_events), (model, run, events) = fits["reference"], fits["engine"]
    for key, value in reference.net.state_dict().items():
        assert torch.equal(model.net.state_dict()[key], value), key
    assert [i.train_edp.loss for i in run.idps] == [i.train_edp.loss for i in reference_run.idps]
    assert events == reference_events and len(events) > 2


def _resume_params(epochs: int, **resume) -> NNTrainParams:
    return NNTrainParams(n_epochs=epochs, train_loader=[(X[:2], Y[:2]), (X[2:], Y[2:])], optim=_sgd(1), **resume)


def test_committed_update_counters_continue_across_a_stateful_resume(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    first = _linear().train(params=_resume_params(2), objective=supervised_objective())
    assert [i.update_count for i in first.idps] == [1, 2, 3, 4]
    counter = _Counter()
    resumed = _linear().train(
        params=_resume_params(1, resume_from_run_id=first.id), objective=supervised_objective(), callbacks=[counter]
    )
    assert resumed.resume_status is not None and "nnx.update_engine" in resumed.resume_status.restored_components
    assert [i.update_count for i in resumed.idps] == [5, 6]
    assert [e.update_idx for e in counter.events] == [5, 6] == counter.counts
    fresh = _linear().train(
        params=_resume_params(1, resume_from_run_id=first.id, resume_mode="weights_only", data_id="fresh"),
        objective=supervised_objective(),
    )
    assert [i.update_count for i in fresh.idps] == [1, 2]  # a weights-only resume starts fresh


class _UpdateLog(Callback):
    def __init__(self):
        self.events = []

    def on_optimizer_update(self, ctx, event):
        self.events.append((event.optimizer, event.update_idx, ctx.update_count))


class _FreezeWeightInEpoch0(Callback):
    """The "weight" optimizer gets no gradient in epoch 0."""

    def on_epoch_begin(self, ctx):
        ctx.model.net.layers[0].weight.requires_grad = ctx.epoch != 0


def _two_optimizer_params(epochs: int, resume=None) -> NNTrainerParams:
    X4, Y4 = torch.tensor([[1.0], [2.0], [4.0], [3.0]]), torch.tensor([0, 1, 1, 0])
    nan = (torch.tensor([[math.nan]]), torch.tensor([1]))  # a window dropped by nonfinite="skip"
    loader = [(X4[:2], Y4[:2]), (X4[2:], Y4[2:]), nan, nan, (X4[:1], Y4[:1])]
    builder = NNTrainerParams.builder().n_epochs(epochs).train_loader(loader)
    for name in ("weight", "bias"):
        optim = (
            NNOptimParams.builder()
            .sgd(max_lr=0.1, momentum=0.0)
            .accumulate_grad(2)
            .param_groups([NNParamGroupSpec(name_pattern=f"layers.0.{name}")])
            .build()
        )
        builder = builder.optimizer(name, optim)
    return (builder.resume_from(resume) if resume else builder).build()


def test_named_optimizers_share_one_update_clock_across_a_resume(tmp_path, monkeypatch):
    """Every named optimizer — one frozen in epoch 0 included — emits the
    engine's committed-update count, a dropped non-finite window counts for
    none, the saved state keeps its per-name ``update_counts`` mapping (the
    format released NNx loads) and a stateful resume continues the clock."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    objective = supervised_objective(nonfinite="skip")
    log = _UpdateLog()
    first = Trainer(_linear()).train(
        params=_two_optimizer_params(2), objective=objective, callbacks=[_FreezeWeightInEpoch0(), log]
    )
    assert log.events == [(name, i, i) for i in (1, 2, 3, 4) for name in ("weight", "bias")]
    saved = NNCheckpoint.load_training_state(run=first.id, type=Checkpoints.LAST)["components"]["nnx.update_engine"]
    assert saved["state"] == {"commits": 4, "skipped": 2, "update_counts": {"weight": 4, "bias": 4}}

    log = _UpdateLog()
    Trainer(_linear()).train(params=_two_optimizer_params(1, resume=first.id), objective=objective, callbacks=[log])
    assert log.events == [(name, i, i) for i in (5, 6) for name in ("weight", "bias")]


def test_the_engine_keeps_one_commit_counter():
    """``commits`` is the engine's only update counter: no per-name mirror
    and no unread window properties."""
    engine = _engine(torch.nn.Parameter(torch.tensor(1.0)))
    for name in ("update_counts", "pending_microbatches", "window_nonfinite"):
        assert not hasattr(engine, name), name
    assert engine.component_state() == {"commits": 0, "skipped": 0, "update_counts": {"default": 0}}


def test_saved_update_counters_restore_the_commit_clock():
    """A saved state (per-name counts equal to ``commits``, as every NNx
    release writes) resumes its clock; one whose per-name counts disagree
    with ``commits`` is refused rather than silently re-counted."""
    model = _linear()
    weight, bias = model.net.layers[0].weight, model.net.layers[0].bias
    events = []
    engine = UpdateEngine(
        optimizers={"weight": torch.optim.SGD([weight], lr=0.1), "bias": torch.optim.SGD([bias], lr=0.1)},
        listeners=[events.append],
    )
    saved = {"commits": 4, "skipped": 2, "update_counts": {"weight": 4, "bias": 4}}
    assert engine.check_component_state(saved, version=1) == []
    engine.load_component_state(saved, version=1)
    _run_window(engine, supervised_objective(), model)
    assert sorted((event.optimizer, event.update_idx) for event in events) == [("bias", 5), ("weight", 5)]
    assert engine.commits == 5 and engine.skipped == 2
    assert engine.component_state()["update_counts"] == {"weight": 5, "bias": 5}

    disagreeing = {"commits": 4, "skipped": 0, "update_counts": {"weight": 4, "bias": 3}}
    (problem,) = engine.check_component_state(disagreeing, version=1)
    assert "disagree" in problem
    (problem,) = engine.check_component_state({"commits": 4, "skipped": 0, "update_counts": [4]}, version=1)
    assert "malformed" in problem


def _feed_fwd() -> NNModel:
    return NNModel(
        net_params=NNParams(input_dim=4, output_dim=2, hidden_dims=[8], dropout_prob=0.0, activation=Activations.RELU),
        params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )


def test_objective_runs_keep_the_topology_reconstruction_guard(tmp_path, monkeypatch):
    from nnx import low_rank_factorize

    monkeypatch.chdir(tmp_path)
    model = _feed_fwd()
    model.net.layers[1] = low_rank_factorize(model.net.layers[1], rank=2)
    with pytest.raises(ValueError, match="no reconstruction recipe"):
        _fit(model, [(torch.randn(2, 4), torch.tensor([0, 1]))], supervised_objective())
    assert not os.path.exists("runs")  # rejected before any run is reserved


@pytest.mark.parametrize("form", SURGERY_FORMS)
def test_trainer_objective_runs_keep_the_topology_reconstruction_guard(form, tmp_path, monkeypatch):
    """#508: Trainer.train(objective=...) refuses unrecorded surgery with
    NNModel.train's own message, before any run is reserved."""
    monkeypatch.chdir(tmp_path)
    batches = [(torch.randn(2, 4), torch.tensor([0, 1]))]
    model = _feed_fwd()
    unrecorded_surgery(model.net, model.net.layers, form)
    with pytest.raises(ValueError) as from_nnmodel:
        _fit(model, batches, supervised_objective())
    params = NNTrainerParams.builder().n_epochs(1).train_loader(batches).optimizer("main", _sgd(1)).build()
    with pytest.raises(ValueError) as from_trainer:
        Trainer(model).train(params=params, objective=supervised_objective())
    assert str(from_trainer.value) == str(from_nnmodel.value)
    assert not os.path.exists("runs")  # rejected before any run is reserved


def test_objective_runs_accept_a_substituted_composite_net(tmp_path, monkeypatch):
    """The guard checks only reparameterized or replaced versions of the
    descriptor's own keys: a composite substituted into model.net, even
    with a spectral-normed submodule, still trains in both loops."""

    class Composite(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = torch.nn.Linear(4, 8)
            self.head = torch.nn.utils.parametrizations.spectral_norm(torch.nn.Linear(8, 2))

        def forward(self, x):
            return self.head(torch.relu(self.encoder(x)))

        def unpack_batch(self, batch):
            X, Y = batch
            return (X,), Y

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    batches = [(torch.randn(2, 4), torch.tensor([0, 1]))]
    model = _feed_fwd()
    model.net = Composite()
    _fit(model, batches, supervised_objective(), optim=_sgd(1))
    params = NNTrainerParams.builder().n_epochs(1).train_loader(batches).optimizer("main", _sgd(1)).build()
    run = Trainer(model).train(params=params, objective=supervised_objective(), salt="trainer")
    assert run.idps[-1].update_count == 1


def test_trainer_objectives_say_they_run_in_full_precision():
    from types import SimpleNamespace

    from nnx.trainer.trainer import _warn_full_precision_objective

    amp_cuda = SimpleNamespace(params=SimpleNamespace(mixed_precision=True), device=torch.device("cuda"))
    with pytest.warns(RuntimeWarning, match="full precision"):
        _warn_full_precision_objective(amp_cuda)
    with warnings_as_errors():
        _warn_full_precision_objective(SimpleNamespace(params=amp_cuda.params, device=torch.device("cpu")))
        _warn_full_precision_objective(
            SimpleNamespace(params=SimpleNamespace(mixed_precision=False), device=torch.device("cuda"))
        )


@contextlib.contextmanager
def warnings_as_errors():
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        yield


def test_a_frozen_optimizers_schedule_advances_without_a_torch_warning():
    """An optimizer frozen in its first window is not stepped, but its
    schedule advances with the committed window: torch's "scheduler before
    optimizer" warning would be misleading, so it is not shown."""
    import warnings

    from nnx._scheduler_clock import step_scheduler

    model = _linear()
    weight, bias = model.net.layers[0].weight, model.net.layers[0].bias
    bias.requires_grad_(False)
    bias_optimizer = torch.optim.SGD([bias], lr=0.1)
    schedule = torch.optim.lr_scheduler.StepLR(bias_optimizer, step_size=1, gamma=0.5)
    engine = UpdateEngine(
        optimizers={"weight": torch.optim.SGD([weight], lr=0.1), "bias": bias_optimizer},
        listeners=[lambda event: step_scheduler(schedule) if event.optimizer == "bias" else None],
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _run_window(engine, supervised_objective(), model)
    assert bias_optimizer.param_groups[0]["lr"] == pytest.approx(0.05)


def test_a_skipped_nonfinite_window_never_reaches_the_epoch_training_loss(tmp_path, monkeypatch):
    """nonfinite="skip" drops a window from the update; the whole-epoch
    training loss drops it too (it was NaN for the whole epoch)."""
    from nnx.monitors import MonitorSpec

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    calls = iter(range(100))

    class SkipSecond:
        nonfinite = "skip"

        def __call__(self, ctx):
            result = supervised_objective()(ctx)
            return _nan_objective(ctx) if next(calls) == 1 else result

    batches = [(X[:1], Y[:1]), (X[1:2], Y[1:2]), (X[2:], Y[2:])]
    run = _linear().train(
        params=NNTrainParams(
            n_epochs=1,
            train_loader=batches,
            optim=_sgd(1),
            save_phase_checkpoints=False,
            monitor=MonitorSpec(metric="loss", split="train", mode="min"),
            data_id="skip-summary",
        ),
        objective=SkipSecond(),
    )
    summary = run.idps[-1].train_summary
    assert summary is not None and summary.loss is not None and math.isfinite(summary.loss)


def test_an_epoch_whose_every_window_is_dropped_has_a_nonfinite_loss(tmp_path, monkeypatch):
    """Under "skip", an epoch that drops every window has a non-finite
    whole-epoch loss (the monitor sees "nonfinite" and EarlyStopping counts
    it), never a missing one that a diverged run trains through."""
    from nnx.monitors import MonitorSpec

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")

    class AllNaN:
        nonfinite = "skip"

        def __call__(self, ctx):
            return _nan_objective(ctx)

    run = _linear().train(
        params=NNTrainParams(
            n_epochs=1,
            train_loader=[(X, Y)],
            optim=_sgd(1),
            save_phase_checkpoints=False,
            monitor=MonitorSpec(metric="loss", split="train", mode="min"),
            data_id="all-dropped",
        ),
        objective=AllNaN(),
    )
    summary = run.idps[-1].train_summary
    assert summary is not None and summary.loss is not None and math.isnan(summary.loss)
    assert run.idps[-1].selection.status == "nonfinite"


def test_a_finite_microbatch_in_a_dropped_window_is_left_out_of_the_epoch_loss(tmp_path, monkeypatch):
    """The rule is per window: a finite microbatch sharing a window with a
    non-finite one is dropped with it (it never reaches an update)."""
    import torch.nn.functional as F

    from nnx.monitors import MonitorSpec

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    xs, ys = torch.tensor([[1.0], [2.0], [4.0], [1.0]]), torch.tensor([0, 1, 1, 0])
    calls = iter(range(100))

    class NaNSecond:
        nonfinite = "skip"

        def __call__(self, ctx):
            result = supervised_objective()(ctx)
            return _nan_objective(ctx) if next(calls) == 1 else result

    model = _linear()
    with torch.no_grad():  # window 1 is dropped, so window 2 sees the initial weights
        expected = F.cross_entropy(model.net(xs[2:]), ys[2:]).item()
    run = model.train(
        params=NNTrainParams(
            n_epochs=1,
            train_loader=[(xs[i : i + 1], ys[i : i + 1]) for i in range(4)],
            optim=_sgd(2),
            save_phase_checkpoints=False,
            monitor=MonitorSpec(metric="loss", split="train", mode="min"),
            data_id="window-rule",
        ),
        objective=NaNSecond(),
    )
    assert run.idps[-1].train_summary.loss == pytest.approx(expected)


def test_an_objective_whose_every_term_is_detached_is_refused(tmp_path, monkeypatch):
    """A detached numerator trained nothing, yet the window counted as a
    committed update (clocks, schedulers, listeners): refuse it."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")

    def detached(ctx):
        term = supervised_objective()(ctx).terms[0]
        return ObjectiveResult((LossTerm("loss", term.numerator.detach(), term.denominator),))

    with pytest.raises(ValueError, match="carry no gradient"):
        _linear().train(
            params=NNTrainParams(n_epochs=1, train_loader=[(X, Y)], optim=_sgd(1), save_phase_checkpoints=False),
            objective=detached,
        )


def test_a_window_dropped_for_non_finite_gradients_is_left_out_of_the_epoch_loss(tmp_path, monkeypatch):
    """Finite terms, non-finite gradients: the engine drops the window, and
    so does the whole-epoch loss (the pre-commit term flag missed it)."""
    import torch.nn.functional as F

    from nnx.monitors import MonitorSpec

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    xs, ys = torch.tensor([[1.0], [2.0]]), torch.tensor([0, 1])
    calls = iter(range(100))

    class InfGradFirst:
        nonfinite = "skip"

        def __call__(self, ctx):
            return _inf_gradient_objective(ctx) if next(calls) == 0 else supervised_objective()(ctx)

    model = _linear()
    with torch.no_grad():  # window 1 is dropped, so window 2 sees the initial weights
        expected = F.cross_entropy(model.net(xs[1:]), ys[1:]).item()
    run = model.train(
        params=NNTrainParams(
            n_epochs=1,
            train_loader=[(xs[i : i + 1], ys[i : i + 1]) for i in range(2)],
            optim=_sgd(1),
            save_phase_checkpoints=False,
            monitor=MonitorSpec(metric="loss", split="train", mode="min"),
            data_id="gradient-drop",
        ),
        objective=InfGradFirst(),
    )
    assert run.idps[-1].train_summary.loss == pytest.approx(expected)


def test_trainer_refuses_a_stop_requested_at_an_update(tmp_path, monkeypatch):
    """stop_at_update set in on_optimizer_update was ignored for the whole
    epoch, then refused with advice to use the hook already in use."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")

    class StopAtUpdate(Callback):
        calls = 0

        def on_optimizer_update(self, ctx, event):
            StopAtUpdate.calls += 1
            ctx.stop_at_update = True

    params = (
        NNTrainerParams.builder()
        .n_epochs(2)
        .train_loader([(X[:1], Y[:1]), (X[1:2], Y[1:2]), (X[2:], Y[2:])])
        .optimizer(
            "weight",
            NNOptimParams.builder()
            .sgd(max_lr=0.1, momentum=0.0)
            .param_groups([NNParamGroupSpec(name_pattern="layers.0.weight")])
            .build(),
        )
        .optimizer(
            "bias",
            NNOptimParams.builder()
            .sgd(max_lr=0.1, momentum=0.0)
            .param_groups([NNParamGroupSpec(name_pattern="layers.0.bias")])
            .build(),
        )
        .save_phase_checkpoints(False)
        .build()
    )
    model = _linear()
    before = model.net.layers[0].weight.detach().clone()
    with pytest.raises(ValueError, match="should_stop in on_epoch_end"):
        Trainer(model).train(params=params, objective=supervised_objective(), callbacks=[StopAtUpdate()])
    # Refused at the first update event, not after the whole epoch.
    assert StopAtUpdate.calls == 1
    assert not torch.equal(model.net.layers[0].weight, before)


# --- #504: windows without usable signal --------------------------------------


def _train_via(via: str, model: NNModel, loader, *, objective, optim=None, epochs=1, **options) -> NNRun:
    """One objective run through ``NNModel.train`` or ``Trainer.train``
    (``scheduler``, ``monitor``, ``callbacks`` and ``data_id`` pass through)."""
    optim = optim or _sgd(1)
    scheduler, monitor = options.get("scheduler"), options.get("monitor")
    callbacks, data_id = options.get("callbacks"), options.get("data_id")
    if via == "trainer":
        builder = (
            NNTrainerParams.builder()
            .n_epochs(epochs)
            .train_loader(loader)
            .optimizer("main", optim)
            .save_phase_checkpoints(False)
        )
        if scheduler is not None:
            builder.scheduler("main", scheduler)
        if monitor is not None:
            builder.monitor(monitor)
        if data_id is not None:
            builder.data_id(data_id)
        return Trainer(model).train(params=builder.build(), objective=objective, callbacks=callbacks)
    kwargs = {"scheduler": scheduler} if scheduler is not None else {}
    params = NNTrainParams(
        n_epochs=epochs,
        train_loader=loader,
        optim=optim,
        save_phase_checkpoints=False,
        monitor=monitor,
        data_id=data_id,
        **kwargs,
    )
    return model.train(params=params, objective=objective, callbacks=callbacks)


def _feed_fwd_4x2() -> NNModel:
    torch.manual_seed(0)
    return NNModel(
        net_params=NNParams(input_dim=4, output_dim=2, hidden_dims=[8], dropout_prob=0.0, activation=Activations.RELU),
        params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )


class _WithAuxiliary:
    """A summed cross-entropy plus, optionally, an auxiliary term of a given
    weight (a regulariser annealed from 0, or a logged-only term)."""

    def __init__(self, aux_weight):
        self.aux_weight = aux_weight
        self.after_updates = 0
        self.snapshots: list[torch.Tensor] = []

    def __call__(self, ctx):
        self.snapshots.append(torch.cat([p.detach().flatten().clone() for p in ctx.model.net.parameters()]))
        x, t = ctx.batch
        ctx.model.net.train()
        logits = ctx.model.net(x)
        ce = F.cross_entropy(logits, t, ignore_index=-100, reduction="sum")
        terms = [LossTerm("ce", ce, int((t != -100).sum()))]
        if self.aux_weight is not None:
            terms.append(LossTerm("l2", logits.pow(2).sum(), logits.numel(), weight=self.aux_weight))
        return ObjectiveResult(terms)

    def after_update(self, events):
        self.after_updates += 1


class _UpdateBatches(Callback):
    def __init__(self):
        self.batches: list[int] = []

    def on_optimizer_update(self, ctx, event):
        if event.optimizer in ("default", "main"):
            self.batches.append(event.batch_idx)


@pytest.mark.parametrize("via", ["model", "trainer"])
@pytest.mark.parametrize("aux_weight", [None, 0.0], ids=["no-aux", "aux-weight-0"])
def test_a_weight_zero_term_never_commits_an_all_masked_window(tmp_path, monkeypatch, via, aux_weight):
    """#504: a weight-0 term with samples made an all-masked window commit:
    no parameter moved, yet the update count, the optimizer_update
    scheduler clock, on_optimizer_update and after_update all advanced."""
    from nnx import NNSchedulerParams

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    g = torch.Generator().manual_seed(0)
    x, y = torch.randn(12, 4, generator=g), torch.randint(0, 2, (12,), generator=g)
    y[4:8] = -100  # batch 1: every target masked
    scheduler = (
        NNSchedulerParams.builder()
        .step(step_size=1, min_lr=0.0, factor=0.5, patience=0, cooldown=0, threshold=0.0)
        .clock("optimizer_update")
        .build()
    )
    objective, events = _WithAuxiliary(aux_weight), _UpdateBatches()
    run = _train_via(
        via,
        _feed_fwd_4x2(),
        [(x[i : i + 4], y[i : i + 4]) for i in (0, 4, 8)],
        objective=objective,
        optim=NNOptimParams.builder().sgd(max_lr=0.1).build(),
        scheduler=scheduler,
        callbacks=[events],
        data_id=f"aux-{via}-{aux_weight}",
    )
    assert torch.equal(objective.snapshots[1], objective.snapshots[2])  # the masked batch moved nothing
    assert [i.update_count for i in run.idps] == [1, 1, 2]
    assert [i.lr for i in run.idps] == pytest.approx([0.1, 0.05, 0.05])
    assert events.batches == [0, 2]
    assert objective.after_updates == 2


def test_a_window_whose_every_term_has_weight_zero_commits_nothing():
    """#504: only a term with a nonzero weight and samples trains, so a
    window of weight-0 terms takes no committed update."""
    param = torch.nn.Parameter(torch.tensor(1.0))
    heard = []
    engine = _engine(param, listeners=[heard.append])
    engine.accumulate([LossTerm("a", param * 2, 1, weight=0.0), LossTerm("b", param * 3, reduction="sum", weight=0.0)])
    engine.accumulate([LossTerm("a", param * 2, 1, weight=0.0), LossTerm("b", param * 3, reduction="sum", weight=0.0)])
    assert engine.commit(epoch_idx=0, batch_idx=1) == ()
    assert engine.commits == 0 and heard == []
    engine.accumulate([LossTerm("a", param * 2, 1, weight=0.0), LossTerm("b", param * 3, reduction="sum")])
    (event,) = engine.commit(epoch_idx=0, batch_idx=2)
    assert engine.commits == 1 and event.losses == {"a": pytest.approx(2.0), "b": pytest.approx(3.0)}
    assert event.loss == pytest.approx(3.0)  # the weight-0 term is reported but adds nothing


@pytest.mark.parametrize("masked_first", [False, True], ids=["summed-first", "no-sample-first"])
def test_a_no_sample_normalized_term_adds_nothing_to_a_summed_window(masked_first):
    """#504: a normalized microbatch with no samples may share a window with
    the term summed, and adds nothing to it: neither gradient nor value,
    even with a nonzero numerator, so the event matches the step."""
    param = torch.nn.Parameter(torch.tensor(1.0))
    engine = UpdateEngine(optimizers={"default": torch.optim.SGD([param], lr=0.1)})
    microbatches = [[LossTerm("t", param * 2, reduction="sum")], [LossTerm("t", param * 0 + 5.0, 0)]]
    for terms in reversed(microbatches) if masked_first else microbatches:
        engine.accumulate(terms)
    (event,) = engine.commit(epoch_idx=0, batch_idx=1)
    assert event.losses == {"t": pytest.approx(2.0)} and event.loss == pytest.approx(2.0)
    assert param.item() == pytest.approx(0.8)  # the gradient of 2 * param alone


@pytest.mark.parametrize("via", ["model", "trainer"])
def test_an_objective_of_weight_zero_terms_never_steps_an_update_clocked_scheduler(tmp_path, monkeypatch, via):
    """#504: a run whose every window has only weight-0 terms commits no
    update, so an optimizer_update scheduler never steps."""
    from nnx import NNSchedulerParams

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")

    def weight_zero(ctx):
        x, t = ctx.batch
        ce = F.cross_entropy(ctx.model.net(x), t, reduction="sum")
        return ObjectiveResult((LossTerm("ce", ce, len(t), weight=0.0),))

    g = torch.Generator().manual_seed(0)
    x, y = torch.randn(8, 4, generator=g), torch.randint(0, 2, (8,), generator=g)
    scheduler = (
        NNSchedulerParams.builder()
        .step(step_size=1, min_lr=0.0, factor=0.5, patience=0, cooldown=0, threshold=0.0)
        .clock("optimizer_update")
        .build()
    )
    model, events = _feed_fwd_4x2(), _UpdateBatches()
    before = {k: v.clone() for k, v in model.net.state_dict().items()}
    run = _train_via(
        via,
        model,
        [(x[:4], y[:4]), (x[4:], y[4:])],
        objective=weight_zero,
        optim=NNOptimParams.builder().sgd(max_lr=0.1).build(),
        scheduler=scheduler,
        callbacks=[events],
        data_id=f"weight-zero-{via}",
    )
    assert [i.update_count for i in run.idps] == [0, 0]
    assert [i.lr for i in run.idps] == pytest.approx([0.1, 0.1])
    assert events.batches == []
    for key, value in model.net.state_dict().items():
        assert torch.equal(value, before[key]), key


@pytest.mark.parametrize("via", ["model", "trainer"])
@pytest.mark.parametrize("aux_weight", [None, 0.0], ids=["no-aux", "aux-weight-0"])
def test_an_all_masked_epoch_with_a_weight_zero_term_has_no_loss(tmp_path, monkeypatch, via, aux_weight):
    """#504: a weight-0 term made an all-masked epoch report loss 0.0 —
    a train-loss monitor elected it BEST, and no later epoch of a
    nonnegative loss could beat it."""
    from nnx.monitors import MonitorSpec

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    x = torch.randn(8, 4, generator=torch.Generator().manual_seed(0))
    y = torch.full((8,), -100)
    run = _train_via(
        via,
        _feed_fwd_4x2(),
        [(x[:4], y[:4]), (x[4:], y[4:])],
        objective=_WithAuxiliary(aux_weight),
        optim=NNOptimParams.builder().sgd(max_lr=0.1).build(),
        monitor=MonitorSpec(metric="loss", split="train", mode="min"),
        data_id=f"all-masked-{via}-{aux_weight}",
    )
    last = run.idps[-1]
    assert [i.train_edp.loss for i in run.idps] == [None, None]
    assert last.train_summary is not None and last.train_summary.loss is None
    assert (last.selection.status, last.selection.improved) == ("missing", False)
    assert [i.update_count for i in run.idps] == [0, 0]


def test_an_objective_records_loss_skips_weight_zero_terms():
    """#504: the microbatch loss covers the terms that train — a weight-0
    term beside a fully masked one is no loss at all, never 0.0."""
    param = torch.nn.Parameter(torch.tensor(1.0))
    masked = LossTerm("ce", param * 0, 0)
    assert ObjectiveResult((masked, LossTerm("l2", param * 4, 2, weight=0.0))).loss() is None
    assert ObjectiveResult((LossTerm("ce", param * 6, 3), LossTerm("l2", param * 4, 2, weight=0.0))).loss() == 2.0


_MASKED_TAIL = [(X[:2], Y[:2]), (X[2:], torch.tensor([-100]))]  # 2nd batch: every target ignored


def _task_free_objective(name: str):
    return supervised_objective() if name == "supervised" else kd_objective(_teacher(), alpha=0.0)


@pytest.mark.parametrize("via", ["model", "trainer"])
@pytest.mark.parametrize("name", ["supervised", "kd-alpha-0"])
def test_a_task_free_all_masked_microbatch_records_the_windows_running_loss(tmp_path, monkeypatch, via, name):
    """#504: a task-free objective recorded NaN for an all-masked
    microbatch, so the default ReduceLROnPlateau skipped its step on it.
    It records the window's running loss, as the default step does."""
    import warnings

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    default = _linear().train(
        params=NNTrainParams(
            n_epochs=1, train_loader=_MASKED_TAIL, optim=_sgd(2), save_phase_checkpoints=False, data_id="default"
        )
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run = _train_via(via, _linear(), _MASKED_TAIL, objective=_task_free_objective(name), optim=_sgd(2))
    losses = [i.train_edp.loss for i in run.idps]
    assert losses == pytest.approx([i.train_edp.loss for i in default.idps])
    assert losses[1] == pytest.approx(losses[0])  # the window's running mean: the valid microbatch's loss
    assert not [w for w in caught if "ReduceLROnPlateau" in str(w.message)]


@pytest.mark.parametrize("via", ["model", "trainer"])
@pytest.mark.parametrize("name", ["supervised", "kd-alpha-0"])
def test_a_task_free_window_masked_throughout_records_no_loss(tmp_path, monkeypatch, via, name):
    """#504: with no valid target anywhere in the window there is no
    running loss either: the records hold None, never NaN."""
    import warnings

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    masked = [(X[:2], torch.tensor([-100, -100])), (X[2:], torch.tensor([-100]))]
    model = _linear()
    before = {k: v.clone() for k, v in model.net.state_dict().items()}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # nothing to schedule on: the plateau scheduler says so
        run = _train_via(via, model, masked, objective=_task_free_objective(name), optim=_sgd(2))
    assert [i.train_edp.loss for i in run.idps] == [None, None]
    assert [i.update_count for i in run.idps] == [0, 0]
    for key, value in model.net.state_dict().items():
        assert torch.equal(value, before[key]), key


@pytest.mark.parametrize("via", ["model", "trainer"])
@pytest.mark.parametrize("name", ["supervised", "kd-alpha-0"])
def test_early_stopping_on_the_training_loss_trains_through_an_all_masked_tail(tmp_path, monkeypatch, via, name):
    """#504: the NaN record of a masked tail counted as an epoch without
    improvement, so EarlyStopping(train_edp.loss, patience=0) stopped after
    one epoch where the default step trains all three."""
    from nnx import EarlyStopping

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    default = _linear().train(
        params=NNTrainParams(
            n_epochs=3, train_loader=_MASKED_TAIL, optim=_sgd(2), save_phase_checkpoints=False, data_id="default"
        ),
        callbacks=[EarlyStopping(monitor="train_edp.loss", patience=0)],
    )
    run = _train_via(
        via,
        _linear(),
        _MASKED_TAIL,
        objective=_task_free_objective(name),
        optim=_sgd(2),
        epochs=3,
        callbacks=[EarlyStopping(monitor="train_edp.loss", patience=0)],
    )
    assert len({i.epoch_idx for i in default.idps}) == 3
    assert len({i.epoch_idx for i in run.idps}) == 3


@pytest.mark.parametrize("name", ["default", "supervised", "kd-alpha-0"])
def test_an_all_masked_microbatch_leaves_its_classification_metrics_unset(tmp_path, monkeypatch, name):
    """FEAT-142: a microbatch whose every target is ignored has nothing to
    score, so its record leaves f1, recall, accuracy and precision unset
    instead of a fabricated 0.0, and a logging callback writes only its loss."""
    from nnx.nn.callbacks import _edp_metric_iter

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    if name == "default":
        params = NNTrainParams(n_epochs=1, train_loader=_MASKED_TAIL, optim=_sgd(2), save_phase_checkpoints=False)
        run = _linear().train(params=params)
    else:
        run = _train_via("model", _linear(), _MASKED_TAIL, objective=_task_free_objective(name), optim=_sgd(2))
    valid, masked = (i.train_edp for i in run.idps)
    assert valid.accuracy == 0.5
    assert (masked.f1, masked.recall, masked.accuracy, masked.precision) == (None, None, None, None)
    assert masked.loss == pytest.approx(valid.loss)  # the window's running loss, unchanged
    assert dict(_edp_metric_iter(masked)) == {"loss": masked.loss}


# --- #512: stock-forward elementwise loss subclasses -------------------------


class _MyMSE(torch.nn.MSELoss):  # the stock forward: only a name
    pass


class _MyBCE(torch.nn.BCEWithLogitsLoss):
    pass


def _stock_forward_case(case: str) -> tuple[NNModel, torch.Tensor, torch.Tensor]:
    """The #512 model and rows: rows 0-3 unmasked, rows 4-7 with one NaN target."""
    generator = torch.Generator().manual_seed(1 if case == "mse" else 2)
    x = torch.randn(8, 3, generator=generator)
    if case == "mse":
        y = torch.randn(8, 3, generator=generator)
        y[5, 1] = math.nan
        task, loss, loss_fn = TaskSpec.regression(3), Losses.MEAN_SQUARED_ERROR, _MyMSE()
    else:
        y = torch.randint(0, 2, (8, 3), generator=generator).float()
        y[6, 0] = math.nan
        task, loss, loss_fn = TaskSpec.multilabel(3), Losses.BINARY_CROSS_ENTROPY, _MyBCE()
    set_seed(0)
    model = NNModel(
        net_params=NNParams(input_dim=3, output_dim=3, hidden_dims=[6], dropout_prob=0.0, activation=Activations.RELU),
        params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=loss, task=task),
    )
    model.loss_fn = loss_fn
    return model, x, y


def _masked_full_batch_loss(case: str, model: NNModel, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    valid = ~torch.isnan(y)
    if case == "mse":
        per_element = (model.net(x) - y.nan_to_num()) ** 2
    else:
        per_element = F.binary_cross_entropy_with_logits(model.net(x), y.nan_to_num(), reduction="none")
    return per_element[valid].mean()


@pytest.mark.parametrize("via", ["model", "trainer"])
@pytest.mark.parametrize("case", ["mse", "bce"])
def test_supervised_objective_weights_a_stock_forward_subclass_per_element(tmp_path, monkeypatch, case, via):
    """#512: an ``[unmasked, masked]`` window of a stock-forward ``MSELoss`` /
    ``BCEWithLogitsLoss`` subclass is one step on the full batch's valid
    targets; the unmasked microbatch was weighted by its rows (a gap of
    8.160e-03 for ``MyMSE``)."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    reference, x, y = _stock_forward_case(case)
    _reference_step(reference, lambda m: _masked_full_batch_loss(case, m, x, y))
    model, _, _ = _stock_forward_case(case)
    _train_via(via, model, [(x[:4], y[:4]), (x[4:], y[4:])], objective=supervised_objective(), optim=_sgd(2))
    _assert_same_weights(reference, model)


# --- kd_objective and a declared TaskSpec (#513) -------------------------------------------------


def test_kd_objective_alpha_0_masks_ignored_rows_as_the_default_step(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    base, teacher = tasks.categorical(), tasks.categorical(seed=1)
    reference, reference_run = tasks.fit(base, tasks.MIXED)
    trained, run = tasks.fit(base, tasks.MIXED, objective=kd_objective(teacher, alpha=0.0))
    torch.testing.assert_close(tasks.weights(trained), tasks.weights(reference))
    got = tasks.record(run)
    assert (got.kind, got.count, got.status) == ("categorical", 4, "ok")
    assert got.loss == pytest.approx(tasks.record(reference_run).loss)


def test_kd_objective_hard_term_scores_only_the_non_ignored_rows(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    base, teacher = tasks.categorical(), tasks.categorical(seed=1)
    _, run = tasks.fit(base, tasks.MIXED, objective=kd_objective(teacher, alpha=0.5, temperature=2.0))
    with torch.no_grad():
        student = base.net(tasks.X)
        keep = tasks.MIXED != 0
        hard = F.cross_entropy(student[keep], tasks.MIXED[keep])
        expected = 0.5 * softened_kl(student, teacher.net(tasks.X), 2.0) + 0.5 * hard
    assert tasks.record(run).loss == pytest.approx(float(expected), rel=1e-5)


def test_kd_objective_alpha_0_takes_no_update_on_an_all_ignored_batch(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    base, teacher = tasks.categorical(), tasks.categorical(seed=1)
    trained, run = tasks.fit(
        base, tasks.ALL_IGNORED, weight_decay=tasks.DECAY, objective=kd_objective(teacher, alpha=0.0)
    )
    assert tasks.moved(trained, base) == 0.0
    assert (tasks.record(run).status, tasks.record(run).loss) == ("empty", None)


@pytest.mark.parametrize("ignore_index", [-1, 255])
def test_kd_objective_masks_an_out_of_range_ignore_index(ignore_index, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    base, teacher = tasks.categorical(ignore_index), tasks.categorical(ignore_index, seed=1)
    Y = torch.tensor([ignore_index, 1, 2, ignore_index, 1, 2])
    reference, _ = tasks.fit(base, Y)
    trained, _ = tasks.fit(base, Y, objective=kd_objective(teacher, alpha=0.0))
    torch.testing.assert_close(tasks.weights(trained), tasks.weights(reference))
    _, run = tasks.fit(base, Y, objective=kd_objective(teacher, alpha=0.5))  # no IndexError
    assert tasks.record(run).count == 4


def test_kd_objective_masks_nan_multilabel_targets(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    task = TaskSpec.multilabel(3)
    base = tasks.model(task, loss=Losses.BINARY_CROSS_ENTROPY)
    teacher = tasks.model(task, loss=Losses.BINARY_CROSS_ENTROPY, seed=1)
    Y = tasks.multilabel_targets()
    _, reference = tasks.fit(base, Y)
    _, run = tasks.fit(base, Y, objective=kd_objective(teacher, alpha=0.0))  # no non-finite term
    assert tasks.record(run).loss == pytest.approx(tasks.record(reference).loss)


def test_kd_objective_refuses_a_regression_task_before_any_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    regression = dict(loss=Losses.MEAN_SQUARED_ERROR, output_dim=2)
    base = tasks.model(TaskSpec.regression(2), **regression)
    teacher = tasks.model(TaskSpec.regression(2), seed=1, **regression)
    with pytest.raises(TaskValidationError) as caught:
        tasks.fit(base, torch.randn(6, 2), objective=kd_objective(teacher, alpha=0.0))
    message = str(caught.value)
    assert "kd_objective" in message and "regression task" in message
    assert "declare the task" not in message and "NNModelParams(task=" not in message
    assert tasks.no_run_left(tmp_path)


@pytest.mark.parametrize("task", [None, "categorical", "multilabel"])
def test_kd_objective_alpha_1_returns_only_the_distillation_term(task):
    from nnx.objectives import ObjectiveContext

    if task is None:  # no declared task: placeholder labels
        base, Y = tasks.model(None), torch.full((6,), -1)
    elif task == "categorical":
        base, Y = tasks.categorical(), tasks.MIXED
    else:
        base, Y = tasks.model(TaskSpec.multilabel(3), loss=Losses.BINARY_CROSS_ENTROPY), tasks.multilabel_targets()
    teacher = tasks.model(None, seed=1)
    result = kd_objective(teacher, alpha=1.0)(
        ObjectiveContext(model=base, batch=(tasks.X, Y), epoch_idx=0, batch_idx=0)
    )
    assert tuple(term.name for term in result.terms) == ("distillation",)


@pytest.mark.parametrize("nonfinite", ["fail", "skip"])
@pytest.mark.parametrize("placeholder", ["-1", "nan"])
def test_kd_objective_alpha_1_trains_like_the_kd_step_on_placeholder_labels(
    placeholder, nonfinite, tmp_path, monkeypatch
):
    from nnx import kd_train_step_factory

    monkeypatch.chdir(tmp_path)
    base, teacher = tasks.model(None), tasks.model(None, seed=1)
    Y = torch.full((6,), -1) if placeholder == "-1" else torch.full((6, 3), float("nan"))
    step, _ = tasks.fit(base, Y, lr=0.1, train_step_fn=kd_train_step_factory(teacher, alpha=1.0))
    objective, _ = tasks.fit(base, Y, lr=0.1, objective=kd_objective(teacher, alpha=1.0, nonfinite=nonfinite))
    assert tasks.moved(objective, base) > 0.0
    torch.testing.assert_close(tasks.weights(objective), tasks.weights(step))


@pytest.mark.parametrize("hook", ["objective", "step"])
def test_kd_alpha_1_still_validates_the_labels_of_a_declared_task(hook, tmp_path, monkeypatch):
    # The labels are not scored at alpha=1, but a declared task still checks
    # them: a placeholder outside the task's range is refused, one equal to
    # its ignore_index trains on the soft term alone.
    from nnx import kd_train_step_factory

    monkeypatch.chdir(tmp_path)
    teacher = tasks.model(None, seed=1)

    def hooks() -> dict[str, Any]:
        if hook == "objective":
            return {"objective": kd_objective(teacher, alpha=1.0)}
        return {"train_step_fn": kd_train_step_factory(teacher, alpha=1.0)}

    placeholders = torch.full((6,), -1)
    with pytest.raises(TaskValidationError, match=r"class indices in \[0, 3\), got values in \[-1, -1\]"):
        tasks.fit(tasks.model(TaskSpec.categorical(3)), placeholders, **hooks())
    base = tasks.categorical(-1)
    trained, run = tasks.fit(base, placeholders, **hooks())
    assert tasks.moved(trained, base) > 0.0
    assert (tasks.record(run).count, tasks.record(run).status) == (0, "empty")


# --- the task-free regression-loss refusal names a remedy that works (#565) -----------------------


def _task_free_mse(task: TaskSpec | None = None) -> NNModel:
    torch.manual_seed(0)
    return NNModel(
        net_params=NNParams(input_dim=4, output_dim=2, hidden_dims=[6], dropout_prob=0.0, activation=Activations.RELU),
        params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.MEAN_SQUARED_ERROR, task=task),
    )


def _continuous_batches() -> list[tuple[torch.Tensor, torch.Tensor]]:
    generator = torch.Generator().manual_seed(1)
    return [(torch.randn(4, 4, generator=generator), torch.rand(4, 2, generator=generator)) for _ in range(2)]


@pytest.mark.parametrize("via", ["model", "trainer"])
def test_task_free_supervised_objective_advises_a_task_declaration(via, tmp_path, monkeypatch):
    """The objective is already passed and is not "the default steps": the
    refusal names only the task declaration that makes it score regression."""
    monkeypatch.chdir(tmp_path)
    model = _task_free_mse()
    before = {k: v.clone() for k, v in model.net.state_dict().items()}
    with pytest.raises(ValueError) as caught:
        _train_via(via, model, _continuous_batches(), objective=supervised_objective())
    assert str(caught.value) == (
        "supervised_objective() without a task scores classification and cannot score MSELoss targets: "
        "declare the task, e.g. NNModelParams(task=TaskSpec.regression(...))"
    )
    assert all(torch.equal(v, before[k]) for k, v in model.net.state_dict().items())  # refused before the update


@pytest.mark.parametrize("via", ["model", "trainer"])
def test_task_free_kd_objective_refuses_like_the_distillation_step(via, tmp_path, monkeypatch):
    """Distillation scores classification: no task declaration makes it
    score regression, so the refusal suggests none (as kd_train_step_factory's)."""
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError) as caught:
        _train_via(via, _task_free_mse(), _continuous_batches(), objective=kd_objective(_task_free_mse()))
    assert str(caught.value) == "kd_objective scores classification only and cannot score MSELoss targets"


def test_supervised_objective_with_a_declared_regression_task_trains(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run = _fit(_task_free_mse(TaskSpec.regression(2)), _continuous_batches(), supervised_objective(), optim=_sgd(1))
    assert run.idps[-1].train_edp.kind == "regression"


# --- FEAT-147: multi-tensor gradient scaling ---------------------------------------


_BITS = {
    torch.float64: torch.int64,
    torch.float32: torch.int32,
    torch.float16: torch.int16,
    torch.bfloat16: torch.int16,
}


def _same_bits(actual: torch.Tensor, expected: torch.Tensor) -> bool:
    if actual.is_sparse:
        actual, expected = actual.coalesce().to_dense(), expected.coalesce().to_dense()
    return torch.equal(actual.view(_BITS[actual.dtype]), expected.view(_BITS[expected.dtype]))


def _one_mul_each(tensors, factor):
    """The rescale before FEAT-147: one ``mul_`` per gradient, a factor of 1 included."""
    for tensor in tensors:
        tensor.mul_(factor)


_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_CUDA)])
@pytest.mark.parametrize("factor", [1 / 3, 0.1, 7.5, 1 / 2048])
def test_scale_in_place_gives_the_products_of_one_mul_each(monkeypatch, factor, device):
    """FEAT-147: float32 and float64 tensors go through one torch._foreach_mul_
    per device and dtype, half, bfloat16 and sparse ones through mul_; every
    result has the bits of tensor.mul_(factor), NaN, inf and -0.0 included."""
    from nnx._update_engine import scale_in_place

    generator = torch.Generator().manual_seed(147)
    dtypes = (torch.float32, torch.float64, torch.float16, torch.bfloat16)
    tensors = [torch.randn(n, generator=generator).to(device, dtype) for dtype in dtypes for n in (1, 33, 1025)]
    tensors.append(torch.tensor([float("nan"), float("inf"), -0.0, 1e-45], device=device))
    tensors.append(torch.sparse_coo_tensor([[0, 2]], [1.5, -2.0], (4,)).to(device))
    expected = [tensor.clone().mul_(factor) for tensor in tensors]
    calls = []
    real = torch._foreach_mul_

    def spy(group, scalar):
        calls.append((group[0].dtype, len(group)))
        return real(group, scalar)

    monkeypatch.setattr(torch, "_foreach_mul_", spy)
    scale_in_place(tensors, factor)
    assert all(_same_bits(actual, wanted) for actual, wanted in zip(tensors, expected, strict=True))
    assert sorted(calls, key=str) == [(torch.float32, 4), (torch.float64, 3)]


def test_scale_in_place_by_exactly_one_runs_nothing(monkeypatch):
    from nnx._update_engine import scale_in_place

    monkeypatch.setattr(torch, "_foreach_mul_", lambda *args: pytest.fail("a factor of 1 launched a multiply"))
    tensor = torch.tensor([1.5, float("nan"), -0.0])
    before = tensor.clone()
    scale_in_place([tensor], 1.0)
    assert _same_bits(tensor, before)


def _engine_window(scale) -> list[torch.Tensor]:
    """Three microbatches of a normalized and a summed term (weights 1 and 0.5)
    over three parameters, one of them frozen, then one SGD step."""
    import nnx._update_engine as engine_module

    torch.manual_seed(147)
    params = [
        torch.nn.Parameter(torch.randn(5, 4)),
        torch.nn.Parameter(torch.randn(4)),
        torch.nn.Parameter(torch.randn(3)),
    ]
    params[2].requires_grad_(False)
    engine = UpdateEngine(optimizers={"default": torch.optim.SGD(params, lr=0.1)})
    generator = torch.Generator().manual_seed(7)
    real = engine_module.scale_in_place
    engine_module.scale_in_place = scale
    try:
        for index in range(3):
            x = torch.randn(6, 5, generator=generator)
            hidden = x @ params[0] + params[1]
            count = 6 - index  # unequal denominators
            engine.accumulate(
                [
                    LossTerm("fit", (hidden[:count] ** 2).sum(), count),
                    LossTerm("l1", hidden.abs().sum(), reduction="sum", weight=0.5),
                ],
                closes_window=index == 2,
            )
        engine.commit(epoch_idx=0, batch_idx=2)
    finally:
        engine_module.scale_in_place = real
    return [param.detach().clone() for param in params]


def test_an_accumulated_window_updates_bit_for_bit_as_with_one_mul_each():
    """FEAT-147: the engine scales each term's buffers with one multi-tensor
    multiply; the committed weights equal those of one mul_ per buffer."""
    from nnx._update_engine import scale_in_place

    for mine, theirs in zip(_engine_window(scale_in_place), _engine_window(_one_mul_each), strict=True):
        assert _same_bits(mine, theirs)


@pytest.mark.parametrize("accumulate", [1, 3])
def test_the_default_step_updates_bit_for_bit_as_with_one_mul_each(tmp_path, monkeypatch, accumulate):
    """FEAT-147: the default step's window rescale (1 / W with ignored targets,
    a short last window) leaves the weights of one mul_ per gradient."""
    import nnx.nn.nn_model as nn_model_module

    def fit(scale, where):
        monkeypatch.setattr(nn_model_module, "scale_in_place", scale)
        monkeypatch.chdir(tmp_path)
        generator = torch.Generator().manual_seed(147)
        X = torch.randn(70, 6, generator=generator)
        Y = torch.randint(0, 4, (70,), generator=generator)
        Y[::5] = -100
        set_seed(0)
        model = NNModel(
            net_params=NNParams(
                input_dim=6, output_dim=4, hidden_dims=[8], dropout_prob=0.0, activation=Activations.RELU
            ),
            params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
        )
        optim = NNOptimParams.builder().sgd(max_lr=0.1).accumulate_grad(accumulate).build()
        loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(X, Y), batch_size=16)
        model.train(params=NNTrainParams(n_epochs=2, seed=0, train_loader=loader, optim=optim), salt=where)
        return [p.detach().clone() for p in model.net.parameters()]

    from nnx._update_engine import scale_in_place

    for mine, theirs in zip(fit(scale_in_place, "foreach"), fit(_one_mul_each, "one-mul-each"), strict=True):
        assert _same_bits(mine, theirs)


# --- FEAT-193: batch-coupled objectives refuse accumulation ------------------


class _InBatchSpread(Objective):
    """A toy batch-coupled loss: each row's output is scored against its microbatch's mean."""

    batch_coupled = True

    def __init__(self) -> None:
        super().__init__()
        self.checked = 0

    def check_run(self, model, *, optimizers, callbacks) -> None:
        self.checked += 1

    def __call__(self, ctx):
        x, _ = ctx.batch
        out = ctx.model.net(x.to(ctx.model.device))
        centred = out - out.mean(0, keepdim=True)
        return ObjectiveResult((LossTerm("spread", centred.pow(2).sum(), centred.numel()),))


_COUPLED_REFUSAL = (
    "_InBatchSpread is batch-coupled (batch_coupled=True): its loss scores each sample against the other samples "
    "in its microbatch, so accumulate_grad_batches=2 would add 2 separate microbatch losses instead of taking one "
    "loss over the whole batch. Set accumulate_grad_batches=1 and raise the batch size instead"
)


@pytest.mark.parametrize("via", ["model", "trainer"])
def test_a_batch_coupled_objective_refuses_accumulation_before_any_run(via, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    objective = _InBatchSpread()
    halves = [(X[:2], Y[:2]), (X[2:], Y[2:])]
    with pytest.raises(ValueError) as caught:
        _train_via(via, _linear(), halves, objective=objective, optim=_sgd(2))
    assert str(caught.value) == _COUPLED_REFUSAL
    assert objective.checked == 0  # refused before check_run
    assert tasks.no_run_left(tmp_path)
    run = _train_via(via, _linear(), [(X, Y)], objective=objective, optim=_sgd(1))
    assert objective.checked == 1 and run.idps[-1].update_count == 1


def test_batch_coupling_is_declared_by_the_class_or_the_instance(tmp_path, monkeypatch):
    from nnx.diffusion import DiffusionObjective
    from nnx.link_tasks import LinkObjective
    from nnx.lm_tasks import CausalLMObjective
    from nnx.paradigms import JEPAObjective, OfflineDistillationObjective
    from nnx.ranking import RankingObjective

    monkeypatch.chdir(tmp_path)
    per_sample = (
        Objective,
        SupervisedObjective,
        KDObjective,
        DiffusionObjective,
        JEPAObjective,
        CausalLMObjective,
        LinkObjective,
        OfflineDistillationObjective,
    )
    assert [cls.batch_coupled for cls in per_sample] == [False] * len(per_sample)
    assert RankingObjective.batch_coupled is True
    halves = [(X[:2], Y[:2]), (X[2:], Y[2:])]
    coupled = supervised_objective()
    coupled.batch_coupled = True  # an instance whose option couples the batch
    with pytest.raises(ValueError, match=r"^SupervisedObjective is batch-coupled \(batch_coupled=True\)"):
        _fit(_linear(), halves, coupled, optim=_sgd(2))

    def spread(ctx):
        return _InBatchSpread()(ctx)

    spread.batch_coupled = True  # a plain function declares it as an attribute
    with pytest.raises(ValueError, match=r"^spread is batch-coupled"):
        _fit(_linear(), halves, spread, optim=_sgd(2))
    assert tasks.no_run_left(tmp_path)
