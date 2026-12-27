"""FEAT-153: on_optimizer_update fires once per committed update on every training path."""

from __future__ import annotations

from dataclasses import fields, replace

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from nnx import (
    Activations,
    Callback,
    Devices,
    Losses,
    Nets,
    NNEvaluationDataPoint,
    NNModel,
    NNModelParams,
    NNOptimParams,
    NNParamGroupSpec,
    NNParams,
    NNTrainerParams,
    NNTrainParams,
    Optims,
    TaskSpec,
    Trainer,
)
from nnx.nn.nn_model import default_train_step
from nnx.objectives import supervised_objective
from nnx.precision import ResolvedPrecision


@pytest.fixture(autouse=True)
def _quiet(monkeypatch, tmp_path):
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    monkeypatch.chdir(tmp_path)


def _model() -> NNModel:
    torch.manual_seed(0)
    return NNModel(
        net_params=NNParams(input_dim=4, output_dim=2, hidden_dims=[8], dropout_prob=0.0, activation=Activations.RELU),
        params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )


def _loader() -> DataLoader:
    torch.manual_seed(0)
    return DataLoader(TensorDataset(torch.randn(32, 4), torch.randint(0, 2, (32,))), batch_size=4, shuffle=False)


def _params(accumulate: int = 1, **extra) -> NNTrainParams:
    optim = NNOptimParams(
        name=Optims.SGD, max_lr=0.1, momentum=0.0, weight_decay=0.0, accumulate_grad_batches=accumulate
    )
    return NNTrainParams(n_epochs=1, seed=0, train_loader=_loader(), optim=optim, **extra)


class _Recorder(Callback):
    def __init__(self) -> None:
        self.events: list = []
        self.counts: list[int] = []

    def on_optimizer_update(self, ctx, event) -> None:
        self.events.append(event)
        self.counts.append(ctx.update_count)


def test_the_default_step_announces_each_of_its_8_updates():
    recorder = _Recorder()
    _model().train(params=_params(), callbacks=[recorder])
    assert [event.update_idx for event in recorder.events] == list(range(1, 9))
    assert recorder.counts == list(range(1, 9))
    assert [event.batch_idx for event in recorder.events] == list(range(8))
    assert {event.optimizer for event in recorder.events} == {"default"}
    assert {event.microbatches for event in recorder.events} == {1}
    assert all(event.loss is None and event.losses == {} for event in recorder.events)


def test_the_default_step_announces_one_update_per_accumulated_window():
    recorder = _Recorder()
    _model().train(params=_params(accumulate=2), callbacks=[recorder])
    assert [event.update_idx for event in recorder.events] == [1, 2, 3, 4]
    assert [event.batch_idx for event in recorder.events] == [1, 3, 5, 7]
    assert {event.microbatches for event in recorder.events} == {2}


@pytest.mark.parametrize("objective", [None, supervised_objective], ids=["default-step", "objective"])
@pytest.mark.parametrize(("accumulate", "masked"), [(1, 2), (2, 2)])
def test_a_fully_masked_window_is_not_counted_in_the_next_update(objective, accumulate, masked):
    """The first batches hold no valid target, so their windows take no update: the next event counts its own."""
    x, y = torch.randn(16, 4), torch.randint(0, 2, (16,))
    y[: 4 * masked] = -100
    model = NNModel(
        net_params=NNParams(input_dim=4, output_dim=2, hidden_dims=[8], dropout_prob=0.0, activation=Activations.RELU),
        params=NNModelParams(
            net=Nets.FEED_FWD, loss=Losses.CROSS_ENTROPY, task=TaskSpec.categorical(2, ignore_index=-100)
        ),
    )
    params = replace(_params(accumulate), train_loader=DataLoader(TensorDataset(x, y), batch_size=4))
    recorder = _Recorder()
    model.train(params=params, objective=objective and objective(), callbacks=[recorder])
    assert [event.microbatches for event in recorder.events] == [accumulate] * ((4 - masked) // accumulate)


def test_an_update_the_loss_scaler_skipped_is_not_counted_in_the_next_one():
    """fp16's scaler drops an update with inf gradients; its batch belongs to no later update."""

    class SkipsTheFirst:
        steps = 0

        def scale(self, loss):
            return loss

        def unscale_(self, optimizer):
            pass

        def step(self, optimizer):
            self.steps += 1
            if self.steps > 1:
                optimizer.step()

        def update(self):
            pass

        def get_scale(self):
            return 1.0 if self.steps == 0 else 0.5

    recorder = _Recorder()
    scaler = SkipsTheFirst()

    class Scaled(ResolvedPrecision):  # full-precision arithmetic that steps through the scaler, as fp16 does on CUDA
        uses_scaler = True

    def step(ctx):
        kept = {field.name: getattr(ctx.precision, field.name) for field in fields(ctx.precision)}
        return default_train_step(replace(ctx, scaler=scaler, precision=Scaled(**kept)))

    _model().train(params=_params(), train_step_fn=step, callbacks=[recorder])
    assert [event.batch_idx for event in recorder.events] == list(range(1, 8))
    assert {event.microbatches for event in recorder.events} == {1}


def test_a_step_function_announces_each_update_it_reports():
    def reporting(ctx):
        ctx.optimizer.zero_grad()
        (x,), y = ctx.model.net.unpack_batch(ctx.batch)
        loss = ctx.model.loss_fn(ctx.model.net(x), y)
        loss.backward()
        ctx.optimizer.step()
        ctx.report_update()
        return NNEvaluationDataPoint(loss=float(loss.detach()), error=float(loss.detach()))

    def silent(ctx):
        ctx.optimizer.zero_grad()
        (x,), y = ctx.model.net.unpack_batch(ctx.batch)
        loss = ctx.model.loss_fn(ctx.model.net(x), y)
        loss.backward()
        ctx.optimizer.step()
        return NNEvaluationDataPoint(loss=float(loss.detach()), error=float(loss.detach()))

    recorder = _Recorder()
    _model().train(params=_params(), train_step_fn=reporting, callbacks=[recorder])
    assert len(recorder.events) == 8
    quiet = _Recorder()
    _model().train(params=_params(overwrite_existing=True), train_step_fn=silent, callbacks=[quiet])
    assert quiet.events == []


def test_an_objective_run_announces_each_update_once():
    recorder = _Recorder()
    _model().train(params=_params(accumulate=2), objective=supervised_objective(), callbacks=[recorder])
    assert [event.update_idx for event in recorder.events] == [1, 2, 3, 4]  # no second dispatch from the step
    assert all(isinstance(event.loss, float) for event in recorder.events)


def test_an_update_listener_and_the_hook_both_hear_the_default_step():
    seen: list[int] = []

    class Both(_Recorder):
        def on_train_begin(self, ctx) -> None:
            ctx.update_listeners.append(lambda ctx: seen.append(ctx.committed_updates))

    recorder = Both()
    _model().train(params=_params(), callbacks=[recorder])
    assert seen == list(range(1, 9))
    assert len(recorder.events) == 8


def _two_optimizer_params(n_epochs: int) -> NNTrainerParams:
    return (
        NNTrainerParams.builder()
        .n_epochs(n_epochs)
        .train_loader(_loader())
        .optimizer(
            "a",
            NNOptimParams.builder()
            .adam(max_lr=1e-2)
            .param_groups([NNParamGroupSpec(name_pattern="layers.0.*")])
            .build(),
        )
        .optimizer(
            "b",
            NNOptimParams.builder()
            .sgd(max_lr=0.05)
            .param_groups([NNParamGroupSpec(name_pattern="layers.1.*")])
            .build(),
        )
        .build()
    )


def _reporting_two_step(ctx):
    for optimizer in ctx.optimizers.values():
        optimizer.zero_grad()
    (x,), y = ctx.model.net.unpack_batch(ctx.batch)
    loss = ctx.model.loss_fn(ctx.model.net(x), y)
    loss.backward()
    ctx.optimizers["a"].step()
    ctx.report_update("a")
    if ctx.batch_idx % 2 == 1:
        ctx.optimizers["b"].step()
        ctx.report_update("b")
    return NNEvaluationDataPoint(loss=float(loss.detach()), error=float(loss.detach()))


def test_trainer_announces_each_reported_update_and_calls_its_listeners():
    seen: list[str] = []

    class ListeningRecorder(_Recorder):
        def on_train_begin(self, ctx) -> None:
            ctx.update_listeners.append(lambda ctx: seen.append("u"))

    recorder = ListeningRecorder()
    Trainer(_model()).train(params=_two_optimizer_params(1), trainer_step_fn=_reporting_two_step, callbacks=[recorder])
    a = [event for event in recorder.events if event.optimizer == "a"]
    b = [event for event in recorder.events if event.optimizer == "b"]
    assert [event.update_idx for event in a] == list(range(1, 9))
    assert {event.microbatches for event in a} == {1}
    assert [event.update_idx for event in b] == [1, 2, 3, 4]
    assert [event.batch_idx for event in b] == [1, 3, 5, 7]
    assert {event.microbatches for event in b} == {2}
    assert len(seen) == 12


def test_trainer_still_refuses_a_stop_at_an_update():
    class Stopping(Callback):
        def on_optimizer_update(self, ctx, event) -> None:
            ctx.stop_at_update = True

    with pytest.raises(ValueError, match="stop_at_update"):
        Trainer(_model()).train(
            params=_two_optimizer_params(1), trainer_step_fn=_reporting_two_step, callbacks=[Stopping()]
        )


class _Counting(Callback):
    """An update listener that records ``ctx.committed_updates`` at each call (FIX-197)."""

    def __init__(self) -> None:
        self.seen: list[int] = []

    def on_train_begin(self, ctx) -> None:
        ctx.update_listeners.append(lambda ctx: self.seen.append(ctx.committed_updates))


def test_trainer_listeners_see_committed_updates_count_each_reported_update():
    counting = _Counting()
    Trainer(_model()).train(params=_two_optimizer_params(2), trainer_step_fn=_reporting_two_step, callbacks=[counting])
    assert counting.seen == list(range(1, 25))  # 8 of "a" and 4 of "b" per epoch, continuing into epoch 2


def test_trainer_objective_listeners_see_one_committed_update_per_window():
    counting = _Counting()
    params = (
        NNTrainerParams.builder()
        .n_epochs(1)
        .train_loader(_loader())
        .optimizer("main", NNOptimParams.builder().sgd(max_lr=0.1).accumulate_grad(2).build())
        .build()
    )
    Trainer(_model()).train(params=params, objective=supervised_objective(), callbacks=[counting])
    assert counting.seen == [1, 2, 3, 4]  # 8 batches, accumulated in windows of 2


@pytest.mark.parametrize("loop", ["nnmodel", "trainer"])
def test_every_update_reported_in_one_batch_counts_that_batch(loop):
    """Several updates per batch (a GAN's critic steps): each after the first said microbatches=0."""
    recorder = _Recorder()

    def two_updates(ctx, report):
        if ctx.batch_idx % 2 == 1:
            report()
            report()
        return NNEvaluationDataPoint(loss=0.0, error=0.0)

    if loop == "nnmodel":
        _model().train(
            params=_params(), train_step_fn=lambda ctx: two_updates(ctx, ctx.report_update), callbacks=[recorder]
        )
        events = recorder.events
    else:
        Trainer(_model()).train(
            params=_two_optimizer_params(1),
            trainer_step_fn=lambda ctx: two_updates(ctx, lambda: ctx.report_update("a")),
            callbacks=[recorder],
        )
        events = [event for event in recorder.events if event.optimizer == "a"]
    assert [(event.batch_idx, event.microbatches) for event in events] == [(b, n) for b in (1, 3, 5, 7) for n in (2, 1)]
