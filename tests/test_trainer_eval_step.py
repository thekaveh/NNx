"""FEAT-159: Trainer.train(eval_step_fn=) validates exactly as NNModel.train(eval_step_fn=) does."""

from __future__ import annotations

import functools
from dataclasses import replace

import pytest
import torch

from nnx import (
    Activations,
    Checkpoints,
    ComponentSpec,
    Devices,
    Losses,
    MetricSpec,
    Nets,
    NNCheckpoint,
    NNEvaluationDataPoint,
    NNModel,
    NNModelParams,
    NNOptimParams,
    NNParams,
    NNTrainerParams,
    NNTrainParams,
    Trainer,
    register_metric,
    unregister_metric,
)
from nnx.streaming import streaming_eval_step


@pytest.fixture(autouse=True)
def _isolated_runs(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")


def _model() -> NNModel:
    return NNModel(
        net_params=NNParams(input_dim=4, output_dim=2, hidden_dims=[8], dropout_prob=0.5, activation=Activations.RELU),
        params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )


def _loaders():
    generator = torch.Generator().manual_seed(1)
    X = torch.randn(24, 4, generator=generator)
    Y = torch.randint(0, 2, (24,), generator=generator)
    train = [(X[i * 4 : (i + 1) * 4], Y[i * 4 : (i + 1) * 4]) for i in range(4)]
    val = [(X[i * 4 : (i + 1) * 4], Y[i * 4 : (i + 1) * 4]) for i in range(4, 6)]
    return train, val


def _sgd():
    return NNOptimParams.builder().sgd(max_lr=0.1).build()


def _trainer_step(ctx) -> NNEvaluationDataPoint:
    """The same SGD step NNModel.train's step below runs, through the Trainer's optimizers."""
    X, Y = ctx.batch
    optimizer = ctx.optimizers["main"]
    optimizer.zero_grad()
    loss = ctx.model.loss_fn(ctx.model.net(X), Y)
    loss.backward()
    optimizer.step()
    return NNEvaluationDataPoint(loss=float(loss.detach()))


def _model_step(ctx) -> NNEvaluationDataPoint:
    X, Y = ctx.batch
    ctx.optimizer.zero_grad()
    loss = ctx.model.loss_fn(ctx.model.net(X), Y)
    loss.backward()
    ctx.optimizer.step()
    return NNEvaluationDataPoint(loss=float(loss.detach()))


class _EvalCounter:
    """Records each validation's epoch, training mode and grad mode; a checkpointed component."""

    def __init__(self):
        self.calls = 0
        self.seen: list[tuple[int, bool, bool]] = []
        self.losses: list[float] = []

    def __call__(self, ctx) -> NNEvaluationDataPoint:
        self.calls += 1
        self.seen.append((ctx.epoch_idx, ctx.model.net.training, torch.is_grad_enabled()))
        losses = [float(ctx.model.loss_fn(ctx.model.net(X), Y).detach()) for X, Y in ctx.val_loader]
        self.losses.append(sum(losses) / len(losses))
        return NNEvaluationDataPoint(loss=self.losses[-1])

    def component_spec(self) -> ComponentSpec:
        return ComponentSpec("tests.eval_counter", version=1)

    def component_state(self) -> dict:
        return {"calls": self.calls}

    def load_component_state(self, state, *, version: int) -> None:
        self.calls = state["calls"]


def test_trainer_validates_through_eval_step_fn_like_nnmodel():
    train, val = _loaders()
    torch.manual_seed(0)
    trainer_eval = _EvalCounter()
    Trainer(_model()).train(
        params=NNTrainerParams(
            n_epochs=2,
            train_loader=train,
            val_loader=val,
            optims={"main": _sgd()},
            save_phase_checkpoints=False,
        ),
        trainer_step_fn=_trainer_step,
        eval_step_fn=trainer_eval,
    )
    torch.manual_seed(0)
    model_eval = _EvalCounter()
    _model().train(
        NNTrainParams(
            n_epochs=2,
            train_loader=train,
            val_loader=val,
            optim=_sgd(),
            save_phase_checkpoints=False,
        ),
        train_step_fn=_model_step,
        eval_step_fn=model_eval,
    )
    assert trainer_eval.seen == [(0, False, False), (1, False, False)]
    assert model_eval.seen == trainer_eval.seen
    assert trainer_eval.losses == pytest.approx(model_eval.losses)


def test_trainer_eval_step_is_a_checkpointed_component():
    train, val = _loaders()
    torch.manual_seed(0)
    eval_counter = _EvalCounter()
    run = Trainer(_model()).train(
        params=NNTrainerParams(
            n_epochs=2,
            train_loader=train,
            val_loader=val,
            optims={"main": _sgd()},
            save_phase_checkpoints=False,
        ),
        trainer_step_fn=_trainer_step,
        eval_step_fn=eval_counter,
    )
    state = NNCheckpoint.load_training_state(run.id, Checkpoints.LAST)
    assert state["components"]["tests.eval_counter"]["state"] == {"calls": 2}


class _StoredScores:
    """A metric without merge(): it needs every stored score."""

    def update(self, target, prediction) -> None:
        pass

    def result(self) -> float:
        return 0.5


@pytest.mark.parametrize("wrap", [lambda fn: fn, functools.partial], ids=["plain", "partial"])
def test_trainer_refuses_what_the_streaming_step_cannot_bound_before_training(tmp_path, wrap):
    """NNModel.train refused both up front; Trainer.train first trained a whole epoch."""
    train, val = _loaders()
    params = NNTrainerParams(n_epochs=1, train_loader=train, val_loader=val, optims={"main": _sgd()})
    model = _model()
    before = [param.detach().clone() for param in model.net.parameters()]

    def fit(**overrides):
        Trainer(model).train(
            params=replace(params, **overrides),
            trainer_step_fn=_trainer_step,
            eval_step_fn=wrap(streaming_eval_step),
        )

    with pytest.raises(ValueError, match="extra_metrics"):
        fit(extra_metrics={"n": lambda y, y_hat: float(len(y))})
    register_metric("tests.stored", 1, lambda config: _StoredScores(), input="probabilities", mode="max")
    try:
        with pytest.raises(ValueError, match="no bounded, mergeable form") as refusal:
            fit(metrics=(MetricSpec("tests.stored"),))
    finally:
        unregister_metric("tests.stored", 1)
    assert type(refusal.value) is ValueError
    assert not (tmp_path / "runs").exists()  # refused before any run was reserved
    assert all(torch.equal(param, old) for param, old in zip(model.net.parameters(), before, strict=True))
    fit()  # without them, the streaming step validates
