"""FEAT-156: optimizers with separate training and evaluation weights are switched per epoch."""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from nnx import (
    Activations,
    Callback,
    Devices,
    Losses,
    Nets,
    NNModel,
    NNModelParams,
    NNOptimFactoryParams,
    NNOptimParams,
    NNParamGroupSpec,
    NNParams,
    NNTrainerParams,
    NNTrainParams,
    OptimizerFactorySpec,
    Trainer,
    register_optimizer_factory,
    unregister_optimizer_factory,
)
from tests.test_update_hooks import _reporting_two_step

FACTORY_ID = "tests.zero_at_eval"


class _ZeroAtEval(torch.optim.SGD):
    """Schedule-Free-style: the evaluation weights are zero; the training iterate is kept in state."""

    calls: list[str] = []

    def eval(self) -> None:
        _ZeroAtEval.calls.append("eval")
        with torch.no_grad():
            for group in self.param_groups:
                for param in group["params"]:
                    self.state[param]["y"] = param.detach().clone()
                    param.zero_()

    def train(self) -> None:
        _ZeroAtEval.calls.append("train")
        with torch.no_grad():
            for group in self.param_groups:
                for param in group["params"]:
                    if "y" in self.state[param]:
                        param.copy_(self.state[param]["y"])


@pytest.fixture(autouse=True)
def _quiet(monkeypatch, tmp_path):
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    monkeypatch.chdir(tmp_path)
    _ZeroAtEval.calls = []


@pytest.fixture
def zero_at_eval():
    register_optimizer_factory(FACTORY_ID, 1, lambda groups, config: _ZeroAtEval(groups, lr=config["lr"]))
    try:
        yield
    finally:
        unregister_optimizer_factory(FACTORY_ID, 1)


def _model(output_dim: int = 3) -> NNModel:
    torch.manual_seed(0)
    return NNModel(
        net_params=NNParams(
            input_dim=4, output_dim=output_dim, hidden_dims=[8], dropout_prob=0.0, activation=Activations.RELU
        ),
        params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )


def _loader(seed: int = 0) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        TensorDataset(torch.randn(16, 4, generator=generator), torch.randint(0, 3, (16,), generator=generator)),
        batch_size=4,
    )


def _factory_optim() -> NNOptimFactoryParams:
    return NNOptimFactoryParams(
        factory=OptimizerFactorySpec(id=FACTORY_ID, version=1, config={"lr": 0.1}), max_lr=0.1, weight_decay=0.0
    )


def _train_params(n_epochs: int, **extra) -> NNTrainParams:
    return NNTrainParams(
        n_epochs=n_epochs,
        seed=0,
        train_loader=_loader(),
        val_loader=_loader(1),
        optim=_factory_optim(),
        overwrite_existing=True,
        **extra,
    )


class _ValidationLosses(Callback):
    def __init__(self) -> None:
        self.losses: list[float] = []

    def on_epoch_end(self, ctx) -> None:
        self.losses.append(ctx.epoch)


def test_validation_callbacks_checkpoints_and_the_end_see_the_eval_weights(zero_at_eval):
    model = _model()
    run = model.train(params=_train_params(2))
    assert _ZeroAtEval.calls == ["train", "eval", "train", "eval"]
    for idp in run.idps:
        if idp.val_edp is not None:
            assert idp.val_edp.loss == pytest.approx(math.log(3))
    assert all(torch.count_nonzero(param) == 0 for param in model.net.parameters())


def test_a_stateful_resume_trains_on_from_the_training_weights(zero_at_eval):
    straight = _model()
    straight.train(params=_train_params(4))
    first = _model()
    run = first.train(params=_train_params(2))
    resumed = _model()
    resumed.train(params=_train_params(4, resume_from_run_id=run.id, resume_mode="stateful"))
    for mine, theirs in zip(resumed.net.parameters(), straight.net.parameters(), strict=True):
        assert torch.equal(mine.detach(), theirs.detach())


def test_trainer_switches_only_the_optimizers_with_modes(zero_at_eval):
    body = NNOptimFactoryParams(
        factory=OptimizerFactorySpec(id=FACTORY_ID, version=1, config={"lr": 0.1}),
        max_lr=0.1,
        weight_decay=0.0,
        param_groups=[NNParamGroupSpec(name_pattern="layers.0.*")],
    )
    head = NNOptimParams.builder().sgd(max_lr=0.05).param_groups([NNParamGroupSpec(name_pattern="layers.1.*")]).build()
    params = (
        NNTrainerParams.builder().n_epochs(2).train_loader(_loader()).optimizer("a", body).optimizer("b", head).build()
    )
    Trainer(_model(output_dim=3)).train(params=params, trainer_step_fn=_reporting_two_step)
    assert _ZeroAtEval.calls == ["train", "eval", "train", "eval"]


def test_an_optimizer_without_modes_is_left_alone():
    from nnx.optimizers import _has_modes, _OptimizerModes

    sgd = torch.optim.SGD([nn.Parameter(torch.zeros(1))], lr=0.1)
    assert not _has_modes(sgd)
    _OptimizerModes([sgd]).eval()
    _OptimizerModes([sgd]).train()
