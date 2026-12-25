"""FEAT-156: optimizers with separate training and evaluation weights are switched per epoch."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from nnx import (
    Activations,
    Callback,
    Devices,
    Losses,
    ModelCheckpoint,
    Nets,
    NNCheckpoint,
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
from nnx.objectives import supervised_objective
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


def _all_zero(net: nn.Module) -> bool:
    return all(torch.count_nonzero(param) == 0 for param in net.parameters())


class _SeesEvalWeights(Callback):
    """Whether ``model.net`` holds the evaluation weights (zeros) at each hook."""

    def __init__(self) -> None:
        self.seen: list[tuple[str, bool]] = []

    def on_epoch_end(self, ctx) -> None:
        self.seen.append(("epoch_end", _all_zero(ctx.model.net)))

    def on_train_end(self, ctx) -> None:
        self.seen.append(("train_end", _all_zero(ctx.model.net)))


def _fit(loop: str, model: NNModel, n_epochs: int, callbacks: list, train_loader=None):
    params = _train_params(n_epochs)
    if train_loader is not None:
        params = replace(params, train_loader=train_loader)
    if loop == "nnmodel":
        return model.train(params=params, callbacks=callbacks)
    trainer_params = NNTrainerParams(
        n_epochs=n_epochs,
        seed=0,
        train_loader=params.train_loader,
        val_loader=params.val_loader,
        optims={"main": params.optim},
        overwrite_existing=True,
    )
    return Trainer(model).train(params=trainer_params, objective=supervised_objective(), callbacks=callbacks)


@pytest.mark.parametrize("loop", ["nnmodel", "trainer"])
def test_validation_callbacks_checkpoints_and_the_end_see_the_eval_weights(loop, zero_at_eval):
    model = _model()
    seen = _SeesEvalWeights()
    run = _fit(loop, model, 2, [seen, ModelCheckpoint(epochs=[0, 1])])
    assert _ZeroAtEval.calls == ["train", "eval", "train", "eval"]
    validated = [idp.val_edp.loss for idp in run.idps if idp.val_edp is not None]
    assert validated == [pytest.approx(math.log(3))] * 2
    assert seen.seen == [("epoch_end", True), ("epoch_end", True), ("train_end", True)]
    assert _all_zero(model.net)
    saved = [path for path in Path("runs", run.id).rglob("*.pt") if ".opt." not in path.name]
    assert len(saved) >= 3, saved  # LAST and one checkpoint per epoch
    for path in saved:
        state = NNCheckpoint.from_file(str(path)).net_state
        assert all(torch.count_nonzero(value) == 0 for value in state.values()), path.name


@pytest.mark.parametrize("error", [OSError, KeyboardInterrupt])
@pytest.mark.parametrize("loop", ["nnmodel", "trainer"])
def test_a_fit_that_breaks_off_inside_an_epoch_ends_at_the_eval_weights(loop, error, zero_at_eval):
    """The caller keeps the net, and has no optimizer left to switch it with."""

    class Breaks:
        def __init__(self) -> None:
            self.epoch = 0

        def __len__(self) -> int:
            return 4

        def __iter__(self):
            self.epoch += 1
            for index, batch in enumerate(_loader()):
                if self.epoch == 2 and index == 1:
                    raise error("the second epoch's data is gone")
                yield batch

    model, seen = _model(), _SeesEvalWeights()
    with pytest.raises(error):
        _fit(loop, model, 2, [seen], train_loader=Breaks())
    assert _ZeroAtEval.calls == ["train", "eval", "train", "eval"]
    assert seen.seen == [("epoch_end", True), ("train_end", True)]
    assert _all_zero(model.net)


def test_a_resume_broken_off_before_its_first_update_keeps_the_callers_weights(zero_at_eval):
    """The rollback hands them back; the resumed optimizer's evaluation weights must not replace them."""

    class Broken:
        def __len__(self) -> int:
            return 4

        def __iter__(self):
            raise OSError("no data")
            yield

    run = _model().train(params=_train_params(1))
    model = _model()
    before = [param.detach().clone() for param in model.net.parameters()]
    params = replace(_train_params(1, resume_from_run_id=run.id, resume_mode="stateful"), train_loader=Broken())
    with pytest.raises(OSError, match="no data"):
        model.train(params=params)
    assert all(torch.equal(param, kept) for param, kept in zip(model.net.parameters(), before, strict=True))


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
