"""FEAT-150: `verbose=False` on the train params silences `train()`.

`NNTrainParams.verbose` and `NNTrainerParams.verbose` (default True) gate
the "Run Details..." table, the progress bar and the "Run saved to" line.
They are runtime-only: never in `state()`, so no run id changes.
"""

from __future__ import annotations

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from nnx import (
    Activations,
    Devices,
    Losses,
    Nets,
    NNEvaluationDataPoint,
    NNModel,
    NNModelParams,
    NNOptimParams,
    NNParams,
    NNTrainerParams,
    NNTrainParams,
    Trainer,
    TrainerStepContext,
)


def _model() -> NNModel:
    torch.manual_seed(0)
    return NNModel(
        net_params=NNParams(input_dim=4, output_dim=2, hidden_dims=[8], dropout_prob=0.0, activation=Activations.RELU),
        params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )


def _loader() -> DataLoader:
    generator = torch.Generator().manual_seed(0)
    data = TensorDataset(torch.randn(16, 4, generator=generator), torch.randint(0, 2, (16,), generator=generator))
    return DataLoader(data, batch_size=8)


def _train_params(**options) -> NNTrainParams:
    return NNTrainParams(
        n_epochs=1, train_loader=_loader(), optim=NNOptimParams.builder().sgd(max_lr=0.1).build(), **options
    )


def _trainer_params(verbose: bool) -> NNTrainerParams:
    return (
        NNTrainerParams.builder()
        .n_epochs(1)
        .train_loader(_loader())
        .optimizer("main", NNOptimParams.builder().sgd(max_lr=0.1).build())
        .verbose(verbose)
        .build()
    )


def _step(ctx: TrainerStepContext) -> NNEvaluationDataPoint:
    model, optimizer = ctx.model, ctx.optimizers["main"]
    optimizer.zero_grad()
    (x,), y = model.net.unpack_batch(ctx.batch)
    loss = model.loss_fn(model.net(x), y)
    loss.backward()
    optimizer.step()
    return NNEvaluationDataPoint(loss=float(loss.detach()), error=float(loss.detach()))


@pytest.fixture
def _bar_shown(tmp_path, monkeypatch):
    """Train in an empty directory with the progress bar enabled."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("NNX_TQDM_DISABLE", raising=False)


@pytest.mark.usefixtures("_bar_shown")
def test_nnmodel_train_prints_by_default(capsys):
    _model().train(params=_train_params())
    out, err = capsys.readouterr()
    assert "Run Details..." in out and "Run saved to runs/" in out
    assert "Training" in err  # the progress bar


@pytest.mark.usefixtures("_bar_shown")
def test_nnmodel_train_with_verbose_false_prints_nothing(capsys):
    run = _model().train(params=_train_params(verbose=False))
    assert capsys.readouterr() == ("", "")
    assert run.idps  # it trained


@pytest.mark.usefixtures("_bar_shown")
@pytest.mark.parametrize("verbose", [True, False])
def test_trainer_train_follows_verbose(capsys, verbose):
    Trainer(_model()).train(params=_trainer_params(verbose), trainer_step_fn=_step)
    out, err = capsys.readouterr()
    assert ("Trainer Run Details..." in out) is verbose
    assert ("Run saved to runs/" in out) is verbose
    assert ("Training" in err) is verbose
    if not verbose:
        assert (out, err) == ("", "")


def test_verbose_is_not_part_of_the_run_id():
    assert _train_params(verbose=False).state() == _train_params().state()
    assert _trainer_params(False).state() == _trainer_params(True).state()
    builder = NNTrainerParams.builder().from_params(_trainer_params(False))
    assert builder.build().verbose is False


@pytest.mark.parametrize("value", ["no", 0, None])
def test_verbose_must_be_a_bool(value):
    with pytest.raises(ValueError, match=r"NNTrainParams\.verbose must be a bool"):
        _train_params(verbose=value)
    with pytest.raises(ValueError, match=r"NNTrainerParams\.verbose must be a bool"):
        NNTrainerParams(n_epochs=1, optims={"main": NNOptimParams.builder().sgd(max_lr=0.1).build()}, verbose=value)
