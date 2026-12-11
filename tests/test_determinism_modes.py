"""DEC-028 option A: `determinism` decides what `seed` does to the cuDNN flags."""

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
    NNRun,
    NNTrainerParams,
    NNTrainParams,
    Trainer,
    TrainerStepContext,
)


def _model() -> NNModel:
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


@pytest.fixture
def ambient_flags(tmp_path, monkeypatch):
    """A process that turned autotuning on itself, on a host with cuDNN."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    monkeypatch.setattr(torch.backends.cudnn, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.cudnn, "deterministic", False)
    monkeypatch.setattr(torch.backends.cudnn, "benchmark", True)


def _flags() -> tuple[bool, bool]:
    return torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark


@pytest.mark.usefixtures("ambient_flags")
@pytest.mark.parametrize(
    ("determinism", "flags"),
    [("strict", (True, False)), ("seeded", (False, True)), ("fast", (False, True))],
)
def test_seeded_train_sets_the_cudnn_flags_of_its_mode(determinism, flags):
    run = _model().train(params=_train_params(seed=0, determinism=determinism))
    assert _flags() == flags
    assert NNRun.load(run.id).determinism == determinism


@pytest.mark.usefixtures("ambient_flags")
def test_default_is_todays_behaviour_and_keeps_the_run_id():
    default = _model().train(params=_train_params(seed=0))
    assert _flags() == (True, False)
    fast = _model().train(params=_train_params(seed=0, determinism="fast", overwrite_existing=True))
    assert fast.id == default.id
    assert _train_params(determinism="fast").state() == _train_params().state()


@pytest.mark.usefixtures("ambient_flags")
def test_without_a_seed_no_flag_changes_and_nothing_is_recorded():
    run = _model().train(params=_train_params(determinism="strict"))
    assert _flags() == (False, True)
    assert NNRun.load(run.id).determinism is None


@pytest.mark.usefixtures("ambient_flags")
def test_trainer_follows_determinism():
    def step(ctx: TrainerStepContext) -> NNEvaluationDataPoint:
        optimizer = ctx.optimizers["main"]
        optimizer.zero_grad()
        (x,), y = ctx.model.net.unpack_batch(ctx.batch)
        loss = ctx.model.loss_fn(ctx.model.net(x), y)
        loss.backward()
        optimizer.step()
        return NNEvaluationDataPoint(loss=float(loss.detach()), error=float(loss.detach()))

    params = (
        NNTrainerParams.builder()
        .n_epochs(1)
        .seed(0)
        .train_loader(_loader())
        .optimizer("main", NNOptimParams.builder().sgd(max_lr=0.1).build())
        .determinism("fast")
        .build()
    )
    run = Trainer(_model()).train(params=params, trainer_step_fn=step)
    assert _flags() == (False, True)
    assert NNRun.load(run.id).determinism == "fast"


@pytest.mark.parametrize("value", ["loose", None, True])
def test_determinism_must_be_a_known_mode(value):
    with pytest.raises(ValueError, match=r"NNTrainParams\.determinism must be one of 'strict', 'seeded', 'fast'"):
        _train_params(determinism=value)
    with pytest.raises(ValueError, match=r"NNTrainerParams\.determinism must be one of"):
        NNTrainerParams(n_epochs=1, optims={"main": NNOptimParams.builder().sgd(max_lr=0.1).build()}, determinism=value)


def test_determinism_is_never_in_state():
    # The field is runtime-only: no run identity or saved state carries it, default or not.
    assert "determinism" not in _train_params().state()
    assert "determinism" not in _train_params(determinism="fast").state()
