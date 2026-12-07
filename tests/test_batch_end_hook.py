"""FEAT-154: Callback.on_batch_end fires after every training batch on every training path."""

from __future__ import annotations

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from nnx import (
    Activations,
    Callback,
    Devices,
    Losses,
    Nets,
    NNModel,
    NNModelParams,
    NNOptimParams,
    NNParams,
    NNTrainParams,
    Optims,
    Trainer,
)
from nnx.nn.nn_model import default_train_step
from tests.test_update_hooks import _reporting_two_step, _two_optimizer_params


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


def _params(n_epochs: int = 2, accumulate: int = 1, **extra) -> NNTrainParams:
    optim = NNOptimParams(
        name=Optims.SGD, max_lr=0.1, momentum=0.0, weight_decay=0.0, accumulate_grad_batches=accumulate
    )
    return NNTrainParams(n_epochs=n_epochs, seed=0, train_loader=_loader(), optim=optim, **extra)


class _Recorder(Callback):
    def __init__(self) -> None:
        self.calls: list[tuple[int, int, float]] = []
        self.updates: list[int] = []

    def on_batch_end(self, ctx, batch_idx, record) -> None:
        self.calls.append((ctx.epoch, batch_idx, record.loss))

    def on_optimizer_update(self, ctx, event) -> None:
        self.updates.append(event.update_idx)


def test_the_default_step_reports_every_batch():
    recorder = _Recorder()
    run = _model().train(params=_params(), callbacks=[recorder])
    assert len(recorder.calls) == 16
    assert [b for e, b, _ in recorder.calls if e == 0] == list(range(8))
    assert [b for e, b, _ in recorder.calls if e == 1] == list(range(8))
    assert [loss for _, _, loss in recorder.calls] == [idp.train_edp.loss for idp in run.idps]


def test_accumulation_reports_every_microbatch():
    recorder = _Recorder()
    _model().train(params=_params(n_epochs=1, accumulate=2), callbacks=[recorder])
    assert len([c for c in recorder.calls if c[0] == 0]) == 8
    assert len(recorder.updates) == 4


def test_step_functions_and_objectives_report_every_batch():
    from nnx.objectives import supervised_objective

    for kwargs in ({"train_step_fn": default_train_step}, {"objective": supervised_objective()}):
        recorder = _Recorder()
        _model().train(params=_params(n_epochs=1), callbacks=[recorder], **kwargs)
        assert len(recorder.calls) == 8, kwargs


def test_trainer_reports_every_batch():
    recorder = _Recorder()
    Trainer(_model()).train(params=_two_optimizer_params(1), trainer_step_fn=_reporting_two_step, callbacks=[recorder])
    assert len(recorder.calls) == 8


def test_trainer_refuses_a_stop_at_a_batch():
    class Stopping(Callback):
        def on_batch_end(self, ctx, batch_idx, record) -> None:
            ctx.stop_at_update = True

    with pytest.raises(ValueError, match="stop_at_update"):
        Trainer(_model()).train(
            params=_two_optimizer_params(1), trainer_step_fn=_reporting_two_step, callbacks=[Stopping()]
        )


def test_a_mid_epoch_stop_from_on_batch_end():
    class StopAtBatchThree(Callback):
        def on_batch_end(self, ctx, batch_idx, record) -> None:
            if ctx.epoch == 1 and batch_idx == 3:
                ctx.stop_at_update = True

    run = _model().train(params=_params(), callbacks=[StopAtBatchThree()])
    assert len(run.idps) == 8
