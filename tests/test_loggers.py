"""FEAT-161: experiment loggers (Logger base, CSVLogger) receive the run's configuration, identity tags, every epoch's scalars and the fit's final status."""

from __future__ import annotations

import csv
import sys
from dataclasses import replace

import pytest
import torch

from nnx import (
    Activations,
    Callback,
    CSVLogger,
    Devices,
    Logger,
    Losses,
    LRMonitor,
    MLflowLogger,
    Nets,
    NNModel,
    NNModelParams,
    NNOptimParams,
    NNParams,
    NNSchedulerParams,
    NNTrainParams,
    Schedulers,
    TaskSpec,
    set_seed,
    supervised_objective,
)
from nnx.optimizers import (
    NNOptimFactoryParams,
    OptimizerFactorySpec,
    register_optimizer_factory,
    unregister_optimizer_factory,
)
from nnx.provenance import ExperimentManifest, load_provenance


@pytest.fixture(autouse=True)
def _isolated_runs(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")


def _model() -> NNModel:
    set_seed(0)
    return NNModel(
        net_params=NNParams(input_dim=3, output_dim=1, hidden_dims=[4], dropout_prob=0.0, activation=Activations.RELU),
        params=NNModelParams(
            net=Nets.FEED_FWD,
            device=Devices.CPU,
            loss=Losses.MEAN_SQUARED_ERROR,
            task=TaskSpec.regression(1),
        ),
    )


def _params(n_epochs: int = 2, **kwargs) -> NNTrainParams:
    """10 rows in batches of 4, the same loader for training and validation."""
    generator = torch.Generator().manual_seed(1)
    X = torch.randn(10, 3, generator=generator)
    Y = torch.randn(10, 1, generator=generator)
    loader = [(X[0:4], Y[0:4]), (X[4:8], Y[4:8]), (X[8:10], Y[8:10])]
    return NNTrainParams(
        n_epochs=n_epochs,
        train_loader=loader,
        val_loader=loader,
        optim=NNOptimParams.builder().sgd(max_lr=0.01).build(),
        save_phase_checkpoints=False,
        overwrite_existing=True,
        **kwargs,
    )


class _Recording(Logger):
    distributed = "writer"

    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def log_hparams(self, run_id, hparams, tags) -> None:
        self.calls.append(("hparams", run_id, dict(hparams), dict(tags)))

    def log_metrics(self, step, values) -> None:
        self.calls.append(("metrics", step, dict(values)))

    def finalize(self, status) -> None:
        self.calls.append(("finalize", status))


class _Boom(Callback):
    def __init__(self, error: BaseException) -> None:
        self.error = error

    def on_epoch_end(self, ctx) -> None:
        raise self.error


def _epoch_records(run):
    return [record for record in run.idps if record.val_edp is not None]


def test_logger_receives_hparams_metrics_and_completed_status():
    logger = _Recording()
    run = _model().train(params=_params(), objective=supervised_objective(), callbacks=[logger])
    kinds = [call[0] for call in logger.calls]
    assert kinds == ["hparams", "metrics", "metrics", "finalize"]
    _, run_id, hparams, tags = logger.calls[0]
    assert run_id == run.id
    assert tags == {"nnx.run_id": run.id}
    assert hparams["id"] == run.id
    assert hparams["train.optim.max_lr"] == 0.01
    epochs = _epoch_records(run)
    metrics = [call for call in logger.calls if call[0] == "metrics"]
    assert [call[1] for call in metrics] == [0, 1]
    for (_, _, values), record in zip(metrics, epochs, strict=True):
        assert values["train/loss"] == pytest.approx(record.train_edp.loss)
        assert values["val/loss"] == pytest.approx(record.val_edp.loss)
        assert values["lr"] == pytest.approx(0.01)
    assert logger.calls[-1] == ("finalize", "completed")


@pytest.mark.parametrize(("error", "status"), [(RuntimeError("boom"), "failed"), (KeyboardInterrupt(), "cancelled")])
def test_logger_finalizes_with_the_failure_status(error, status):
    logger = _Recording()
    with pytest.raises(type(error)):
        _model().train(params=_params(), objective=supervised_objective(), callbacks=[logger, _Boom(error)])
    assert logger.calls[-1] == ("finalize", status)


def test_logger_tags_carry_the_provenance_fingerprint_and_attempt():
    logger = _Recording()
    run = _model().train(
        params=_params(),
        objective=supervised_objective(),
        callbacks=[logger],
        provenance=ExperimentManifest(),
    )
    record = load_provenance(run.id)
    assert record is not None and record.attempt is not None
    tags = logger.calls[0][3]
    assert tags == {
        "nnx.run_id": run.id,
        "nnx.provenance_fingerprint": record.fingerprint,
        "nnx.attempt_id": record.attempt.attempt_id,
    }


def test_csv_logger_writes_one_row_per_scalar(tmp_path):
    path = tmp_path / "logs" / "metrics.csv"
    run = _model().train(params=_params(), objective=supervised_objective(), callbacks=[CSVLogger(path)])
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    assert rows[0] == ["step", "name", "value"]
    body = rows[1:]
    assert {int(row[0]) for row in body} == {0, 1}
    by_key = {(int(row[0]), row[1]): float(row[2]) for row in body}
    for step, record in enumerate(_epoch_records(run)):
        assert by_key[(step, "train/loss")] == pytest.approx(record.train_edp.loss)
        assert by_key[(step, "val/loss")] == pytest.approx(record.val_edp.loss)
        assert by_key[(step, "lr")] == pytest.approx(0.01)


def test_a_logger_without_log_metrics_is_refused_at_the_first_epoch():
    class Incomplete(Logger):
        pass

    with pytest.raises(NotImplementedError, match=r"Incomplete must implement log_metrics\(step, values\)"):
        _model().train(params=_params(), objective=supervised_objective(), callbacks=[Incomplete()])


def test_mlflow_logger_names_the_extra_when_mlflow_is_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "mlflow", None)
    with pytest.raises(ImportError) as caught:
        MLflowLogger("nnx-test")
    assert str(caught.value) == (
        "MLflowLogger needs mlflow: pip install \"thekaveh-nnx[mlflow]\" (or pip install 'mlflow-skinny>=3.0')"
    )


def test_logger_gets_each_epochs_tensor_learning_rate_as_a_float():
    """A tensor learning rate changes in place: a logger that kept it recorded the final rate for every epoch."""

    def build(groups, config):
        for group in groups:
            group["lr"] = torch.tensor(float(group["lr"]))
        return torch.optim.SGD(groups, foreach=False)

    register_optimizer_factory("tests.tensor_lr", 1, build)
    try:
        params = replace(
            _params(n_epochs=3),
            optim=NNOptimFactoryParams(factory=OptimizerFactorySpec(id="tests.tensor_lr", version=1), max_lr=0.05),
            scheduler=NNSchedulerParams(
                kind=Schedulers.STEP, step_size=1, factor=0.5, min_lr=0.0, patience=1, cooldown=0, threshold=0.0
            ),
        )
        logger, monitor = _Recording(), LRMonitor()
        _model().train(params=params, callbacks=[logger, monitor])
    finally:
        unregister_optimizer_factory("tests.tensor_lr", 1)
    lrs = [call[2]["lr"] for call in logger.calls if call[0] == "metrics"]
    assert all(type(lr) is float for lr in lrs)
    assert lrs == monitor.history == pytest.approx([0.025, 0.0125, 0.00625])  # after each epoch's step
