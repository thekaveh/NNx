"""FEAT-162: MLflowLogger logs each fit as an MLflow run (params, epoch metrics, NNx tags, final status)."""

from __future__ import annotations

import pytest

pytest.importorskip("mlflow")

import mlflow  # noqa: E402

from nnx import MLflowLogger, supervised_objective  # noqa: E402
from nnx.provenance import ExperimentManifest, load_provenance  # noqa: E402
from tests.test_loggers import _Boom, _model, _params  # noqa: E402


@pytest.fixture
def uri(monkeypatch, tmp_path):
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
    monkeypatch.chdir(tmp_path)
    return (tmp_path / "mlruns").as_uri()


def test_mlflow_logger_records_params_metrics_tags_and_status(uri):
    logger = MLflowLogger("nnx-test", run_name="toy", tracking_uri=uri)
    run = _model().train(
        params=_params(2),
        objective=supervised_objective(),
        callbacks=[logger],
        provenance=ExperimentManifest(),
    )
    client = mlflow.MlflowClient(tracking_uri=uri)
    mlrun = client.get_run(logger.mlflow_run_id)
    assert mlrun.info.status == "FINISHED"
    assert mlrun.info.run_name == "toy"
    record = load_provenance(run.id)
    assert record is not None and record.attempt is not None
    assert mlrun.data.tags["nnx.run_id"] == run.id
    assert mlrun.data.tags["nnx.provenance_fingerprint"] == record.fingerprint
    assert mlrun.data.tags["nnx.attempt_id"] == record.attempt.attempt_id
    assert mlrun.data.params["id"] == run.id
    assert mlrun.data.params["train.optim.max_lr"] == "0.01"
    history = client.get_metric_history(logger.mlflow_run_id, "val/loss")
    assert [point.step for point in history] == [0, 1]
    epochs = [record for record in run.idps if record.val_edp is not None]
    assert [point.value for point in history] == pytest.approx([epoch.val_edp.loss for epoch in epochs])
    assert client.get_experiment_by_name("nnx-test") is not None


def test_mlflow_logger_ends_a_failed_fit_as_failed(uri):
    logger = MLflowLogger("nnx-test", tracking_uri=uri)
    with pytest.raises(RuntimeError, match="boom"):
        _model().train(
            params=_params(2),
            objective=supervised_objective(),
            callbacks=[logger, _Boom(RuntimeError("boom"))],
        )
    status = mlflow.MlflowClient(tracking_uri=uri).get_run(logger.mlflow_run_id).info.status
    assert status == "FAILED"


def test_mlflow_logger_reuses_an_existing_experiment(uri):
    first = MLflowLogger("shared", tracking_uri=uri)
    second = MLflowLogger("shared", tracking_uri=uri)
    _model().train(params=_params(1), objective=supervised_objective(), callbacks=[first])
    _model().train(params=_params(2), objective=supervised_objective(), callbacks=[second])
    client = mlflow.MlflowClient(tracking_uri=uri)
    experiment = client.get_experiment_by_name("shared")
    runs = client.search_runs([experiment.experiment_id])
    assert {run.info.run_id for run in runs} == {first.mlflow_run_id, second.mlflow_run_id}


def test_mlflow_logger_cuts_long_param_values_and_batches_many_params(uri):
    logger = MLflowLogger("nnx-test", tracking_uri=uri)
    hparams = {f"p{i}": str(i) for i in range(250)}
    hparams["long"] = "x" * 7000
    logger.log_hparams("rid", hparams, {"nnx.run_id": "rid"})
    logger.finalize("completed")
    params = mlflow.MlflowClient(tracking_uri=uri).get_run(logger.mlflow_run_id).data.params
    assert len(params) == 251
    assert params["long"] == "x" * 6000
    assert params["p249"] == "249"


def test_mlflow_logger_refuses_an_empty_experiment():
    with pytest.raises(ValueError, match="MLflowLogger: experiment must be a non-empty string, got ''"):
        MLflowLogger("")
