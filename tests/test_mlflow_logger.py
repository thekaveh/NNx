"""FEAT-162: MLflowLogger logs each fit as an MLflow run (params, epoch metrics, NNx tags, final status)."""

from __future__ import annotations

import os
import warnings

import pytest

pytest.importorskip("mlflow")

import mlflow  # noqa: E402
from mlflow.exceptions import MlflowException  # noqa: E402

from nnx import MLflowLogger, NNOptimParams, NNTrainerParams, Trainer, supervised_objective  # noqa: E402
from nnx.provenance import ExperimentManifest, load_provenance  # noqa: E402
from tests.test_loggers import _Boom, _model, _params  # noqa: E402


@pytest.fixture
def uri(monkeypatch, tmp_path):
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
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


# FIX-198: the keys MLflow refuses, and what MLflowLogger logs them as.
_RENAMED = {
    "trainer.optims.main(1).max_lr": "trainer.optims.main_1_.max_lr",
    "val/top@1": "val/top_1",
    "a:b": "a_b",
    "/abs": "_/abs",
    "a//b": "a/_/b",
    "a/./b": "a/_/b",
    "x/": "x/_",
    "../up": "_./up",
    "": "_",
    "k" * 300: "k" * 250,
    "k" * 249 + "/z": "k" * 249 + "_",
}


@pytest.mark.parametrize(("key", "logged"), [*_RENAMED.items(), ("train/loss", "train/loss"), ("ok key", "ok key")])
def test_mlflow_key_keeps_accepted_keys_and_renames_refused_ones(key, logged):
    from nnx.loggers import _mlflow_key

    assert _mlflow_key(key) == logged


def test_mlflow_logger_logs_refused_keys_under_their_new_names(uri):
    # "a/./b" shares "a//b"'s new name; "" becomes "_", which MLflow's file
    # store cannot hold beside "_/abs" (a file named "_" and a directory "_").
    keys = [key for key in _RENAMED if key not in ("a/./b", "")]
    logger = MLflowLogger("nnx-test", tracking_uri=uri)
    with pytest.warns(
        UserWarning, match=r"MLflowLogger renamed the param keys MLflow refuses: 'trainer\.optims\.main\(1\)"
    ):
        logger.log_hparams(
            "rid", {**{key: i for i, key in enumerate(keys)}, "train/loss": "kept"}, {"nnx.run_id": "rid"}
        )
    with pytest.warns(
        UserWarning, match=r"MLflowLogger renamed the metric names MLflow refuses: 'val/top@1' -> 'val/top_1'"
    ):
        logger.log_metrics(0, {"val/top@1": 0.5, "train/loss": 1.0})
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)  # each rename is reported once; MLflow's own warnings are not ours
        logger.log_metrics(1, {"val/top@1": 0.25, "train/loss": 0.5})
    logger.finalize("completed")
    client = mlflow.MlflowClient(tracking_uri=uri)
    params = client.get_run(logger.mlflow_run_id).data.params
    assert params == {**{_RENAMED[key]: str(i) for i, key in enumerate(keys)}, "train/loss": "kept"}
    assert [point.value for point in client.get_metric_history(logger.mlflow_run_id, "val/top_1")] == [0.5, 0.25]


def test_a_renamed_key_never_takes_an_accepted_keys_name(uri):
    logger = MLflowLogger("nnx-test", tracking_uri=uri)
    with pytest.warns(UserWarning, match=r"'a\(1\)' -> 'a_1_' \(not logged: another key has that name\)"):
        logger.log_hparams("rid", {"a(1)": "renamed", "a_1_": "accepted"}, {"nnx.run_id": "rid"})
    logger.finalize("completed")
    assert mlflow.MlflowClient(tracking_uri=uri).get_run(logger.mlflow_run_id).data.params == {"a_1_": "accepted"}


def test_a_trainer_optimizer_name_mlflow_refuses_trains(uri):
    params = (
        NNTrainerParams.builder()
        .n_epochs(1)
        .train_loader(_params(1).train_loader)
        .optimizer("main(1)", NNOptimParams.builder().sgd(max_lr=0.01).build())
        .build()
    )
    logger = MLflowLogger("nnx-test", tracking_uri=uri)
    with pytest.warns(UserWarning, match=r"'trainer\.optims\.main\(1\)\.max_lr' -> 'trainer\.optims\.main_1_\.max_lr'"):
        Trainer(_model()).train(params=params, objective=supervised_objective(), callbacks=[logger])
    mlrun = mlflow.MlflowClient(tracking_uri=uri).get_run(logger.mlflow_run_id)
    assert mlrun.info.status == "FINISHED"
    assert mlrun.data.params["trainer.optims.main_1_.max_lr"] == "0.01"


@pytest.mark.parametrize("failing", ["params", "metrics"])
def test_mlflow_logger_ends_the_run_failed_when_logging_raises(uri, monkeypatch, failing):
    log_batch = mlflow.MlflowClient.log_batch

    def refusing(self, run_id, **kwargs):
        if kwargs.get(failing):
            raise MlflowException("the tracking server refused the batch")
        return log_batch(self, run_id, **kwargs)

    monkeypatch.setattr(mlflow.MlflowClient, "log_batch", refusing)
    logger = MLflowLogger("nnx-test", tracking_uri=uri)
    with pytest.raises(MlflowException, match="refused the batch"):
        _model().train(params=_params(2), objective=supervised_objective(), callbacks=[logger])
    assert logger.mlflow_run_id is not None
    assert mlflow.MlflowClient(tracking_uri=uri).get_run(logger.mlflow_run_id).info.status == "FAILED"


def test_the_suite_opts_out_of_mlflow_telemetry():
    """FIX-206: tests/conftest.py turns MLflow's usage telemetry off before this module imports MLflow.
    MLflow's own test detection (``PYTEST_CURRENT_TEST``) misses an import at collection time, so
    without the opt-out a local run fetches MLflow's telemetry config from its telemetry host."""
    telemetry = pytest.importorskip("mlflow.telemetry.utils")
    assert os.environ.get("MLFLOW_DISABLE_TELEMETRY", "").lower() in ("true", "1")  # a caller's own "1" is kept
    assert "DO_NOT_TRACK" in os.environ
    assert telemetry.is_telemetry_disabled() is True
