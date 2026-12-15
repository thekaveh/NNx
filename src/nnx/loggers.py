"""Experiment loggers (FEAT-161): :class:`Logger`, the base every logger
subclasses, :class:`CSVLogger` and :class:`MLflowLogger`. ``TensorBoardCallback`` and
``WandbCallback`` (``nnx.nn.callbacks``) are loggers too."""

from __future__ import annotations

import csv
import os
import time
from collections.abc import Mapping
from typing import IO, Any, Optional, Union

from ._optional import require
from .nn.callbacks import Logger

__all__ = ["CSVLogger", "Logger", "MLflowLogger"]

# MLflow's limits (mlflow.utils.validation): a param value holds at most
# 6000 characters and one log_batch call at most 100 params / 1000 metrics.
_MLFLOW_PARAM_VALUE_LIMIT = 6000
_MLFLOW_PARAMS_PER_BATCH = 100
_MLFLOW_METRICS_PER_BATCH = 1000
_MLFLOW_STATUS = {"completed": "FINISHED", "failed": "FAILED", "cancelled": "KILLED"}


class CSVLogger(Logger):
    """Write every epoch's scalars to a CSV file, one ``step,name,value`` row per scalar.

    Args:
        path: the CSV file. Its directory is created when missing; each fit
            overwrites the file (a resumed fit starts a new file).

    The file is opened at ``on_train_begin``, flushed after every epoch and
    closed at ``on_train_end`` whatever the fit's outcome. Values are written
    as Python floats. The run's configuration is not written: it is in
    ``runs/<id>/run.yaml``.
    """

    distributed = "writer"  # rank behaviour under DDP (FEAT-030): writes on the writer rank only

    def __init__(self, path: Union[str, os.PathLike[str]]) -> None:
        self.path = os.fspath(path)
        self._file: Optional[IO[str]] = None
        self._writer: Any = None

    def log_hparams(self, run_id: str, hparams: Mapping[str, Any], tags: Mapping[str, str]) -> None:
        """Open (truncate) the CSV file and write its ``step,name,value`` header."""
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        self._file = open(self.path, "w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow(("step", "name", "value"))
        self._file.flush()

    def log_metrics(self, step: int, values: Mapping[str, float]) -> None:
        """Append one row per scalar and flush."""
        if self._file is None:
            raise RuntimeError("CSVLogger.log_metrics called before on_train_begin opened the file")
        for name, value in values.items():
            self._writer.writerow((step, name, float(value)))
        self._file.flush()

    def finalize(self, status: str) -> None:
        """Close the file."""
        if self._file is not None:
            self._file.close()
            self._file = None
            self._writer = None


class MLflowLogger(Logger):
    """Log a fit's configuration, per-epoch scalars and NNx identity to an MLflow run.

    Args:
        experiment: the MLflow experiment's name; created when it does not exist.
        run_name: the MLflow run's name. ``None`` lets MLflow generate one.
        tracking_uri: where MLflow stores the run, e.g. ``"file:///path/mlruns"``
            or ``"http://host:5000"``. ``None`` uses MLflow's own resolution
            (``MLFLOW_TRACKING_URI``, then its default store).

    Each fit starts one MLflow run at ``on_train_begin``. Its params are the
    NNx run's flattened ``NNRun.state()`` (values as ``str``; a value longer
    than 6000 characters, MLflow's limit, is cut to 6000); its tags are
    ``nnx.run_id`` and, with a provenance manifest,
    ``nnx.provenance_fingerprint`` and ``nnx.attempt_id``. Each epoch logs
    every scalar at ``step=epoch_idx``. ``on_train_end`` ends the run as
    ``FINISHED``, ``FAILED`` or ``KILLED`` (a ``KeyboardInterrupt``).

    Raises:
        ImportError: ``mlflow`` is not installed; the message names the
            ``mlflow`` extra.
        ValueError: ``experiment`` is empty.
    """

    distributed = "writer"  # rank behaviour under DDP (FEAT-030): logs on the writer rank only

    def __init__(self, experiment: str, run_name: Optional[str] = None, tracking_uri: Optional[str] = None) -> None:
        if not isinstance(experiment, str) or not experiment:
            raise ValueError(f"MLflowLogger: experiment must be a non-empty string, got {experiment!r}")
        self._mlflow = require("mlflow", "MLflowLogger")
        self.experiment = experiment
        self.run_name = run_name
        self.tracking_uri = tracking_uri
        self._client: Any = None
        self.mlflow_run_id: Optional[str] = None

    def log_hparams(self, run_id: str, hparams: Mapping[str, Any], tags: Mapping[str, str]) -> None:
        """Start the MLflow run with ``tags`` and log ``hparams`` as its params."""
        from mlflow.entities import Param

        client = self._mlflow.MlflowClient(tracking_uri=self.tracking_uri)
        found = client.get_experiment_by_name(self.experiment)
        experiment_id = found.experiment_id if found is not None else client.create_experiment(self.experiment)
        run = client.create_run(experiment_id, run_name=self.run_name, tags=dict(tags))
        self._client = client
        self.mlflow_run_id = run.info.run_id
        params = [Param(key, str(value)[:_MLFLOW_PARAM_VALUE_LIMIT]) for key, value in hparams.items()]
        for start in range(0, len(params), _MLFLOW_PARAMS_PER_BATCH):
            client.log_batch(self.mlflow_run_id, params=params[start : start + _MLFLOW_PARAMS_PER_BATCH])

    def log_metrics(self, step: int, values: Mapping[str, float]) -> None:
        """Log every scalar at ``step``."""
        from mlflow.entities import Metric

        if self.mlflow_run_id is None:
            raise RuntimeError("MLflowLogger.log_metrics called before on_train_begin started the MLflow run")
        timestamp = int(time.time() * 1000)
        metrics = [Metric(key, float(value), timestamp, step) for key, value in values.items()]
        for start in range(0, len(metrics), _MLFLOW_METRICS_PER_BATCH):
            self._client.log_batch(self.mlflow_run_id, metrics=metrics[start : start + _MLFLOW_METRICS_PER_BATCH])

    def finalize(self, status: str) -> None:
        """End the MLflow run with the status matching ``status``."""
        if self.mlflow_run_id is not None:
            self._client.set_terminated(self.mlflow_run_id, status=_MLFLOW_STATUS[status])
