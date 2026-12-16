"""Experiment loggers (FEAT-161): :class:`Logger`, the base every logger
subclasses, :class:`CSVLogger` and :class:`MLflowLogger`. ``TensorBoardCallback`` and
``WandbCallback`` (``nnx.nn.callbacks``) are loggers too."""

from __future__ import annotations

import contextlib
import csv
import os
import posixpath
import re
import time
from collections.abc import Iterable, Mapping
from typing import IO, Any, Optional, Union

from ._optional import require
from ._warnings import _warn_at_user_frame
from .nn.callbacks import Logger

__all__ = ["CSVLogger", "Logger", "MLflowLogger"]

# MLflow's limits (mlflow.utils.validation): a param value holds at most
# 6000 characters, a param key or metric name at most 250, and one log_batch
# call at most 100 params / 1000 metrics.
_MLFLOW_PARAM_VALUE_LIMIT = 6000
_MLFLOW_KEY_LIMIT = 250
_MLFLOW_PARAMS_PER_BATCH = 100
_MLFLOW_METRICS_PER_BATCH = 1000
_MLFLOW_STATUS = {"completed": "FINISHED", "failed": "FAILED", "cancelled": "KILLED"}
# The characters MLflow accepts in a param key or metric name on every
# platform: letters, digits, "_", "-", ".", space and "/" (":" too, except on Windows).
_MLFLOW_KEY = re.compile(r"[\w\-. /]+")
_MLFLOW_REFUSED_CHARACTER = re.compile(r"[^\w\-. /]")


def _mlflow_key(key: str) -> str:
    """``key`` as :class:`MLflowLogger` logs it (FIX-198).

    A key MLflow accepts on every platform is kept: at most 250 characters,
    only letters, digits, ``_``, ``-``, ``.``, space and ``/``, and a relative
    path with no empty, ``.`` or ``..`` part. Any other key is renamed: each
    other character becomes ``_``; each ``/``-separated part that is empty
    becomes ``_``, and a part's leading ``.`` becomes ``_``; the key is cut to
    250 characters, and a ``/`` the cut leaves at the end becomes ``_``.
    """
    if (
        len(key) <= _MLFLOW_KEY_LIMIT
        and _MLFLOW_KEY.fullmatch(key) is not None
        and posixpath.normpath(key) == key
        and key != "."
        and not key.startswith(("/", ".."))
    ):
        return key
    parts = _MLFLOW_REFUSED_CHARACTER.sub("_", key).split("/")
    renamed = "/".join(f"_{part[1:]}" if part.startswith(".") else part or "_" for part in parts)
    renamed = renamed[:_MLFLOW_KEY_LIMIT]
    return f"{renamed[:-1]}_" if renamed.endswith("/") else renamed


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
    ``FINISHED``, ``FAILED`` or ``KILLED`` (a ``KeyboardInterrupt``); a
    failure while ``on_train_begin`` logs the params ends it ``FAILED`` there.

    A param key or metric name MLflow refuses (a Trainer optimizer named
    ``main(1)``, a metric named ``top@1``) is logged under a new name: each
    character other than a letter, digit, ``_``, ``-``, ``.``, space or ``/``
    becomes ``_``, so ``trainer.optims.main(1).max_lr`` is logged as
    ``trainer.optims.main_1_.max_lr``; an empty ``/``-separated part, or a
    part's leading ``.``, becomes ``_``; a name longer than 250 characters is
    cut to 250. A ``UserWarning`` names each renamed key once. A key MLflow
    accepts keeps its name, and a renamed key whose new name another key
    holds is not logged (the warning says so).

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
        self._reported: set[tuple[str, str]] = set()  # (kind, rename) already named in a warning (FIX-198)

    def _names(self, keys: Iterable[str], kind: str) -> dict[str, str]:
        """``{key: the name MLflow stores it under}`` for ``keys`` (FIX-198).
        A key MLflow accepts keeps its name; a renamed key whose new name is
        already taken is left out. A ``UserWarning`` names each rename the
        first time this logger makes it."""
        names = {key: _mlflow_key(key) for key in keys}
        taken = {name for key, name in names.items() if name == key}
        kept: dict[str, str] = {}
        renames: list[str] = []
        for key, name in names.items():
            if name == key:
                kept[key] = name
            elif name in taken:
                renames.append(f"{key!r} -> {name!r} (not logged: another key has that name)")
            else:
                taken.add(name)
                kept[key] = name
                renames.append(f"{key!r} -> {name!r}")
        new = [rename for rename in renames if (kind, rename) not in self._reported]
        if new:
            self._reported.update((kind, rename) for rename in new)
            _warn_at_user_frame(f"MLflowLogger renamed the {kind}s MLflow refuses: {'; '.join(new)}", UserWarning)
        return kept

    def log_hparams(self, run_id: str, hparams: Mapping[str, Any], tags: Mapping[str, str]) -> None:
        """Start the MLflow run with ``tags`` and log ``hparams`` as its params."""
        from mlflow.entities import Param

        client = self._mlflow.MlflowClient(tracking_uri=self.tracking_uri)
        found = client.get_experiment_by_name(self.experiment)
        experiment_id = found.experiment_id if found is not None else client.create_experiment(self.experiment)
        run = client.create_run(experiment_id, run_name=self.run_name, tags=dict(tags))
        self._client = client
        self.mlflow_run_id = run.info.run_id
        try:
            names = self._names(hparams, "param key")
            params = [Param(name, str(hparams[key])[:_MLFLOW_PARAM_VALUE_LIMIT]) for key, name in names.items()]
            for start in range(0, len(params), _MLFLOW_PARAMS_PER_BATCH):
                client.log_batch(self.mlflow_run_id, params=params[start : start + _MLFLOW_PARAMS_PER_BATCH])
        except BaseException as error:
            # A logger whose on_train_begin raised never gets on_train_end, so
            # the run it created is ended here instead of staying RUNNING (FIX-198).
            status = _MLFLOW_STATUS["cancelled" if isinstance(error, KeyboardInterrupt) else "failed"]
            with contextlib.suppress(Exception):  # the logging error is the one to report
                client.set_terminated(self.mlflow_run_id, status=status)
            raise

    def log_metrics(self, step: int, values: Mapping[str, float]) -> None:
        """Log every scalar at ``step``."""
        from mlflow.entities import Metric

        if self.mlflow_run_id is None:
            raise RuntimeError("MLflowLogger.log_metrics called before on_train_begin started the MLflow run")
        timestamp = int(time.time() * 1000)
        names = self._names(values, "metric name")
        metrics = [Metric(name, float(values[key]), timestamp, step) for key, name in names.items()]
        for start in range(0, len(metrics), _MLFLOW_METRICS_PER_BATCH):
            self._client.log_batch(self.mlflow_run_id, metrics=metrics[start : start + _MLFLOW_METRICS_PER_BATCH])

    def finalize(self, status: str) -> None:
        """End the MLflow run with the status matching ``status``."""
        if self.mlflow_run_id is not None:
            self._client.set_terminated(self.mlflow_run_id, status=_MLFLOW_STATUS[status])
