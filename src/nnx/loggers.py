"""Experiment loggers (FEAT-161): :class:`Logger`, the base every logger
subclasses, and :class:`CSVLogger`. ``TensorBoardCallback`` and
``WandbCallback`` (``nnx.nn.callbacks``) are loggers too."""

from __future__ import annotations

import csv
import os
from collections.abc import Mapping
from typing import IO, Any, Optional, Union

from .nn.callbacks import Logger

__all__ = ["CSVLogger", "Logger"]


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
