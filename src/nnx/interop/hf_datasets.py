"""A Hugging Face ``datasets`` adapter that records the dataset's identity.

:func:`from_hf_dataset` turns an in-memory ``datasets.Dataset`` into an
:class:`~nnx.NNTabularDataset` (with its train / validation / test loaders)
and an :class:`HFDatasetIdentity`: the Hub repository, the commit it was
loaded at, the config and split, and a SHA-256 digest NNx computes over the
selected columns. ``identity.refs("train")`` drops into
``ExperimentManifest(data=...)`` (``nnx.provenance``).

Needs the ``datasets`` extra (``pip install "thekaveh-nnx[datasets]"``);
importing this module does not import ``datasets``.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch

from .._optional import require
from ..nn.dataset.nn_tabular_dataset import NNTabularDataset
from ..provenance import IdentityRef

__all__ = ["HFDataset", "HFDatasetIdentity", "from_hf_dataset"]

_COMMIT = re.compile(r"[0-9a-f]{40}")
_DIGEST_FORMAT = "nnx.hf-columns/1"


@dataclass(frozen=True)
class HFDatasetIdentity:
    """Where a Hugging Face split came from, and a digest of the columns NNx read from it."""

    repo_id: str
    revision: str
    config: Optional[str]
    split: str
    columns: tuple[str, ...]
    num_rows: int
    content: IdentityRef

    def source(self) -> IdentityRef:
        """The declared Hub source: ``hf-datasets:<repo_id>@<revision>/<config>/<split>``."""
        return IdentityRef.declared(
            f"hf-datasets:{self.repo_id}@{self.revision}/{self.config or 'default'}/{self.split}"
        )

    def refs(self, name: str = "train") -> dict[str, IdentityRef]:
        """``{name: content digest, name + ".source": declared source}`` for ``ExperimentManifest(data=...)``."""
        if not isinstance(name, str) or not name:
            raise ValueError(f"name must be a non-empty string, got {name!r}")
        return {name: self.content, f"{name}.source": self.source()}

    def state(self) -> dict[str, Any]:
        """The identity as JSON-like data, with ``content`` as its ``IdentityRef.state()``."""
        return {
            "repo_id": self.repo_id,
            "revision": self.revision,
            "config": self.config,
            "split": self.split,
            "columns": list(self.columns),
            "num_rows": self.num_rows,
            "content": self.content.state(),
        }


@dataclass(frozen=True, eq=False)
class HFDataset:
    """The NNx dataset built from a Hugging Face split, the frame it was built from, and the split's identity."""

    dataset: NNTabularDataset
    frame: pd.DataFrame
    identity: HFDatasetIdentity


def _content_digest(frame: pd.DataFrame, columns: Sequence[str]) -> IdentityRef:
    """SHA-256 over a JSON header (format, column names, dtypes, row count)
    followed by each column's values as contiguous little-endian bytes."""
    arrays = [frame[name].to_numpy() for name in columns]
    for name, values in zip(columns, arrays, strict=True):
        if values.dtype.kind not in "biuf":
            raise ValueError(
                f"column {name!r} has dtype {values.dtype}: from_hf_dataset reads numeric or boolean columns "
                "(encode or drop the others first)"
            )
    header = {
        "format": _DIGEST_FORMAT,
        "rows": int(len(frame)),
        "columns": [[name, values.dtype.newbyteorder("<").str] for name, values in zip(columns, arrays, strict=True)],
    }
    digest = hashlib.sha256(json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    for values in arrays:
        digest.update(np.ascontiguousarray(values, dtype=values.dtype.newbyteorder("<")).tobytes())
    return IdentityRef("digest", f"sha256:{digest.hexdigest()}")


def from_hf_dataset(
    dataset: Any,
    *,
    feature_cols: Sequence[str],
    target_col: str,
    repo_id: str,
    revision: str,
    split: str,
    config: Optional[str] = None,
    batch_sizes: tuple[Optional[int], Optional[int], Optional[int]] = (None, None, None),
    val_proportion: float = 0.15,
    test_proportion: float = 0.15,
    seed: Optional[int] = None,
    standardize: bool = False,
    name_override: Optional[str] = None,
    target_dtype: Optional[torch.dtype] = None,
) -> HFDataset:
    """Build an ``NNTabularDataset`` from one split of a Hub dataset and record which split and commit it was.

    ``dataset`` is an in-memory ``datasets.Dataset`` loaded at ``revision``
    (``load_dataset(repo_id, config, split=split, revision=revision)``). The
    ``feature_cols`` and ``target_col`` columns are read into a pandas frame in
    that order and passed to ``NNTabularDataset`` with the remaining arguments,
    which mean what they mean there. The identity's ``content`` is a SHA-256
    over those columns' names, dtypes and values: the same rows give the same
    digest however they were loaded, and one changed value changes it.

    Raises:
        ImportError: ``datasets`` is not installed; the message names the
            ``datasets`` extra.
        TypeError: ``dataset`` is a ``DatasetDict``, an ``IterableDataset`` or
            not a ``datasets.Dataset``.
        ValueError: an empty ``repo_id``, ``split`` or ``config``; a
            ``revision`` that is not a 40-character commit sha; a ``split`` or
            ``config`` that contradicts the dataset's own; a repeated column;
            a selected column that is not numeric or boolean.
        KeyError: a selected column the dataset does not have.
    """
    datasets = require("datasets", "from_hf_dataset")
    if isinstance(dataset, datasets.DatasetDict):
        raise TypeError(
            f"from_hf_dataset needs one split, got a DatasetDict with splits {sorted(dataset)}: pass dataset[{split!r}]"
        )
    if isinstance(dataset, datasets.IterableDataset):
        raise TypeError(
            "from_hf_dataset reads an in-memory datasets.Dataset; a streaming IterableDataset has no fixed "
            "content to digest (load it without streaming=True)"
        )
    if not isinstance(dataset, datasets.Dataset):
        raise TypeError(f"from_hf_dataset needs a datasets.Dataset, got {type(dataset).__name__}")
    for name, value in (("repo_id", repo_id), ("split", split)):
        if not isinstance(value, str) or not value:
            raise ValueError(f"{name} must be a non-empty string, got {value!r}")
    if not isinstance(revision, str) or not _COMMIT.fullmatch(revision):
        raise ValueError(
            f"revision must be the 40-character commit sha the split was loaded at "
            f"(load_dataset(..., revision=sha)), got {revision!r}: a branch or tag can move"
        )
    if config is not None and (not isinstance(config, str) or not config):
        raise ValueError(f"config must be a non-empty string or None, got {config!r}")
    own_split = None if dataset.split is None else str(dataset.split)
    if own_split is not None and own_split != split:
        raise ValueError(f"split={split!r} contradicts the dataset's own split {own_split!r}")
    own_config = dataset.info.config_name
    if config is not None and own_config is not None and own_config != config:
        raise ValueError(f"config={config!r} contradicts the dataset's own config {own_config!r}")
    if isinstance(feature_cols, str) or not isinstance(feature_cols, Sequence) or not feature_cols:
        raise ValueError(f"feature_cols must be a non-empty sequence of column names, got {feature_cols!r}")
    columns = (*feature_cols, target_col)
    if len(set(columns)) != len(columns):
        raise ValueError(f"feature_cols and target_col must name distinct columns, got {list(columns)}")
    missing = [name for name in columns if name not in dataset.column_names]
    if missing:
        raise KeyError(f"from_hf_dataset columns not in the dataset: {missing}")
    loaded = dataset.select_columns(list(columns)).to_pandas()
    assert isinstance(loaded, pd.DataFrame)  # an unbatched to_pandas() returns one frame
    frame = loaded.reindex(columns=list(columns))  # the declared order
    identity = HFDatasetIdentity(
        repo_id=repo_id,
        revision=revision,
        config=config if config is not None else own_config,
        split=split,
        columns=tuple(columns),
        num_rows=int(len(frame)),
        content=_content_digest(frame, columns),
    )
    built = NNTabularDataset(
        df=frame,
        feature_cols=list(feature_cols),
        target_col=target_col,
        batch_sizes=batch_sizes,
        val_proportion=val_proportion,
        test_proportion=test_proportion,
        seed=seed,
        standardize=standardize,
        name_override=name_override,
        target_dtype=target_dtype,
    )
    return HFDataset(dataset=built, frame=frame, identity=identity)
