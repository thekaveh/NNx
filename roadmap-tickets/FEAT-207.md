---
id: FEAT-207
title: "[FEAT-207] Add a Hugging Face datasets adapter that records the dataset identity"
labels: ["enhancement", "area: data", "priority: P3", "roadmap: 2026-12-03"]
sources: ["LS opportunity 8", "LT top-10 item 8", "_optional.py L25-L41", "provenance.py L136-L199"]
depends_on: []
related_issues: [885, 1136]
status: READY
---

**Category:** Data · **Priority:** P3 · **Size:** M · **Evidence:** read at `747ac31` (develop); re-checked at `a237f15`; measured in the roadmap study at `5235014`

## Summary

FEAT-207: NNx has no Hugging Face `datasets` integration, so a run trained on a Hub dataset records at most a name the user typed. Add `nnx.interop.from_hf_dataset(...)`: it builds an `NNTabularDataset` from one in-memory split and returns an identity holding the repository, the commit sha, the config, the split and a SHA-256 digest of the columns read, ready for `ExperimentManifest(data=...)`. It sits behind a new `datasets` extra; `import nnx` stays free of `datasets`.

## Context

**What happens today.** `datasets` is installed only as part of the `lm` extra, for one example (`pyproject.toml` L174-L180):

```toml
# Decoder-only LM path: HF Rust BPE tokenizer + the example dataset
# loader. Kept opt-in so users on the FeedFwd / GNN path don't pull
# a multi-MB Rust binary they'll never call.
lm = [
    "tokenizers>=0.20",
    "datasets>=2.20",
]
```

`src/nnx` never imports it (the only import is `examples/11_tinystories_lm.py` L117), and `DOMAIN_EXTRAS` (`src/nnx/_optional.py` L25-L41) has no entry for it. Provenance reads data only through `hash_file` / `hash_bytes` (`docs/concepts.md` L542-L543), so a Hub split can be recorded only as a declared name, which is never verified:

```python
ExperimentManifest(data={"train": "org/name"})  # declared: recorded, not verified
```

**Why it matters.** A Hub dataset name does not identify data: a branch moves, and the same repository has several configs and splits. The specialized-libraries survey rates "HF `datasets` adapter + dataset identity in provenance" as opportunity 8 (value medium, effort S), and the training-frameworks survey lists "no HF `datasets` integration" among NNx's data-pipeline gaps (top-10 item 8 covers HF streaming with sequence packing, of which this ticket is the identity half).

The survey's sketch records the dataset's `fingerprint`. Measured for this ticket with `datasets` 5.2.0: the same 40 rows built twice with `Dataset.from_dict` share the fingerprint `b791ffde9fffcd22`, but after `save_to_disk` / `load_from_disk` the same rows carry `ff93654598d988bd`. A fingerprint names the object's processing history, not its content, so this ticket digests the columns instead, and the digest is equal across that round trip.

**History.**
- FIX-151 (#1136, open, P2) lands before this ticket. It rewrites the `_optional.py` module docstring, adds six entries after `"onnxscript"` in `DOMAIN_EXTRAS`, and replaces the fixed package set in `tests/test_optional_extras.py` with a scan of `src/nnx` that also reads `require("<module>", ...)` calls. Steps 2 and 6 are written against the code as FIX-151 leaves it: the scan finds this ticket's `require("datasets", ...)`, so the registry test needs no edit.
- FEAT-162 (#1210) and FEAT-189 (#1237) land before this ticket and also add a registry entry, a docstring extra, an extra and a README line. They anchor on other lines (`"wandb"`, the last entry `"IPython"`, ``` ``wandb`` and ``notebook`` ```, ``` ``optuna``, ```), so step 2's anchors `"optuna"` and ``` ``hub``, ``` are still there.
- #885 (FIX-128, open, P2) appends two tests at the end of `tests/test_optional_extras.py`; this ticket inserts one line in the `test_install_hint_leads_with_the_extra` parameters.
- No open issue covers Hugging Face datasets.

**Background for the worker.**
- **A Hub dataset split** is addressed by a repository id (`org/name`), a revision (a branch, tag or 40-character commit sha), a config name and a split (`train`, `test`, or a slice such as `train[:10%]`). Only the commit sha is immutable. `datasets.load_dataset(repo_id, config, split=split, revision=sha)` returns an in-memory `datasets.Dataset` (Arrow-backed) for one split; without `split=` it returns a `DatasetDict`, and with `streaming=True` an `IterableDataset`. A loaded `Dataset` knows its `split` and `info.config_name`, but not reliably the repository or the commit it came from, so the caller passes both and the adapter refuses a revision that is not a commit sha.
- **`IdentityRef`** (`src/nnx/provenance.py` L136-L196): `"declared"` (a name, never reported as verified), `"digest"` (a content digest NNx computed; equal digests are verified equality) or `"unknown"`. `ExperimentManifest(data={name: ref})` records them under `data`, and the fingerprint changes when one changes. A digest value is `sha256:<hex>`, as `hash_bytes` (L199) writes it.
- **The content digest** (format `nnx.hf-columns/1`): SHA-256 over a canonical JSON header (`{"format", "rows", "columns": [[name, little-endian dtype], ...]}` with sorted keys and no spaces) followed by each selected column's values as contiguous little-endian bytes, in the declared column order. It depends only on the rows NNx reads, so a reloaded or re-downloaded copy of the same data gives the same digest. Measured: 1,000,000 rows × 10 float64 columns (80 MB) digest in 130 ms, about as long as `to_pandas()` (120 ms) on the same data. Only numeric and boolean columns are digested and passed on, because `NNTabularDataset` builds float tensors from them; a string column is refused with a message to encode or drop it.
- **The declared source** records `hf-datasets:<repo_id>@<sha>/<config or default>/<split>` as a `declared` reference next to the digest. NNx does not contact the Hub, so it cannot verify that the rows came from that commit; the digest is what a later run compares.
- **`NNTabularDataset`** (`src/nnx/nn/dataset/nn_tabular_dataset.py` L87-L196): a frozen dataclass over a pandas frame with `feature_cols`, `target_col`, `batch_sizes`, `val_proportion` / `test_proportion` (default 0.15 each, L82-L83), `seed`, `standardize`, `name_override`, `target_dtype`, and the split-replay fields `split`, `id_col`, `source_identity`. The adapter passes the first group through unchanged.
- **Optional dependencies** go through `nnx._optional.require(module, feature)`, which raises `ImportError` naming `pip install "thekaveh-nnx[<extra>]"` when the package is missing and lets an error from inside an installed package propagate (L50-L69). Every registered package must name an extra that installs it (`tests/test_optional_extras.py`, `test_every_registered_package_names_an_extra_that_installs_it`), and the README must list every extra (`tests/test_docs_projection.py` L131-L145).

**Proposal.**

1. New `src/nnx/interop/hf_datasets.py`:

   ```python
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
   ```

   The defaults 0.15 / 0.15 equal `NNTabularDataset`'s (L82-L83). `dtype.newbyteorder` and `zip(..., strict=True)` work on the supported NumPy and Python 3.11.

2. `src/nnx/_optional.py`, as FIX-151 (#1136) leaves it:
   - In `DOMAIN_EXTRAS`, on a new line directly after `"optuna": ("optuna", "optuna"),` (L42 after FIX-151) add `"datasets": ("datasets", "'datasets>=2.20'"),`. The requirement is quoted because it carries a version bound, as the file's other bounded entries are.
   - In the module docstring's extras list (L7 after FIX-151), replace ``` ``hub``, ``` with ``` ``hub``, ``datasets``, ```. Change only those words; do not re-wrap the paragraph (ruff ignores E501 here). The docstring's `import nnx` sentence stays true: `datasets` is imported only inside `from_hf_dataset`.

3. `pyproject.toml`: after the `lm` extra (ends L180) add

   ```toml
   # Hugging Face datasets adapter: ``nnx.interop.from_hf_dataset``.
   datasets = ["datasets>=2.20"]
   ```

   Keep `datasets` in `lm` too (the TinyStories example uses it there). Then run `uv lock` with the pinned uv (`python -m pip install -r requirements-tools.txt` installs uv 0.13.9). The lock gains the extra in three places (`[package.optional-dependencies]`, `requires-dist` and `provides-extras`) and no package version changes: checked with uv 0.11.32, which resolves the same 224 packages but also rewrites the lock's `revision` header, so use the pinned version. CI's `lint-and-test` lane already runs `uv sync --frozen --all-extras` and `uv lock --check` (`.github/workflows/ci.yml` L58-L70), so the new tests run there without a workflow change.

4. `src/nnx/interop/__init__.py`:
   - after `from .gguf import write_gguf` (L22) add `from .hf_datasets import HFDataset, HFDatasetIdentity, from_hf_dataset`;
   - L25: `__all__ = ["write_gguf", "export_ollama_modelfile", "from_hf_dataset", "HFDataset", "HFDatasetIdentity"]`;
   - docstring: after the `nnx.interop.ollama` bullet (L7-L8) add

     ```text
     * ``nnx.interop.hf_datasets`` — ``from_hf_dataset``: an ``NNTabularDataset``
       from one split of a Hugging Face dataset, with its recorded identity.
       Optional dep: ``pip install 'thekaveh-nnx[datasets]'``.
     ```

     and change "Both submodules import lazily so that ``import nnx.interop`` works even\nwhen the optional ``gguf`` package isn't installed." (L10-L11) to "The submodules import lazily so that ``import nnx.interop`` works even\nwhen the optional ``gguf`` or ``datasets`` package isn't installed.".

5. `src/nnx/provenance.py`, `IdentityRef` docstring, old text (L143-L144):

   ```text
       - ``digest`` — a content digest NNx computed (:func:`hash_file`,
         :func:`hash_bytes`): equal digests are verified equality;
   ```

   New text:

   ```text
       - ``digest`` — a content digest NNx computed (:func:`hash_file`,
         :func:`hash_bytes`, :func:`nnx.interop.from_hf_dataset`): equal digests
         are verified equality;
   ```

6. `tests/test_optional_extras.py`:
   - `test_the_registry_covers_every_optional_package_nnx_imports_on_use` needs no edit: FIX-151's scan of `src/nnx` finds the new `require("datasets", ...)` call, so it fails until step 2's entry exists;
   - in the `test_install_hint_leads_with_the_extra` parameters, after the `plotly` case (L102 after FIX-151) add `("datasets", "pip install \"thekaveh-nnx[datasets]\" (or pip install 'datasets>=2.20')"),`.

7. New `tests/test_hf_datasets.py` (the tests that need `datasets` skip without it; the missing-package test always runs):

   ```python
   """FEAT-207: the Hugging Face datasets adapter records the dataset identity."""

   from __future__ import annotations

   import sys

   import pytest

   from nnx.interop import HFDataset, from_hf_dataset
   from nnx.provenance import ExperimentManifest, IdentityRef

   SHA = "0123456789abcdef0123456789abcdef01234567"


   @pytest.fixture
   def hf():
       return pytest.importorskip("datasets")


   def _split(hf, n=40, name="train"):
       rows = {
           "x1": [float(i) for i in range(n)],
           "x2": [float(i % 3) for i in range(n)],
           "y": [i % 2 for i in range(n)],
           "text": [f"t{i}" for i in range(n)],
       }
       return hf.Dataset.from_dict(rows, split=name)


   def _load(ds, **kwargs):
       options = {
           "feature_cols": ["x1", "x2"],
           "target_col": "y",
           "repo_id": "org/toy",
           "revision": SHA,
           "split": "train",
           "seed": 0,
       }
       options.update(kwargs)
       return from_hf_dataset(ds, **options)


   def test_a_missing_datasets_package_names_the_extra(monkeypatch):
       monkeypatch.setitem(sys.modules, "datasets", None)
       with pytest.raises(ImportError, match=r'^from_hf_dataset needs datasets: pip install "thekaveh-nnx\[datasets\]"'):
           _load(object())


   def test_the_adapter_builds_loaders_and_records_the_identity(hf):
       result = _load(_split(hf))
       assert isinstance(result, HFDataset)
       assert result.dataset.input_dim == 2 and result.dataset.output_dim == 2
       assert sum(len(batch[0]) for batch in result.dataset.train_loader) > 0
       assert list(result.frame.columns) == ["x1", "x2", "y"]
       identity = result.identity
       assert (identity.repo_id, identity.revision, identity.config, identity.split) == ("org/toy", SHA, None, "train")
       assert identity.columns == ("x1", "x2", "y") and identity.num_rows == 40
       assert identity.content.verified and identity.content.value.startswith("sha256:")
       assert identity.source() == IdentityRef.declared(f"hf-datasets:org/toy@{SHA}/default/train")
       manifest = ExperimentManifest(data=identity.refs("train"))
       assert manifest.state()["data"] == {
           "train": {"identity": "digest", "value": identity.content.value},
           "train.source": {"identity": "declared", "value": f"hf-datasets:org/toy@{SHA}/default/train"},
       }


   def test_the_digest_follows_the_rows_not_the_dataset_object(hf, tmp_path):
       identity = _load(_split(hf)).identity
       # A save / load round trip gives a new object with the same rows: same digest.
       _split(hf).save_to_disk(str(tmp_path / "saved"))
       assert _load(hf.load_from_disk(str(tmp_path / "saved"))).identity.content == identity.content
       # One changed value changes it, and so does another column order.
       changed = _split(hf).map(lambda row, i: {"x1": row["x1"] + (1.0 if i == 5 else 0.0)}, with_indices=True)
       assert _load(changed).identity.content != identity.content
       assert _load(_split(hf), feature_cols=["x2", "x1"]).identity.content != identity.content


   @pytest.mark.parametrize(
       ("kwargs", "error", "match"),
       [
           ({"revision": "main"}, ValueError, "40-character commit sha"),
           ({"split": "test"}, ValueError, "contradicts the dataset's own split 'train'"),
           ({"repo_id": ""}, ValueError, "repo_id must be a non-empty string"),
           ({"feature_cols": ["x1", "nope"]}, KeyError, "nope"),
           ({"feature_cols": ["x1", "text"]}, ValueError, "column 'text' has dtype object"),
           ({"feature_cols": "x1"}, ValueError, "feature_cols must be a non-empty sequence"),
           ({"target_col": "x1"}, ValueError, "distinct columns"),
       ],
   )
   def test_refusals(hf, kwargs, error, match):
       with pytest.raises(error, match=match):
           _load(_split(hf), **kwargs)


   def test_streaming_and_dict_inputs_are_refused(hf):
       with pytest.raises(TypeError, match="streaming IterableDataset"):
           _load(_split(hf).to_iterable_dataset())
       with pytest.raises(TypeError, match=r"DatasetDict with splits \['train'\]"):
           _load(hf.DatasetDict({"train": _split(hf)}))
   ```

   No test touches the network: every dataset is built in memory or on `tmp_path`.

8. `docs/concepts.md` §4.4:
   - **Identity references**, old text (L542-L543):

     ```text
       never reported as verified. A `digest` comes from the explicit `hash_file` /
       `hash_bytes` calls, the only ones that read data. A `SplitManifest` passed
     ```

     New text:

     ```text
       never reported as verified. A `digest` comes from the explicit `hash_file` /
       `hash_bytes` calls and `nnx.interop.from_hf_dataset`, the only ones that
       read data. A `SplitManifest` passed
     ```

   - Directly after that bullet (ends L544) add:

     ```text
     - **Hugging Face datasets.** `nnx.interop.from_hf_dataset(ds,
       feature_cols=[...], target_col="label", repo_id="org/name",
       revision="<commit sha>", split="train")` builds an `NNTabularDataset`
       from an in-memory `datasets.Dataset` and returns it with an `identity`.
       `identity.refs("train")` gives a `digest` of the columns read (their
       names, dtypes and values) and a declared
       `hf-datasets:<repo>@<sha>/<config>/<split>` source, for
       `ExperimentManifest(data=...)`. The same rows reloaded keep the digest
       and one changed value changes it; the Hub source is recorded, not
       verified. A branch or tag as `revision`, a `DatasetDict`, a streaming
       dataset and a non-numeric column are refused. `datasets`' own
       fingerprint is not used: it names the object's processing history, and
       the same rows reloaded from disk get a new one. Needs the `datasets`
       extra.
     ```

9. `docs/capabilities.md` §7: after the **Datasets** bullet (L214-L216) add

   ```text
   - **Hugging Face datasets.** `nnx.interop.from_hf_dataset` builds an
     `NNTabularDataset` from one split of a Hub dataset and records its
     repository, commit, config, split and a content digest for provenance
     (`datasets` extra).
   ```

10. `README.md` §2: after the `[lm]` line (L106) add the line below, then regenerate `PYPI_README.md` with `uv run python -m scripts.docs.build_pypi_readme`:

    ```text
    pip install "thekaveh-nnx[datasets]"            # nnx.interop.from_hf_dataset: HF datasets with a recorded identity
    ```

11. `scripts/docs/api_reference_catalog.txt`: after `@api nnx.export_conformance.ConformanceError` (the end of §16.2, before `## 17.`) add

    ```text
    ### 16.3. Hugging Face datasets with a recorded identity (`from_hf_dataset`)

    Builds an `NNTabularDataset` from one split of a Hub dataset and records its repository, commit, config, split and a SHA-256 digest of the columns read, for `ExperimentManifest(data=...)`. Opt-in via `pip install "thekaveh-nnx[datasets]"`.

    @api nnx.interop.hf_datasets.from_hf_dataset

    @api nnx.interop.hf_datasets.HFDataset

    @api nnx.interop.hf_datasets.HFDatasetIdentity
    ```

    and regenerate `docs/api.md` with `uv run python -m scripts.docs.build_api_reference`. Every member has a docstring, so none renders as "No public description".

12. `CHANGELOG.md`, `[Unreleased]` → `### Added`:

    ```text
    - **Hugging Face datasets adapter (`nnx.interop.from_hf_dataset`).** Builds an `NNTabularDataset` from one split of an in-memory `datasets.Dataset` and returns its identity: repository, commit sha, config, split and a SHA-256 digest of the columns read, ready for `ExperimentManifest(data=...)`. Install with the new `datasets` extra.
    ```

No config field, run-id input or torch API is involved: the adapter builds an ordinary `NNTabularDataset`, and the identity enters a run only through a manifest the user passes.

**Worker setup.** Branch from `develop` after FIX-151 (#1136) has merged. `uv sync --frozen --all-extras` installs `datasets` (through `lm` today, through the new extra after the lock update). No test downloads anything.

## Acceptance criteria

- [ ] `tests/test_hf_datasets.py` passes: the missing-package message names the extra, the adapter builds loaders and records repository, commit, config, split, columns, row count and a verified digest that `ExperimentManifest` stores as given, the digest survives a disk round trip and changes with one value or the column order, and every refusal. Check: `uv run pytest tests/test_hf_datasets.py -q`
- [ ] Written first: the new file fails on `develop` before the change (`nnx.interop` has no `from_hf_dataset`). Check: `uv run pytest tests/test_hf_datasets.py -q`
- [ ] The registry names the `datasets` extra and the extra installs the package. Check: `uv run pytest tests/test_optional_extras.py -q`
- [ ] The lock matches `pyproject.toml`. Check: `uv lock --check`
- [ ] `import nnx` and `import nnx.interop` do not import `datasets`. Check: `uv run python -c "import sys, nnx, nnx.interop; assert 'datasets' not in sys.modules"`
- [ ] The README lists the new extra. Check: `uv run pytest tests/test_docs_projection.py -q -k install_guidance`
- [ ] The interop and provenance suites pass unchanged. Check: `uv run pytest tests/test_imports.py tests/test_provenance.py tests/test_interop_gguf_writer.py -q`
- [ ] `docs/api.md` and `PYPI_README.md` are current and the docs build passes. Check: `uv run python -m scripts.docs.build_api_reference && git diff --exit-code docs/api.md && uv run python -m scripts.docs.build_pypi_readme --check && uv run python -m scripts.docs.build_docs --check`
- [ ] The CHANGELOG bullet is under `[Unreleased]` → `### Added`. Check: `grep -n "Hugging Face datasets adapter" CHANGELOG.md`
- [ ] `uv run ruff check src/ tests/ examples/ scripts/` and `uv run ruff format --check src/ tests/ examples/ scripts/` pass. Check: `uv run ruff check src/ tests/ examples/ scripts/ && uv run ruff format --check src/ tests/ examples/ scripts/`
- [ ] `uv run pyright --warnings` passes. Check: `uv run pyright --warnings`

## Evidence

| Location | What it shows |
|---|---|
| [pyproject.toml L174-L180](https://github.com/thekaveh/NNx/blob/747ac31/pyproject.toml#L174-L180) | `datasets` ships only inside the `lm` extra |
| [_optional.py L1-L41](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/_optional.py#L1-L41) | the registry docstring and `DOMAIN_EXTRAS`, with no `datasets` entry (FIX-151 rewrites the docstring and adds six entries) |
| [_optional.py L50-L69](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/_optional.py#L50-L69) | `require`: names the extra for a missing package |
| [provenance.py L136-L199](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/provenance.py#L136-L199) | `IdentityRef` kinds; `hash_bytes` writes `sha256:<hex>` |
| [provenance.py L296-L340](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/provenance.py#L296-L340) | `ExperimentManifest(data=...)` takes named identities |
| [nn_tabular_dataset.py L82-L196](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/dataset/nn_tabular_dataset.py#L82-L196) | `NNTabularDataset` fields and default proportions |
| [interop/__init__.py L1-L25](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/interop/__init__.py#L1-L25) | the interop surface: GGUF and Ollama only |
| [concepts.md L540-L544](https://github.com/thekaveh/NNx/blob/747ac31/docs/concepts.md#L540-L544) | digests come only from `hash_file` / `hash_bytes` |
| [test_optional_extras.py L24-L64](https://github.com/thekaveh/NNx/blob/a237f15/tests/test_optional_extras.py#L24-L64) | the fixed package set (FIX-151 replaces it with a scan), the extra check, the install hints |
| [test_docs_projection.py L131-L145](https://github.com/thekaveh/NNx/blob/747ac31/tests/test_docs_projection.py#L131-L145) | the README must list every extra |
| [ci.yml L58-L70](https://github.com/thekaveh/NNx/blob/747ac31/.github/workflows/ci.yml#L58-L70) | `uv sync --frozen --all-extras` and `uv lock --check` |
| [11_tinystories_lm.py L117](https://github.com/thekaveh/NNx/blob/747ac31/examples/11_tinystories_lm.py#L117) | the only `datasets` import in the repository |
| [libraries_specialized_infra.md L534-L540](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/libraries_specialized_infra.md) | opportunity 8: HF `datasets` adapter + dataset identity (value medium, effort S) |
| [libraries_training_frameworks.md L228, L453](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/libraries_training_frameworks.md) | "No HF `datasets` integration"; top-10 item 8 (streaming + packing) |
| Measured, `datasets` 5.2.0 | fingerprint `b791ffde9fffcd22` for two builds of the same rows, `ff93654598d988bd` after a disk round trip; the column digest equal across it; 80 MB digested in 130 ms |
| #1136, #885 | open edits to `_optional.py` and `tests/test_optional_extras.py` |

## Scope

**In:** `nnx.interop.from_hf_dataset`, `HFDataset`, `HFDatasetIdentity`, the `datasets` extra and registry entry, the lock update, docs (§4.4, capabilities, README, API catalog), tests, CHANGELOG.

**Out:**
- streaming (`IterableDataset`) input, text datasets with tokenization, and sequence packing for `CausalLMTask` (the rest of top-10 item 8): not planned;
- replaying a `SplitManifest` through the adapter (`NNTabularDataset(split=..., id_col=..., source_identity=...)`): an id column would have to be digested and passed through too; not planned;
- an `IdentityRef.from_hf_dataset` classmethod in `nnx.provenance` (the survey's sketch): `provenance` imports no optional package, so the identity lives beside the adapter;
- non-numeric columns (strings, lists, images): refused; encoding them is the caller's step;
- verifying the Hub source against the Hub (network access): the source stays declared.

## Dependencies

**Blocked by:** FIX-151 (#1136) (the `_optional.py` docstring and the scanning registry test that steps 2 and 6 build on).
**Blocks:** none.
**Related:** #885 (FIX-128: appends tests to the same test file, no shared lines), FEAT-162 (#1210) and FEAT-189 (#1237) (same registry, docstring list and README block, on different lines; see History).
