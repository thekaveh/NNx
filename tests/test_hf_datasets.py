"""FEAT-207: the Hugging Face datasets adapter records the dataset identity."""

from __future__ import annotations

import sys

import pytest
import torch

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


def test_a_boolean_feature_column_next_to_a_numeric_one_builds(hf):
    """FIX-194: a bool column beside a numeric one used to fail inside torch.tensor."""
    n = 40
    rows = {"x1": [float(i) for i in range(n)], "flag": [i % 3 == 0 for i in range(n)], "y": [i % 2 for i in range(n)]}
    result = _load(
        hf.Dataset.from_dict(rows, split="train"), feature_cols=["x1", "flag"], val_proportion=0.0, test_proportion=0.0
    )
    assert result.frame["flag"].dtype == bool  # the frame, and so the digest, keep the source dtype
    features = torch.cat([batch[0] for batch in result.dataset.train_loader])
    features = features[features[:, 0].argsort()]
    assert features.dtype == torch.float32
    assert torch.equal(features, torch.tensor([[float(i), float(i % 3 == 0)] for i in range(n)]))
