"""Tests for nnx.embeddings.faiss_export.

The headline TDD assertion is :func:`test_export_to_faiss_creates_searchable_index`:
embed a 100-text corpus, save, reload, and verify that searching for
each item's own embedding returns its own index at top-1.

Optional-deps gating: FAISS tests are skipped (not failed) when
``faiss-cpu`` isn't installed. ``export_to_safetensors`` writes with
NNx's own writer, so its tests run without the ``safetensors`` package;
only :func:`test_export_to_safetensors_output_loads_with_the_safetensors_package`,
which reads the file back with that package, skips without it.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import zipfile
import zlib

import pytest
import torch
from torch import nn

# Note: ``tests/conftest.py`` sets ``KMP_DUPLICATE_LIB_OK=TRUE`` and
# ``OMP_NUM_THREADS=1`` before any nnx/torch import to dodge a
# macOS-specific libomp double-init bug in faiss-cpu's parallel
# search kernel.
from nnx import set_seed
from nnx.bundles import _load_tensors
from nnx.embeddings import embed_texts, export_to_faiss, export_to_safetensors
from nnx.embeddings.faiss_export import _build_index

HAS_FAISS = importlib.util.find_spec("faiss") is not None
HAS_SAFETENSORS = importlib.util.find_spec("safetensors") is not None


# Same tiny encoder as the contrastive trainer tests — no network, no
# HF Hub download. Kept inline (rather than imported across files) so
# the two test modules stay independent. Tokens are bucketed with CRC-32,
# not ``hash()``: string hashing is salted per process (PYTHONHASHSEED),
# so ``hash()`` made the token ids — and any collision between two
# corpus rows — change from run to run.
class _HashEmbedder(nn.Module):
    def __init__(self, vocab_size: int = 4096, dim: int = 32):
        super().__init__()
        self.vocab_size = vocab_size
        self.dim = dim
        self.embed = nn.Embedding(vocab_size, dim)

    def token_ids(self, text: str) -> list[int]:
        return [zlib.crc32(w.encode("utf-8")) % self.vocab_size for w in text.split()] or [0]

    def forward(self, texts: list[str]) -> torch.Tensor:
        device = self.embed.weight.device
        out: list[torch.Tensor] = []
        for t in texts:
            ids = self.token_ids(t)
            v = self.embed(torch.tensor(ids, dtype=torch.long, device=device)).mean(dim=0)
            out.append(v)
        return torch.stack(out, dim=0)


# -------------------------------------------------------------------------
# Validation / error-path tests — run without faiss installed.
# -------------------------------------------------------------------------


def test_export_rejects_empty_corpus():
    with pytest.raises(ValueError, match="corpus is empty"):
        export_to_faiss(_HashEmbedder(), [], "/dev/null")


# -------------------------------------------------------------------------
# FAISS-required tests.
# -------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_FAISS, reason="faiss-cpu not installed")
def test_build_index_rejects_unknown_type():
    import faiss

    with pytest.raises(ValueError, match="unsupported index_type"):
        _build_index(faiss, 16, "IndexBogusGarbage")


@pytest.mark.skipif(not HAS_FAISS, reason="faiss-cpu not installed")
def test_build_index_constructs_known_types():
    import faiss

    for kind in ["IndexFlatIP", "IndexFlatL2", "IndexHNSWFlat"]:
        idx = _build_index(faiss, 16, kind)
        # FAISS indices all expose `d` (dim) and `ntotal`.
        assert idx.d == 16
        assert idx.ntotal == 0


@pytest.mark.skipif(not HAS_FAISS, reason="faiss-cpu not installed")
def test_export_to_faiss_creates_searchable_index(tmp_path):
    """Headline assertion: a corpus written to a FAISS index, reloaded,
    and queried with each item's own embedding returns that item's
    own corpus index at top-1.

    Implemented with ``IndexFlatIP`` + auto-normalize (= cosine sim),
    which makes self-similarity exactly 1.0 by construction — the
    top-1 result MUST be the query's own row.
    """
    set_seed(0)
    backbone = _HashEmbedder(vocab_size=8192, dim=32)
    corpus = [f"document number {i} with unique words {i * 7 + 13} foo bar" for i in range(100)]
    # Precondition for a unique top-1: no two rows may share a bag of token
    # ids (row 6 holds "6 … 55" and row 55 "55 … 398", so one colliding pair
    # of buckets would make them identical and tie).
    bags = {tuple(sorted(backbone.token_ids(text))) for text in corpus}
    assert len(bags) == len(corpus), "corpus rows collide in the hash vocab; the top-1 check would tie"

    out = tmp_path / "index.faiss"
    path = export_to_faiss(backbone, corpus, str(out))
    assert path == str(out)
    assert out.exists()

    import faiss

    idx = faiss.read_index(str(out))
    assert idx.ntotal == 100

    # Query: encode each corpus item the SAME way the export pipeline
    # did (normalize=True for IndexFlatIP) and check top-1 is itself.
    queries = embed_texts(backbone, corpus, normalize=True).cpu().numpy().astype("float32")
    _, ids = idx.search(queries, 1)
    for i in range(100):
        assert ids[i][0] == i, f"top-1 for corpus[{i}] was {ids[i][0]}, expected {i}"


@pytest.mark.skipif(not HAS_FAISS, reason="faiss-cpu not installed")
def test_export_to_faiss_query_one_item(tmp_path):
    """Smoke test for the README-style "search for text 5" pattern from
    the plan."""
    set_seed(0)
    backbone = _HashEmbedder(vocab_size=8192, dim=32)
    # Each text gets a deliberately distinctive token so the hash
    # collisions don't mask the top-1.
    corpus = [f"document text content alpha_{i} beta_{i} gamma_{i}" for i in range(100)]

    out = tmp_path / "index.faiss"
    export_to_faiss(backbone, corpus, str(out))

    import faiss

    idx = faiss.read_index(str(out))
    q_emb = embed_texts(backbone, [corpus[5]], normalize=True).cpu().numpy().astype("float32")
    _, ids = idx.search(q_emb, 1)
    assert ids[0][0] == 5


@pytest.mark.skipif(not HAS_FAISS, reason="faiss-cpu not installed")
def test_export_to_faiss_l2_index_preserves_corpus_size(tmp_path):
    """The IndexFlatL2 path doesn't auto-normalize (would distort
    distances); confirm it still round-trips."""
    backbone = _HashEmbedder(vocab_size=4096, dim=16)
    corpus = [f"text {i}" for i in range(20)]
    out = tmp_path / "l2.faiss"
    export_to_faiss(backbone, corpus, str(out), index_type="IndexFlatL2")

    import faiss

    idx = faiss.read_index(str(out))
    assert idx.ntotal == 20


@pytest.mark.skipif(not HAS_FAISS, reason="faiss-cpu not installed")
def test_export_to_faiss_explicit_normalize_override(tmp_path):
    """Default normalize=None auto-selects True for IndexFlatIP and
    False for the others. Passing an explicit bool MUST take precedence.

    We verify by computing the IndexFlatIP search scores for two
    exports of the same corpus — one with normalize=True (the default
    for IP) and one with normalize=False (the explicit override). The
    score of v vs v itself is 1.0 under cosine but ||v||² under the
    raw inner product, so the diagonal scores MUST differ between the
    two builds. If the override were ignored, both would be ≈1.0."""
    backbone = _HashEmbedder(vocab_size=4096, dim=16)
    corpus = [f"text alpha_{i} beta_{i}" for i in range(10)]

    out_norm = tmp_path / "ip-norm.faiss"
    out_raw = tmp_path / "ip-raw.faiss"
    export_to_faiss(backbone, corpus, str(out_norm), index_type="IndexFlatIP", normalize=True)
    export_to_faiss(backbone, corpus, str(out_raw), index_type="IndexFlatIP", normalize=False)

    import faiss

    norm_idx = faiss.read_index(str(out_norm))
    raw_idx = faiss.read_index(str(out_raw))

    # Query with each embedding form on its matching index — diagonals
    # should look like ones (normalized) vs the squared L2 norms (raw).
    q_norm = embed_texts(backbone, corpus, normalize=True).cpu().numpy().astype("float32")
    q_raw = embed_texts(backbone, corpus, normalize=False).cpu().numpy().astype("float32")

    norm_diag, _ = norm_idx.search(q_norm, 1)
    raw_diag, _ = raw_idx.search(q_raw, 1)

    # Normalized self-similarity ≈ 1.0; raw self-IP ≈ ||v||² and the
    # hash embedder's outputs are NOT unit norm so the raw diagonal
    # must differ from the normalized one by more than a numerical
    # rounding margin.
    import numpy as np

    assert np.allclose(norm_diag.ravel(), 1.0, atol=1e-4)
    assert not np.allclose(raw_diag.ravel(), 1.0, atol=1e-2), (
        "normalize=False override appears to have been ignored — raw IP diagonal is suspiciously close to 1.0"
    )


# -------------------------------------------------------------------------
# export_to_safetensors
# -------------------------------------------------------------------------


def test_export_to_safetensors_writes_a_file(tmp_path):
    """The file must exist and be non-empty."""
    backbone = _HashEmbedder(vocab_size=128, dim=8)
    out = tmp_path / "weights.bin"
    path = export_to_safetensors(backbone, str(out))
    assert path == str(out)
    assert out.exists()
    assert out.stat().st_size > 0


def test_export_to_safetensors_handles_tied_weights(tmp_path):
    """Modules with tied (storage-sharing) weights — TransformerNN's
    default tie_embeddings, and most HF LMs — must export. Pre-fix the
    cleaner used .contiguous(), a no-op on an already-contiguous shared
    tensor, and safetensors raised 'Some tensors share memory'."""

    class _Tied(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(16, 8)
            self.head = nn.Linear(8, 16, bias=False)
            self.head.weight = self.emb.weight  # tie

    tied = _Tied()
    out = tmp_path / "tied.safetensors"
    path = export_to_safetensors(tied, str(out))
    assert path == str(out)
    assert out.stat().st_size > 0


def test_export_to_safetensors_writes_safetensors_without_the_package(tmp_path, monkeypatch):
    """Without the safetensors package the file is still safetensors, never a
    pickle (#237: no pickle fallback): an 8-byte little-endian header length,
    a JSON header, then the tensors, readable by NNx's own reader."""
    monkeypatch.setitem(sys.modules, "safetensors", None)
    monkeypatch.setitem(sys.modules, "safetensors.torch", None)
    backbone = _HashEmbedder(vocab_size=128, dim=8)
    out = tmp_path / "weights.safetensors"
    export_to_safetensors(backbone, str(out))

    assert not zipfile.is_zipfile(out)  # torch.save writes a zip archive
    data = out.read_bytes()
    length = int.from_bytes(data[:8], "little")
    header = json.loads(data[8 : 8 + length])
    assert header["embed.weight"]["dtype"] == "F32" and header["embed.weight"]["shape"] == [128, 8]
    loaded = _load_tensors(data, "weights")
    expected = backbone.state_dict()
    assert set(loaded) == set(expected)
    for k in expected:
        assert torch.equal(loaded[k], expected[k])


def test_export_to_safetensors_refuses_non_tensor_state(tmp_path):
    out = tmp_path / "weights.safetensors"
    with pytest.raises(TypeError, match=r"not tensors: note, step\."):
        export_to_safetensors({"w": torch.ones(2), "step": 3, "note": "x"}, str(out))
    assert list(tmp_path.iterdir()) == []


def test_export_to_safetensors_refuses_a_dtype_safetensors_cannot_hold(tmp_path):
    out = tmp_path / "weights.safetensors"
    with pytest.raises(TypeError, match=r"no safetensors dtype for: z \(torch\.complex64\)"):
        export_to_safetensors({"z": torch.zeros(2, dtype=torch.complex64)}, str(out))
    assert list(tmp_path.iterdir()) == []


_NOT_DENSE = {
    "sparse_coo": (lambda: torch.eye(3).to_sparse(), r"s \(torch\.sparse_coo\)"),
    "sparse_csr": (lambda: torch.eye(3).to_sparse_csr(), r"s \(torch\.sparse_csr\)"),
    "quantized": (lambda: torch.quantize_per_tensor(torch.ones(2), 0.1, 0, torch.qint8), r"s \(quantized\)"),
    "meta": (lambda: torch.empty(3, device="meta"), r"s \(meta\)"),
    # FIX-185: a nested tensor has the strided layout but no single shape for the header
    "nested": (lambda: torch.nested.nested_tensor([torch.ones(2), torch.ones(3)]), r"s \(nested\)"),
    "jagged": (
        lambda: torch.nested.nested_tensor([torch.ones(2), torch.ones(3)], layout=torch.jagged),
        r"s \(torch\.jagged\)",
    ),
}


@pytest.mark.parametrize("kind", sorted(_NOT_DENSE))
def test_export_to_safetensors_refuses_a_tensor_that_is_not_dense_by_key(tmp_path, kind):
    """A safetensors file holds dense tensors with their data. A sparse, meta or (strided) nested tensor failed
    inside the writer with a torch error that named no key; a quantized one was refused for its dtype alone."""
    make, named = _NOT_DENSE[kind]
    message = rf"writes dense tensors only; these state entries are sparse, quantized, meta or nested: {named}$"
    with pytest.raises(TypeError, match=message):
        export_to_safetensors({"w": torch.ones(2), "s": make()}, str(tmp_path / "weights.safetensors"))
    assert list(tmp_path.iterdir()) == []


def test_export_to_safetensors_leaves_an_earlier_file_when_the_write_fails(tmp_path, monkeypatch):
    import nnx._atomic_io as atomic_io

    out = tmp_path / "weights.safetensors"
    out.write_bytes(b"earlier")

    def boom(partial, path):
        raise OSError("disk full")

    monkeypatch.setattr(atomic_io, "commit_partial", boom)
    with pytest.raises(OSError, match="disk full"):
        export_to_safetensors(_HashEmbedder(vocab_size=16, dim=4), str(out))
    assert out.read_bytes() == b"earlier"
    assert [p.name for p in tmp_path.iterdir()] == ["weights.safetensors"]


@pytest.mark.skipif(not HAS_SAFETENSORS, reason="safetensors not installed")
def test_export_to_safetensors_output_loads_with_the_safetensors_package(tmp_path):
    """The file NNx's own writer produces loads with the safetensors package's reader."""
    backbone = _HashEmbedder(vocab_size=64, dim=8)
    out = tmp_path / "weights.safetensors"
    export_to_safetensors(backbone, str(out))

    from safetensors.torch import load_file

    loaded = load_file(str(out))
    expected = backbone.state_dict()
    assert set(loaded.keys()) == set(expected.keys())
    for k in expected:
        assert torch.equal(loaded[k], expected[k])


@pytest.mark.skipif(not HAS_FAISS, reason="faiss-cpu not installed")
def test_export_to_faiss_refuses_an_unknown_index_type_before_embedding(tmp_path):
    calls = []

    class Counting(_HashEmbedder):
        def forward(self, texts):
            calls.append(len(texts))
            return super().forward(texts)

    with pytest.raises(ValueError, match="unsupported index_type"):
        export_to_faiss(Counting(vocab_size=64, dim=8), ["a", "b"], str(tmp_path / "x.faiss"), index_type="Bogus")
    assert calls == []  # nothing was embedded


@pytest.mark.parametrize("bad", [0, -1, 1.5, True])
def test_embed_texts_refuses_a_batch_size_below_one(bad):
    with pytest.raises(ValueError, match="batch_size"):
        embed_texts(_HashEmbedder(vocab_size=64, dim=8), ["a"], batch_size=bad)


def test_embed_texts_takes_a_numpy_batch_size():
    """#544, a regression: np.int64(2) was refused; it embeds like 2."""
    import numpy as np

    texts = ["a", "bb", "ccc", "dddd"]
    backbone = _HashEmbedder(vocab_size=64, dim=8)
    expected = embed_texts(backbone, texts, batch_size=2)
    for batch_size in (np.int64(2), np.int32(2)):
        torch.testing.assert_close(embed_texts(backbone, texts, batch_size=batch_size), expected)


def test_export_to_faiss_without_faiss_names_the_embeddings_extra(monkeypatch):
    import sys

    from nnx.embeddings.faiss_export import _import_faiss

    monkeypatch.setitem(sys.modules, "faiss", None)
    expected = r'^export_to_faiss needs faiss: pip install "thekaveh-nnx\[embeddings\]" \(or pip install faiss-cpu\)$'
    with pytest.raises(ImportError, match=expected):
        _import_faiss()
