"""FAISS index export for trained text embedders.

The handoff from NNx training to downstream RAG: take a trained
backbone, embed a corpus, write a FAISS index file. Any FAISS-aware
retriever (LangChain ``FAISS`` vector store, LlamaIndex ``FaissVectorStore``,
Haystack ``FAISSDocumentStore``, raw ``faiss.read_index``) can then
load the file and serve queries.

NNx's job ends here. Chunking, reranking, prompt orchestration, query
expansion — all out of scope. Those are framework-of-the-month and we
explicitly don't pin them.

Public surface:

  - :func:`export_to_faiss` — embed a corpus, build a FAISS index of the
    requested type, save to disk.
  - :func:`export_to_safetensors` — persist the backbone's state_dict
    for HuggingFace Hub / sentence-transformers reload, as a safetensors
    file written by NNx itself (no optional package needed).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Union

import torch

from .. import _atomic_io
from .._optional import require
from ..bundles import _CODES, _save_tensors
from .contrastive_trainer import embed_texts


def _import_faiss():
    """Import faiss lazily with a helpful error message.

    Keeping the import inside the call site means ``import
    nnx.embeddings`` doesn't blow up when the optional FAISS extra
    isn't installed — only the actual export call does.
    """
    return require("faiss", "export_to_faiss")


_INDEX_TYPES = ("IndexFlatIP", "IndexFlatL2", "IndexHNSWFlat")


def _build_index(faiss_mod: Any, dim: int, index_type: str) -> Any:
    """Construct a FAISS index of the requested type and dimension.

    Supported strings:

      - ``IndexFlatIP``   — exact inner-product search. Cosine sim
        when the inputs are L2-normalized (the
        :func:`embed_texts` default).
      - ``IndexFlatL2``   — exact L2-distance search.
      - ``IndexHNSWFlat`` — approximate, graph-based. Built with
        ``M=32`` (FAISS's standard default).

    Anything else raises :class:`ValueError`. We don't auto-route to
    every FAISS index family — the call site is explicit and rejecting
    misspellings beats silently building the wrong index.
    """
    if index_type == "IndexFlatIP":
        return faiss_mod.IndexFlatIP(dim)
    if index_type == "IndexFlatL2":
        return faiss_mod.IndexFlatL2(dim)
    if index_type == "IndexHNSWFlat":
        # M=32 is the FAISS docs' standard recall/memory trade-off.
        return faiss_mod.IndexHNSWFlat(dim, 32)
    raise ValueError(
        f"unsupported index_type {index_type!r}. Pass one of 'IndexFlatIP', 'IndexFlatL2', 'IndexHNSWFlat'."
    )


def export_to_faiss(
    backbone: Any,
    corpus: list[str],
    out_path: Union[str, Path],
    *,
    batch_size: int = 64,
    index_type: str = "IndexFlatIP",
    normalize: Optional[bool] = None,
    device: Optional[Union[str, torch.device]] = None,
) -> str:
    """Embed ``corpus`` with ``backbone`` and write a FAISS index file.

    The default ``IndexFlatIP`` + ``normalize=True`` combination is
    cosine similarity: L2-normalize the embeddings, then use inner
    product as the score. This is the standard FAISS-cosine recipe
    (FAISS itself doesn't ship a cosine index; the normalize-then-IP
    pattern is canonical).

    The corpus order is preserved in the index — ``index.search``'s
    returned ids are positions into ``corpus``. The caller is
    responsible for keeping a parallel list / DataFrame of original
    document ids or metadata.

    Args:
        backbone: text encoder. Either a
            :class:`sentence_transformers.SentenceTransformer` or any
            ``nn.Module`` whose ``forward(list[str]) -> Tensor[B, D]``.
        corpus: list of strings to embed. Order is the index's id space.
            Empty raises :class:`ValueError` — FAISS rejects 0-length
            adds.
        out_path: destination file path. The parent directory must
            exist. The file is written via FAISS's native
            ``write_index`` (atomic depends on the underlying FS).
        batch_size: forward-pass batch size. Default 64.
        index_type: FAISS index family to build. One of
            ``"IndexFlatIP"`` (default), ``"IndexFlatL2"``,
            ``"IndexHNSWFlat"``.
        normalize: whether to L2-normalize each embedding before
            insertion. ``None`` (the default) auto-selects: True for
            ``IndexFlatIP`` (cosine via IP), False for everything else.
            Pass an explicit bool to override.
        device: passed to :func:`embed_texts`, which encodes where the
            backbone lives; the embeddings are moved to the CPU for the
            index, so this argument has no effect on the result.

    Returns:
        The string path written. Same value as ``str(out_path)`` —
        returned for call-chain convenience.

    Raises:
        ImportError: if ``faiss`` isn't installed (lazy import; only
            this call requires it).
        ValueError: empty corpus, unknown ``index_type``.
    """
    if not corpus:
        raise ValueError("corpus is empty — FAISS rejects zero-row adds")

    faiss = _import_faiss()
    if index_type not in _INDEX_TYPES:  # before the corpus is embedded
        raise ValueError(f"unsupported index_type {index_type!r}. Pass one of {', '.join(map(repr, _INDEX_TYPES))}.")

    if normalize is None:
        # Cosine-via-IP is the default reason callers pick IndexFlatIP,
        # so auto-normalize there. L2 / HNSW shouldn't be normalized
        # unless the caller specifically wants unit-sphere geometry.
        normalize = index_type == "IndexFlatIP"

    emb = embed_texts(
        backbone,
        corpus,
        batch_size=batch_size,
        device=device,
        normalize=normalize,
    )
    # FAISS expects float32 contiguous arrays on CPU.
    emb_np = emb.detach().cpu().to(torch.float32).contiguous().numpy()
    dim = emb_np.shape[1]

    index = _build_index(faiss, dim, index_type)
    index.add(emb_np)

    out_path = str(out_path)
    faiss.write_index(index, out_path)
    return out_path


def _not_dense_reason(tensor: torch.Tensor) -> Optional[str]:
    """Why a safetensors file cannot hold ``tensor``, shown after its key, or ``None`` for a dense tensor.
    A nested tensor with the default (strided) layout has no single shape for the header (FIX-185)."""
    if tensor.is_quantized:
        return "quantized"
    if tensor.is_meta:
        return "meta"
    if tensor.layout is not torch.strided:
        return str(tensor.layout)
    if tensor.is_nested:
        return "nested"
    return None


def export_to_safetensors(backbone: Any, out_path: Union[str, Path]) -> str:
    """Persist ``backbone.state_dict()`` as a safetensors file.

    Writes the safetensors format (canonical for HuggingFace Hub
    artifacts and sentence-transformers ≥3) with NNx's own writer, so no
    optional package is needed and the file is never a pickle. The write
    is atomic: the file is written beside ``out_path`` and renamed onto
    it once complete, so a failed export leaves an earlier file intact.
    Storage-sharing (tied) tensors are written as separate copies.

    Args:
        backbone: anything with a ``state_dict()`` method.
            Sentence-transformers, raw ``nn.Module``, even a plain
            ``OrderedDict`` of tensors.
        out_path: destination file path, conventionally suffixed
            ``.safetensors`` (not enforced).

    Returns:
        The string path written.

    Raises:
        TypeError: if a state entry is not a tensor; if a tensor is
            sparse, quantized, nested or on the meta device (a safetensors
            file holds dense tensors with their data only); or if a tensor's
            dtype has no safetensors code (a complex tensor, for example).
            The message names the keys. Nothing is written.
    """
    out_path = str(out_path)
    sd = backbone.state_dict() if hasattr(backbone, "state_dict") else backbone
    not_tensors = sorted(str(k) for k, v in sd.items() if not isinstance(v, torch.Tensor))
    if not_tensors:
        raise TypeError(
            f"export_to_safetensors writes tensors only; these state entries are not tensors: "
            f"{', '.join(not_tensors)}. Remove them from the state dict, or save them separately."
        )
    # Before the dtype check: a quantized tensor's dtype (torch.qint8) has no code either, but "quantized" says why.
    not_dense = sorted(f"{k} ({reason})" for k, v in sd.items() if (reason := _not_dense_reason(v)) is not None)
    if not_dense:
        raise TypeError(
            "export_to_safetensors writes dense tensors only; these state entries are sparse, quantized, meta or "
            f"nested: {', '.join(not_dense)}"
        )
    unsupported = sorted(f"{k} ({v.dtype})" for k, v in sd.items() if v.dtype not in _CODES)
    if unsupported:
        raise TypeError(f"export_to_safetensors has no safetensors dtype for: {', '.join(unsupported)}")
    data = _save_tensors({str(k): v for k, v in sd.items()}, {})
    # Written beside out_path and renamed onto it only once complete: a failed
    # export leaves an earlier file at out_path intact.
    with _atomic_io.partial_file(out_path) as partial, open(partial, "wb") as handle:
        handle.write(data)
    return out_path
