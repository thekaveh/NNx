# 7. Embeddings — Contrastive Trainer + FAISS Export

`nnx.embeddings` is NNx's one RAG-adjacent surface. It trains a domain-specific text embedder via the existing SimCLR / NT-Xent contrastive machinery. It then exports the trained model to a FAISS index for downstream retrieval.

NNx does NOT host the RAG stack. Chunking, reranking, prompt orchestration, vector-DB clients — those are inference-time concerns and live in your retriever-framework of choice (LangChain, LlamaIndex, Haystack, raw FAISS). NNx's responsibility ends at the FAISS index on disk.

## 1. When to use this

Use `nnx.embeddings` when:

- You have domain-specific text, and the off-the-shelf SBERT / OpenAI embedding API is mediocre at retrieving in-domain results. Examples are legal contracts, medical notes, code search and narrow product catalogs.
- You can produce `(anchor, positive)` pairs cheaply — query/document mining, in-batch positives, paraphrase generation, click logs.
- You want a portable artifact (a FAISS index file) that any RAG framework can load. NNx doesn't lock you into LangChain / LlamaIndex / Haystack.

If you don't have pairs, or your off-the-shelf embedding is already good enough, skip this — it's not worth the training overhead.

## 2. Install

```bash
pip install "thekaveh-nnx[embeddings]"
```

Pulls in `faiss-cpu` (used by `export_to_faiss`) and `sentence-transformers` (a convenience backbone source: NNx never imports it, and any `nn.Module` that maps `list[str]` to a tensor works). `import nnx.embeddings` works without either; `export_to_faiss` raises an `ImportError` naming the extra when `faiss` is missing.

On macOS, the `faiss-cpu` and `torch` wheels each bundle their own OpenMP runtime. A process that loads both can abort ("OMP: Error #15") or crash inside a FAISS search. Set `KMP_DUPLICATE_LIB_OK=TRUE` and `OMP_NUM_THREADS=1` before you import either library. [`examples/ranking_offline.py`](https://github.com/thekaveh/NNx/blob/main/examples/ranking_offline.py) shows how.

## 3. Quickstart

```python
from sentence_transformers import SentenceTransformer

import nnx
from nnx.embeddings import (
    ContrastiveTextDataset,
    train_contrastive,
    export_to_faiss,
)

# 1. Domain pairs — (anchor, positive). In-batch negatives are free
#    via NT-Xent; you don't need to mine hard negatives explicitly.
pairs = [
    ("how do I reset my password", "I forgot my password — how to reset"),
    ("invoice past due notice", "your bill is overdue"),
    # ... thousands more, mined from your domain
]

# 2. Start from a pretrained SBERT backbone (recommended) — or any
#    nn.Module whose forward(list[str]) -> Tensor[B, D] matches.
backbone = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# 3. Contrastive fine-tune — 3 epochs is usually plenty.
train_contrastive(
    backbone,
    pairs,
    n_epochs=3,
    batch_size=32,
    lr=2e-5,          # SBERT-canonical fine-tune LR
    temperature=0.05, # text encoders work in high-dim cosine space;
                      # sharper than SimCLR's image default (0.5)
)

# 4. Embed your corpus and write a FAISS index. The default
#    IndexFlatIP + normalize-then-IP gives you cosine similarity.
corpus = ["doc 1 text", "doc 2 text", ...]  # your retrieval corpus
export_to_faiss(backbone, corpus, "domain.faiss")
```

`domain.faiss` is now a standard FAISS index file. Hand it off to any framework:

```python
# LangChain — wrap the raw index; LCFAISS.load_local expects a *folder*
# with index.faiss + index.pkl (docstore), not a bare index file.
import faiss
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_community.vectorstores import FAISS as LCFAISS
from langchain_core.documents import Document
idx = faiss.read_index("domain.faiss")
# Row i of the index is corpus[i]: give LangChain the documents and the map.
docstore = InMemoryDocstore({str(i): Document(page_content=text) for i, text in enumerate(corpus)})
vs = LCFAISS(embedding_function=..., index=idx,
             docstore=docstore, index_to_docstore_id={i: str(i) for i in range(len(corpus))})

# LlamaIndex
from llama_index.vector_stores.faiss import FaissVectorStore
vs = FaissVectorStore.from_persist_path("domain.faiss")

# Raw FAISS
import faiss
idx = faiss.read_index("domain.faiss")
```

NNx's job ends here. Pick the retrieval framework that fits your stack — they all consume the same FAISS index file.

## 4. API

### 4.1. `ContrastiveTextDataset`

```text
ContrastiveTextDataset(pairs: list[tuple[str, str]])
```

Wraps `(anchor, positive)` string pairs as a `torch.utils.data.Dataset`. Each `__getitem__` returns a 2-tuple of strings; pair with `pair_collate` (see §4.2) if you build your own `DataLoader` instead of going through `train_contrastive`.

Raises `ValueError` on empty input or non-string entries. One pair is enough for inference; `train_contrastive` needs at least two, because NT-Xent needs a negative in each batch.

### 4.2. `pair_collate`

```text
pair_collate(batch: Iterable[tuple[str, str]]) -> tuple[list[str], list[str]]
```

`DataLoader` `collate_fn` for `ContrastiveTextDataset`. Splits a batch of `(anchor, positive)` 2-tuples into two parallel lists: `(anchors: list[str], positives: list[str])`. `train_contrastive` (§4.3) uses it as the default `collate_fn`; pass it explicitly when you wire your own `DataLoader`:

```python
from nnx.embeddings import ContrastiveTextDataset, pair_collate
from torch.utils.data import DataLoader

loader = DataLoader(
    ContrastiveTextDataset(pairs),
    batch_size=16,
    shuffle=True,
    collate_fn=pair_collate,
)
```

### 4.3. `train_contrastive`

```text
train_contrastive(
    backbone,                       # SentenceTransformer or any nn.Module(list[str]) -> Tensor[B, D]
    dataset,                        # ContrastiveTextDataset or raw list of (anchor, positive)
    *,
    n_epochs=3,
    batch_size=16,
    lr=2e-5,
    temperature=0.05,
    device=None,                    # None infers from backbone
    shuffle=True,
    grad_clip_norm=1.0,             # global L2 grad-clip; None to disable
    weight_decay=0.0,
    optimizer_cls=torch.optim.AdamW,
    verbose=False,
) -> backbone                       # in-place + returned for chaining
```

Runs `n_epochs` of NT-Xent contrastive updates over the dataset and returns the (in-place-mutated) backbone. Parameters with `requires_grad=False` are excluded from the optimizer, so freezing layers via `nnx.freeze(backbone, ...)` composes cleanly.

For the full callback / checkpoint / `runs/<id>/` machinery, drop down to `text_contrastive_train_step_factory` (see §4.5).

### 4.4. `embed_texts`

```text
embed_texts(
    backbone,
    texts: list[str],
    *,
    batch_size=64,
    device=None,
    normalize=True,
) -> torch.Tensor[N, D]
```

Inference helper. Runs in `torch.no_grad()` + `eval()` mode. The same call that `export_to_faiss` uses internally — useful for ad-hoc similarity probes or building your own non-FAISS retrieval.

### 4.5. `text_contrastive_train_step_factory`

```text
text_contrastive_train_step_factory(*, temperature=0.5) -> TrainStepFn
```

Lower-level: returns an `nnx.TrainStepFn` suitable for `NNModel.train(train_step_fn=...)`. The training loader must yield `(anchors: list[str], positives: list[str])` batches — pair `ContrastiveTextDataset` with `pair_collate` when building the `DataLoader`. Use this when you want NNx's standard run-tracking, callbacks, `runs/<id>/` persistence, etc., wrapped around the contrastive step.

### 4.6. `export_to_faiss`

```text
export_to_faiss(
    backbone,
    corpus: list[str],
    out_path,
    *,
    batch_size=64,
    index_type="IndexFlatIP",       # or "IndexFlatL2" / "IndexHNSWFlat"
    normalize=None,                 # None → auto: True for IP, False for L2/HNSW
    device=None,
) -> str                            # the path written
```

Embeds `corpus` and writes a FAISS index file. The corpus order becomes the index's id space — search results return positions into `corpus`.

Default `IndexFlatIP` + auto-normalize = cosine similarity. FAISS doesn't ship a native cosine index. The standard pattern is to normalize embeddings to unit norm and use inner product as the score. That score equals cosine on the unit sphere.

For approximate search at scale, switch `index_type="IndexHNSWFlat"`. The wrapper builds with FAISS's standard `M=32` recall/memory trade-off; for finer-grained tuning, build the index manually with `faiss.IndexHNSWFlat(dim, M)` and `index.hnsw.efConstruction = ...`.

### 4.7. `export_to_safetensors`

```text
export_to_safetensors(backbone, out_path) -> str
```

Persists the backbone's `state_dict()` to disk for HuggingFace Hub / sentence-transformers reload, in the `safetensors` format. NNx writes the file itself, so the `safetensors` package is not needed and the file is never a pickle. The write is atomic. A non-tensor state entry, a sparse, quantized, nested or meta tensor, or a dtype safetensors cannot hold, raises `TypeError` naming the keys.

## 5. How it composes with the rest of NNx

`nnx.embeddings` is built entirely on top of the existing public surface:

- **NT-Xent loss** — `nnx.nt_xent_loss` (the SimCLR objective). The trainer reuses this for in-batch contrastive learning.
- **`finalize_step` helper** — the `text_contrastive_train_step_factory` path routes through `nnx._step_helpers.finalize_step` for NaN-guard, grad-clip, and the standard paradigm-factory contract (no AMP, no gradient accumulation).
- **Freezing / LoRA** — both compose with the trainer. A `SentenceTransformer` prefixes its parameter names with the module index (for example `0.model.embeddings...`), so start patterns with `*`. `nnx.freeze(backbone, "*encoder.layer.0.*")` excludes those parameters from the optimizer. The optimizer in `train_contrastive` collects only `requires_grad=True` parameters.

    `nnx.apply_lora_to(backbone, "*.dense")` wraps every matched `Linear`, including frozen ones. Each wrapper freezes its base layer and adds trainable LoRA parameters. To keep a frozen block free of adapters, use patterns that do not match it.

## 6. What this is NOT

- Not a LangChain / LlamaIndex / Haystack wrapper. Those are downstream retrieval frameworks; pick the one your stack uses.
- Not a reranker. Cross-encoder rerankers are a separate training problem with their own loss (pointwise / pairwise). The contrastive trainer here is biencoder-only.
- Not a zero-shot classifier. Scoring a text against candidate labels supplied at inference is `nnx.decisions.NLIProvider` ([Typed decisions §5](decisions.md#5-the-nli-baseline-adapter)). It uses a caller-supplied NLI cross-encoder. It does not extend `embed_texts` or `export_to_faiss`. How well its scores transfer to a task stays empirical.
- Not a vector-database client. The FAISS index is a file on disk. If you need Pinecone / Weaviate / Milvus / pgvector, embed via `embed_texts` and `INSERT` the vectors yourself.
- Not a chunker, query expander, prompt orchestrator, or evaluation harness. Document chunking is a preprocessing concern for the retrieval framework (every major one ships its own). NNx's responsibility ends at the FAISS index file.

That deliberate scope-cut is the point. NNx ships the one training-time piece (a domain embedder you fully control) and stays out of the inference-orchestration arms race.
