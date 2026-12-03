---
id: FEAT-175
title: "[FEAT-175] Write stock llama-architecture GGUF files"
labels: ["enhancement", "area: interoperability", "priority: P2", "roadmap: 2026-12-03"]
sources: ["LS opportunity 2", "R: Consequence for GGUF", "R: Three docs claims are wrong"]
depends_on: []
related_issues: [255, 885, 905, 1141, 972]
status: READY
---

**Category:** Interoperability · **Priority:** P2 · **Size:** M · **Evidence:** read at `747ac31` (develop); re-checked at `a237f15`

## Summary

FEAT-175: `write_gguf` labels every file `nnx_transformer`, an architecture stock llama.cpp, Ollama and LM Studio do not implement, and its docstring forbids the `llama` label because of a RoPE-layout concern that does not apply to llama.cpp. This ticket adds `architecture="llama"` (the default stays `nnx_transformer`), which writes the same tensors and keys under the `llama.` prefix plus `llama.vocab_size` and a vocabulary padded to `vocab_size`, refuses any other architecture label, and adds a test that runs llama.cpp's `llama` graph on the file and matches the network's logits.

## Context

**What happens today.** The writer accepts any label and documents the `llama` label as wrong (`src/nnx/interop/gguf/writer.py` L157-L162):

```python
        architecture: ``general.architecture`` metadata value. Defaults
            to ``"nnx_transformer"``. Stock llama.cpp/Ollama do not
            implement this architecture; the artifact is intended for
            GGUF inspection or a reader that explicitly supports NNx.
            Do not relabel it ``"llama"``: NNx uses interleaved RoPE,
            which is not LLaMA's split-half layout.
```

`docs/gguf.md` §5 (L154-L167) repeats the rule. Every metadata key the writer emits is already a llama.cpp key; `GGUFWriter(partial, arch=architecture)` prefixes them with the label (L269-L279):

```python
            writer.add_context_length(params.max_seq_len)
            writer.add_block_count(params.n_layers)
            writer.add_embedding_length(params.d_model)
            writer.add_feed_forward_length(feed_forward_length)
            writer.add_head_count(n_heads)
            writer.add_head_count_kv(n_heads)  # NNx is MHA (not GQA) — kv heads == q heads
            writer.add_layer_norm_rms_eps(1e-6)  # matches RMSNorm default in transformer_layers.py
            writer.add_rope_freq_base(params.rope_base)
            # The RoPE dimension count is the per-head dim (rotary is applied
            # per head). llama.cpp expects this exact number.
            writer.add_rope_dimension_count(head_dim)
```

**What llama.cpp does** (read in the llama.cpp source vendored in llama-cpp-python 0.3.38):
- `llama_model_rope_type` returns `LLAMA_ROPE_TYPE_NORM` for `LLM_ARCH_LLAMA`, with the comment "use what we call a normal RoPE, operating on pairs of consecutive head values" (`src/llama-model.cpp`). The CPU kernel (`ggml/src/ggml-cpu/ops.cpp`, `rotate_pairs`) rotates `(x[i0], x[i0+1])` by `p * freq_base^(-i0/n_dims)`. That is exactly NNx's `apply_rotary` (`transformer_layers.py` L116-L137). A port of that kernel matched NNx's rotation within 1.6e-7 at bases 10000 and 500; Hugging Face's rotate-half differed by more than 2. So the tensors need no reordering for llama.cpp (unlike the Hugging Face export, FEAT-174).
- The tensor names NNx writes (`token_embd`, `blk.N.attn_q`, …, `output_norm`, `output`) are gguf-py 0.19.0's `MODEL_TENSORS[MODEL_ARCH.LLAMA]` names, and `output.weight` is optional: a tied model takes the head from `token_embd` (`src/models/llama.cpp`).
- llama.cpp sizes `token_embd` from `llama.vocab_size`, or from the token list's length when the key is absent. NNx's `train_bpe` tokenizer usually has fewer tokens than `vocab_size` (the test tokenizer has 40 for `vocab_size=64`), so without the key the load fails on a shape mismatch. llama.cpp's own converter (`conversion/base.py`, `get_vocab_base`) pads the token list to `vocab_size` with `[PAD<id>]` tokens of type UNUSED (5); this ticket does the same.
- The tokenizer stays `tokenizer.ggml.model = "gpt2"`, `tokenizer.ggml.pre = "default"`. llama.cpp loads it, but its GPT-2 byte-level text handling does not match NNx's whitespace BPE, so text prompts can tokenize differently. Token ids are exact.

**Why it matters.** With the stock label, the file runs in llama.cpp and the tools built on it (`llama-quantize`, Ollama, LM Studio) without a patched runtime. The roadmap study ([reports/NNx research and ecosystem roadmap.md](https://github.com/thekaveh/NNx/blob/173f95b/reports/NNx%20research%20and%20ecosystem%20roadmap.md#L560-L568)) found that NNx's layout is llama.cpp's and called the stock mode "unverified until a parity test runs". The reference-graph test below is that parity test.

**History.**
- #255 (FEAT-038) wrote the "do not relabel" rule into `docs/gguf.md`. This ticket replaces it with the corrected rule.
- #905 (FIX-148) added the runtime caveat to `README.md` L56 and chose to "keep it and document it"; #1141 (FIX-156, open) copies it into `docs/index.md`. This ticket updates the caveat in both files to name the new option.
- #972 (FEAT-123) introduced the `_QUANTIZATIONS` table and reads the FFN width from the network; unchanged here.
- #885 (FIX-128, open) moves `_require_gguf` to `nnx._optional.require`; this ticket does not touch `_require_gguf`.
- FIX-167 (this roadmap batch) rewrites `docs/gguf.md` §5 to state the llama.cpp fact while NNx still writes `nnx_transformer`. This ticket replaces the whole §5 again, so it works on either text.

**Background for the worker.**
- **GGUF:** llama.cpp's single-file model format: key/value metadata plus named tensors. `general.architecture` names the compute graph a runtime builds; every other model key is prefixed with it (`llama.block_count`). Written with the `gguf` Python package (`gguf-write` extra).
- **`LLM_ARCH_LLAMA`:** llama.cpp's graph for Llama-family models: RMSNorm, rotary attention, SwiGLU feed-forward, RMSNorm and a head. It is the same block structure as `TransformerNN`.
- **`LLAMA_ROPE_TYPE_NORM` vs `NEOX`:** llama.cpp's two rotary layouts. NORM rotates consecutive pairs `(2k, 2k+1)` (the original RoFormer layout, Su et al. 2021, arXiv:2104.09864, and NNx's); NEOX rotates `(k, k + D/2)` (Hugging Face's rotate-half). The `llama` architecture uses NORM.
- **Token type codes:** GGUF marks each vocabulary entry NORMAL (1), CONTROL (3, special tokens) or UNUSED (5, padding).
- **`_tokenizer_vocab` / `_Vocab`:** the writer reads the tokenizer once into a frozen `_Vocab(tokens, token_types, merges, special_ids)` before writing (`writer.py` L320-L375).
- **Partial file:** the writer fills a hidden file beside `out_path` and renames it on success, so a refusal before the write leaves nothing (`_atomic_io.partial_file`, from FEAT-073 (#922); before it, `nn_run`'s `_reserve_partial` / `_commit_partial`).

**Proposal.**

1. `src/nnx/interop/gguf/writer.py`:
   1. L30: `from dataclasses import dataclass` → `from dataclasses import dataclass, replace`.
   2. After `SUPPORTED_QUANTIZATIONS: tuple[str, ...] = tuple(_QUANTIZATIONS)` (L60) add:

      ```python

      # ``general.architecture`` values write_gguf writes. ``llama`` is stock llama.cpp's LLM_ARCH_LLAMA, whose
      # LLAMA_ROPE_TYPE_NORM rotates consecutive channel pairs, the layout TransformerNN computes, so the
      # tensors are written unchanged under either label.
      SUPPORTED_ARCHITECTURES: tuple[str, ...] = ("nnx_transformer", "llama")
      ```
   3. After `_validate_quantization(quantization)` (L213), before `gguf = _require_gguf()`:

      ```python
          if architecture not in SUPPORTED_ARCHITECTURES:
              raise ValueError(f"Unknown architecture {architecture!r}; write_gguf writes one of {SUPPORTED_ARCHITECTURES}.")
      ```
   4. After `vocab = _tokenizer_vocab(tokenizer)` (L237):

      ```python
          if architecture == "llama":
              vocab = _padded_vocab(vocab, params.vocab_size)
      ```
   5. After `writer.add_rope_dimension_count(head_dim)` (L279):

      ```python
                  if architecture == "llama":
                      # llama.cpp sizes token_embd / output from this key (else from the token list).
                      writer.add_vocab_size(params.vocab_size)
      ```
   6. After `_CONTROL_TOKEN = 3` (L396):

      ```python
      _UNUSED_TOKEN = 5


      def _padded_vocab(vocab: _Vocab, vocab_size: int) -> _Vocab:
          """Pad the token list to the network's ``vocab_size`` with ``[PAD<id>]`` tokens of type UNUSED,
          as llama.cpp's own converter does (``conversion/base.py`` ``get_vocab_base``)."""
          n_tokens = len(vocab.tokens)
          if n_tokens > vocab_size:
              raise ValueError(
                  f"The tokenizer has {n_tokens} tokens but the network's vocab_size is {vocab_size}: "
                  "token ids past the embedding have no row. Export the tokenizer the network was trained with."
              )
          padding = range(n_tokens, vocab_size)
          return replace(
              vocab,
              tokens=vocab.tokens + [f"[PAD{i}]" for i in padding],
              token_types=vocab.token_types + [_UNUSED_TOKEN] * len(padding),
          )
      ```
   7. Replace the `architecture:` entry of the `write_gguf` docstring (L157-L162) with:

      ```
              architecture: ``general.architecture`` metadata value, one of
                  :data:`SUPPORTED_ARCHITECTURES`. ``"nnx_transformer"`` (the
                  default) is NNx's own label: stock llama.cpp, Ollama and LM
                  Studio do not implement it. ``"llama"`` is llama.cpp's
                  ``LLM_ARCH_LLAMA``, whose ``LLAMA_ROPE_TYPE_NORM`` rotates
                  consecutive channel pairs as ``TransformerNN`` does, so the
                  same tensors run there; the file also carries
                  ``llama.vocab_size`` and a token list padded to it with
                  ``[PAD<id>]`` entries. llama.cpp's text tokenization of NNx's
                  whitespace BPE vocabulary is not NNx's: feed token ids.
      ```
      and add to the `Raises:` section, after the `ImportError` entry: ``ValueError: an architecture outside SUPPORTED_ARCHITECTURES, or (for "llama") a tokenizer with more tokens than vocab_size. Raised before anything is written.``
   8. Module docstring: replace L1-L6 with

      ```
      """GGUF writer for ``TransformerNN``.

      Single public entry point: :func:`write_gguf`. Writes a TransformerNN
      plus its tokenizer to a ``.gguf`` file tagged with NNx's own
      ``nnx_transformer`` architecture (the default, which stock
      llama.cpp-derived runtimes do not implement) or with stock llama.cpp's
      ``llama`` architecture (``architecture="llama"``).
      ```

      and replace L19-L22 ("The writer is intentionally narrow: … would warrant a separate writer.") with

      ```
      The writer is intentionally narrow: it knows how to emit one specific
      architecture (NNx's decoder-only TransformerNN) under the
      ``nnx_transformer`` or the ``llama`` tag. Extending to
      encoder-decoders or vision models would warrant a separate writer.
      ```

2. `src/nnx/interop/gguf/__init__.py`: import and export the constant:

   ```python
   from .writer import SUPPORTED_ARCHITECTURES, SUPPORTED_QUANTIZATIONS, write_gguf

   __all__ = ["write_gguf", "SUPPORTED_QUANTIZATIONS", "SUPPORTED_ARCHITECTURES"]
   ```

   In its docstring, replace L3-L6 ("GGUF is a container format … do not implement that architecture.") with

   ```
   GGUF is a container format used by llama.cpp-derived tools. NNx writes
   ``TransformerNN`` under the custom ``nnx_transformer`` architecture for
   inspection, archival exchange, or runtimes explicitly patched for NNx
   (stock llama.cpp, Ollama, and LM Studio do not implement it), or under
   stock llama.cpp's ``llama`` architecture with ``architecture="llama"``.
   ```

   and add this bullet after the `SUPPORTED_QUANTIZATIONS` bullet:

   ```
   * :data:`SUPPORTED_ARCHITECTURES` — ``('nnx_transformer', 'llama')``, the
     ``general.architecture`` labels ``write_gguf`` writes.
   ```

3. Tests: append to `tests/test_interop_gguf_writer.py` (it already defines `_tiny_transformer()`, a 2-layer, `d_model=32`, 4-head, `vocab_size=64` network, and `_tiny_tokenizer(tmp_path)`, a 40-token BPE tokenizer; the module skips without `gguf`):

   ```python
   # -------------------- architecture="llama" --------------------


   def _llama_cpp_reference_logits(path, tokens, *, rope_type="norm"):
       """What llama.cpp's LLM_ARCH_LLAMA graph computes from the file (src/models/llama.cpp), in torch:
       RMSNorm with the file's epsilon, LLAMA_ROPE_TYPE_NORM rotation of consecutive channel pairs
       (ggml-cpu ops.cpp rotate_pairs) with the file's freq_base, causal softmax attention scaled by
       1/sqrt(head_dim), a SwiGLU feed-forward, and token_embd as the head when output.weight is absent."""
       import gguf
       import numpy as np
       import torch

       reader = gguf.GGUFReader(str(path))
       arch = reader.get_field("general.architecture").contents()

       def key(name):
           return reader.get_field(f"{arch}.{name}").contents()

       w = {
           t.name: torch.from_numpy(np.array(t.data)).float().reshape([int(d) for d in reversed(t.shape)])
           for t in reader.tensors
       }
       n_head, eps, base = key("attention.head_count"), key("attention.layer_norm_rms_epsilon"), key("rope.freq_base")
       n_rot = key("rope.dimension_count")

       def rms(x, weight):
           return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight

       def rope(x):  # (T, H, D): pair k turns by p * base^(-2k/n_rot)
           t = torch.arange(x.shape[0], dtype=torch.float32)[:, None]
           theta = t * base ** (-torch.arange(0, n_rot, 2, dtype=torch.float32) / n_rot)
           cos, sin = theta.cos()[:, None, :], theta.sin()[:, None, :]
           if rope_type == "neox":  # LLAMA_ROPE_TYPE_NEOX: channel i pairs with i + n_rot/2
               x0, x1 = x[..., : n_rot // 2], x[..., n_rot // 2 :]
               return torch.cat((x0 * cos - x1 * sin, x0 * sin + x1 * cos), dim=-1)
           x0, x1 = x[..., 0::2], x[..., 1::2]
           return torch.stack((x0 * cos - x1 * sin, x0 * sin + x1 * cos), dim=-1).flatten(-2)

       out = []
       for seq in tokens:
           h = w["token_embd.weight"][seq]
           t_len = h.shape[0]
           mask = torch.full((t_len, t_len), float("-inf")).triu(1)
           for i in range(key("block_count")):
               x = rms(h, w[f"blk.{i}.attn_norm.weight"])
               q = rope((x @ w[f"blk.{i}.attn_q.weight"].T).view(t_len, n_head, -1))
               k = rope((x @ w[f"blk.{i}.attn_k.weight"].T).view(t_len, n_head, -1))
               v = (x @ w[f"blk.{i}.attn_v.weight"].T).view(t_len, n_head, -1)
               scores = torch.einsum("thd,shd->hts", q, k) / q.shape[-1] ** 0.5 + mask
               attn = torch.einsum("hts,shd->thd", scores.softmax(-1), v).reshape(t_len, -1)
               h = h + attn @ w[f"blk.{i}.attn_output.weight"].T
               x = rms(h, w[f"blk.{i}.ffn_norm.weight"])
               gate = torch.nn.functional.silu(x @ w[f"blk.{i}.ffn_gate.weight"].T)
               h = h + (gate * (x @ w[f"blk.{i}.ffn_up.weight"].T)) @ w[f"blk.{i}.ffn_down.weight"].T
           head = w.get("output.weight", w["token_embd.weight"])
           out.append(rms(h, w["output_norm.weight"]) @ head.T)
       return torch.stack(out)


   def _nontrivial(net: TransformerNN) -> TransformerNN:
       import torch

       torch.manual_seed(0)
       with torch.no_grad():
           for parameter in net.parameters():
               parameter.normal_(0.0, 0.3)  # nontrivial norms and weights: a wrong layout shows
       return net.eval()


   def _llama_tokens(batch: int):
       import torch

       return torch.randint(0, 64, (batch, 12), generator=torch.Generator().manual_seed(1))


   @pytest.mark.parametrize("tie_embeddings", [True, False])
   def test_a_llama_gguf_computes_the_network_under_llama_cpps_llama_graph(tmp_path, tie_embeddings):
       import dataclasses

       import gguf
       import torch

       from nnx.interop.gguf import write_gguf

       params = dataclasses.replace(_tiny_transformer().params, tie_embeddings=tie_embeddings, rope_base=500.0)
       net = _nontrivial(TransformerNN(params=params))
       path = write_gguf(net, _tiny_tokenizer(tmp_path), tmp_path / "model.gguf", architecture="llama", quantization="F32")
       reader = gguf.GGUFReader(path)
       assert reader.get_field("general.architecture").contents() == "llama"
       assert reader.get_field("llama.vocab_size").contents() == 64
       assert reader.get_field("llama.attention.head_count_kv").contents() == 4
       tokens = reader.get_field("tokenizer.ggml.tokens").contents()
       assert len(tokens) == 64 and tokens[-1] == "[PAD63]"
       assert reader.get_field("tokenizer.ggml.token_type").contents()[-1] == 5
       llama_names = {
           gguf.TENSOR_NAMES[t].format(bid=i) + ".weight"
           for t in gguf.MODEL_TENSORS[gguf.MODEL_ARCH.LLAMA]
           for i in range(2)
       }
       assert {t.name for t in reader.tensors} <= llama_names
       ids = _llama_tokens(2)
       with torch.no_grad():
           expected = net(ids)
       assert torch.allclose(_llama_cpp_reference_logits(path, ids), expected, atol=1e-4, rtol=1e-4)


   def test_the_reference_graph_tells_the_two_rope_layouts_apart(tmp_path):
       """Control: with Hugging Face's rotate-half pairing the reference gives different logits, so the
       parity above shows the layout is right."""
       import torch

       from nnx.interop.gguf import write_gguf

       net = _nontrivial(_tiny_transformer())
       path = write_gguf(net, _tiny_tokenizer(tmp_path), tmp_path / "model.gguf", architecture="llama", quantization="F32")
       ids = _llama_tokens(2)
       with torch.no_grad():
           expected = net(ids)
       assert (_llama_cpp_reference_logits(path, ids, rope_type="neox") - expected).abs().max() > 1e-2


   def test_an_unknown_architecture_is_refused_before_anything_is_written(tmp_path):
       from nnx.interop.gguf import write_gguf

       with pytest.raises(
           ValueError, match=r"Unknown architecture 'qwen2'; write_gguf writes one of \('nnx_transformer', 'llama'\)"
       ):
           write_gguf(
               _tiny_transformer(), _tiny_tokenizer(tmp_path), tmp_path / "out" / "model.gguf", architecture="qwen2"
           )
       assert not (tmp_path / "out").exists()


   def test_a_llama_gguf_refuses_a_tokenizer_larger_than_the_vocabulary(tmp_path):
       import dataclasses

       from nnx.interop.gguf import write_gguf

       params = dataclasses.replace(_tiny_transformer().params, vocab_size=8, input_dim=8, output_dim=8)
       with pytest.raises(ValueError, match="the network's vocab_size is 8"):
           write_gguf(
               TransformerNN(params=params),
               _tiny_tokenizer(tmp_path),
               tmp_path / "out" / "model.gguf",
               architecture="llama",
           )
       assert not (tmp_path / "out").exists()


   def test_the_default_architecture_file_is_unchanged(tmp_path):
       import gguf

       from nnx.interop.gguf import write_gguf

       tokenizer = _tiny_tokenizer(tmp_path)
       path = write_gguf(_tiny_transformer(), tokenizer, tmp_path / "model.gguf")
       reader = gguf.GGUFReader(path)
       assert reader.get_field("general.architecture").contents() == "nnx_transformer"
       assert len(reader.get_field("tokenizer.ggml.tokens").contents()) == tokenizer.tokenizer.get_vocab_size()
       assert reader.get_field("nnx_transformer.vocab_size") is None


   def test_llama_cpp_python_runs_a_llama_gguf_with_the_networks_logits(tmp_path):
       """Runs only where llama-cpp-python is installed; no NNx extra or CI lane installs it."""
       llama_cpp = pytest.importorskip("llama_cpp")
       import numpy as np
       import torch

       from nnx.interop.gguf import write_gguf

       net = _nontrivial(_tiny_transformer())
       path = write_gguf(net, _tiny_tokenizer(tmp_path), tmp_path / "model.gguf", architecture="llama", quantization="F32")
       ids = _llama_tokens(1)
       llm = llama_cpp.Llama(model_path=path, n_ctx=16, n_threads=1, logits_all=True, verbose=False)
       llm.eval(ids[0].tolist())
       got = torch.from_numpy(np.array(llm.scores[: ids.shape[1]], dtype=np.float32))
       with torch.no_grad():
           expected = net(ids)[0]
       assert torch.allclose(got, expected, atol=1e-3, rtol=1e-3)
   ```

   The last test was not executed when this ticket was written. The PR author runs it once locally (`uv pip install llama-cpp-python==0.3.38`, which builds llama.cpp from source and needs a C++ compiler and CMake, then `uv run pytest tests/test_interop_gguf_writer.py -k llama_cpp_python`) and pastes the result into the PR description. If it fails, the PR description records the maximum logit difference and the PR keeps the test.

4. Docs, `docs/gguf.md`:
   1. Replace everything from the `## 5. Architecture compatibility` heading up to, but not including, `## 6. Modelfile bundle generation` with:

      ```markdown
      ## 5. Architecture compatibility

      `write_gguf` writes one of two `general.architecture` labels
      (`nnx.interop.gguf.SUPPORTED_ARCHITECTURES`):

      | `architecture=` | Runs in | Notes |
      |---|---|---|
      | `"nnx_transformer"` (default) | A runtime patched for NNx; generic GGUF parsers | Stock llama.cpp, Ollama and LM Studio do not implement it. |
      | `"llama"` | llama.cpp's `llama` architecture and tools built on it | Same tensors and keys, plus `llama.vocab_size`; the token list is padded to `vocab_size` with `[PAD<id>]` entries. |

      llama.cpp's `llama` architecture rotates consecutive pairs of each head's
      channels (`LLAMA_ROPE_TYPE_NORM`), which is the layout `TransformerNN`
      computes, so the tensors are written unchanged. Hugging Face's Llama
      rotates the two halves of each head instead; that is why the Hugging Face
      export reorders query and key rows and this one does not.

      ```python
      write_gguf(net, tokenizer, "out/model.gguf", architecture="llama")
      ```

      A test runs llama.cpp's `llama` graph, rebuilt in PyTorch from the file's
      tensors and keys, and matches the network's logits within 1e-4. A second
      test runs the file in llama-cpp-python when it is installed; no NNx extra
      installs it.

      The tokenizer is written as `gpt2` BPE. llama.cpp's byte-level text
      handling differs from NNx's whitespace BPE, so text prompts can tokenize
      differently in llama.cpp-based tools. Token ids are exact.

      Any other label raises `ValueError` before anything is written.
      ```
   2. Intro (L8-L11): replace "This support is experimental. NNx writes `general.architecture = "nnx_transformer"`, which stock llama.cpp, Ollama, and LM Studio do not implement." with "This support is experimental. By default NNx writes `general.architecture = "nnx_transformer"`, which stock llama.cpp, Ollama, and LM Studio do not implement; `architecture="llama"` writes llama.cpp's stock `llama` architecture (§5)."
   3. §2 table: after the `SUPPORTED_QUANTIZATIONS` row add ``| `nnx.interop.gguf.SUPPORTED_ARCHITECTURES` | `("nnx_transformer", "llama")`; see §5. |``.

5. `README.md` L56 and the `- **Networks and export**` line of `docs/index.md` (L58 today; #1141 may already have replaced it): replace the whole line in both files with

   ```
   - **Networks and export** — feed-forward, convolutional, graph, transformer and ViT networks; a small language-model path; ONNX, Hub, safetensors and experimental GGUF / Ollama-bundle export. The GGUF file uses NNx's own `nnx_transformer` architecture by default, which stock llama.cpp, Ollama and LM Studio cannot load; `write_gguf(..., architecture="llama")` writes llama.cpp's stock `llama` architecture instead.
   ```

   Then regenerate `PYPI_README.md` with `uv run python -m scripts.docs.build_pypi_readme`.

6. `docs/capabilities.md` L205-L207: replace "`nnx.interop.write_gguf` writes an NNx-tagged GGUF file. Stock llama.cpp, Ollama and LM Studio do not implement its architecture." with "`nnx.interop.write_gguf` writes an NNx-tagged GGUF file by default, which stock llama.cpp, Ollama and LM Studio do not implement, or llama.cpp's stock `llama` architecture with `architecture="llama"`." `docs/external-contracts.md` L28, last cell: replace "Stock llama.cpp, Ollama, and LM Studio execution remains explicitly unsupported because those runtimes do not implement `nnx_transformer`." with "Under `nnx_transformer`, stock llama.cpp, Ollama, and LM Studio execution is unsupported. Under `llama`, a PyTorch rebuild of llama.cpp's `llama` graph matches the network's logits; llama-cpp-python execution is tested only where it is installed."

   Examples 17 and 18, module docstrings: remove the "do not relabel" sentence so that neither file contains "relabel". The line ranges below hold it both at `747ac31` and after FIX-167, which rewrites only its second line.
   - `examples/17_export_transformer_to_gguf.py`: replace L11-L12 with
     ```
     inspection or with a runtime explicitly patched for NNx.
     ``write_gguf(..., architecture="llama")`` writes llama.cpp's stock ``llama``
     architecture instead (docs/gguf.md §5).
     ```
   - `examples/18_export_ollama_bundle.py`: replace L9-L10 with
     ```
     model. Use it for inspecting the bundle or developing a patched runtime.
     ``write_gguf(..., architecture="llama")`` writes llama.cpp's stock ``llama``
     architecture instead (docs/gguf.md §5).
     ```

7. `scripts/docs/api_reference_catalog.txt` L1063: `@api nnx.interop.gguf members=SUPPORTED_QUANTIZATIONS` → `@api nnx.interop.gguf members=SUPPORTED_QUANTIZATIONS,SUPPORTED_ARCHITECTURES`. Regenerate `docs/api.md`: `uv run python -m scripts.docs.build_api_reference`.

8. `CHANGELOG.md`, `[Unreleased]`:
   - `### Added` (L65):

     ```markdown
     - **Stock llama-architecture GGUF.** `write_gguf(..., architecture="llama")` writes llama.cpp's `llama` architecture: the same tensors (llama.cpp's `llama` RoPE rotates consecutive pairs, as `TransformerNN` does), plus `llama.vocab_size` and a token list padded with `[PAD<id>]` entries. The default stays `nnx_transformer`.
     ```
   - `### Changed` (L9):

     ```markdown
     - **`write_gguf` accepts only the `nnx_transformer` and `llama` architecture labels.** Any other label raises `ValueError` before anything is written, instead of writing a file no runtime implements.
     ```

**Worker setup.** Branch from `develop`. `uv sync --frozen --all-extras` installs torch and every extra the tests need (`gguf`, `tokenizers`).

## Acceptance criteria

- [ ] `test_a_llama_gguf_computes_the_network_under_llama_cpps_llama_graph`, parametrized over `tie_embeddings` in (True, False), with `rope_base=500.0`, `_nontrivial` weights and `quantization="F32"`: `general.architecture == "llama"`, `llama.vocab_size == 64`, `llama.attention.head_count_kv == 4`, 64 tokens whose last is `"[PAD63]"` with type 5, every tensor name is a `gguf.MODEL_TENSORS[gguf.MODEL_ARCH.LLAMA]` name, and `_llama_cpp_reference_logits(path, ids)` equals `net(ids)` within `atol=1e-4, rtol=1e-4` (measured 6.6e-7). Check: `uv run pytest tests/test_interop_gguf_writer.py -k llama_cpps_llama_graph`
- [ ] `test_the_reference_graph_tells_the_two_rope_layouts_apart`: on the same file, `_llama_cpp_reference_logits(path, ids, rope_type="neox")` differs from `net(ids)` by more than 1e-2 (measured 0.30). Check: `uv run pytest tests/test_interop_gguf_writer.py -k two_rope_layouts`
- [ ] `test_an_unknown_architecture_is_refused_before_anything_is_written`: `architecture="qwen2"` raises `ValueError` matching `Unknown architecture 'qwen2'; write_gguf writes one of \('nnx_transformer', 'llama'\)`, and `tmp_path / "out"` does not exist. Check: `uv run pytest tests/test_interop_gguf_writer.py -k unknown_architecture`
- [ ] `test_a_llama_gguf_refuses_a_tokenizer_larger_than_the_vocabulary`: a network with `vocab_size=8` and the 40-token test tokenizer raises `ValueError` matching "the network's vocab_size is 8". Check: `uv run pytest tests/test_interop_gguf_writer.py -k larger_than_the_vocabulary`
- [ ] `test_the_default_architecture_file_is_unchanged`: with the default label the file is still `nnx_transformer`, the token list has the tokenizer's 40 entries, and there is no `nnx_transformer.vocab_size` key. Check: `uv run pytest tests/test_interop_gguf_writer.py -k default_architecture_file`
- [ ] `test_llama_cpp_python_runs_a_llama_gguf_with_the_networks_logits` (step 3) is present and skips without `llama_cpp`; the PR description holds its local run. Check: `uv run pytest tests/test_interop_gguf_writer.py -k llama_cpp_python -rs`
- [ ] On `develop` with only the test file changed, the llama-graph (both cases), unknown-architecture and larger-than-vocabulary tests fail, and the rope-layout control and default-file tests pass. Check: `uv run pytest tests/test_interop_gguf_writer.py -k "llama_cpps_llama_graph or two_rope or unknown_architecture or larger_than_the_vocabulary or default_architecture_file"` reports 4 failed, 2 passed
- [ ] The whole GGUF and Ollama suites still pass. Check: `uv run pytest tests/test_interop_gguf_writer.py tests/test_imports.py`
- [ ] The "do not relabel" rule is gone from the docs, the docstring and the generated API page. Check: `grep -rn --include="*.py" --include="*.md" "Do not relabel\|split-half layout" docs/gguf.md docs/api.md src/nnx/interop | wc -l` prints 0 (5 on `develop`)
- [ ] Examples 17 and 18 no longer tell users not to relabel. Check: `grep -c "relabel" examples/17_export_transformer_to_gguf.py examples/18_export_ollama_bundle.py` prints 0 for each file
- [ ] README, `docs/index.md` and `PYPI_README.md` carry the new bullet. Check: `grep -c 'architecture="llama"' README.md docs/index.md PYPI_README.md` prints 1 for each
- [ ] `uv run ruff check src/ tests/ examples/ scripts/` and `uv run ruff format --check src/ tests/ examples/ scripts/` pass. Check: `uv run ruff check src/ tests/ examples/ scripts/ && uv run ruff format --check src/ tests/ examples/ scripts/`
- [ ] `uv run pyright --warnings` passes. Check: `uv run pyright --warnings`
- [ ] `docs/api.md` is regenerated and the docs build passes. Check: `uv run python -m scripts.docs.build_api_reference && uv run python -m scripts.docs.build_docs --check`
- [ ] Both CHANGELOG bullets of step 8 are under `[Unreleased]`. Check: `grep -n "Stock llama-architecture GGUF\|accepts only the" CHANGELOG.md`

## Evidence

| Location | What it shows |
|---|---|
| [writer.py L137-L162](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/interop/gguf/writer.py#L137-L162) | `write_gguf` signature; the "Do not relabel it llama" docstring |
| [writer.py L211-L214](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/interop/gguf/writer.py#L211-L214) | Label validation runs before `gguf` is imported |
| [writer.py L269-L287](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/interop/gguf/writer.py#L269-L287) | The llama.cpp keys and the `gpt2` / `default` tokenizer keys |
| [writer.py L320-L396](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/interop/gguf/writer.py#L320-L396) | `_Vocab`, `_tokenizer_vocab`, `_add_tokenizer_vocab`, token-type codes |
| [tensor_name_map.py L198-L296](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/interop/gguf/tensor_name_map.py#L198-L296) | The tensor names, already gguf-py's LLAMA names |
| [transformer_layers.py L116-L137](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/net/transformer_layers.py#L116-L137) | Consecutive-pair rotation = `LLAMA_ROPE_TYPE_NORM` |
| [docs/gguf.md L154-L167](https://github.com/thekaveh/NNx/blob/747ac31/docs/gguf.md#L154-L167) | §5, the rule this ticket replaces |
| [README.md L56](https://github.com/thekaveh/NNx/blob/747ac31/README.md#L56) | The runtime caveat (#905) |
| [docs/capabilities.md L205-L207](https://github.com/thekaveh/NNx/blob/747ac31/docs/capabilities.md#L205-L207) | Capability line |
| [docs/external-contracts.md L28](https://github.com/thekaveh/NNx/blob/747ac31/docs/external-contracts.md#L28) | GGUF contract row |
| [Roadmap report L560-L568](https://github.com/thekaveh/NNx/blob/173f95b/reports/NNx%20research%20and%20ecosystem%20roadmap.md#L560-L568) | The docs claim is wrong for llama.cpp; "Consequence for GGUF" |
| [Libraries note L473-L482](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/libraries_specialized_infra.md#L473-L482) | Opportunity 2: stock-llama GGUF mode |
| llama-cpp-python 0.3.38 sdist, vendored llama.cpp: `include/llama.h` L84-L91, `src/llama-model.cpp` `llama_model_rope_type`, `ggml/src/ggml-cpu/ops.cpp` `rotate_pairs`, `src/models/llama.cpp`, `conversion/base.py` `get_vocab_base` | NORM rope for `LLM_ARCH_LLAMA`; vocab-size key; `[PAD<id>]` padding |
| #255, #905, #1141, #885, #972 | The relabel rule; README caveat; index caveat; `_require_gguf`; quantization table |

## Scope

**In:** the `architecture` validation and `llama` branch in `write_gguf`, `SUPPORTED_ARCHITECTURES`, the tests, `docs/gguf.md` §5 and intro, the README / index / capabilities / external-contracts lines, the module docstrings of examples 17 and 18, the API catalog, the CHANGELOG bullets.

**Out:**
- Q8_0 / Q4_0 tensors: FEAT-176.
- `export_ollama_modelfile(..., architecture=...)`: the Ollama bundle keeps `nnx_transformer`; a follow-up ticket can forward the label once a stock Ollama run is tested.
- A byte-level tokenizer, or a `tokenizer.ggml.pre` that reproduces NNx's whitespace split in llama.cpp.
- A recorded `nnx.export_conformance` profile running llama-cpp-python, and a `gguf-run` extra or CI lane for it.
- Grouped-query attention (`head_count_kv < head_count`): FEAT-171.
- Rewriting §5 for the current label only: FIX-167 (replaced again here).

## Dependencies

**Blocked by:** none.
**Blocks:** FEAT-171, FEAT-176.
**Related:** #255, #885, #905, #1141, #972, #922 (FEAT-073: `write_gguf`'s partial file); FIX-167 (gguf.md §5), FEAT-174 (Hugging Face export), FEAT-171 (GQA export).
