---
id: FEAT-176
title: "[FEAT-176] Write Q8_0 and Q4_0 GGUF tensors"
labels: ["enhancement", "area: interoperability", "priority: P3", "roadmap: 2026-12-03"]
sources: ["PB Q14 QR-8", "code/post_b/09_gptq.out"]
depends_on: ["FEAT-175"]
related_issues: [972, 885]
status: READY
---

**Category:** Interoperability · **Priority:** P3 · **Size:** M · **Evidence:** read at `747ac31` (develop); re-checked at `a237f15`; measured in the roadmap study at `5235014`

## Summary

FEAT-176: `write_gguf` writes only F32, F16 and BF16 tensors and refuses `Q8_0` and `Q4_0` with an `ImportError` that sends the user to build llama.cpp's C++ `llama-quantize`. The `gguf` package NNx already uses has pure-Python Q8_0 and Q4_0 quantizers. This ticket writes both types directly, applying llama.cpp's per-tensor rules: norms stay F32, a row that is not whole 32-value blocks falls back to F16 with a warning, and a Q4_0 file keeps its head at Q8_0.

## Context

**What happens today.** The writer has one table of direct types, and lists `Q8_0` and `Q4_0` among the labels that need the C++ tool (`src/nnx/interop/gguf/writer.py` L54-L73):

```python
_QUANTIZATIONS: dict[str, tuple[torch.dtype, str]] = {
    "F32": (torch.float32, "ALL_F32"),
    "F16": (torch.float16, "MOSTLY_F16"),
    "BF16": (torch.bfloat16, "MOSTLY_BF16"),
}
SUPPORTED_QUANTIZATIONS: tuple[str, ...] = tuple(_QUANTIZATIONS)

# Quantizations that exist in the GGUF format but require the C++
# ``llama-quantize`` post-pass. We list them so the error message can
# tell the user which one they asked for and point at the install.
_NEEDS_LLAMA_QUANTIZE: frozenset[str] = frozenset(
    {
        "Q8_0",
        ...
        "Q4_0",
```

The research script `code/post_b/09_gptq.py` measured it: `[NNx write_gguf Q4_0] refused: ImportError: Quantization 'Q4_0' requires the C++ llama-quantize binary`. In the same run, `gguf.quants` packed a Q4_0 weight into 46,080 bytes instead of 327,680 bytes at fp32 (7.11x smaller), and dequantizing the packed bytes gave back the quantized weight exactly (`max|gguf.dequantize(packed) - GPTQ weight| = 0.00e+00`).

**What gguf-py 0.19.0 provides** (the `gguf-write` extra pins `gguf>=0.19.0`; `uv.lock` has 0.19.0):
- `gguf.quants.quantize(array, qtype)` returns the packed `uint8` blocks for `Q8_0` and `Q4_0`. `gguf.quants.dequantize(data, qtype)` reverses it. `GGUFWriter.add_tensor(name, packed, raw_dtype=qtype)` stores packed data and records the logical shape.
- A block covers 32 consecutive values of a row (the last NumPy axis). `quantize` raises `gguf.QuantError` when a row length is not a multiple of 32.
- Q6_K, Q4_K_M and the other K-quants are not implemented in Python; they stay with `llama-quantize`.

**What llama.cpp does with the same types** (read in the llama.cpp source vendored in llama-cpp-python 0.3.38):
- Its converter (`conversion/base.py`, L1595-L1650) keeps norms and other 1-D tensors F32, quantizes every matrix to the file type, and, when `gguf.quants.quantize` raises `QuantError`, logs "falling back to F16" and writes that tensor as F16.
- `llama-quantize` (`src/llama-quant.cpp`) writes the head (`output.weight`, or `token_embd.weight` when there is no `output.weight`) as Q6_K, or as Q8_0 when its row is not a multiple of 256 (L580-L600). A 32-block type whose row does not fit becomes F16 (L494-L500).

This ticket follows those rules. One difference: gguf-py cannot write Q6_K, so a Q4_0 file writes its head as Q8_0, one step more precise than `llama-quantize` would for a head whose row is a multiple of 256.

**Why it matters.** Q8_0 halves an F16 file and Q4_0 roughly quarters it. Today a user must build llama.cpp from source to get either. With FEAT-175's `architecture="llama"`, a Q8_0 or Q4_0 file runs in stock llama.cpp without any C++ build on the export side. The roadmap study ([reports/NNx research and ecosystem roadmap.md](https://github.com/thekaveh/NNx/blob/173f95b/reports/NNx%20research%20and%20ecosystem%20roadmap.md)) lists this as QR-8 in its post-training research note.

**Departures from the study.** The study's QR-8 also lists Q4_1, Q5_0, Q5_1, TQ1_0, TQ2_0 and MXFP4, a lossless path for already-quantized `QuantizedLinear` layers, and a refusal for rows that are not whole blocks. This ticket covers only Q8_0 and Q4_0 (the plan's scope); `QuantizedLinear` does not exist at `747ac31`. It falls back to F16 with a warning instead of refusing, because both llama.cpp tools do that and NNx's own small test networks have 85-value feed-forward rows. A refusal would make them unexportable.

**History.** #972 (FEAT-123, closed) introduced the `_QUANTIZATIONS` table and `general.file_type` from it; this ticket adds a second table beside it. #885 (FIX-128, open) moves `_require_gguf` to `nnx._optional.require`; this ticket does not touch `_require_gguf`.

**Background for the worker.**
- **GGUF tensor types** (from the ggml library behind llama.cpp, repo `ggml-org/llama.cpp`): each tensor in a `.gguf` file has its own type. F32, F16 and BF16 are plain floats. `Q8_0` stores each block of 32 values as one F16 scale plus 32 signed 8-bit integers (34 bytes). `Q4_0` stores one F16 scale plus 32 4-bit integers (18 bytes). Values are rebuilt as `scale * integer`.
- **`general.file_type`:** a header key naming the file's main type (`gguf.LlamaFileType.MOSTLY_Q8_0` = 7, `MOSTLY_Q4_0` = 2). Individual tensors can still use other types.
- **Row:** for a weight of shape `(out_features, in_features)`, a row is one output's `in_features` values. Blocks never span two rows.
- **Head:** the matrix that turns the final hidden state into vocabulary logits. In NNx it is `output.weight` (untied) or `token_embd.weight` when `tie_embeddings=True` (the embedding is reused as the head). llama.cpp keeps the head more precise because errors there reach every logit directly.
- **`map_tensors(net)`** (`tensor_name_map.py`) returns every GGUF tensor as a float32 NumPy array; the writer then casts or quantizes it.
- **`_warn_at_user_frame(message, category)`** (`src/nnx/_warnings.py` once FEAT-082 (#931) has moved it out of `nn/callbacks.py`): NNx's warning helper. It attributes the warning to the first caller frame outside `nnx` and uses a fresh warning registry per call, so the warning points at the user's `write_gguf` call and shows on every export; NNx code uses it instead of `warnings.warn(..., stacklevel=...)`.
- **FEAT-175** adds `architecture="llama"`, `_llama_cpp_reference_logits`, `_nontrivial` and `_llama_tokens` to the test module; this ticket reuses them.

**Proposal.**

All edits are in `src/nnx/interop/gguf/writer.py` unless named otherwise. Line numbers are `develop` at `747ac31`; FEAT-175 shifts them by a few lines, so locate each anchor by its text.

1. Add `import numpy as np` on its own line directly above `import torch` (L34), in the same import group, and `from ..._warnings import _warn_at_user_frame` on its own line directly above `from .tensor_name_map import map_tensors` (L37). FEAT-082 (#931) creates `src/nnx/_warnings.py`; it imports only the standard library, so this module-top import adds no cycle.

2. Replace `SUPPORTED_QUANTIZATIONS: tuple[str, ...] = tuple(_QUANTIZATIONS)` (L60) with:

   ```python
   # Block quantizations gguf-py writes in pure Python (gguf.quants.quantize), each with its
   # gguf.LlamaFileType member. A block holds 32 consecutive values of a row.
   _BLOCK_QUANTIZATIONS: dict[str, str] = {"Q8_0": "MOSTLY_Q8_0", "Q4_0": "MOSTLY_Q4_0"}
   _BLOCK_SIZE = 32
   SUPPORTED_QUANTIZATIONS: tuple[str, ...] = (*_QUANTIZATIONS, *_BLOCK_QUANTIZATIONS)
   ```

3. In `_NEEDS_LLAMA_QUANTIZE` (L65-L87), delete the `"Q8_0",` and `"Q4_0",` lines.

4. In `_validate_quantization` (L108-L134):
   - In the `ImportError` text, `"(NNx's GGUF writer is pure-Python and only supports F32 / F16 / BF16 "` → `"(NNx's GGUF writer is pure-Python and only supports F32 / F16 / BF16 / Q8_0 / Q4_0 "`.
   - In the `ValueError` text, `f"{SUPPORTED_QUANTIZATIONS}. Sub-F16 quantizations require the C++ "` → `f"{SUPPORTED_QUANTIZATIONS}. The other llama.cpp quantizations require the C++ "`.

5. In `write_gguf`:
   1. Directly above `with _atomic_io.partial_file(out_path) as partial:` add `fallback: list[str] = []`. (FEAT-073 (#922) lands first and puts that line in place of `partial = _reserve_partial(out_path)` / `try:`, L249-L250 at `a237f15`; the block below it keeps its indentation.)
   2. Replace `writer.add_file_type(int(getattr(gguf.LlamaFileType, _QUANTIZATIONS[quantization][1])))` (L263) with:

      ```python
                  file_type = _BLOCK_QUANTIZATIONS.get(quantization) or _QUANTIZATIONS[quantization][1]
                  writer.add_file_type(int(getattr(gguf.LlamaFileType, file_type)))
      ```
   3. Replace the `# ---------- tensors ----------` section (L289-L304, up to but not including `# ---------- flush ----------`) with the existing loop moved under an `else:` branch:

      ```python
                  # ---------- tensors ----------
                  if quantization in _BLOCK_QUANTIZATIONS:
                      fallback = _add_block_quantized_tensors(writer, gguf, tensors, quantization, params.tie_embeddings)
                  else:
                      target_dtype = _QUANTIZATIONS[quantization][0]
                      for name, arr in tensors.items():
                          # The map returns numpy arrays already in F32. Cast via torch
                          # so we get a single code path for F16 / BF16 / F32 (numpy
                          # doesn't have a native bfloat16 dtype; torch + ml_dtypes is
                          # how the upstream gguf package handles it).
                          t = torch.from_numpy(arr).to(target_dtype)
                          if target_dtype == torch.bfloat16:
                              # GGUFWriter accepts bfloat16 via numpy when the user
                              # passes raw_dtype=BF16; we route through that contract
                              # because numpy proper has no bfloat16 scalar.
                              np_arr = t.view(torch.uint16).numpy()
                              writer.add_tensor(name, np_arr, raw_dtype=gguf.GGMLQuantizationType.BF16)
                          else:
                              writer.add_tensor(name, t.numpy())

      ```
   4. Replace the blank line plus `return out_path` at the end of `write_gguf` (L316-L317) with a warning issued only after the file is committed:

      ```python
          if fallback:
              _warn_at_user_frame(
                  f"write_gguf(quantization={quantization!r}) wrote {', '.join(fallback)} as F16: "
                  f"{'its rows are' if len(fallback) == 1 else 'their rows are'} not a multiple of the "
                  f"{_BLOCK_SIZE}-value {quantization} block. Choose d_model and ffn_mult so every "
                  f"weight row length is a multiple of {_BLOCK_SIZE} to quantize every matrix.",
                  UserWarning,
              )
          return out_path
      ```
   5. Add two helpers after `write_gguf`, before `class _Vocab`:

      ```python
      def _block_tensor_type(name: str, arr: np.ndarray, quantization: str, tie_embeddings: bool) -> str:
          """The type one tensor is written with under a block quantization (follows llama.cpp's rules)."""
          if arr.ndim <= 1 or name.endswith("_norm.weight"):
              return "F32"  # norms and other vectors stay F32, as llama.cpp's converter keeps them
          if arr.shape[-1] % _BLOCK_SIZE:
              return "F16"  # a row that is not whole blocks: llama.cpp's converter and llama-quantize fall back to F16
          head = name == "output.weight" or (tie_embeddings and name == "token_embd.weight")
          if quantization == "Q4_0" and head:
              # llama-quantize writes the head as Q6_K (Q8_0 for rows not a multiple of 256); gguf-py has no Q6_K.
              return "Q8_0"
          return quantization


      def _add_block_quantized_tensors(
          writer: Any, gguf: Any, tensors: dict[str, np.ndarray], quantization: str, tie_embeddings: bool
      ) -> list[str]:
          """Add every tensor of a Q8_0 / Q4_0 file; return the names of the matrices written as F16."""
          fallback: list[str] = []
          for name, arr in tensors.items():
              kind = _block_tensor_type(name, arr, quantization, tie_embeddings)
              if kind == "F32":
                  writer.add_tensor(name, arr)
              elif kind == "F16":
                  fallback.append(name)
                  writer.add_tensor(name, arr.astype(np.float16))
              else:
                  qtype = getattr(gguf.GGMLQuantizationType, kind)
                  writer.add_tensor(name, gguf.quants.quantize(arr, qtype), raw_dtype=qtype)
          return fallback
      ```

6. Docstrings:
   - `write_gguf`, the `quantization:` entry (L163-L165) becomes:

     ```
             quantization: One of ``"F32"``, ``"F16"``, ``"BF16"``, ``"Q8_0"``,
                 ``"Q4_0"``. Under Q8_0 / Q4_0, norms stay F32; a matrix whose
                 rows are not a multiple of 32 values is written as F16 and named
                 in a ``UserWarning``; a Q4_0 file writes its head
                 (``output.weight``, or the tied ``token_embd.weight``) as Q8_0.
                 Other llama.cpp quantizations require the C++
                 ``llama-quantize`` binary — see the ``ImportError`` message for
                 the shell-out recipe.
     ```
   - Module docstring, the two quantization bullets (L10-L17) become:

     ```
     * **F32 / F16 / BF16** — handled directly here via ``GGUFWriter``.
       The numpy array's dtype determines the on-disk storage; GGUFWriter
       records the matching ``GGMLQuantizationType`` in the tensor header.
     * **Q8_0 / Q4_0** — quantized here with ``gguf.quants.quantize``
       (pure Python), following llama.cpp's per-tensor rules.
     * **K-quants and the rest** (Q4_K_M, Q5_K_M, Q6_K, IQ4_XS, ...) require
       the C++ ``llama-quantize`` binary because the k-quant codebook
       generation is not implemented in pure Python. We raise a clear
       ImportError pointing at an official llama.cpp source build and the
       two-step shell-out path.
     ```
   - `src/nnx/interop/gguf/__init__.py` L10-L17: "at F32 / F16 / BF16. Sub-F16 quantization (Q4_K_M etc.)" → "at F32 / F16 / BF16 / Q8_0 / Q4_0. K-quants (Q4_K_M etc.)", and "``write_gguf`` writes natively: ``('F32', 'F16', 'BF16')``. Sub-F16 types route through ``llama-quantize`` instead." → "``write_gguf`` writes natively: ``('F32', 'F16', 'BF16', 'Q8_0', 'Q4_0')``. Other llama.cpp types route through ``llama-quantize`` instead."

7. Tests in `tests/test_interop_gguf_writer.py`:
   1. Make both readers of stored tensors dequantize, so they read Q8_0 / Q4_0 files. In `_rebuilt_from_gguf` (L882-L913) replace

      ```python
          stored = {t.name: torch.from_numpy(np.array(t.data)) for t in gguf.GGUFReader(str(path)).tensors}
      ```
      with

      ```python
          stored = {
              t.name: torch.from_numpy(np.array(gguf.quants.dequantize(t.data, t.tensor_type), dtype=np.float32))
              for t in gguf.GGUFReader(str(path)).tensors
          }
      ```
      and in FEAT-175's `_llama_cpp_reference_logits` replace the `w = {…}` comprehension with

      ```python
          w = {
              t.name: torch.from_numpy(np.array(gguf.quants.dequantize(t.data, t.tensor_type), dtype=np.float32)).reshape(
                  [int(d) for d in reversed(t.shape)]
              )
              for t in reader.tensors
          }
      ```
      (`dequantize` returns F32 data unchanged and widens F16, so the existing tests keep their values.)
   2. Append:

      ```python
      # -------------------- Q8_0 / Q4_0 --------------------


      def _block_friendly_transformer(*, tie_embeddings: bool = True) -> TransformerNN:
          """Every weight row is a multiple of 32 values: d_model 96, SwiGLU hidden int(2 * 4 * 96 / 3) = 256."""
          import torch

          torch.manual_seed(0)
          params = NNTransformerParams(
              input_dim=64,
              output_dim=64,
              dropout_prob=0.0,
              vocab_size=64,
              n_layers=2,
              n_heads=4,
              d_model=96,
              ffn_mult=4,
              max_seq_len=16,
              tie_embeddings=tie_embeddings,
          )
          return TransformerNN(params=params).eval()


      def _dequantized(path) -> dict:
          import gguf
          import numpy as np

          out = {}
          for t in gguf.GGUFReader(str(path)).tensors:
              shape = [int(d) for d in reversed(t.shape)]
              out[t.name] = (t.tensor_type.name, np.asarray(gguf.quants.dequantize(t.data, t.tensor_type)).reshape(shape))
          return out


      @pytest.mark.parametrize("quantization", ["Q8_0", "Q4_0"])
      @pytest.mark.parametrize("tie_embeddings", [True, False])
      def test_block_quantizations_follow_llama_cpps_per_tensor_rules(tmp_path, quantization, tie_embeddings):
          import warnings

          import gguf
          import numpy as np

          from nnx.interop.gguf import write_gguf
          from nnx.interop.gguf.tensor_name_map import map_tensors

          net = _block_friendly_transformer(tie_embeddings=tie_embeddings)
          with warnings.catch_warnings():
              warnings.simplefilter("error")
              path = write_gguf(net, _tiny_tokenizer(tmp_path), tmp_path / "model.gguf", quantization=quantization)
          reader = gguf.GGUFReader(path)
          assert reader.get_field("general.file_type").contents() == int(
              getattr(gguf.LlamaFileType, f"MOSTLY_{quantization}")
          )
          stored = _dequantized(path)
          head = "token_embd.weight" if tie_embeddings else "output.weight"
          for name, original in map_tensors(net).items():
              kind, values = stored[name]
              if name.endswith("_norm.weight"):
                  assert kind == "F32"
                  assert np.array_equal(values, original)
                  continue
              expected = "Q8_0" if (quantization == "Q4_0" and name == head) else quantization
              assert kind == expected, name
              qtype = getattr(gguf.GGMLQuantizationType, expected)
              assert np.array_equal(values, gguf.quants.dequantize(gguf.quants.quantize(original, qtype), qtype))


      @pytest.mark.parametrize("quantization", ["Q8_0", "Q4_0"])
      def test_a_row_that_is_not_a_whole_number_of_blocks_is_written_as_f16_with_a_warning(tmp_path, quantization):
          import numpy as np

          from nnx.interop.gguf import write_gguf
          from nnx.interop.gguf.tensor_name_map import map_tensors

          net = _tiny_transformer()  # d_model 32: ffn_down rows hold int(2 * 4 * 32 / 3) = 85 values
          expected = (
              rf"write_gguf\(quantization='{quantization}'\) wrote blk\.0\.ffn_down\.weight, blk\.1\.ffn_down\.weight as F16"
          )
          with pytest.warns(UserWarning, match=expected):
              path = write_gguf(net, _tiny_tokenizer(tmp_path), tmp_path / "model.gguf", quantization=quantization)
          stored = _dequantized(path)
          assert stored["blk.0.ffn_down.weight"][0] == "F16"
          original = map_tensors(net)["blk.0.ffn_down.weight"]
          assert np.array_equal(stored["blk.0.ffn_down.weight"][1], original.astype(np.float16).astype(np.float32))


      @pytest.mark.parametrize("quantization", ["Q8_0", "Q4_0"])
      @pytest.mark.parametrize("tie_embeddings", [True, False])
      def test_llama_cpps_graph_on_a_block_quantized_file_computes_the_stored_weights(tmp_path, quantization, tie_embeddings):
          import torch

          from nnx.interop.gguf import write_gguf

          net = _block_friendly_transformer(tie_embeddings=tie_embeddings)
          path = write_gguf(
              net, _tiny_tokenizer(tmp_path), tmp_path / "model.gguf", architecture="llama", quantization=quantization
          )
          ids = _llama_tokens(2)
          with torch.no_grad():
              expected = _rebuilt_from_gguf(path, net.params)(ids)
          assert torch.allclose(_llama_cpp_reference_logits(path, ids), expected, atol=1e-4, rtol=1e-4)
      ```

8. Docs:
   - `docs/gguf.md` §2 table: the `write_gguf` row's "F16, F32, and BF16 are written directly." → "F16, F32, BF16, Q8_0 and Q4_0 are written directly."; the `SUPPORTED_QUANTIZATIONS` row → `Direct writer modes: ("F32", "F16", "BF16", "Q8_0", "Q4_0").`
   - `docs/gguf.md` §4: replace the table (L133-L136) with

     ```markdown
     | Label | Path |
     |---|---|
     | `F32` / `F16` / `BF16` | Written directly with the Python `gguf` package. |
     | `Q8_0` / `Q4_0` | Quantized directly with `gguf.quants`, tensor by tensor (below). |
     | `Q6_K` / `Q5_K_M` / `Q4_K_M` / other llama.cpp modes | Write F16 first, then use a compatible `llama-quantize` binary. |

     Under `Q8_0` and `Q4_0` the writer follows llama.cpp's converter and
     `llama-quantize`:

     | Tensor | Written as |
     |---|---|
     | Norm weights (`*_norm.weight`) | F32 |
     | A matrix whose rows are not a multiple of 32 values | F16, named in a `UserWarning` |
     | The head (`output.weight`, or the tied `token_embd.weight`) in a `Q4_0` file | Q8_0 (`llama-quantize` would use Q6_K, which the Python package cannot write) |
     | Every other matrix | The requested type |

     A block holds 32 values of one row, so choose `d_model` and `ffn_mult`
     so that `d_model` and the feed-forward width `int(2 * ffn_mult * d_model / 3)`
     are multiples of 32 (for example `d_model=96, ffn_mult=4` gives 256).
     ```
     and in the paragraph after the build commands replace "`write_gguf(..., quantization="Q4_K_M")`" with "`write_gguf(..., quantization="Q4_K_M")` (or any label outside `SUPPORTED_QUANTIZATIONS`)".
   - `examples/17_export_transformer_to_gguf.py` L90 (L91 after FEAT-175): `` "\n[gguf] For Q4_K_M / Q5_K_M / Q8_0 quantization, build `llama-quantize`\n" `` → `` "\n[gguf] Q8_0 and Q4_0 are written directly; for Q4_K_M / Q5_K_M / Q6_K, build `llama-quantize`\n" ``.
   - Regenerate `docs/api.md`: `uv run python -m scripts.docs.build_api_reference`.

9. `CHANGELOG.md`, `[Unreleased]` → `### Added` (L65):

   ```markdown
   - **Q8_0 and Q4_0 GGUF export.** `write_gguf(..., quantization="Q8_0")` and `"Q4_0"` quantize in Python with the `gguf` package instead of raising `ImportError`. Norms stay F32, a matrix whose rows are not whole 32-value blocks is written as F16 with a warning, and a Q4_0 file keeps its head at Q8_0, as llama.cpp's own tools do. K-quants still need `llama-quantize`.
   ```

**Worker setup.** Branch from `develop` after FEAT-175, FEAT-073 (#922) and FEAT-082 (#931) have merged. `uv sync --frozen --all-extras` installs `gguf` 0.19.0 and `tokenizers`.

## Acceptance criteria

- [ ] `test_block_quantizations_follow_llama_cpps_per_tensor_rules` (Q8_0 and Q4_0 × tied and untied): no warning; `general.file_type` is `MOSTLY_Q8_0` (7) or `MOSTLY_Q4_0` (2); norms are F32 and bit-identical; every other tensor has the requested type (the Q4_0 head is Q8_0) and dequantizes to exactly `dequantize(quantize(original))`. Check: `uv run pytest tests/test_interop_gguf_writer.py -k per_tensor_rules`
- [ ] `test_a_row_that_is_not_a_whole_number_of_blocks_is_written_as_f16_with_a_warning`: the 32-wide test network (85-value `ffn_down` rows) warns naming `blk.0.ffn_down.weight, blk.1.ffn_down.weight`, and those tensors are F16 copies of the originals. Check: `uv run pytest tests/test_interop_gguf_writer.py -k whole_number_of_blocks`
- [ ] `test_llama_cpps_graph_on_a_block_quantized_file_computes_the_stored_weights`: FEAT-175's reference of llama.cpp's `llama` graph, run on a `architecture="llama"` Q8_0 / Q4_0 file, equals a `TransformerNN` loaded with the file's dequantized weights within `atol=1e-4, rtol=1e-4`. Check: `uv run pytest tests/test_interop_gguf_writer.py -k block_quantized_file`
- [ ] On the FEAT-175 branch with only the test file changed, those 10 new test cases fail (`Q8_0` and `Q4_0` raise `ImportError`). Check: `uv run pytest tests/test_interop_gguf_writer.py -k "per_tensor_rules or whole_number_of_blocks or block_quantized_file"` reports 10 failed
- [ ] `Q4_K_M` still raises the `llama-quantize` `ImportError` and an unknown label the `ValueError`. Check: `uv run pytest tests/test_interop_gguf_writer.py -k "subq8 or unknown_quantization or quantization_label"`
- [ ] The whole GGUF suite and the imports test pass. Check: `uv run pytest tests/test_interop_gguf_writer.py tests/test_imports.py`
- [ ] `SUPPORTED_QUANTIZATIONS` lists the two new types. Check: `uv run python -c "from nnx.interop.gguf import SUPPORTED_QUANTIZATIONS as s; assert s == ('F32', 'F16', 'BF16', 'Q8_0', 'Q4_0'), s"`
- [ ] The example still imports. Check: `uv run pytest tests/test_examples_smoke.py -k 17_export_transformer_to_gguf`
- [ ] `uv run ruff check src/ tests/ examples/ scripts/` and `uv run ruff format --check src/ tests/ examples/ scripts/` pass. Check: `uv run ruff check src/ tests/ examples/ scripts/ && uv run ruff format --check src/ tests/ examples/ scripts/`
- [ ] `uv run pyright --warnings` passes. Check: `uv run pyright --warnings`
- [ ] `docs/api.md` is regenerated and the docs build passes. Check: `uv run python -m scripts.docs.build_api_reference && uv run python -m scripts.docs.build_docs --check`
- [ ] The CHANGELOG bullet of step 9 is under `[Unreleased]` → `### Added`. Check: `grep -n "Q8_0 and Q4_0 GGUF export" CHANGELOG.md`

## Evidence

| Location | What it shows |
|---|---|
| [writer.py L8-L17](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/interop/gguf/writer.py#L8-L17) | Module docstring: "Q8_0 and below … require the C++ llama-quantize binary" |
| [writer.py L50-L87](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/interop/gguf/writer.py#L50-L87) | `_QUANTIZATIONS`, `SUPPORTED_QUANTIZATIONS`, `_NEEDS_LLAMA_QUANTIZE` with Q8_0 and Q4_0 |
| [writer.py L108-L134](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/interop/gguf/writer.py#L108-L134) | `_validate_quantization` and its two messages |
| [writer.py L163-L165](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/interop/gguf/writer.py#L163-L165) | `quantization` docstring |
| [writer.py L249-L317](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/interop/gguf/writer.py#L249-L317) | `general.file_type`, the float-only tensor loop, commit |
| [gguf/__init__.py L10-L17](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/interop/gguf/__init__.py#L10-L17) | Package docstring |
| [docs/gguf.md L29-L35](https://github.com/thekaveh/NNx/blob/747ac31/docs/gguf.md#L29-L35), [L131-L152](https://github.com/thekaveh/NNx/blob/747ac31/docs/gguf.md#L131-L152) | Public-surface table; §4 Quantization |
| [examples/17 L88-L92](https://github.com/thekaveh/NNx/blob/747ac31/examples/17_export_transformer_to_gguf.py#L88-L92) | The example's quantization pointer |
| [tests/test_interop_gguf_writer.py L882-L913](https://github.com/thekaveh/NNx/blob/747ac31/tests/test_interop_gguf_writer.py#L882-L913) | `_rebuilt_from_gguf` reads raw `t.data` |
| [Post-training note QR-8, L955-L966](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_posttraining_b.md#L955-L966) | The proposal this ticket narrows |
| [09_gptq.out](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/post_b/09_gptq.out) | Q4_0 refused today; packed Q4_0 is 7.11x smaller and dequantizes exactly |
| llama-cpp-python 0.3.38 sdist, vendored llama.cpp: `conversion/base.py` L1595-L1650, `src/llama-quant.cpp` L480-L500 and L580-L600 | F32 norms; F16 on `QuantError`; head as Q6_K / Q8_0; F16 for a 32-block row that does not fit |
| #972, #885 | Quantization table; `_require_gguf` refactor |

## Scope

**In:** Q8_0 and Q4_0 in `write_gguf` (and therefore in `export_ollama_modelfile`, which forwards `quantization`), the per-tensor rules, the F16 fallback warning, the tests, the docstrings, `docs/gguf.md`, the example text, the CHANGELOG bullet.

**Out:**
- Q4_1, Q5_0, Q5_1, TQ1_0, TQ2_0, MXFP4 and K-quants.
- Writing already-quantized weights losslessly from a `QuantizedLinear` (it does not exist at `747ac31`; FEAT-195 adds it).
- A command-line flag or per-tensor override of the rules.
- Running the quantized file in llama-cpp-python (FEAT-175's opt-in test covers F32 only).

## Dependencies

**Blocked by:** FEAT-175 (`architecture="llama"` and its test helpers `_llama_cpp_reference_logits`, `_nontrivial`, `_llama_tokens`), FEAT-073 (#922) (it rewrites `write_gguf`'s partial-file block, step 5.1's anchor), FEAT-082 (#931) (it moves `_warn_at_user_frame`, which step 5.4 calls, to `nnx._warnings`).
**Blocks:** none.
**Related:** #972, #885; FEAT-195 (QuantizedLinear), FEAT-197 (GPTQ).
