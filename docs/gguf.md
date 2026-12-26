# 10. Experimental GGUF export

NNx can serialize `TransformerNN` weights and tokenizer metadata into a
[GGUF](https://github.com/ggerganov/ggml/blob/master/docs/gguf.md) container.
The writer is useful for inspecting the model with GGUF tooling, archiving a
self-describing artifact, or handing it to a runtime explicitly patched for
NNx.

This support is experimental. By default NNx writes `general.architecture = "nnx_transformer"`, which stock llama.cpp, Ollama, and LM Studio do not implement; `architecture="llama"` writes llama.cpp's stock `llama` architecture (§5). A structurally valid GGUF file is not automatically
an executable model for every GGUF consumer.

## 1. Install

Install the upstream Python GGUF writer with the optional extra:

```bash
pip install "thekaveh-nnx[gguf-write]"
```

The extra provides `gguf>=0.19.0`. Language-model examples also need the `lm`
extra for the Hugging Face `tokenizers` package:

```bash
pip install "thekaveh-nnx[gguf-write,lm]"
```

## 2. Public surface

| Symbol | Notes |
|---|---|
| `nnx.interop.write_gguf` | Write a `.gguf`, NNx-tagged by default or as `llama` (§5), from a `TransformerNN` and tokenizer. F16, F32, BF16, Q8_0 and Q4_0 are written directly. |
| `nnx.interop.export_ollama_modelfile` | Generate `model.gguf` plus a syntactically valid Modelfile. This does not add stock Ollama runtime support. |
| `nnx.interop.gguf.SUPPORTED_QUANTIZATIONS` | Direct writer modes: `("F32", "F16", "BF16", "Q8_0", "Q4_0")`. |
| `nnx.interop.gguf.SUPPORTED_ARCHITECTURES` | `("nnx_transformer", "llama")`; see §5. |

## 3. Write and inspect a GGUF

```python
from nnx.interop import write_gguf

# `net` is a trained TransformerNN and `tokenizer` is its matching
# NNTokenizerParams.
write_gguf(net, tokenizer, "out/model.gguf")  # F16 by default
```

NNx records model dimensions, RoPE and normalization metadata, tokenizer
metadata, and stable tensor names. The fused QKV projection is split into
`attn_q`, `attn_k`, and `attn_v`; SwiGLU projections are similarly mapped to
separate gate, up, and down tensors.
With grouped-query attention (`NNTransformerParams(n_kv_heads=k)`), `attn_k` and `attn_v` hold `k` heads and `head_count_kv` records `k`.

The writer reads each module's stored weight; it does not call the module.
Bake or remove forward-pre-hook reparameterizations before exporting, and
export a tied net whose head or embedding is parametrized as an untied copy:

- An unbaked prune mask (`magnitude_prune(bake=False)` or a
  `torch.nn.utils.prune` method) recomputes `.weight` from `weight_orig` and
  `weight_mask` only when the module is called. After a `load_state_dict` or
  an optimizer step, the stored weight is stale. A masked tied `lm_head` has
  no GGUF slot of its own, because `token_embd` holds the unmasked embedding.
  Bake the masks with `torch.nn.utils.prune.remove`, or prune with
  `magnitude_prune(bake=True)`.
- The legacy `torch.nn.utils.weight_norm` and `spectral_norm` hooks have the
  same problem. Remove them with `torch.nn.utils.remove_weight_norm` /
  `remove_spectral_norm`, or use the `torch.nn.utils.parametrizations` forms,
  which compute the weight on every read. Export a `spectral_norm`
  parametrization in eval mode: in training mode, each read takes one more
  power-iteration step. A norm on a tied `lm_head` unties it, removed or
  parametrized: export an untied copy (next item).
- With tied embeddings (`tie_embeddings=True`, the default), the `lm_head`
  has no GGUF slot of its own. Readers take it from `token_embd`, and no
  `output.weight` is written. The head must therefore still read the
  embedding's weight.
- A `torch.nn.utils.parametrize` parametrization on the `lm_head` or
  `tok_embed` weight computes that module's weight. The other module still
  reads the raw tensor, so the two can disagree.
- An `lm_head.weight` reassigned to another tensor is refused when its values
  differ from the embedding's. So is a head left untied by
  `remove_parametrizations` with different values. The file would drop the
  head's weight.
- A distinct tensor with the embedding's exact values exports, as
  `load_state_dict(assign=True)` leaves it.
- To keep the outputs the model computes, export an untied copy (below).
  Removing a parametrization and re-tying the head
  (`net.lm_head.weight = net.tok_embed.weight`) also exports. It keeps only
  one of the two weights, so the exported model's outputs change.
- An untied model exports a parametrized head or embedding as its forward
  reads it.

`write_gguf` and `export_ollama_modelfile` refuse such a hook on any module,
and a tied head that no longer reads the embedding's weight, with a
`TypeError` that names the affected tensors and the fix.
They also refuse PEFT adapters, factorized projections and any `state_dict`
entry that no GGUF tensor carries (an auxiliary head, a `logit_scale`, a bias);
the `TypeError` names every such key. Remove the entry from the network before
exporting. A kept prune mask (a `MaskedLinear` from `keep_mask=True` or
`nnx.prune.keep_masks`) is refused with a `TypeError` that names the layers:
call `nnx.prune.bake_masks(model)` on the `NNModel` first. A model from
`nnx.quantize_int8` is refused the same way, because its weights are torchao
tensors. Export the float model, with `quantization="Q8_0"` for 8-bit weights
(§4). A refused export
writes no `.gguf`, `model.gguf` or Modelfile.

They also refuse a `TransformerNN` built with an `NNTransformerParams`
option that GGUF has no key or tensor for, with a `TypeError` naming the
option. Save such a model with `NNModel.save_pretrained` instead:

- `causal=False` (a bidirectional net).
- `qk_norm=True` (no QK-norm tensors).
- `attn_gate="elementwise"` or `"headwise"` (no attention-gate tensor).
- `norm="dyt"` (llama.cpp applies RMSNorm; there is no DyT `alpha` or `bias` tensor).

An untied copy of a tied net holds both of its weights, so its file computes
what the net computes. Copy in the weights the net's forward reads (a
parametrized module's `.weight` is the computed one). The weights of `net` are not changed, and the snippet's `net.eval()` switches its mode. Remove a legacy norm, and bake a prune mask, first.

```python
import operator

import torch

from nnx import NNTransformerParams, TransformerNN
from nnx.interop import write_gguf

net.eval()  # a spectral_norm parametrization steps on each read in training mode
untied = TransformerNN(
    params=NNTransformerParams.from_state({**net.params.state(), "tie_embeddings": False})
)
with torch.no_grad():
    for name, tensor in untied.state_dict().items():
        tensor.copy_(operator.attrgetter(name)(net))
write_gguf(untied, tokenizer, "out/model.gguf")  # output.weight holds the head
```

The upstream Python reader can inspect the resulting container:

```python
import gguf

reader = gguf.GGUFReader("out/model.gguf")
print(reader.get_field("general.architecture").contents())
print(len(reader.tensors))
```

## 4. Quantization

| Label | Path |
|---|---|
| `F32` / `F16` / `BF16` | Written directly with the Python `gguf` package. |
| `Q8_0` / `Q4_0` | Quantized directly with `gguf.quants`, tensor by tensor (below). |
| `Q6_K` / `Q5_K_M` / `Q4_K_M` / other llama.cpp modes | Write F16 first, then use a compatible `llama-quantize` binary. |

In every mode, norm weights (`*_norm.weight`) and any other 1-D tensor are
written as F32, as llama.cpp's converter writes them: llama.cpp's CPU backend
has no F16 or BF16 case for the norm multiply and aborts on such a file.
`general.file_type` still names the requested mode.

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

Build the official llama.cpp tools from source to obtain `llama-quantize`:

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cmake -B llama.cpp/build -S llama.cpp -DLLAMA_BUILD_TESTS=OFF
cmake --build llama.cpp/build --config Release -j

llama.cpp/build/bin/llama-quantize \
  out/model.gguf out/model.Q4_K_M.gguf Q4_K_M
```

Quantization support for a custom architecture depends on the chosen
llama.cpp revision or patch set. `write_gguf` never invokes an external binary.
`write_gguf(..., quantization="Q4_K_M")` raises an `ImportError` containing the
two-step guidance, and so do `Q6_K`, `Q5_K_M`, `Q5_K_S`, `Q4_K_S`, `Q4_1`,
`Q3_K_S`, `Q3_K_M`, `Q3_K_L`, `Q2_K`, `IQ4_XS`, `IQ4_NL`, `IQ3_XS`, `IQ3_M`,
`IQ2_XS`, `IQ2_M` and `IQ1_S`. Any other label outside `SUPPORTED_QUANTIZATIONS`
raises a `ValueError`, including `Q5_0`, `Q5_1` and lowercase spellings such as
`"q8_0"`.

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
test runs the file in llama-cpp-python at every quantization, each in its own
process, when it is installed; no NNx extra installs it.

The tokenizer is written as `gpt2` BPE. llama.cpp's byte-level text
handling differs from NNx's whitespace BPE, so text prompts can tokenize
differently in llama.cpp-based tools. Token ids are exact.

Any other label raises `ValueError` before anything is written.

## 6. Modelfile bundle generation

`export_ollama_modelfile` generates a GGUF and adjacent Modelfile for testing,
inspection, or a patched Ollama/runtime integration:

```python
from nnx.interop import export_ollama_modelfile

export_ollama_modelfile(
    net,
    tokenizer,
    out_dir="out/ollama_bundle",
    system="You are a tiny storytelling model.",
    parameters={
        "temperature": 0.8,
        "top_k": 40,
        "top_p": 0.95,
        "stop": ["<eos>"],
    },
    template="{{ if .System }}{{ .System }}\n{{ end }}{{ .Prompt }}",
)
```

A `SYSTEM` message reaches the model only through `{{ .System }}` in the
template, so a template without it drops the system prompt.

The helper writes `model.gguf` and `Modelfile` only. If you also save the tokenizer there,
as `examples/18_export_ollama_bundle.py` does, `tokenizer.json` sits beside them.

The helper validates the Ollama `v0.32.2` tagged-source parameter set:

- integer `num_ctx`, `repeat_last_n`, `seed`, `num_predict`,
  `draft_num_predict`, and `top_k`;
- finite numeric `repeat_penalty`, `temperature`, `top_p`, and `min_p`;
- scalar or repeated string `stop`.

Unknown names and mismatched types fail before GGUF generation.
A string parameter value may not contain a double quote, carriage return,
line feed or NUL byte. NNx rejects these rather than escaping them; other
characters pass unchanged. The helper writes the standard `FROM`, `PARAMETER`, `TEMPLATE`, and
`SYSTEM` directives. Stock `ollama create` still rejects or cannot execute the
`nnx_transformer` architecture.

## 7. Examples

| Example | Demonstrates |
|---|---|
| [`examples/17_export_transformer_to_gguf.py`](https://github.com/thekaveh/NNx/blob/main/examples/17_export_transformer_to_gguf.py) | Write F16 GGUF and inspect it with `gguf.GGUFReader`. |
| [`examples/18_export_ollama_bundle.py`](https://github.com/thekaveh/NNx/blob/main/examples/18_export_ollama_bundle.py) | Generate and inspect a GGUF + Modelfile bundle while documenting the stock-runtime limitation. |

## 8. Scope

The writer covers NNx's decoder-only `TransformerNN`. Feed-forward, graph,
convolutional, diffusion, and other NNx networks are outside its scope. GGUF
import back into NNx is also not implemented.

The GGUF metadata holds one `feed_forward_length` for every block, read from
the stored `ffn_gate` tensors. A network whose blocks have
different feed-forward widths (a hand-resized `ffn`) is refused with a
`ValueError` before anything is written.
