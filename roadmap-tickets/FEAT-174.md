---
id: FEAT-174
title: "[FEAT-174] Export TransformerNN as a Hugging Face Llama checkpoint"
labels: ["enhancement", "area: interoperability", "priority: P2", "roadmap: 2026-12-03"]
sources: ["LS opportunity 1", "R: Consequence for vLLM", "R: Three docs claims are wrong"]
depends_on: []
related_issues: [885, 925, 261]
status: READY
---

**Category:** Interoperability · **Priority:** P2 · **Size:** M · **Evidence:** read at `747ac31` (develop); re-checked at `a237f15`

## Summary

FEAT-174: NNx cannot hand a trained `TransformerNN` to the Hugging Face stack: its Hub layout has no `architectures` field, and its rotary layout differs from Hugging Face Llama's. This ticket adds `nnx.interop.write_hf_llama(net, tokenizer, out_dir)` and `GenerativeNNModel.to_hf_llama(directory)`, which write a `LlamaForCausalLM` directory (`config.json`, `model.safetensors`, `tokenizer.json`, `tokenizer_config.json`, `generation_config.json`) whose logits in `transformers` match the network's within 1e-4.

## Context

**What happens today.** NNx's only transformer export besides the Hub mixin is the GGUF writer. It reads the fused Q/K/V projection as three row blocks, unchanged (`src/nnx/interop/gguf/tensor_name_map.py` L251-L259):

```python
        # Split the fused QKV projection. Layout in NNx:
        #   w_qkv.weight has shape (3 * d_model, d_model) and the
        #   forward path does w_qkv(x).chunk(3, dim=-1) on the OUTPUT,
        #   i.e. the leading dim is the concatenated [Q | K | V] block.
        # That maps cleanly to a row-wise slice of the weight tensor.
        w_qkv = weight(block.attn.w_qkv)  # (3*d, d)
        out[f"blk.{i}.attn_q.weight"] = _to_numpy(w_qkv[0:d_model, :])
        out[f"blk.{i}.attn_k.weight"] = _to_numpy(w_qkv[d_model : 2 * d_model, :])
        out[f"blk.{i}.attn_v.weight"] = _to_numpy(w_qkv[2 * d_model : 3 * d_model, :])
```

NNx rotates consecutive channel pairs of each head (`src/nnx/nn/net/transformer_layers.py` L126-L136):

```python
    x_even = x[..., 0::2]  # (B, H, T, D/2)
    x_odd = x[..., 1::2]  # (B, H, T, D/2)
    # Broadcast cos/sin over batch/head dims.
    cos = cos.unsqueeze(0).unsqueeze(0)  # (1, 1, T, D/2)
    sin = sin.unsqueeze(0).unsqueeze(0)
    rot_even = x_even * cos - x_odd * sin
    rot_odd = x_even * sin + x_odd * cos
    # Re-interleave.
    out = torch.empty_like(x)
    out[..., 0::2] = rot_even
    out[..., 1::2] = rot_odd
```

`transformers`' Llama pairs channel `i` with channel `i + D/2` instead, so copying the weights unchanged gives wrong logits. Measured on the 2-layer test network below: max |logit difference| 0.32 without the row reordering, 5.5e-7 with it.

**Why it matters.** A `LlamaForCausalLM` directory is the entry point to vLLM, SGLang, TensorRT-LLM, MLX-LM, lm-evaluation-harness and llama.cpp's own converter. The roadmap study ([reports/NNx research and ecosystem roadmap.md](https://github.com/thekaveh/NNx/blob/173f95b/reports/NNx%20research%20and%20ecosystem%20roadmap.md#L560-L570)) ranks this export first among the library opportunities and states what it needs: the row reordering and `"architectures": ["LlamaForCausalLM"]`.

**History.**
- #261 (FIX-026) pinned RMSNorm's epsilon at 1e-6 (`tests/test_generative_nn_model.py`); the export writes `rms_norm_eps: 1e-6` from the same constant.
- #885 (FIX-128, open) routes the GGUF writer's `gguf` import through `nnx._optional.require`. This ticket uses `require` from the start for `safetensors`, so it does not overlap.
- #925 (FEAT-076, open) moves the Hub mixin's I/O into `nn/_hub.py`. This export does not use the mixin and does not touch those files.
- FIX-168 (this roadmap batch) removes the "readable by vLLM" claim from `docs/hub.md` L5-L7 and names this ticket as the planned route. This ticket adds its own section to `docs/hub.md` and does not edit L5-L7.

**Background for the worker.**
- **Hugging Face Llama checkpoint:** a directory that `transformers.LlamaForCausalLM.from_pretrained(directory)` loads. `config.json` names the class in `architectures` and gives the shapes; `model.safetensors` holds the weights under names such as `model.layers.0.self_attn.q_proj.weight`; `tokenizer.json` plus `tokenizer_config.json` let `AutoTokenizer` load the tokenizer (library: `huggingface/transformers`, `LlamaForCausalLM`, 2023 onward).
- **RoPE (rotary position embedding):** each query and key vector is split into 2-D pairs, and each pair is rotated by an angle proportional to the token position (Su et al., "RoFormer", 2021, arXiv:2104.09864). NNx pairs channels `(2k, 2k+1)` ("consecutive pairs"); Hugging Face Llama pairs `(k, k + D/2)` ("rotate-half"). Both use the angle `position * base^(-2k/D)` for pair `k`.
- **Row reordering:** the q/k projection's output rows of one head are reordered so that rows `0, 2, 4, …` come first and rows `1, 3, 5, …` follow. Then Hugging Face's pair `(k, k + D/2)` holds NNx's pair `(2k, 2k+1)`, rotated by the same angle, and the attention scores are unchanged (a permutation of the channels inside the dot product). This is the inverse of the permutation `transformers`' own Meta-to-HF Llama converter applies. Value, output and feed-forward weights are copied unchanged.
- **`map_tensors(net)`:** NNx's GGUF tensor map (`src/nnx/interop/gguf/tensor_name_map.py`). It returns `{gguf_name: float32 numpy array}` and refuses a PEFT adapter, an unbaked prune mask, a legacy weight-norm hook, a tied head that no longer reads the embedding, and any `state_dict` entry it does not read. This export reuses it, so it refuses exactly the same networks.
- **SwiGLU names:** NNx's `w1`/`w3`/`w2` are Hugging Face's `gate_proj`/`up_proj`/`down_proj` (GGUF `ffn_gate`/`ffn_up`/`ffn_down`).
- **`state()` and omitted defaults:** `NNTransformerParams.state()` leaves out every optional field at its default (the module docstring's "broken-three-times" invariant). So an option added later (`causal`, `qk_norm`, `attn_gate`, `n_kv_heads`, `norm` in FEAT-168 to FEAT-172) appears in `state()` only when a config sets it. The export refuses any state key it does not map.
- **`nnx._optional.require(module, feature)`:** imports an optional package, or raises `ImportError` naming the extra registered in `DOMAIN_EXTRAS` (`safetensors` → `hub`).
- **Staging directory:** the files are written into a hidden `mkdtemp` directory beside the target and moved in with `os.replace`, `config.json` last, as `NNModel.save_pretrained` does (`src/nnx/nn/nn_model.py` L4769-L4796; it moves `config.json` and then its `nnx_hub_manifest.json` last, as its docstring states since `a237f15`). A failed write leaves no partial checkpoint under the target name.

**Proposal.**

1. Create `src/nnx/interop/hf_llama.py` with exactly this content:

   ```python
   """Export a ``TransformerNN`` as a Hugging Face Llama checkpoint (FEAT-174).

   ``TransformerNN`` computes what ``transformers.LlamaForCausalLM`` computes
   (pre-norm RMSNorm blocks, rotary attention, a SwiGLU feed-forward, an
   RMSNorm before the head) with one difference in layout: NNx rotates
   *consecutive* pairs of each head's query/key channels, ``(0, 1), (2, 3), ...``,
   while Hugging Face's Llama rotates the two *halves*, ``(0, D/2), (1, D/2+1), ...``.
   Reordering the query and key output rows of each head (even rows first,
   then odd rows) makes the two computations identical; the value, output
   and feed-forward weights are copied unchanged.
   """

   from __future__ import annotations

   import json
   import os
   import shutil
   import tempfile
   from pathlib import Path
   from typing import TYPE_CHECKING, Any, cast

   import torch
   from torch import nn

   from nnx._optional import require
   from nnx.interop.gguf.tensor_name_map import map_tensors

   if TYPE_CHECKING:
       from nnx.nn.net.transformer_nn import TransformerNN
       from nnx.nn.params.nn_tokenizer_params import NNTokenizerParams

   SUPPORTED_DTYPES: tuple[str, ...] = ("float32", "float16", "bfloat16")
   _TORCH_DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
   # RMSNorm's epsilon in nnx.nn.net.transformer_layers (pinned by #261).
   _RMS_NORM_EPS = 1e-6
   # The special tokens nnx's train_bpe registers, by Hugging Face role.
   _SPECIAL_TOKENS = {"bos_token": "<bos>", "eos_token": "<eos>", "unk_token": "<unk>", "pad_token": "<pad>"}
   # The NNTransformerParams state keys this exporter maps. TransformerNN ignores the NNParams base
   # fields, and resid_dropout acts only in training. A field added to NNTransformerParams later
   # appears in state() only when a config sets it away from its default, and is refused here
   # until this exporter maps it.
   _MAPPED_PARAMS = frozenset(
       {
           "input_dim",
           "output_dim",
           "dropout_prob",
           "dropout_probs",
           "hidden_dims",
           "activation",
           "activations",
           "n_heads",
           "n_layers",
           "d_model",
           "vocab_size",
           "max_seq_len",
           "ffn_mult",
           "rope_base",
           "tie_embeddings",
           "attn_dropout",
           "resid_dropout",
       }
   )
   # config.json moves into place last: a directory without it is not a loadable checkpoint.
   _MOVE_ORDER = {"config.json": 1}


   def _rotate_half_rows(weight: torch.Tensor, n_heads: int) -> torch.Tensor:
       """Reorder each head's query/key rows from consecutive-pair to rotate-half RoPE."""
       out_features, in_features = weight.shape
       head_dim = out_features // n_heads
       return weight.reshape(n_heads, head_dim // 2, 2, in_features).transpose(1, 2).reshape(out_features, in_features)


   def write_hf_llama(
       transformer_nn: TransformerNN,
       tokenizer: NNTokenizerParams,
       out_dir: str | os.PathLike,
       *,
       dtype: str = "float32",
   ) -> str:
       """Write a TransformerNN + tokenizer as a Hugging Face ``LlamaForCausalLM`` directory.

       Args:
           transformer_nn: the network. Its query/key rows are reordered for
               Hugging Face's rotate-half RoPE; every other weight is copied.
           tokenizer: an ``NNTokenizerParams`` (or a ``tokenizers.Tokenizer``)
               with at most ``vocab_size`` tokens. ``<bos>``, ``<eos>``,
               ``<unk>`` and ``<pad>`` become the special tokens when present.
           out_dir: the checkpoint directory. Existing files of the same names
               are replaced; other files are kept.
           dtype: ``"float32"``, ``"float16"`` or ``"bfloat16"`` weights.

       Returns:
           The absolute path of the directory.

       Raises:
           TypeError: ``transformer_nn`` is not a ``TransformerNN``, or
               ``map_tensors`` refuses it (the message wraps its reason).
           ValueError: an unknown ``dtype``; a ``TransformerNN`` option this
               format cannot express; a tokenizer larger than ``vocab_size``.
           ImportError: ``safetensors`` is missing (the ``hub`` extra).
           Nothing is written on any refusal.
       """
       from nnx.nn.net.transformer_nn import TransformerNN

       if not isinstance(transformer_nn, TransformerNN):
           raise TypeError(f"write_hf_llama exports a TransformerNN, got {type(transformer_nn).__name__}.")
       if dtype not in _TORCH_DTYPES:
           raise ValueError(f"write_hf_llama dtype must be one of {', '.join(SUPPORTED_DTYPES)}, got {dtype!r}.")
       unmapped = sorted(set(transformer_nn.params.state()) - _MAPPED_PARAMS)
       if unmapped:
           raise ValueError(
               f"write_hf_llama cannot express {', '.join(unmapped)} in a Hugging Face Llama checkpoint; "
               "export a TransformerNN that leaves these options at their defaults."
           )
       safetensors_torch = require("safetensors.torch", "write_hf_llama")

       params = transformer_nn.params
       assert params.n_heads is not None, "TransformerNN params must have n_heads set"
       n_heads = params.n_heads
       head_dim = params.d_model // n_heads
       try:
           gguf_tensors = map_tensors(transformer_nn)
       except TypeError as error:
           raise TypeError(
               f"write_hf_llama reads the weights the way write_gguf does and refuses the same networks: {error}"
           ) from error
       tk: Any = getattr(tokenizer, "tokenizer", tokenizer)  # the tokenizers.Tokenizer inside NNTokenizerParams
       vocab = tk.get_vocab()
       if tk.get_vocab_size() > params.vocab_size:
           raise ValueError(
               f"write_hf_llama: the tokenizer has {tk.get_vocab_size()} tokens but the network's vocab_size is "
               f"{params.vocab_size}, so some token ids have no embedding row; export the tokenizer the network "
               "was trained with."
           )
       special_ids = {role: vocab[token] for role, token in _SPECIAL_TOKENS.items() if token in vocab}

       target = _TORCH_DTYPES[dtype]

       def tensor(name: str) -> torch.Tensor:
           return torch.from_numpy(gguf_tensors[name]).to(target).contiguous()

       state: dict[str, torch.Tensor] = {"model.embed_tokens.weight": tensor("token_embd.weight")}
       for i in range(params.n_layers):
           prefix = f"model.layers.{i}"
           state[f"{prefix}.input_layernorm.weight"] = tensor(f"blk.{i}.attn_norm.weight")
           state[f"{prefix}.self_attn.q_proj.weight"] = _rotate_half_rows(tensor(f"blk.{i}.attn_q.weight"), n_heads)
           state[f"{prefix}.self_attn.k_proj.weight"] = _rotate_half_rows(tensor(f"blk.{i}.attn_k.weight"), n_heads)
           state[f"{prefix}.self_attn.v_proj.weight"] = tensor(f"blk.{i}.attn_v.weight")
           state[f"{prefix}.self_attn.o_proj.weight"] = tensor(f"blk.{i}.attn_output.weight")
           state[f"{prefix}.post_attention_layernorm.weight"] = tensor(f"blk.{i}.ffn_norm.weight")
           state[f"{prefix}.mlp.gate_proj.weight"] = tensor(f"blk.{i}.ffn_gate.weight")
           state[f"{prefix}.mlp.up_proj.weight"] = tensor(f"blk.{i}.ffn_up.weight")
           state[f"{prefix}.mlp.down_proj.weight"] = tensor(f"blk.{i}.ffn_down.weight")
       state["model.norm.weight"] = tensor("output_norm.weight")
       if not params.tie_embeddings:
           state["lm_head.weight"] = tensor("output.weight")

       intermediate_size = cast(nn.Linear, transformer_nn.get_submodule("blocks.0.ffn.w1")).out_features
       config = {
           "architectures": ["LlamaForCausalLM"],
           "model_type": "llama",
           "vocab_size": params.vocab_size,
           "hidden_size": params.d_model,
           "intermediate_size": intermediate_size,
           "num_hidden_layers": params.n_layers,
           "num_attention_heads": n_heads,
           "num_key_value_heads": n_heads,
           "head_dim": head_dim,
           "hidden_act": "silu",
           "max_position_embeddings": params.max_seq_len,
           "rms_norm_eps": _RMS_NORM_EPS,
           # transformers 5 reads rope_parameters; transformers 4 and vLLM read rope_theta.
           "rope_theta": float(params.rope_base),
           "rope_parameters": {"rope_type": "default", "rope_theta": float(params.rope_base)},
           "tie_word_embeddings": bool(params.tie_embeddings),
           "attention_bias": False,
           "mlp_bias": False,
           "attention_dropout": float(params.attn_dropout),
           "initializer_range": 0.02,
           "use_cache": True,
           # transformers 5 reads dtype; transformers 4 reads torch_dtype.
           "torch_dtype": dtype,
           "dtype": dtype,
           "bos_token_id": special_ids.get("bos_token"),
           "eos_token_id": special_ids.get("eos_token"),
           "pad_token_id": special_ids.get("pad_token"),
       }
       generation_config = {
           "bos_token_id": special_ids.get("bos_token"),
           "eos_token_id": special_ids.get("eos_token"),
           "pad_token_id": special_ids.get("pad_token"),
       }
       tokenizer_config = {
           "tokenizer_class": "PreTrainedTokenizerFast",
           "model_max_length": params.max_seq_len,
           **{role: token for role, token in _SPECIAL_TOKENS.items() if token in vocab},
       }

       target_dir = Path(out_dir).expanduser().resolve()
       target_dir.parent.mkdir(parents=True, exist_ok=True)
       staging = tempfile.mkdtemp(prefix=".nnx-hf-llama-", dir=str(target_dir.parent))
       try:
           safetensors_torch.save_file(state, os.path.join(staging, "model.safetensors"), metadata={"format": "pt"})
           Path(staging, "tokenizer.json").write_text(tk.to_str(pretty=True), encoding="utf-8")
           for name, payload in (
               ("tokenizer_config.json", tokenizer_config),
               ("generation_config.json", generation_config),
               ("config.json", config),
           ):
               Path(staging, name).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
           target_dir.mkdir(parents=True, exist_ok=True)
           for name in sorted(os.listdir(staging), key=lambda produced: _MOVE_ORDER.get(produced, 0)):
               os.replace(os.path.join(staging, name), target_dir / name)
       finally:
           shutil.rmtree(staging, ignore_errors=True)
       return str(target_dir)
   ```

2. `src/nnx/interop/__init__.py`: after `from .gguf import write_gguf` (L22) add `from .hf_llama import write_hf_llama`; change L25 to `__all__ = ["write_gguf", "export_ollama_modelfile", "write_hf_llama"]`; in the module docstring after the `nnx.interop.ollama` bullet (L7-L8) add:

   ```
   * ``nnx.interop.hf_llama`` — ``write_hf_llama``: a ``TransformerNN`` as a
     Hugging Face ``LlamaForCausalLM`` checkpoint. Optional dep:
     ``pip install 'thekaveh-nnx[hub]'``.
   ```

3. `src/nnx/nn/generative_nn_model.py`: add `import os` before `from collections.abc import ...` (L11), and insert this method directly before the `# ---------- generate ----------` comment (L87):

   ```python
       def to_hf_llama(self, directory: str | os.PathLike, *, dtype: str = "float32") -> str:
           """Write this model as a Hugging Face ``LlamaForCausalLM`` directory (see :func:`nnx.interop.write_hf_llama`)."""
           if self.tokenizer is None:
               raise ValueError(
                   "GenerativeNNModel.to_hf_llama requires a tokenizer. "
                   "Construct with `GenerativeNNModel(..., tokenizer=NNTokenizerParams.of(tk, path))`."
               )
           from ..interop.hf_llama import write_hf_llama

           return write_hf_llama(cast(Any, self.net), self.tokenizer, directory, dtype=dtype)
   ```

4. `pyproject.toml`, `dev` extra (L112-L129): after the `"onnxruntime>=1.17",` line add

   ```
       # Loads write_hf_llama's checkpoints in tests (FEAT-174).
       "transformers>=5.0",
   ```

   Then run `uv lock` with the pinned uv (`uv==0.13.9`, `requirements-tools.txt` L2; an older uv rewrites the lock header). `uv.lock` already pins `transformers` 5.24.0 (pulled by `sentence-transformers` in the `embeddings` extra), so only the `dev` edge is added. The `lint-and-test` lane (`uv sync --frozen --all-extras`) installs it; the `floor-deps` lane does not, and the tests skip there through `importorskip`. No `_optional` registry change: `nnx` itself never imports `transformers`, and `safetensors` is already registered under `hub`.

5. Create `tests/test_interop_hf_llama.py` with the tests listed in the Acceptance criteria. The module starts with `pytest.importorskip("tokenizers")`; every test that loads into `transformers` calls `transformers = pytest.importorskip("transformers")` first. Shared helpers:

   ```python
   def _net(*, tie_embeddings: bool = True, rope_base: float = 10000.0) -> TransformerNN:
       torch.manual_seed(0)
       params = NNTransformerParams(
           input_dim=64, output_dim=64, dropout_prob=0.0, vocab_size=64, n_layers=2, n_heads=4,
           d_model=32, max_seq_len=16, tie_embeddings=tie_embeddings, rope_base=rope_base,
       )
       net = TransformerNN(params=params).eval()
       with torch.no_grad():
           for parameter in net.parameters():
               parameter.normal_(0.0, 0.3)  # nontrivial norms and weights: a wrong layout shows
       return net


   def _tokenizer(tmp_path):
       from nnx.nn.params.nn_tokenizer_params import NNTokenizerParams, train_bpe

       corpus = ["hello world", "the cat sat", "once upon a time"] * 20
       tk = train_bpe(texts=corpus, vocab_size=64, special_tokens=["<unk>", "<pad>", "<bos>", "<eos>"])
       return NNTokenizerParams.of(tokenizer=tk, path=str(tmp_path / "tokenizer.json"))


   def _rotate_half(x: torch.Tensor, base: float) -> torch.Tensor:
       """transformers' Llama rotary embedding on (T, D): channel i pairs with i + D/2."""
       t_len, d = x.shape
       inv_freq = 1.0 / (base ** (torch.arange(0, d, 2, dtype=torch.float32) / d))
       freqs = torch.outer(torch.arange(t_len, dtype=torch.float32), inv_freq)
       emb = torch.cat((freqs, freqs), dim=-1)
       rotated = torch.cat((-x[:, d // 2 :], x[:, : d // 2]), dim=-1)
       return x * emb.cos() + rotated * emb.sin()
   ```

   The permutation test, which needs no `transformers`:

   ```python
   def test_rotate_half_rows_turns_consecutive_pair_rope_into_rotate_half():
       torch.manual_seed(0)
       n_heads, head_dim, d_model, t_len, base = 2, 8, 16, 6, 500.0
       weight = torch.randn(n_heads * head_dim, d_model)
       x = torch.randn(t_len, d_model)
       cos, sin = RoPE(dim=head_dim, max_seq_len=t_len, base=base)(seq_len=t_len)
       nnx_q = apply_rotary((x @ weight.T).view(t_len, n_heads, head_dim).transpose(0, 1)[None], cos, sin)[0]
       hf_q = (x @ _rotate_half_rows(weight, n_heads).T).view(t_len, n_heads, head_dim).transpose(0, 1)
       order = torch.cat((torch.arange(0, head_dim, 2), torch.arange(1, head_dim, 2)))
       for head in range(n_heads):
           assert torch.allclose(_rotate_half(hf_q[head], base), nnx_q[head][:, order], atol=1e-5)
   ```

6. Docs. `docs/hub.md`: append after §4 (after L311) a new section:

   ````markdown
   ## 5. Export a TransformerNN as a Hugging Face Llama checkpoint

   `nnx.interop.write_hf_llama` writes a `TransformerNN` and its tokenizer as a
   `transformers.LlamaForCausalLM` directory: `config.json` (with
   `"architectures": ["LlamaForCausalLM"]`), `model.safetensors`,
   `tokenizer.json`, `tokenizer_config.json` and `generation_config.json`.
   It needs the `hub` extra.

   ```python
   from nnx.interop import write_hf_llama

   write_hf_llama(net, tokenizer, "out/llama-hf", dtype="bfloat16")
   # or, from a GenerativeNNModel with a tokenizer:
   model.to_hf_llama("out/llama-hf")
   ```

   NNx rotates consecutive channel pairs of each attention head; Hugging Face's
   Llama rotates the two halves of the head. The export reorders each head's
   query and key rows so `transformers` computes the same logits; the tests
   check this within 1e-4.

   - The export refuses what `write_gguf` refuses (a PEFT adapter, an unbaked
     prune mask, a legacy weight-norm hook, state the tensor map does not read),
     and any `NNTransformerParams` option it cannot express.
   - `num_key_value_heads` equals `num_attention_heads`: `TransformerNN` uses
     full multi-head attention.
   - Only `tokenizer.json` carries the tokenizer. NNx's `train_bpe` tokenizer
     splits on whitespace, not GPT-2 bytes, so other runtimes that rebuild a
     tokenizer from the vocabulary alone can tokenize text differently; feed
     them token ids.
   - Loading the directory in vLLM, SGLang or MLX-LM is not tested here.
   ````

7. `scripts/docs/api_reference_catalog.txt`, §16 (L1057-L1069): after `@api nnx.interop.ollama.export_ollama_modelfile` add a blank line and `@api nnx.interop.hf_llama.write_hf_llama`. Regenerate `docs/api.md` with `uv run python -m scripts.docs.build_api_reference` (it also picks up `GenerativeNNModel.to_hf_llama`, listed through L31).

8. `tests/test_imports.py::test_interop_subpackage_imports` (L306-L319): add `assert hasattr(interop, "write_hf_llama")`.

9. `CHANGELOG.md`, `[Unreleased]` → `### Added` (L65):

   ```
   - **Hugging Face Llama export.** `nnx.interop.write_hf_llama(net, tokenizer, directory)` and `GenerativeNNModel.to_hf_llama(directory)` write a `TransformerNN` as a `LlamaForCausalLM` checkpoint that `transformers` loads with the same logits. Each head's query and key rows are reordered for Hugging Face's rotate-half RoPE. Needs the `hub` extra.
   ```

The reference implementation was run against `transformers` 5.25.0 and `torch` 2.15 on CPU: tied and untied heads at `rope_base` 10000 and 500 matched within 5.5e-7; `AutoTokenizer` encoded "hello world the cat" to the same ids as NNx; a `bfloat16` export loaded as `bfloat16`.

**Worker setup.** Branch from `develop`. `uv sync --frozen --all-extras` installs torch and every extra the tests need (after step 4, `uv sync --all-extras` once to pick up the new `dev` entry).

## Acceptance criteria

- [ ] `test_rotate_half_rows_turns_consecutive_pair_rope_into_rotate_half` (step 5) passes without `transformers`. Check: `uv run pytest tests/test_interop_hf_llama.py -k rotate_half_rows`
- [ ] `test_transformers_computes_the_networks_logits`, parametrized over `tie_embeddings` in (True, False) and `rope_base` in (10000.0, 500.0): `write_hf_llama(_net(...), _tokenizer(tmp_path), tmp_path / "llama")`; `config.json` has `architectures == ["LlamaForCausalLM"]` and the right `tie_word_embeddings`; `LlamaForCausalLM.from_pretrained(out)` loads float32 weights; on `torch.randint(0, 64, (3, 16), generator=torch.Generator().manual_seed(1))` its logits equal `net(tokens)` within `atol=1e-4, rtol=1e-4`. Check: `uv run pytest tests/test_interop_hf_llama.py -k networks_logits`
- [ ] `test_without_the_row_permutation_the_logits_differ`: with `nnx.interop.hf_llama._rotate_half_rows` monkeypatched to return its input, the max |logit difference| exceeds 1e-2. Check: `uv run pytest tests/test_interop_hf_llama.py -k without_the_row_permutation`
- [ ] `test_the_tokenizer_and_bfloat16_weights_load_in_transformers`: `AutoTokenizer.from_pretrained(out)` encodes `"hello world the cat"` (`add_special_tokens=False`) to `tokenizer.tokenizer.encode(text).ids`; its `bos_token_id`, `eos_token_id`, `pad_token_id` are the ids of `<bos>`, `<eos>`, `<pad>`; a `dtype="bfloat16"` export loads with `bfloat16` parameters. Check: `uv run pytest tests/test_interop_hf_llama.py -k bfloat16`
- [ ] `test_refused_exports_write_nothing`: a `torch.nn.Linear` raises `TypeError` "write_hf_llama exports a TransformerNN, got Linear"; `dtype="int8"` raises `ValueError` "dtype must be one of float32, float16, bfloat16, got 'int8'"; a network with `vocab_size=8` raises `ValueError` "the network's vocab_size is 8"; a registered `logit_scale` buffer raises `TypeError` "refuses the same networks: GGUF export has no tensor slot for logit_scale"; `NNTransformerParams.state` monkeypatched to add `"qk_norm": True` raises `ValueError` "write_hf_llama cannot express qk_norm"; with `sys.modules["safetensors"]` and `["safetensors.torch"]` set to `None`, `ImportError` matches `write_hf_llama needs safetensors: pip install "thekaveh-nnx[hub]"`. After all of them, `tmp_path / "out"` does not exist. Check: `uv run pytest tests/test_interop_hf_llama.py -k refused`
- [ ] `test_an_export_into_an_existing_directory_keeps_other_files`: a `README.md` already in the directory survives; the directory then holds exactly `README.md`, `config.json`, `generation_config.json`, `model.safetensors`, `tokenizer.json`, `tokenizer_config.json`; no `.nnx-hf-llama-*` directory remains beside it. Check: `uv run pytest tests/test_interop_hf_llama.py -k existing_directory`
- [ ] `test_a_generative_model_exports_its_network_and_tokenizer`: `GenerativeNNModel(..., tokenizer=None).to_hf_llama(dir)` raises `ValueError` "GenerativeNNModel.to_hf_llama requires a tokenizer" and creates nothing; with a tokenizer it returns the absolute directory and `config.json` has `model_type == "llama"`. Check: `uv run pytest tests/test_interop_hf_llama.py -k generative_model`
- [ ] `tests/test_imports.py::test_interop_subpackage_imports` asserts `hasattr(interop, "write_hf_llama")`. Check: `uv run pytest tests/test_imports.py::test_interop_subpackage_imports`
- [ ] The new tests fail on `develop` before the change: with only `tests/test_interop_hf_llama.py` added to a clean `develop` checkout, collection errors with `ModuleNotFoundError: No module named 'nnx.interop.hf_llama'`. Check: `uv run pytest tests/test_interop_hf_llama.py` (on that checkout)
- [ ] The existing GGUF tests still pass. Check: `uv run pytest tests/test_interop_gguf_writer.py`
- [ ] `uv lock --check` passes after `uv lock`. Check: `uv lock --check`
- [ ] `uv run ruff check src/ tests/ examples/ scripts/` and `uv run ruff format --check src/ tests/ examples/ scripts/` pass. Check: `uv run ruff check src/ tests/ examples/ scripts/ && uv run ruff format --check src/ tests/ examples/ scripts/`
- [ ] `uv run pyright --warnings` passes. Check: `uv run pyright --warnings`
- [ ] `docs/api.md` is regenerated and the docs build passes. Check: `uv run python -m scripts.docs.build_api_reference && uv run python -m scripts.docs.build_docs --check`
- [ ] The CHANGELOG bullet of step 9 is under `[Unreleased]` → `### Added`. Check: `grep -n "Hugging Face Llama export" CHANGELOG.md`

## Evidence

| Location | What it shows |
|---|---|
| [tensor_name_map.py L198-L296](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/interop/gguf/tensor_name_map.py#L198-L296) | `map_tensors`: GGUF names, refusals, unpermuted Q/K/V split (L251-L259) |
| [transformer_layers.py L116-L137](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/net/transformer_layers.py#L116-L137) | `apply_rotary`: consecutive-pair rotation |
| [transformer_layers.py L283-L297](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/net/transformer_layers.py#L283-L297) | Fused QKV `chunk(3)`, RoPE applied to q and k only |
| [nn_transformer_params.py L39-L57](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/params/nn_transformer_params.py#L39-L57) | The fields the export maps |
| [writer.py L269-L279](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/interop/gguf/writer.py#L269-L279) | The GGUF writer's shape keys (rms eps 1e-6, kv heads = heads) |
| [generative_nn_model.py L47-L59](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/generative_nn_model.py#L47-L59) | `GenerativeNNModel` holds an optional tokenizer |
| [nn_model.py L4769-L4796](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L4769-L4796) | `save_pretrained`'s staging pattern, `config.json` and then the manifest moved last |
| [_optional.py L25-L41](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/_optional.py#L25-L41) | `safetensors` registered under `hub` |
| [interop/__init__.py L16-L25](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/interop/__init__.py#L16-L25) | The subpackage exports |
| [pyproject.toml L112-L129](https://github.com/thekaveh/NNx/blob/747ac31/pyproject.toml#L112-L129) | The `dev` extra |
| [Roadmap report L560-L570](https://github.com/thekaveh/NNx/blob/173f95b/reports/NNx%20research%20and%20ecosystem%20roadmap.md#L560-L570) | "Consequence for vLLM": the permutation and `architectures` |
| [Libraries note L456-L471](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/libraries_specialized_infra.md#L456-L471) | Opportunity 1: the HF-Llama exporter sketch |
| #261, #885, #925 | RMSNorm epsilon pin; GGUF optional import; Hub I/O move |

## Scope

**In:** `nnx/interop/hf_llama.py`, the `nnx.interop` export, `GenerativeNNModel.to_hf_llama`, the `dev` extra entry, the tests, `docs/hub.md` §5, the API catalog, the CHANGELOG bullet.

**Out:**
- Grouped-query attention (`num_key_value_heads < num_attention_heads`): FEAT-171 adds it and its export.
- The other `TransformerNN` options (FEAT-168 `causal`, FEAT-169 `qk_norm`, FEAT-170 `attn_gate`, FEAT-172 `norm`): refused here by `_MAPPED_PARAMS` until their tickets map them.
- A recorded `nnx.export_conformance` profile for this export, and running the directory in vLLM, SGLang or MLX-LM.
- A manifest file with per-file SHA-256 sums beside the checkpoint.
- Hugging Face import back into NNx.
- Removing the vLLM claim from `docs/hub.md` L5-L7: FIX-168.

## Dependencies

**Blocked by:** none.
**Blocks:** FEAT-171.
**Related:** #261, #885, #925; FIX-168 (hub.md intro), FEAT-171 (GQA export), FEAT-175 (stock llama GGUF).
