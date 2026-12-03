---
id: FEAT-170
title: "[FEAT-170] Add a gated attention output option to TransformerNN"
labels: ["enhancement", "area: model-integration", "priority: P2", "roadmap: 2026-12-03"]
sources: ["AA P-TFM-OPTS (gated attention)", "AA code/arch_a/01_gated_attention.py"]
depends_on: ["FEAT-169"]
related_issues: [515, 525, 889]
status: READY
---

**Category:** Model Integration · **Priority:** P2 · **Size:** S · **Evidence:** read at `747ac31` (develop); re-checked at `a237f15`; measured in the roadmap study at `5235014`

## Summary

FEAT-170: `TransformerNN` cannot gate its attention output, the change that won a NeurIPS 2025 Best Paper award and ships in Qwen3-Next. This ticket adds `NNTransformerParams.attn_gate: Literal["none", "elementwise", "headwise"] = "none"`. A gated block computes `o = W_o(SDPA(...) * sigmoid(W_g x))`: `"elementwise"` gives one gate per channel and `"headwise"` one per head. The field is left out of `state()` at its default. GGUF export and `PrefixTuner` refuse a gated net.

## Context

**What happens today.** The merged attention output goes straight into the output projection (`src/nnx/nn/net/transformer_layers.py` L311–L317):

```python
        attn_out = multi_head_causal_attention(q, k, v, mask, dropout_p=self.attn_dropout if self.training else 0.0)
        # (B, H, T, D_head) -> (B, T, d_model)
        attn_out = attn_out.transpose(1, 2).contiguous().view(b, t, self.d_model)
        out = self.w_o(attn_out)

        new_kv = (k, v) if use_cache else None
        return out, new_kv
```

**Why it matters.** The roadmap study (reports/NNx research and ecosystem roadmap.md, [permalink](https://github.com/thekaveh/NNx/blob/173f95b/reports/NNx%20research%20and%20ecosystem%20roadmap.md)) ranks "gated attention + QK-norm" second among architecture additions as "the cheapest stability win for NNx's own `TransformerNN`" ([`research_architecture_optimization.md`](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/research_architecture_optimization.md)). Its script [`code/arch_a/01_gated_attention.py`](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/arch_a/01_gated_attention.py) had to replace each block's attention module by hand (`GatedMHCA`, L158–L173). The [output](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/arch_a/01_gated_attention.out) shows the gated `TransformerNN` trains and decodes correctly: "[native] TransformerNN+GatedMHCA: train 2.772 -> 0.065; val nll 0.0678 tok_acc 0.975; step 9.29 ms; KV-cached == uncached greedy: True". A reload, though, needs the hand-made factory: a config field removes it.

**History.**
- FEAT-168 and FEAT-169 add `causal` and `qk_norm` and the shared refusal tables this ticket extends.
- #515 (FIX-048) normalized NumPy scalars and strings in params so `run.yaml` saves. `attn_gate` is a string field, so it is stored with `plain_str`, as other string params are.
- #525 and #889 set and document the GGUF `TypeError` refusal convention.
- No board issue covers gated attention.

**Background for the worker.**
- *Gated attention*: "Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free" (Qiu et al., Qwen team, 2025, arXiv 2505.06708; NeurIPS 2025 Best Paper). It multiplies the scaled-dot-product attention output by a query-dependent sigmoid gate computed from the same hidden state that produced the query, before the output projection. The paper reports better quality, training stability and learning-rate tolerance, and no "attention sinks" (heads that dump attention on the first token). It compares an elementwise gate (one value per channel, `d_model` outputs) with a headwise gate (one scalar per head, `n_heads` outputs).
- *Reference code*: the authors' repository `qiuzh20/gated_attention` (MIT) and Qwen3-Next in `transformers` 5.25.0 (`models/qwen3_next/modeling_qwen3_next.py`, `Qwen3NextAttention`). There the query projection outputs twice the width and is split into query and gate (`query_states, gate = torch.chunk(...)`, L270), and `attn_output = attn_output * torch.sigmoid(gate)` (L301) runs before `self.o_proj` (L303). This ticket uses a separate `w_gate` projection instead of widening `w_qkv`. The arithmetic is the same, and the fused `w_qkv` and its GGUF split stay unchanged.
- *Gate input*: `x`, the input of `MultiHeadCausalAttention.forward`. In `TransformerBlock` that is `norm1(x)`, the same tensor `w_qkv` reads, as in Qwen3-Next.
- *KV cache*: the gate depends only on the current token's `x`, so nothing new is cached and cached decoding needs no change.
- *`plain_str`*: `nnx._validation.plain_str` turns a `str` subclass such as `numpy.str_` into a plain `str`, so `state()` and `run.yaml` hold ordinary text.
- *Omit-when-default, pinned run id, refusal tables, class-level defaults*: see FEAT-168.

**Proposal.**

1. `src/nnx/nn/params/nn_transformer_params.py`:
   - `from typing import TYPE_CHECKING, Literal`; add `plain_str` to the `..._validation` import.
   - Below the `TYPE_CHECKING` block:
     ```python
     # The attention output gates `NNTransformerParams.attn_gate` accepts.
     ATTN_GATES = ("none", "elementwise", "headwise")
     ```
   - Append after `qk_norm: bool = False`:
     ```python
         # Sigmoid gate on the attention output before the output projection:
         # "elementwise" (one gate per channel) or "headwise" (one per head).
         # Omitted from state() when "none".
         attn_gate: Literal["none", "elementwise", "headwise"] = "none"
     ```
   - In `__post_init__`, after the `qk_norm` check:
     ```python
             if not isinstance(self.attn_gate, str) or self.attn_gate not in ATTN_GATES:
                 raise ValueError(f"NNTransformerParams.attn_gate must be one of {ATTN_GATES}, got {self.attn_gate!r}")
             object.__setattr__(self, "attn_gate", plain_str(self.attn_gate))
     ```
   - In `state()`: `if self.attn_gate != "none":` / `d["attn_gate"] = self.attn_gate`. In `from_state`: `attn_gate=state.get("attn_gate", "none"),`.

2. `src/nnx/nn/params/nn_transformer_params_builder.py`: `from typing import Any, ClassVar, Literal, Optional`; append `"attn_gate",` to `_PARAMS_FIELDS`; add before `build()`:
   ```python
       def attn_gate(self, kind: Literal["none", "elementwise", "headwise"]) -> NNTransformerParamsBuilder:
           """Gate the attention output: `"elementwise"` (one sigmoid gate per
           channel), `"headwise"` (one per head) or `"none"` (the default). The
           fluent contract is "last call wins" — `.attn_gate("headwise")`
           followed by `.attn_gate("none")` leaves the dataclass at the default
           (which `state()` then omits)."""
           self._fields["attn_gate"] = kind
           return self
   ```

3. `src/nnx/nn/net/transformer_layers.py`, `MultiHeadCausalAttention`:
   - Append to the class docstring: ```"``attn_gate`` multiplies the merged attention output by ``sigmoid(w_gate(x))`` before ``w_o``: ``"elementwise"`` gives ``w_gate`` ``d_model`` outputs (one gate per channel), ``"headwise"`` gives it ``n_heads`` outputs (one gate per head). ``x`` is this module's input."```
   - Class attribute `attn_gate: str = "none"` under `qk_norm: bool = False`.
   - Keyword-only argument `attn_gate: str = "none"` after `qk_norm`. After the `d_model % n_heads` check:
     ```python
             if attn_gate not in ("none", "elementwise", "headwise"):
                 raise ValueError(f"attn_gate must be 'none', 'elementwise' or 'headwise', got {attn_gate!r}")
     ```
     Store `self.attn_gate = attn_gate` after `self.qk_norm = qk_norm`. After the `q_norm` / `k_norm` block:
     ```python
             if attn_gate != "none":
                 self.w_gate = nn.Linear(d_model, d_model if attn_gate == "elementwise" else n_heads, bias=False)
     ```
     `w_gate` keeps the default `nn.Linear` initialization, like `w_qkv` and `w_o`.
   - In `forward`, replace `out = self.w_o(attn_out)` (after the merge at L313) with:
     ```python
             if self.attn_gate == "elementwise":  # one sigmoid gate per channel, from this module's input
                 attn_out = attn_out * torch.sigmoid(self.w_gate(x))
             elif self.attn_gate == "headwise":  # one sigmoid gate per head
                 gate = torch.sigmoid(self.w_gate(x)).unsqueeze(-1)  # (B, T, H, 1)
                 attn_out = (attn_out.view(b, t, self.n_heads, self.head_dim) * gate).view(b, t, self.d_model)
             out = self.w_o(attn_out)
     ```
   - `TransformerBlock.__init__`: keyword-only `attn_gate: str = "none"` after `qk_norm`; pass `attn_gate=attn_gate` to `MultiHeadCausalAttention(...)`.

4. `src/nnx/nn/net/transformer_nn.py`: pass `attn_gate=params.attn_gate,` to `TransformerBlock(...)` after `qk_norm=params.qk_norm,`.

5. `src/nnx/interop/gguf/tensor_name_map.py`: `_UNEXPORTABLE_OPTIONS = {"causal": True, "qk_norm": False, "attn_gate": "none"}`. Neither GGUF layout has an attention-gate tensor. Extend the docstring parenthesis with `` `attn_gate="elementwise"` or `"headwise"` ``.

6. `src/nnx/peft/prefix.py`: `_DEFAULT_ATTENTION_OPTIONS = {"causal": True, "qk_norm": False, "attn_gate": "none"}`. The patched forward does not apply the gate. Extend the `Raises:` parenthesis with ``` ``attn_gate="elementwise"`` or ``"headwise"`` ```.

7. Tests, appended to `tests/test_transformer_options.py` under `# ---------------- attn_gate (FEAT-170) ----------------`. Add `("attn_gate", "headwise")` to `_PREFIX_REFUSED_OPTIONS` and a module-docstring bullet ``` - ``attn_gate`` (FEAT-170): a sigmoid gate on the attention output. ```
   - `test_attn_gate_is_omitted_from_state_at_its_default_and_round_trips`: no key by default; `"elementwise"` and `"headwise"` emitted and round-tripped.
   - `test_attn_gate_must_be_a_known_kind` (parametrized `"sigmoid"`, `""`, `None`, `True`): `ValueError` matching `NNTransformerParams.attn_gate must be one of`.
   - `test_attn_gate_stores_a_numpy_string_as_plain_text`: `numpy` via `pytest.importorskip`; `_params(attn_gate=np.str_("headwise"))` stores `type(...) is str` on the field and in `state()`.
   - `test_attn_gate_multiplies_each_head_output_before_the_projection` (parametrized `("elementwise", 32)`, `("headwise", 4)`): `w_gate.weight.shape == (gates, 32)`; reference: heads from `w_qkv`, RoPE, `F.scaled_dot_product_attention(..., is_causal=True)`, transposed to `(B, T, H, D)`, multiplied by `sigmoid(w_gate(x))` viewed as `(2, 6, 4, 8)` (elementwise) or `.unsqueeze(-1)` (headwise), reshaped, `w_o`; `assert_close(rtol=1e-5, atol=1e-6)`.
   - `test_attn_gate_cached_decoding_matches_the_full_forward` (parametrized over both kinds): as FEAT-169's cached test.
   - `tests/test_interop_gguf_writer.py`: append `("attn_gate", "elementwise")` to `_GGUF_REFUSED_OPTIONS`.
   - `tests/test_builder_branching.py::_full_transformer`: add `attn_gate="headwise",` after `qk_norm=True,`.

8. Docs.
   - `docs/lm.md` §1 row: add `` `attn_gate` `` after `` `qk_norm` ``.
   - `docs/lm.md` §6 "Architecture options", new sub-bullet:
     ```
         - `attn_gate="elementwise"` or `"headwise"` (builder:
           `.attn_gate(...)`) multiplies the attention output by
           `sigmoid(w_gate(x))` before the output projection, as in "Gated
           Attention for Large Language Models" (NeurIPS 2025) and Qwen3-Next.
           `w_gate` has `d_model` outputs (elementwise) or `n_heads` outputs
           (headwise). Cached decoding is unchanged. `PrefixTuner` and GGUF
           export refuse it.
     ```
   - `docs/gguf.md` §3 refusal list: ``- `attn_gate="elementwise"` or `"headwise"` (no attention-gate tensor).``
   - Regenerate `docs/api.md`: `uv run python -m scripts.docs.build_api_reference`.

9. `CHANGELOG.md`, `## [Unreleased]` → `### Added`:
   ```markdown
   - **Gated attention for `TransformerNN`.** `NNTransformerParams(attn_gate="elementwise")` or `"headwise"` (builder: `.attn_gate(...)`) multiplies each block's attention output by a sigmoid gate computed from the block input, before the output projection (Qiu et al., NeurIPS 2025). The field is left out of `state()` at its default, so existing run ids do not change. `PrefixTuner` and GGUF export refuse it.
   ```

**Reference implementation.** `GatedMHCA` in `code/arch_a/01_gated_attention.py` (L158–L165) adds `self.w_gate = nn.Linear(d_model, d_model, bias=False)` to NNx's `MultiHeadCausalAttention` and multiplies `sigmoid(w_gate(x))` into the input of `w_o`. Step 3 is that code moved into the class, plus the headwise variant. The script's numbers (val NLL 0.0678) come from a 48-step run of a separate toy task, so the tests use exact reference equality instead.

**Worker setup.** Branch from `develop`. `uv sync --frozen --all-extras` installs torch and every extra the tests need.

## Acceptance criteria

- [ ] The new `attn_gate` tests pass and fail on `develop` before the change. Check: `uv run pytest tests/test_transformer_options.py -k attn_gate`
- [ ] The default run id is unchanged: FEAT-168's pinned test passes unmodified, and `attn_gate` is absent from a default `state()`. Check: `uv run pytest tests/test_transformer_options.py::test_a_default_transformer_run_keeps_its_pinned_id tests/test_transformer_options.py::test_attn_gate_is_omitted_from_state_at_its_default_and_round_trips`
- [ ] Both gate kinds equal the reference computation, and cached decoding equals the full forward. Check: `uv run pytest tests/test_transformer_options.py -k "multiplies_each_head or attn_gate_cached"`
- [ ] GGUF export and `PrefixTuner` refuse a gated net with messages naming the option. Check: `uv run pytest tests/test_interop_gguf_writer.py::test_write_gguf_refuses_an_option_gguf_cannot_express tests/test_transformer_options.py::test_prefix_tuner_refuses_a_non_default_attention_option`
- [ ] The every-field builder round trip carries `attn_gate`. Check: `uv run pytest tests/test_builder_branching.py`
- [ ] The existing transformer suites pass. Check: `uv run pytest tests/test_transformer_nn.py tests/test_transformer_layers.py tests/test_nn_transformer_params_builder.py tests/test_params_round_trip.py tests/test_peft_prefix.py`
- [ ] `uv run ruff check src/ tests/ examples/ scripts/` and `uv run ruff format --check src/ tests/ examples/ scripts/` pass. Check: `uv run ruff check src/ tests/ examples/ scripts/ && uv run ruff format --check src/ tests/ examples/ scripts/`
- [ ] `uv run pyright --warnings` passes. Check: `uv run pyright --warnings`
- [ ] `docs/api.md` is regenerated and the docs build is clean. Check: `uv run python -m scripts.docs.build_docs --check`
- [ ] `CHANGELOG.md` has the `### Added` bullet. Check: `grep -c "Gated attention for .TransformerNN." CHANGELOG.md` prints 1.

## Evidence

| Location | What it shows |
|---|---|
| [transformer_layers.py L311-L317](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/net/transformer_layers.py#L311-L317) | The merged attention output goes straight into `w_o`. |
| [transformer_layers.py L231-L260](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/net/transformer_layers.py#L231-L260) | `MultiHeadCausalAttention.__init__`: `w_qkv`, `w_o`, `rope`. |
| [transformer_layers.py L352-L361](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/net/transformer_layers.py#L352-L361) | `TransformerBlock.forward` passes `norm1(x)` to the attention. |
| [nn_transformer_params.py L132-L145](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/params/nn_transformer_params.py#L132-L145) | The `state()` omit block. |
| [_validation.py L129-L137](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/_validation.py#L129-L137) | `plain_str`. |
| [nn_transformer_params_builder.py L37-L55](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/params/nn_transformer_params_builder.py#L37-L55) | `_PARAMS_FIELDS`. |
| [tensor_name_map.py L236-L294](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/interop/gguf/tensor_name_map.py#L236-L294) | The GGUF map has no gate slot. |
| [prefix.py L378-L382](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/peft/prefix.py#L378-L382) | `PrefixTuner`'s patched forward projects with `w_o` directly. |
| [arch_a/01_gated_attention.py](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/arch_a/01_gated_attention.py) | `GatedMHCA`: the gate on NNx's own attention (L158–L173). |
| [arch_a/01_gated_attention.out](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/arch_a/01_gated_attention.out) | Gated `TransformerNN` trains (2.772 → 0.065) and cached == uncached greedy. |
| [research_architecture_optimization.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/research_architecture_optimization.md) | Gated attention: paper, award, Qwen3-Next adoption, ranking. |
| [nnx_mapping_architecture_a.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_architecture_a.md) | P-TFM-OPTS: `attn_gate` ∈ {none, headwise, elementwise}, GGUF refusal. |
| `transformers` 5.25.0 `models/qwen3_next/modeling_qwen3_next.py` L241–L303 | Qwen3-Next: gate split from `q_proj`, `attn_output * sigmoid(gate)` before `o_proj`. |
| #515, #525, #889 | NumPy strings in params; GGUF refusal convention and docs. |

## Scope

**In:** `NNTransformerParams.attn_gate`, its builder setter and validation; `w_gate` in `MultiHeadCausalAttention`; GGUF and `PrefixTuner` refusals; tests, docs and CHANGELOG.

**Out:**
- Folding the gate into `w_qkv` as Qwen3-Next does; it would change the fused projection's shape and the GGUF split.
- Other gate positions from the paper (after the value projection, after the output projection).
- Changes to the Hugging Face Llama export (FEAT-174): `LlamaForCausalLM` has no gate, and `write_hf_llama` refuses `attn_gate` through its `_MAPPED_PARAMS` allow-list whichever ticket lands first (FEAT-171 adds a test that pins it). The llama-architecture GGUF (FEAT-175) inherits the `map_tensors` refusal.

## Dependencies

**Blocked by:** FEAT-169.

**Blocks:** FEAT-171.

**Related:** #515, #525, #889; FEAT-174, FEAT-175.
