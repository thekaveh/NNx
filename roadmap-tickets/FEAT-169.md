---
id: FEAT-169
title: "[FEAT-169] Add QK-norm to TransformerNN attention"
labels: ["enhancement", "area: model-integration", "priority: P2", "roadmap: 2026-12-03"]
sources: ["AB §14 P-TFM-OPTS", "AB code/arch_b/12_attention_stability.py", "AA (attention stability bundle)"]
depends_on: ["FEAT-168"]
related_issues: [261, 525, 889]
status: READY
---

**Category:** Model Integration · **Priority:** P2 · **Size:** S · **Evidence:** read at `747ac31` (develop); re-checked at `a237f15`; measured in the roadmap study at `5235014`

## Summary

FEAT-169: `TransformerNN` attention has no query/key normalization, a stability option that Qwen3, OLMo 2 and Gemma 3 use. This ticket adds `NNTransformerParams.qk_norm: bool = False`. When it is True, each block applies an RMSNorm over every head's query and key after the head split and before RoPE, in Qwen3's layout. The field is left out of `state()` at its default. GGUF export and `PrefixTuner` refuse it.

## Context

**What happens today.** `MultiHeadCausalAttention.forward` splits the heads and applies RoPE directly (`src/nnx/nn/net/transformer_layers.py` L281–L297):

```python
        b, t, _ = x.shape
        qkv = self.w_qkv(x)  # (B, T, 3*d_model)
        q, k, v = qkv.chunk(3, dim=-1)
        # Reshape to (B, H, T, D_head).
        q = q.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)

        # Apply RoPE to Q and K. The position offset is 0 in the
        # train/full-forward path; the KV-cache path passes a non-zero
        # offset equal to the cached prefix length.
        offset = 0
        if use_cache and past_kv is not None:
            offset = past_kv[0].size(-2)
        cos, sin = self.rope(seq_len=t, offset=offset)
        q = apply_rotary(q, cos, sin)
```

**Why it matters.** The roadmap study (reports/NNx research and ecosystem roadmap.md, [permalink](https://github.com/thekaveh/NNx/blob/173f95b/reports/NNx%20research%20and%20ecosystem%20roadmap.md)) lists QK-norm first in its attention stability bundle. Its [`nnx_mapping_architecture_b.md`](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_architecture_b.md) §14 (P-TFM-OPTS) proposes a `qk_norm` field with a GGUF refusal. Script [`code/arch_b/12_attention_stability.py`](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/arch_b/12_attention_stability.py) had to subclass `TransformerNN` and register a factory to get it. Its [output](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/arch_b/12_attention_stability.out) shows NNx trains such a model exactly: "max |loss_nnx - loss_raw| over 36 steps = 5.78e-07". The study did not measure a stability gain at toy scale; the case for the option rests on the published results below.

**History.**
- FEAT-168 adds the `causal` field, the GGUF option refusal (`_UNEXPORTABLE_OPTIONS`), the `PrefixTuner` option refusal (`_DEFAULT_ATTENTION_OPTIONS`), `tests/test_transformer_options.py` and its pinned default run id test. This ticket extends each.
- #261 (FIX-026) made `RMSNorm` accumulate in at least FP32 and keep FP64. QK-norm reuses that class, so half-precision and double models keep that behaviour.
- #525 and #889 set and document the GGUF `TypeError` refusal convention.
- No board issue covers QK-norm.

**Background for the worker.**
- *QK-norm*: normalize each attention head's query and key vectors before their dot product, so attention logits cannot grow without bound as weights grow. Introduced as "Query-Key Normalization for Transformers" (Henry et al., Findings of EMNLP 2020, arXiv 2010.04245). It was used for stability at scale in "Scaling Vision Transformers to 22 Billion Parameters" (Dehghani et al., 2023, arXiv 2302.05442). "Small-scale proxies for large-scale Transformer training instabilities" (Wortsman et al., 2023, arXiv 2309.14322) shows it prevents attention-logit growth.
- *Placement in current models*, checked in the `transformers` 5.25.0 source:
  - Qwen3 ("Qwen3 Technical Report", 2025, arXiv 2505.09388), `models/qwen3/modeling_qwen3.py`, `Qwen3Attention`: `self.q_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)  # unlike olmo, only on the head dim!` (L229), then `query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)` (L245). RoPE (`apply_rotary_pos_emb`) comes after, at L250. So the norm runs per head, over `head_dim`, with one weight shared by all heads, **before RoPE**. Gemma 3 does the same (`gemma3/modeling_gemma3.py` L310–L311, L329–L330).
  - OLMo 2 ("2 OLMo 2 Furious", 2025, arXiv 2501.00656), `models/olmo2/modeling_olmo2.py`, `Olmo2Attention`: `Olmo2RMSNorm(config.num_attention_heads * self.head_dim, ...)` (L209), applied to the whole projection before the head split, `query_states = self.q_norm(self.q_proj(hidden_states))` (L224). RoPE follows at L233. So OLMo 2 also normalizes **before RoPE**, but over all heads together.
  - This ticket uses the Qwen3 layout: per head, before RoPE.
- *Why the order matters only with a learned weight*: RoPE rotates channel pairs and keeps each pair's length, so the RMS over `head_dim` is the same before and after RoPE. With unit weights, norm-then-RoPE equals RoPE-then-norm. A non-uniform norm weight makes them differ, which is why the placement test sets random weights.
- *`RMSNorm`*: NNx's own class (`transformer_layers.py` L39–L68), `weight` initialized to ones, `eps=1e-6`, mean of squares in at least FP32. It normalizes over the last axis, so applied to a `(B, H, T, head_dim)` tensor it normalizes each head of each token.
- *KV cache*: the cache stores keys after QK-norm and RoPE. Cached decoding therefore needs no change; the test below checks cached equals full.
- *Omit-when-default, pinned run id, `_UNEXPORTABLE_OPTIONS`, `_DEFAULT_ATTENTION_OPTIONS`, class-level defaults*: see FEAT-168. A class-level `qk_norm = False` on `MultiHeadCausalAttention` keeps a module pickled whole before this ticket working: it has no instance attribute, and it never touches `q_norm`.

**Proposal.**

1. `src/nnx/nn/params/nn_transformer_params.py`:
   - Append after `causal: bool = True`. New fields always go at the end of the class, so positional pickles stay readable (FEAT-168):
     ```python
         # RMSNorm over each head's query and key before RoPE (QK-norm). Omitted
         # from state() when False.
         qk_norm: bool = False
     ```
   - In `__post_init__`, after the `causal` check:
     ```python
             if not isinstance(self.qk_norm, bool):
                 raise ValueError(f"NNTransformerParams.qk_norm must be a bool, got {self.qk_norm!r}")
     ```
   - In `state()`, after the `causal` lines: `if self.qk_norm is not False:` / `d["qk_norm"] = self.qk_norm`.
   - In `from_state`: `qk_norm=state.get("qk_norm", False),` after `causal=...`.

2. `src/nnx/nn/params/nn_transformer_params_builder.py`: append `"qk_norm",` to `_PARAMS_FIELDS` after `"causal",`, and add before `build()`:
   ```python
       def qk_norm(self, value: bool) -> NNTransformerParamsBuilder:
           """Toggle QK-norm: an RMSNorm over each head's query and key before
           RoPE. Default is False. The fluent contract is "last call wins" —
           `.qk_norm(True)` followed by `.qk_norm(False)` leaves the dataclass
           at the default (which `state()` then omits)."""
           self._fields["qk_norm"] = value
           return self
   ```

3. `src/nnx/nn/net/transformer_layers.py`, `MultiHeadCausalAttention`:
   - Append to the class docstring: ```"``qk_norm=True`` applies an RMSNorm over each head's query and key (``q_norm`` / ``k_norm``, one ``head_dim`` weight shared by all heads) after the head split and before RoPE, as Qwen3 does."```
   - Change FEAT-168's class-attribute comment to "Class-level defaults: a module pickled whole before an option existed has no instance attribute and keeps the earlier behaviour." and add `qk_norm: bool = False` under `causal: bool = True`.
   - Add the keyword-only argument `qk_norm: bool = False` after `causal`, store `self.qk_norm = qk_norm` after `self.causal = causal`, and after `self.rope = RoPE(...)`:
     ```python
             if qk_norm:
                 self.q_norm = RMSNorm(self.head_dim)
                 self.k_norm = RMSNorm(self.head_dim)
     ```
     With `qk_norm=False` no module is registered, so the default `state_dict` keys are unchanged.
   - In `forward`, directly after the `v = v.view(...)` line (L287) and before the "Apply RoPE" comment:
     ```python
             if self.qk_norm:  # per-head RMSNorm before RoPE (Qwen3 order)
                 q = self.q_norm(q)
                 k = self.k_norm(k)
     ```
     FEAT-171 later changes the K and V views; keep this block directly after them.
   - `TransformerBlock.__init__`: add keyword-only `qk_norm: bool = False` after `causal`, and pass `qk_norm=qk_norm` to `MultiHeadCausalAttention(...)`.

4. `src/nnx/nn/net/transformer_nn.py`: pass `qk_norm=params.qk_norm,` to `TransformerBlock(...)` after `causal=params.causal,`.

5. `src/nnx/interop/gguf/tensor_name_map.py`: `_UNEXPORTABLE_OPTIONS = {"causal": True, "qk_norm": False}`. The `nnx_transformer` GGUF layout and llama.cpp's llama architecture have no `attn_q_norm` / `attn_k_norm` tensors. Without this entry the export would still fail, but with the generic "no tensor slot for blocks.0.attn.q_norm.weight" error; the entry names the option instead. In the `write_gguf` and `map_tensors` docstrings, extend FEAT-168's parenthesis to ``(`causal=False`, `qk_norm=True`)``.

6. `src/nnx/peft/prefix.py`: `_DEFAULT_ATTENTION_OPTIONS = {"causal": True, "qk_norm": False}`. The patched forward does not apply `q_norm` / `k_norm`, so a prefix-tuned QK-norm net would silently compute a different attention. Extend the `Raises:` docstring parenthesis to ```(``causal=False``, ``qk_norm=True``)```.

7. Tests, appended to `tests/test_transformer_options.py` under a `# ---------------- qk_norm (FEAT-169) ----------------` header. Add `("qk_norm", True)` to `_PREFIX_REFUSED_OPTIONS`, and add the bullet ``` - ``qk_norm`` (FEAT-169): RMSNorm over each head's query and key before RoPE. ``` to the module docstring.
   - Helper `_rms(t, weight)`: `t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + 1e-6) * weight`.
   - `test_qk_norm_is_omitted_from_state_at_its_default_and_round_trips`: no `qk_norm` key by default; `True` emitted; `from_state` round trip.
   - `test_qk_norm_must_be_a_bool`: `_params(qk_norm=1)` raises `ValueError` matching `NNTransformerParams.qk_norm must be a bool`.
   - `test_qk_norm_adds_one_head_width_weight_per_projection`: the `state_dict` names ending in `q_norm.weight` / `k_norm.weight` are exactly `blocks.{i}.attn.{q,k}_norm.weight` for `i` in 0, 1 (in that order); `q_norm.weight.shape == (8,)`; a default net has no `q_norm` key.
   - `test_qk_norm_normalizes_each_head_before_rope`: eval `MultiHeadCausalAttention(32, 4, 16, qk_norm=True)` with `q_norm.weight` and `k_norm.weight` filled by `uniform_(0.5, 1.5)` under `torch.manual_seed(0)`. Reference: split `w_qkv(x)` into heads, `apply_rotary(_rms(q, q_norm.weight), cos, sin)` (same for k), `F.scaled_dot_product_attention(q, k, v, is_causal=True)`, merge, `w_o`. `assert_close(rtol=1e-5, atol=1e-6)`. The docstring explains that the non-uniform weight is what makes the order observable.
   - `test_qk_norm_cached_decoding_matches_the_full_forward`: eval net, tokens `[[3, 1, 4, 1, 5, 9, 2, 6]]`, `forward_with_cache` on the first 5 then one token at a time; concatenated logits `assert_close` to `net(tokens)` with `rtol=1e-5, atol=1e-5`.
   - `tests/test_interop_gguf_writer.py`: append `("qk_norm", True)` to `_GGUF_REFUSED_OPTIONS`.
   - `tests/test_builder_branching.py::_full_transformer`: add `qk_norm=True,` after `causal=False,`.

8. Docs.
   - `docs/lm.md` §1 row: `` `resid_dropout`, `causal`. `` becomes `` `resid_dropout`, `causal`, `qk_norm`. ``
   - `docs/lm.md` §6 "Architecture options" list (added by FEAT-168), new sub-bullet after `causal=False`:
     ```
         - `qk_norm=True` (builder: `.qk_norm(True)`) applies an RMSNorm over
           each head's query and key after the head split and before RoPE, as
           Qwen3 does (OLMo 2 normalizes the whole projection instead). It adds
           `blocks.{i}.attn.q_norm.weight` and `k_norm.weight`, each `head_dim`
           wide. Cached decoding is unchanged. `PrefixTuner` and GGUF export
           refuse it.
     ```
   - `docs/gguf.md` §3 refusal list (added by FEAT-168): add ``- `qk_norm=True` (no QK-norm tensors).``
   - Regenerate `docs/api.md`: `uv run python -m scripts.docs.build_api_reference`.

9. `CHANGELOG.md`, `## [Unreleased]` → `### Added`:
   ```markdown
   - **QK-norm for `TransformerNN`.** `NNTransformerParams(qk_norm=True)` (builder: `.qk_norm(True)`) applies an RMSNorm over each attention head's query and key before RoPE, the Qwen3 layout. The field is left out of `state()` at its default, so existing run ids do not change. `PrefixTuner` and GGUF export refuse it.
   ```

**Reference implementation.** `StableAttention` in `code/arch_b/12_attention_stability.py` (L41–L63) applies `nn.RMSNorm(self.dh)` to `q` and `k` after the head split (L50, L57). It uses no RoPE. This ticket uses NNx's own `RMSNorm` instead of `torch.nn.RMSNorm` (added in torch 2.4) so the FP32 accumulation and FP64 rule of #261 apply.

**Worker setup.** Branch from `develop`. `uv sync --frozen --all-extras` installs torch and every extra the tests need.

## Acceptance criteria

- [ ] The new `qk_norm` tests pass and fail on `develop` before the change. Check: `uv run pytest tests/test_transformer_options.py -k qk_norm`
- [ ] The default run id is unchanged: FEAT-168's pinned test passes unmodified, and `qk_norm` is absent from a default `state()`. Check: `uv run pytest tests/test_transformer_options.py::test_a_default_transformer_run_keeps_its_pinned_id tests/test_transformer_options.py::test_qk_norm_is_omitted_from_state_at_its_default_and_round_trips`
- [ ] The norm runs per head, before RoPE, and cached decoding equals the full forward. Check: `uv run pytest tests/test_transformer_options.py::test_qk_norm_normalizes_each_head_before_rope tests/test_transformer_options.py::test_qk_norm_cached_decoding_matches_the_full_forward`
- [ ] GGUF export and `PrefixTuner` refuse `qk_norm=True` with messages naming `NNTransformerParams(qk_norm=True)`. Check: `uv run pytest tests/test_interop_gguf_writer.py::test_write_gguf_refuses_an_option_gguf_cannot_express tests/test_transformer_options.py::test_prefix_tuner_refuses_a_non_default_attention_option`
- [ ] The every-field builder round trip carries `qk_norm`. Check: `uv run pytest tests/test_builder_branching.py`
- [ ] The existing transformer suites pass. Check: `uv run pytest tests/test_transformer_nn.py tests/test_transformer_layers.py tests/test_nn_transformer_params_builder.py tests/test_params_round_trip.py tests/test_peft_prefix.py`
- [ ] `uv run ruff check src/ tests/ examples/ scripts/` and `uv run ruff format --check src/ tests/ examples/ scripts/` pass. Check: `uv run ruff check src/ tests/ examples/ scripts/ && uv run ruff format --check src/ tests/ examples/ scripts/`
- [ ] `uv run pyright --warnings` passes. Check: `uv run pyright --warnings`
- [ ] `docs/api.md` is regenerated and the docs build is clean. Check: `uv run python -m scripts.docs.build_docs --check`
- [ ] `CHANGELOG.md` has the `### Added` bullet. Check: `grep -c "QK-norm for .TransformerNN." CHANGELOG.md` prints 1.

## Evidence

| Location | What it shows |
|---|---|
| [transformer_layers.py L281-L297](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/net/transformer_layers.py#L281-L297) | Head split then RoPE, with no normalization between them. |
| [transformer_layers.py L39-L68](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/net/transformer_layers.py#L39-L68) | NNx `RMSNorm`: ones init, `eps=1e-6`, FP32 accumulation, last-axis norm. |
| [transformer_layers.py L231-L260](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/net/transformer_layers.py#L231-L260) | `MultiHeadCausalAttention.__init__`. |
| [transformer_layers.py L320-L350](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/net/transformer_layers.py#L320-L350) | `TransformerBlock.__init__` builds the attention module. |
| [nn_transformer_params.py L132-L145](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/params/nn_transformer_params.py#L132-L145) | The `state()` omit block. |
| [nn_transformer_params_builder.py L37-L55](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/params/nn_transformer_params_builder.py#L37-L55) | `_PARAMS_FIELDS`. |
| [tensor_name_map.py L236-L294](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/interop/gguf/tensor_name_map.py#L236-L294) | The GGUF map has no QK-norm slot; unread state is refused generically. |
| [prefix.py L325-L338](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/peft/prefix.py#L325-L338) | `PrefixTuner`'s patched forward splits heads and applies RoPE without any norm. |
| [test_builder_branching.py L98-L119](https://github.com/thekaveh/NNx/blob/747ac31/tests/test_builder_branching.py#L98-L119) | `_full_transformer`. |
| [arch_b/12_attention_stability.py](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/arch_b/12_attention_stability.py) | Research `StableAttention`: per-head `RMSNorm` on q and k. |
| [arch_b/12_attention_stability.out](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/arch_b/12_attention_stability.out) | NNx-vs-raw parity 5.78e-07; needed a subclass and a registered factory. |
| [nnx_mapping_architecture_b.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_architecture_b.md) | §14 P-TFM-OPTS proposes `qk_norm` with a GGUF refusal. |
| `transformers` 5.25.0 `models/qwen3/modeling_qwen3.py` L229–L250 | Qwen3: per-head `q_norm` / `k_norm` over `head_dim`, applied before `apply_rotary_pos_emb`. |
| `transformers` 5.25.0 `models/olmo2/modeling_olmo2.py` L209–L233 | OLMo 2: `q_norm` over the whole projection, before the head split and before RoPE. |
| #261, #525, #889 | RMSNorm precision; GGUF refusal convention and docs. |

## Scope

**In:** `NNTransformerParams.qk_norm`, its builder setter and validation; `q_norm` / `k_norm` in `MultiHeadCausalAttention`; GGUF and `PrefixTuner` refusals; tests, docs and CHANGELOG.

**Out:**
- OLMo 2's whole-projection QK-norm, logit soft-capping, attention sinks and value residuals (the rest of the study's stability bundle); no ticket in this batch.
- QK-norm for `ViTNN`.
- Changes to the Hugging Face Llama export (FEAT-174): `LlamaForCausalLM` has no QK-norm, and `write_hf_llama` refuses `qk_norm` through its `_MAPPED_PARAMS` allow-list whichever ticket lands first (FEAT-171 adds a test that pins it). The llama-architecture GGUF (FEAT-175) inherits the `map_tensors` refusal.

## Dependencies

**Blocked by:** FEAT-168 (its `causal` field is the field this one follows; its `_UNEXPORTABLE_OPTIONS`, `_DEFAULT_ATTENTION_OPTIONS`, `_PREFIX_REFUSED_OPTIONS`, `_GGUF_REFUSED_OPTIONS` and pinned run id test are extended here).

**Blocks:** FEAT-170.

**Related:** #261, #525, #889; FEAT-174, FEAT-175.
