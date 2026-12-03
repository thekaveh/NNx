---
id: FEAT-172
title: "[FEAT-172] Add a Dynamic Tanh normalization option to TransformerNN"
labels: ["enhancement", "area: model-integration", "priority: P3", "roadmap: 2026-12-03"]
sources: ["AB P-TFM-OPTS norm", "AB code/arch_b/10_dyt.py"]
depends_on: ["FEAT-171"]
related_issues: [261, 525, 889]
status: READY
---

**Category:** Model Integration · **Priority:** P3 · **Size:** S · **Evidence:** read at `747ac31` (develop); re-checked at `a237f15`; measured in the roadmap study at `5235014`

## Summary

FEAT-172: every `TransformerNN` normalization layer is an `RMSNorm`, and the study could swap in Dynamic Tanh (DyT) only by a registered factory that walks the module tree. This ticket adds `NNTransformerParams.norm: Literal["rms", "dyt"] = "rms"`. With `"dyt"`, each block's two pre-norms and the output norm become `DyT`: `weight * tanh(alpha * x) + bias`, with one learnable scalar `alpha` per layer, initialized to 0.5. The field is left out of `state()` at its default. GGUF export and the Hugging Face Llama export refuse a DyT net.

## Context

**What happens today.** `TransformerBlock` hard-codes its norms (`src/nnx/nn/net/transformer_layers.py` L340 and L348):

```python
        self.norm1 = RMSNorm(d_model)
        ...
        self.norm2 = RMSNorm(d_model)
```

and so does the network's output norm (`src/nnx/nn/net/transformer_nn.py` L36 and L68):

```python
    norm_out: RMSNorm
    ...
        self.norm_out = RMSNorm(params.d_model)
```

The GGUF map exports each norm as one weight vector (`blk.{i}.attn_norm.weight`, `blk.{i}.ffn_norm.weight`, `output_norm.weight`; `src/nnx/interop/gguf/tensor_name_map.py` L248–L249, L264–L265, L273–L274), and the writer records RMSNorm's epsilon (`writer.py` L275).

**Why it matters.** The roadmap study (reports/NNx research and ecosystem roadmap.md, [permalink](https://github.com/thekaveh/NNx/blob/173f95b/reports/NNx%20research%20and%20ecosystem%20roadmap.md)) lists `norm` among the `NNTransformerParams` options (P-TFM-OPTS). Its DyT experiment ([`nnx_mapping_architecture_b.md`](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_architecture_b.md) §3, script [`code/arch_b/10_dyt.py`](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/arch_b/10_dyt.py)) found:
- A generic `replace_norms` helper "silently replaces **0** modules on NNx nets, because NNx uses its own `RMSNorm` class" (`norms replaced by replace_norms(): 0 | NNx RMSNorm modules left: 5`). The script needed its own `swap_nnx_norms` and a registered factory (`arch_b.lm_norm@1`) to train a DyT `TransformerNN`.
- With that factory, NNx trains DyT exactly as a raw loop does (`max |loss_nnx - loss_raw| over 36 steps = 7.15e-07`) and rebuilds from the LAST checkpoint with the same logits.
- A config field removes the factory: the option then reaches `run.yaml`, the run id, `NNCheckpoint` and `save_pretrained` like any other field.

**History.**
- FEAT-168 to FEAT-171 add `causal`, `qk_norm`, `attn_gate` and `n_kv_heads`, the pinned default run id test, the GGUF refusal table and the Hugging Face refusal test this ticket extends.
- #261 (FIX-026) made `RMSNorm` accumulate in at least FP32 and keep FP64. DyT computes no mean or variance, so it has no accumulation to protect; its output dtype follows the usual input/parameter promotion, as RMSNorm's does.
- #525 and #889 set and document the GGUF `TypeError` refusal convention.
- No board issue covers DyT or normalization-free transformers.

**Background for the worker.**
- *Dynamic Tanh (DyT)*: "Transformers without Normalization" (Zhu, Chen, He, LeCun, Liu; CVPR 2025; arXiv 2503.10622). DyT replaces a normalization layer with the elementwise `DyT(x) = weight * tanh(alpha * x) + bias`: `alpha` is one learnable scalar, `weight` (ones) and `bias` (zeros) are per channel. It computes no statistic over the channels, so it needs no reduction. The paper reports that ViT, ConvNeXt, DiT, wav2vec and LLaMA models with DyT match or beat their normalized versions. The study's notes quote ImageNet-1K ViT-B accuracy of 82.3 (LayerNorm) and 82.5 (DyT).
- *Reference implementation*: `jiachenzhu/DyT` (MIT), `dynamic_tanh.py`: `DynamicTanh(normalized_shape, channels_last, alpha_init_value=0.5)` with `self.alpha = nn.Parameter(torch.ones(1) * alpha_init_value)`, `weight = ones`, `bias = zeros`, and `forward` = `torch.tanh(self.alpha * x) * self.weight + self.bias`. This ticket's `DyT` is that module for the channels-last case, which is the only case `TransformerNN` has.
- *Initial alpha*: this ticket uses the reference default `alpha_init_value=0.5` for every DyT layer, as the constant `DYT_ALPHA_INIT`. The repository's LLaMA recipe (`other_tasks/LLaMA/README.md`) sets a separate value per position and model size, smaller for larger models: `--attn_alpha_init_value` / `--ffn_alpha_init_value` / `--dec_alpha_init_value` = 0.8 / 0.2 / 0.2 (LLaMA2 7B), 0.6 / 0.15 / 0.15 (13B), 0.2 / 0.05 / 0.05 (34B and 70B). Those values are tuned for billions of parameters and do not transfer to NNx's small models.
- *What the study measured at NNx's scale* (`code/arch_b/10_dyt.out`, 36 updates of a tiny LM): RMSNorm reached val NLL 1.6300 (token accuracy 0.785); DyT with α0 = 0.5 reached 2.7603 (0.098); DyT with α0 = 2.0 reached 1.9818 (0.283). DyT learns more slowly than RMSNorm at this scale, and a larger α0 closes much of the gap. The docs must say this. A configurable α0 is out of scope here (see Scope).
- *Cost*: eager DyT forward + backward took 0.998 ms against 0.420 ms for NNx's `RMSNorm` (64×16×256, CPU; `10_dyt.out`).
- *Which norms change*: `norm1` and `norm2` of every `TransformerBlock` and `TransformerNN.norm_out`. The per-head QK-norm modules of FEAT-169 (`attn.q_norm`, `attn.k_norm`) stay `RMSNorm`: they exist to bound the attention logits, which a normalization does and DyT does not guarantee.
- *State dict*: a DyT layer holds `alpha` (shape `(1,)`), `weight` and `bias`, so a DyT net has the keys `blocks.{i}.norm1.alpha`, `blocks.{i}.norm1.weight`, `blocks.{i}.norm1.bias`, and so on. A default net's keys do not change.
- *Exports*: llama.cpp's graphs and `LlamaForCausalLM` apply RMSNorm with one weight vector; neither has a slot for `alpha` or `bias`. GGUF export refuses through FEAT-168's `_UNEXPORTABLE_OPTIONS`. `write_hf_llama` (FEAT-174) refuses through its `_MAPPED_PARAMS` allow-list, because `norm` appears in `state()` only when it is `"dyt"`.
- *Omit-when-default, pinned run id, refusal tables*: see FEAT-168. `plain_str` stores a NumPy string as plain text: see FEAT-170.

**Proposal.**

1. `src/nnx/nn/params/nn_transformer_params.py`:
   - Below `ATTN_GATES` (FEAT-170):
     ```python
     # The normalizations `NNTransformerParams.norm` accepts.
     NORMS = ("rms", "dyt")
     ```
   - Append after `n_kv_heads: Optional[int] = None`:
     ```python
         # The block and output normalization: "rms" (RMSNorm) or "dyt" (Dynamic
         # Tanh, weight * tanh(alpha * x) + bias). Omitted from state() when "rms".
         norm: Literal["rms", "dyt"] = "rms"
     ```
   - In `__post_init__`, after the `n_kv_heads` block:
     ```python
             if not isinstance(self.norm, str) or self.norm not in NORMS:
                 raise ValueError(f"NNTransformerParams.norm must be one of {NORMS}, got {self.norm!r}")
             object.__setattr__(self, "norm", plain_str(self.norm))
     ```
   - In `state()`: `if self.norm != "rms":` / `d["norm"] = self.norm`. In `from_state`: `norm=state.get("norm", "rms"),`.

2. `src/nnx/nn/params/nn_transformer_params_builder.py`: append `"norm",` to `_PARAMS_FIELDS`; add before `build()`:
   ```python
       def norm(self, kind: Literal["rms", "dyt"]) -> NNTransformerParamsBuilder:
           """Choose the block and output normalization: `"rms"` (RMSNorm, the
           default) or `"dyt"` (Dynamic Tanh). The fluent contract is "last
           call wins" — `.norm("dyt")` followed by `.norm("rms")` leaves the
           dataclass at the default (which `state()` then omits)."""
           self._fields["norm"] = kind
           return self
   ```

3. `src/nnx/nn/net/transformer_layers.py`:
   - Module docstring: change "Pre-norm with RMSNorm (no LayerNorm bias term)." to "Pre-norm with RMSNorm (no LayerNorm bias term), or Dynamic Tanh with ``NNTransformerParams(norm="dyt")``." and add ``DyT`` to the first line's list.
   - Directly before `class RoPE(nn.Module):`:
     ```python
     # DyT's initial alpha: the default of the reference implementation
     # (jiachenzhu/DyT, dynamic_tanh.py, alpha_init_value=0.5).
     DYT_ALPHA_INIT = 0.5


     class DyT(nn.Module):
         """Dynamic Tanh: ``weight * tanh(alpha * x) + bias`` over the last axis.

         A normalization-free stand-in for a norm layer (Zhu et al., "Transformers
         without Normalization", CVPR 2025, arXiv 2503.10622): ``alpha`` is one
         learnable scalar that starts at ``alpha_init``; ``weight`` (ones) and
         ``bias`` (zeros) are per-channel. No statistic is computed, so the output
         dtype follows the input and parameter dtypes.
         """

         def __init__(self, dim: int, alpha_init: float = DYT_ALPHA_INIT):
             super().__init__()
             require_finite_real(alpha_init, "alpha_init", owner="DyT")
             self.alpha = nn.Parameter(torch.full((1,), float(alpha_init)))
             self.weight = nn.Parameter(torch.ones(dim))
             self.bias = nn.Parameter(torch.zeros(dim))

         def forward(self, x: torch.Tensor) -> torch.Tensor:
             return torch.tanh(self.alpha * x) * self.weight + self.bias


     def make_norm(kind: str, dim: int) -> nn.Module:
         """The norm layer ``NNTransformerParams.norm`` names: ``RMSNorm`` for
         ``"rms"``, ``DyT`` for ``"dyt"``."""
         if kind == "rms":
             return RMSNorm(dim)
         if kind == "dyt":
             return DyT(dim)
         raise ValueError(f"norm must be 'rms' or 'dyt', got {kind!r}")
     ```
     `require_finite_real` is already imported (L26).
   - `TransformerBlock`: add the keyword-only argument `norm: str = "rms"` after `n_kv_heads`; replace `self.norm1 = RMSNorm(d_model)` with `self.norm1 = make_norm(norm, d_model)` and `self.norm2 = RMSNorm(d_model)` with `self.norm2 = make_norm(norm, d_model)`. Change the class docstring's first line to `"""Pre-norm decoder block: x = x + attn(norm1(x)); x = x + ffn(norm2(x)).` and add: "``norm1`` and ``norm2`` are ``RMSNorm``, or ``DyT`` with ``norm="dyt"``."
   - Do not export `DyT` or `make_norm` from `nnx` or `nnx.nn.net`: `RMSNorm` is not exported either.

4. `src/nnx/nn/net/transformer_nn.py`:
   - L21: `from .transformer_layers import TransformerBlock, make_norm` (`RMSNorm` is no longer used here).
   - L36: `norm_out: nn.Module  # RMSNorm, or DyT with NNTransformerParams(norm="dyt")`.
   - Pass `norm=params.norm,` to `TransformerBlock(...)` after `n_kv_heads=params.n_kv_heads,`.
   - L68: `self.norm_out = make_norm(params.norm, params.d_model)`.
   - Module docstring L4: "RMSNorm output normalization sits between" → "An output normalization (RMSNorm, or DyT with ``norm="dyt"``) sits between".

5. `src/nnx/interop/gguf/tensor_name_map.py`: add `"norm": "rms"` to `_UNEXPORTABLE_OPTIONS`, so it reads `{"causal": True, "qk_norm": False, "attn_gate": "none", "norm": "rms"}`. Extend the `map_tensors` and `write_gguf` `Raises:` parenthesis with `` `norm="dyt"` ``. Without this entry the export would still fail on the unread `alpha` and `bias` tensors, but with a message about state the map does not read instead of the option.

6. `src/nnx/peft/prefix.py`: no change. `PrefixTuner` patches only the attention forward and runs each block's own `norm1` and `norm2`, so it supports a DyT net. `PromptTuner` calls `model.norm_out` (`src/nnx/peft/prompt.py` L158), so it does too.

7. Tests.
   - `tests/test_transformer_options.py`, under `# ---------------- norm (FEAT-172) ----------------`; import `DYT_ALPHA_INIT`, `DyT` and `RMSNorm` from `nnx.nn.net.transformer_layers`, and add a module-docstring bullet ``` - ``norm`` (FEAT-172): ``"dyt"`` replaces the block and output RMSNorms with Dynamic Tanh. ```
     ```python
     def test_norm_is_omitted_from_state_at_its_default_and_round_trips():
         assert "norm" not in _params().state()
         dyt = _params(norm="dyt")
         assert dyt.state()["norm"] == "dyt"
         assert NNTransformerParams.from_state(dyt.state()) == dyt


     @pytest.mark.parametrize("kind", ["layer", "RMS", None, 1])
     def test_norm_must_be_a_known_kind(kind):
         with pytest.raises(ValueError, match="NNTransformerParams.norm must be one of"):
             _params(norm=kind)


     def test_dyt_replaces_every_block_and_output_norm():
         net = TransformerNN(_params(norm="dyt", qk_norm=True))
         norms = [net.blocks[0].norm1, net.blocks[0].norm2, net.blocks[1].norm1, net.blocks[1].norm2, net.norm_out]
         assert all(type(m) is DyT for m in norms)
         assert all(m.alpha.item() == DYT_ALPHA_INIT == 0.5 for m in norms)
         assert type(net.blocks[0].attn.q_norm) is RMSNorm  # QK-norm stays an RMSNorm over each head
         assert {"blocks.0.norm1.alpha", "blocks.0.norm1.weight", "blocks.0.norm1.bias"} <= set(net.state_dict())


     def test_dyt_computes_weight_times_tanh_of_alpha_x_plus_bias():
         torch.manual_seed(0)
         norm = DyT(8, alpha_init=0.7)
         with torch.no_grad():
             norm.weight.uniform_(0.5, 1.5)
             norm.bias.uniform_(-0.5, 0.5)
         x = torch.randn(2, 3, 8)
         torch.testing.assert_close(norm(x), norm.weight * torch.tanh(0.7 * x) + norm.bias)
         assert norm.half()(x.half()).dtype == torch.float16


     def test_a_trained_dyt_alpha_survives_a_checkpoint_reload(tmp_path):
         model = NNModel(net_params=_params(norm="dyt"), params=_model_params())
         with torch.no_grad():
             for module in model.net.modules():
                 if isinstance(module, DyT):
                     module.alpha.fill_(2.0)
         path = tmp_path / "dyt.ckpt"
         NNCheckpoint(
             idp=None, model_params=model.params, net_params=model.net_params, net_state=model.net.state_dict()
         ).to_file(str(path))
         loaded = NNCheckpoint.from_file(str(path))
         assert loaded is not None
         restored = NNModel.from_checkpoint(loaded)
         assert restored.net_params.norm == "dyt"
         assert [m.alpha.item() for m in restored.net.modules() if isinstance(m, DyT)] == [2.0] * 5


     def test_dyt_cached_decoding_matches_the_full_forward():
         torch.manual_seed(0)
         net = TransformerNN(_params(norm="dyt")).eval()
         tokens = torch.tensor([[3, 1, 4, 1, 5, 9, 2, 6]])
         with torch.no_grad():
             full = net(tokens)
             logits, cache = net.forward_with_cache(tokens[:, :5])
             steps = [logits]
             for i in range(5, 8):
                 logits, cache = net.forward_with_cache(tokens[:, i : i + 1], past_kvs=cache)
                 steps.append(logits)
         torch.testing.assert_close(torch.cat(steps, dim=1), full, rtol=1e-5, atol=1e-5)
     ```
   - `tests/test_interop_gguf_writer.py`: append `("norm", "dyt")` to `_GGUF_REFUSED_OPTIONS`.
   - `tests/test_interop_hf_llama.py`: append `("norm", "dyt")` to `_HF_REFUSED_OPTIONS` (FEAT-171).
   - `tests/test_builder_branching.py::_full_transformer`: add `norm="dyt",` after `n_kv_heads=1,`.

8. Docs.
   - `docs/lm.md` §1 row: add `` `norm` `` after `` `n_kv_heads` ``. In the `nnx.TransformerNN` row, "final RMSNorm" becomes "final RMSNorm (or DyT)".
   - `docs/lm.md` §6 "Architecture options", new sub-bullet:
     ```
         - `norm="dyt"` (builder: `.norm("dyt")`) replaces each block's two
           RMSNorms and the output RMSNorm with Dynamic Tanh,
           `weight * tanh(alpha * x) + bias` ("Transformers without
           Normalization", CVPR 2025). `alpha` is one learnable scalar per
           layer and starts at 0.5, the reference implementation's default.
           At NNx's toy scale DyT learned more slowly than RMSNorm in the
           roadmap study (val NLL 2.76 against 1.63 after 36 updates; 1.98
           with a starting alpha of 2.0), so compare it against RMSNorm on
           your own task. QK-norm (`qk_norm=True`) stays an RMSNorm. GGUF and
           Hugging Face Llama exports refuse it.
     ```
   - `docs/gguf.md` §3 refusal list (FEAT-168): add ``- `norm="dyt"` (llama.cpp applies RMSNorm; there is no DyT `alpha` or `bias` tensor).``
   - Regenerate `docs/api.md`: `uv run python -m scripts.docs.build_api_reference`.

9. `CHANGELOG.md`, `## [Unreleased]` → `### Added`:
   ```markdown
   - **Dynamic Tanh normalization for `TransformerNN`.** `NNTransformerParams(norm="dyt")` (builder: `.norm("dyt")`) replaces the block and output RMSNorms with DyT, `weight * tanh(alpha * x) + bias` with a learnable scalar `alpha` starting at 0.5 (Zhu et al., CVPR 2025). The field is left out of `state()` at its default, so existing run ids do not change. GGUF and Hugging Face Llama exports refuse it.
   ```

**Reference implementation.** `DyT` in [`code/arch_b/10_dyt.py`](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/arch_b/10_dyt.py) and `DynamicTanh` in `jiachenzhu/DyT` `dynamic_tanh.py` compute the same function as step 3. The study's `swap_nnx_norms` replaced `RMSNorm` modules after construction; step 3 builds the right module in the first place, so no factory is needed and the option is recorded in the config.

**Worker setup.** Branch from `develop`. `uv sync --frozen --all-extras` installs torch and every extra the tests need.

## Acceptance criteria

- [ ] The new `norm` and DyT tests pass and fail on `develop` before the change. Check: `uv run pytest tests/test_transformer_options.py -k "norm or dyt"`
- [ ] The default run id is unchanged: FEAT-168's pinned test passes unmodified, and `norm` is absent from a default `state()`. Check: `uv run pytest tests/test_transformer_options.py::test_a_default_transformer_run_keeps_its_pinned_id tests/test_transformer_options.py::test_norm_is_omitted_from_state_at_its_default_and_round_trips`
- [ ] `norm="dyt"` replaces all five norms with `DyT` (alpha 0.5), keeps QK-norm an `RMSNorm`, computes `weight * tanh(alpha * x) + bias`, and decodes from the cache as the full forward does. Check: `uv run pytest tests/test_transformer_options.py -k "dyt_replaces or dyt_computes or dyt_cached"`
- [ ] A trained alpha survives an `NNCheckpoint` reload. Check: `uv run pytest tests/test_transformer_options.py::test_a_trained_dyt_alpha_survives_a_checkpoint_reload`
- [ ] GGUF export refuses a DyT net with the `NNTransformerParams(norm='dyt')` message, and `write_hf_llama` refuses it with "write_hf_llama cannot express norm". Check: `uv run pytest tests/test_interop_gguf_writer.py::test_write_gguf_refuses_an_option_gguf_cannot_express tests/test_interop_hf_llama.py::test_write_hf_llama_refuses_an_option_llama_cannot_express`
- [ ] The every-field builder round trip carries `norm`, and the existing transformer, PEFT and GGUF suites pass. Check: `uv run pytest tests/test_builder_branching.py tests/test_transformer_nn.py tests/test_transformer_layers.py tests/test_nn_transformer_params_builder.py tests/test_params_round_trip.py tests/test_peft_prefix.py tests/test_peft_prompt.py tests/test_interop_gguf_writer.py tests/test_legacy_net_pickles.py`
- [ ] `uv run ruff check src/ tests/ examples/ scripts/` and `uv run ruff format --check src/ tests/ examples/ scripts/` pass. Check: `uv run ruff check src/ tests/ examples/ scripts/ && uv run ruff format --check src/ tests/ examples/ scripts/`
- [ ] `uv run pyright --warnings` passes. Check: `uv run pyright --warnings`
- [ ] `docs/api.md` is regenerated and the docs build is clean. Check: `uv run python -m scripts.docs.build_docs --check`
- [ ] `CHANGELOG.md` has the `### Added` bullet. Check: `grep -c "Dynamic Tanh normalization for .TransformerNN." CHANGELOG.md` prints 1.

## Evidence

| Location | What it shows |
|---|---|
| [transformer_layers.py L320-L361](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/net/transformer_layers.py#L320-L361) | `TransformerBlock` builds `RMSNorm` for `norm1` and `norm2`. |
| [transformer_layers.py L39-L68](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/net/transformer_layers.py#L39-L68) | NNx's own `RMSNorm` class (not `nn.RMSNorm`). |
| [transformer_nn.py L21-L68](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/net/transformer_nn.py#L21-L68) | `norm_out: RMSNorm` and its construction. |
| [tensor_name_map.py L246-L274](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/interop/gguf/tensor_name_map.py#L246-L274) | GGUF exports each norm as one weight vector. |
| [writer.py L275](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/interop/gguf/writer.py#L275) | The writer records RMSNorm's epsilon. |
| [prompt.py L158](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/peft/prompt.py#L158) | `PromptTuner` calls `norm_out` as a module. |
| [nnx_mapping_architecture_b.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_architecture_b.md) | §3: DyT grade, `replace_norms` replaced 0 modules, proposed `norm` field and GGUF refusal. |
| [arch_b/10_dyt.py](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/arch_b/10_dyt.py) | `DyT`, `swap_nnx_norms`, the `arch_b.lm_norm@1` factory. |
| [arch_b/10_dyt.out](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/arch_b/10_dyt.out) | Val NLL 1.6300 (RMSNorm), 2.7603 (DyT α0 0.5), 1.9818 (DyT α0 2.0); parity 7.15e-07; DyT 0.998 ms vs RMSNorm 0.420 ms. |
| `jiachenzhu/DyT` `dynamic_tanh.py`, `other_tasks/LLaMA/README.md` | `alpha_init_value=0.5`; LLaMA α0 per position and size. |
| #261, #525, #889 | RMSNorm accumulation; GGUF refusal convention and docs. |

## Scope

**In:** `NNTransformerParams.norm`, its builder setter and validation; `DyT`, `DYT_ALPHA_INIT` and `make_norm` in `transformer_layers.py`; `norm` threaded through `TransformerBlock` and `TransformerNN.norm_out`; the GGUF refusal; tests, docs and CHANGELOG.

**Out:**
- A configurable starting alpha (the study's `norm_alpha_init`), or per-position values as in the LLaMA recipe. Changing `alpha` by hand after construction is not recorded in the config, so a run rebuilt from `run.yaml` would start at 0.5 again; a follow-up ticket should add the field if users need it.
- Derf (`erf`-based, CVPR 2026), which the study tested next to DyT.
- `norm` for `ViTNN` (`NNViTParams`).
- DyT for the QK-norm modules.
- Mapping DyT into GGUF or the Hugging Face format.

## Dependencies

**Blocked by:** FEAT-171 (the option chain; it also adds `_HF_REFUSED_OPTIONS` and makes FEAT-174 land first).
- Assumes FEAT-174 provides `write_hf_llama` with the `_MAPPED_PARAMS` allow-list and the message `write_hf_llama cannot express {keys} in a Hugging Face Llama checkpoint; …`, as its ticket gives them.

**Blocks:** FEAT-173.

**Related:** #261, #525, #889.
