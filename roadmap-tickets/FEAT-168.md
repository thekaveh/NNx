---
id: FEAT-168
title: "[FEAT-168] Add a bidirectional option to TransformerNN"
labels: ["enhancement", "area: model-integration", "priority: P2", "roadmap: 2026-12-03"]
sources: ["GA Q5 P-TFM-OPTS T1", "GA code/gen_a/05_masked_diffusion_lm.out"]
depends_on: ["FEAT-145"]
related_issues: [85, 525, 889, 203]
status: READY
---

**Category:** Model Integration · **Priority:** P2 · **Size:** M · **Evidence:** read at `747ac31` (develop); re-checked at `a237f15`; measured in the roadmap study at `5235014`

## Summary

FEAT-168: `TransformerNN` always applies a causal mask, so it cannot serve as the bidirectional denoiser of a masked diffusion LM or a masked LM. This ticket adds `NNTransformerParams.causal: bool = True`. With `causal=False` every position attends to every position. The field is left out of `state()` at its default, so no run id changes. Cached decoding, `GenerativeNNModel`, `CausalLMTask`, `PrefixTuner` and GGUF export refuse a bidirectional net with exact messages. The ticket also adds the shared pieces the rest of the option chain (FEAT-169 to FEAT-173) extends: a pinned default run id test, a GGUF option refusal, a `PrefixTuner` option refusal, and positional-pickle defaults for `NNTransformerParams`.

## Context

**What happens today.** `MultiHeadCausalAttention.forward` builds the causal mask unconditionally (`src/nnx/nn/net/transformer_layers.py` L304–L311):

```python
        # Build the additive causal mask. Under the cache path (T_q < T_kv),
        # only the trailing T_q rows of the full T_kv x T_kv mask apply.
        kv_len = k.size(-2)
        mask = build_causal_mask(seq_len=kv_len, device=x.device)
        if t < kv_len:
            mask = mask[-t:, :]

        attn_out = multi_head_causal_attention(q, k, v, mask, dropout_p=self.attn_dropout if self.training else 0.0)
```

`NNTransformerParams` has no field for the attention direction. Its optional fields follow one rule (`src/nnx/nn/params/nn_transformer_params.py` L132–L145):

```python
        # Omit-when-default invariants (see module docstring). These
        # exist so a "vanilla" TRANSFORMER config hashes to a stable
        # run.id even as we add more knobs over time.
        if self.ffn_mult != 4:
            d["ffn_mult"] = self.ffn_mult
        if self.rope_base != 10000.0:
            d["rope_base"] = self.rope_base
        if self.tie_embeddings is not True:
            d["tie_embeddings"] = self.tie_embeddings
        if self.attn_dropout != 0.0:
            d["attn_dropout"] = self.attn_dropout
        if self.resid_dropout != 0.0:
            d["resid_dropout"] = self.resid_dropout
        return d
```

**Why it matters.** The roadmap study (reports/NNx research and ecosystem roadmap.md, [permalink](https://github.com/thekaveh/NNx/blob/173f95b/reports/NNx%20research%20and%20ecosystem%20roadmap.md)) trained a masked diffusion LM on NNx. Its script [`code/gen_a/05_masked_diffusion_lm.py`](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/gen_a/05_masked_diffusion_lm.py) had two workarounds. Workaround A built a bidirectional net from `nnx.ViTBlock` (no RoPE). Workaround B patched `transformer_layers.build_causal_mask` process-wide to return zeros. The [output](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/gen_a/05_masked_diffusion_lm.out) shows why a config field is needed: "workaround B (mask patched, RoPE kept), 2,000 steps: successor pairs 1.000, infilling acc 1.000; after the patch is lifted (e.g. a reloaded checkpoint) the same weights give successor pairs 1.000, infilling acc 0.300 (silently causal)". A reloaded checkpoint does not know it was trained bidirectionally. A `causal` field is stored in `state()`, so `run.yaml`, checkpoints and `save_pretrained` rebuild the same net.

**History.**
- #85 set the rule this ticket follows: emit a new field "only when present, and **omit them when they equal the uniform value**, so existing net-wide configs keep hashing to the same `run.id`".
- #525 (FIX-058) made GGUF export refuse, with a `TypeError` before anything is written, a net whose stored weights differ from what the forward computes. This ticket refuses a non-default architecture option the same way.
- #889 (FIX-132) documented the GGUF refusals in `docs/gguf.md` §3. This ticket adds to that paragraph.
- #203 (FIX-004) made the manual (dropout) attention path dtype-safe. A bidirectional net with `attn_dropout > 0` runs that path with no mask.
- No open or closed issue covers a bidirectional `TransformerNN`.

**Background for the worker.**
- *Causal mask*: a decoder LM lets position `t` attend only to positions `<= t`, so the logit at `t` predicts token `t + 1` without seeing it. `build_causal_mask` returns an additive `(T, T)` float mask with `-inf` above the diagonal.
- *Bidirectional encoder*: the same blocks with no mask, so every position attends to every position. BERT is the classic example ("BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding", 2018, arXiv 1810.04805).
- *Masked diffusion LM*: a language model trained to fill in randomly masked tokens at random mask ratios, then sampled by unmasking a few tokens per step. It needs a bidirectional denoiser. See MDLM ("Simple and Effective Masked Diffusion Language Models", Sahoo et al., 2024, arXiv 2406.07524) and LLaDA ("Large Language Diffusion Models", Nie et al., 2025, arXiv 2502.09992).
- *KV cache*: `TransformerNN.forward_with_cache` keeps each layer's keys and values for the tokens already seen and processes only new tokens. This is valid only when earlier positions never attend to later ones, that is, only for a causal net.
- *SDPA*: `torch.nn.functional.scaled_dot_product_attention`. `multi_head_causal_attention` (L172–L228) calls it when there is no attention dropout, and otherwise runs a manual softmax-dropout path.
- *FEAT-145*: lands before this ticket. It replaces the mask block quoted above with a selection that sets two variables, `mask` and `is_causal`: `is_causal=True` and no mask when the query and key lengths are equal, no mask for a one-token decode step, and an explicit mask for a multi-token step with a cache. `multi_head_causal_attention` gains a keyword-only `is_causal: bool = False` and accepts `mask=None`.
- *Run id*: `NNRun.__post_init__` hashes `str()` of the model, net and train `state()` dicts with MD5 (`src/nnx/nn/params/nn_run.py` L937–L974). A key added to a default config's `state()` changes every existing run id. A field is therefore emitted only when it differs from its default ("omit-when-default"; module docstring of `nn_transformer_params.py`, L11–L15).
- *Positional pickles*: a frozen `slots` dataclass pickles as a list of field values in declaration order. Python's generated `__setstate__` leaves any field missing from an older pickle unset, so the first read raises `AttributeError`. `pickle_with_trailing_defaults(cls)` (`src/nnx/nn/params/_pickling.py` L7–L38) restores a missing trailing field with its default. `NNModelParams` already uses it (`nn_model_params.py` L154). `NNTransformerParams` does not yet.
- *`LMTaskError`*: the `ValueError` subclass every `CausalLMTask` refusal raises (`src/nnx/lm_tasks.py` L84).
- *`Objective.check_run(model, *, optimizers, callbacks)`*: an objective hook that `NNModel.train` and `Trainer.train` call before any run is reserved (`src/nnx/objectives.py` L219–L225). The default accepts every run.
- *`PrefixTuner`*: `nnx.peft.prefix.PrefixTuner` replaces each block's attention `forward` with `_prefix_patched_forward` (`src/nnx/peft/prefix.py` L306–L391). That function re-implements the default attention and always builds a causal mask (L369).
- *GGUF export*: `write_gguf` (`src/nnx/interop/gguf/writer.py`) reads the net through `map_tensors` (`tensor_name_map.py` L198) before it creates any directory (L232, L243). GGUF has no key that records the attention direction.

**Proposal.**

1. `src/nnx/nn/params/nn_transformer_params.py`:
   - Add `from ._pickling import pickle_with_trailing_defaults` below the `Activations` import.
   - Add the field after `resid_dropout: float = 0.0` (it must be the last field; every later option is appended after it):
     ```python
         # Attention direction. True: each position attends to itself and earlier
         # positions (a decoder). False: every position attends to every position
         # (a bidirectional encoder, e.g. a masked-diffusion denoiser). New fields
         # are appended after this one: positional pickles restore a missing
         # trailing field with its default (pickle_with_trailing_defaults below).
         causal: bool = True
     ```
   - In `__post_init__`, directly after the `tie_embeddings` check (L97–L98):
     ```python
             if not isinstance(self.causal, bool):  # a truthy string would mask while run.yaml recorded it
                 raise ValueError(f"NNTransformerParams.causal must be a bool, got {self.causal!r}")
     ```
   - In `state()`, after the `resid_dropout` lines and before `return d`:
     ```python
             if self.causal is not True:
                 d["causal"] = self.causal
     ```
   - In `from_state`, add `causal=state.get("causal", True),` after `resid_dropout=...` (L192).
   - At the end of the module, after the class:
     ```python
     # A whole-module pickle written before a trailing field existed restores that
     # field's default instead of leaving the slot unset (FEAT-168).
     pickle_with_trailing_defaults(NNTransformerParams)
     ```
     The stored layout (a list of field values in declaration order) is the one Python's generated `__getstate__` already writes, so existing pickles load unchanged.

2. `src/nnx/nn/params/nn_transformer_params_builder.py`:
   - Module docstring L3: replace `Six fluent methods present the TransformerNN-shaped knobs without` with `Fluent setters present the TransformerNN-shaped knobs without`. Class docstring L23: replace ``Reach via `NNTransformerParams.builder()`. The six methods can be`` with ``Reach via `NNTransformerParams.builder()`. The setters can be``. (Later options add setters; the count would go stale.)
   - Append `"causal",` to `_PARAMS_FIELDS` after `"resid_dropout",`. `tests/test_builder_branching.py::test_from_params_field_coverage_matches_the_dataclass` fails until it is there.
   - Add this setter before `build()`:
     ```python
         def causal(self, value: bool) -> NNTransformerParamsBuilder:
             """Choose the attention direction. Default is True: each position
             attends to itself and earlier positions (a decoder). False builds a
             bidirectional encoder: every position attends to every position.
             The fluent contract is "last call wins" — `.causal(False)` followed
             by `.causal(True)` leaves the dataclass at the default (which
             `state()` then omits)."""
             self._fields["causal"] = value
             return self
     ```

3. `src/nnx/nn/net/transformer_layers.py`, `MultiHeadCausalAttention`:
   - Append to the class docstring: ```"``causal=False`` drops the causal mask: every query attends to every key (a bidirectional encoder). Use it without a cache."```
   - Add a class attribute directly under the docstring. A module pickled whole before this ticket has no instance attribute, and the class attribute keeps it causal:
     ```python
         # Class-level default: a module pickled whole before the option existed
         # has no instance attribute and stays causal.
         causal: bool = True
     ```
   - Change the signature to `__init__(self, d_model, n_heads, max_seq_len, rope_base=10000.0, attn_dropout=0.0, *, causal: bool = True)` and store `self.causal = causal` after `self.attn_dropout = attn_dropout`.
   - In `forward`, put FEAT-145's mask selection under `if self.causal:`. Both variables start at "no mask", so `causal=False` passes `mask=None, is_causal=False` on every path. With FEAT-145's selection as assumed under Dependencies, the block reads:
     ```python
             kv_len = k.size(-2)
             mask: Optional[torch.Tensor] = None
             is_causal = False
             if self.causal:  # causal=False: no mask, every query attends to every key
                 if t == kv_len:
                     is_causal = True
                 elif t > 1:
                     mask = build_causal_mask(seq_len=kv_len, device=x.device)[-t:, :]

             attn_out = multi_head_causal_attention(
                 q, k, v, mask, dropout_p=self.attn_dropout if self.training else 0.0, is_causal=is_causal
             )
     ```
     Keep FEAT-145's own lines inside `if self.causal:` exactly as FEAT-145 wrote them. Only the indentation changes. If FEAT-165 (left-padded batches) has landed first, its leading `if attn_mask is not None: mask = attn_mask` branch is part of that statement and moves inside `if self.causal:` with it (a bidirectional net never receives `attn_mask`: `forward_with_cache` refuses it, step 5).
   - In `multi_head_causal_attention`'s manual path, the additive mask is applied only when present: FEAT-145 (step 4) already guards the addition with `if mask is not None:`. Keep that guard; `causal=False` relies on it. The test in AC 3 checks this path.

4. `TransformerBlock.__init__` (same file): add `*, causal: bool = True` after `resid_dropout`, and pass `causal=causal` to `MultiHeadCausalAttention(...)`.

5. `src/nnx/nn/net/transformer_nn.py`:
   - Pass `causal=params.causal,` to `TransformerBlock(...)` after `resid_dropout=params.resid_dropout,` (L63).
   - In `forward_with_cache`, before `b, t = tokens.shape` (L136):
     ```python
             if not self.params.causal:
                 raise ValueError(
                     "TransformerNN.forward_with_cache needs a causal net: with NNTransformerParams(causal=False) "
                     "earlier positions attend to later ones, so the cached keys and values of a prefix go stale "
                     "as tokens arrive. Call forward() on the whole sequence instead."
                 )
     ```

6. `src/nnx/nn/generative_nn_model.py`, `GenerativeNNModel.__init__`: after the `TypeError` at L57 and before `super().__init__(...)`:
   ```python
           if getattr(net_params, "causal", True) is False:
               raise ValueError(
                   "GenerativeNNModel decodes left to right and needs a causal TransformerNN; "
                   "NNTransformerParams(causal=False) builds a bidirectional one. Wrap it in NNModel instead."
               )
   ```
   Refusing at construction covers both decode paths: the cached path and the `use_cache=False` path. The no-cache path would read the last position's logits, which a bidirectional net does not train as a next-token prediction. It also covers `from_checkpoint` and `from_pretrained`, which call the constructor. The research script used `NNModel` for its bidirectional runs, so nothing that works today breaks.

7. `src/nnx/lm_tasks.py`:
   - After `class LMTaskError` (L84–L85):
     ```python
     _BIDIRECTIONAL_REFUSAL = (
         "CausalLMTask trains and scores next-token prediction, which needs a causal net: with "
         "NNTransformerParams(causal=False) position t attends to token t + 1, the target it predicts. "
         "Train a bidirectional net with an objective of your own."
     )


     def _refuse_bidirectional(model: Any) -> None:
         """Refuse a model whose net sees the token it predicts (FEAT-168)."""
         if getattr(getattr(model, "net_params", None), "causal", True) is False:
             raise LMTaskError(_BIDIRECTIONAL_REFUSAL)
     ```
   - First line of `CausalLMTask.logits` (L432), after the docstring: `_refuse_bidirectional(model)`. `CausalLMObjective.__call__` and `CausalLMEval.__call__` both call `logits`.
   - Add to `CausalLMObjective`, after `__init__` (L547–L552), so `NNModel.train` refuses before it reserves a run:
     ```python
         def check_run(
             self, model: Any, *, optimizers: Mapping[str, torch.optim.Optimizer], callbacks: Sequence[Any]
         ) -> None:
             """Refuse, before any run is reserved, a net that sees the token it
             predicts (``NNTransformerParams(causal=False)``)."""
             _refuse_bidirectional(model)
     ```
     `Mapping` and `Sequence` are already imported.

8. `src/nnx/interop/gguf/tensor_name_map.py`:
   - Above `_refuse_adapters` (L57):
     ```python
     # NNTransformerParams options GGUF has no key or tensor for, each with the one
     # value an export accepts (its default). Any other value is refused (FEAT-168).
     _UNEXPORTABLE_OPTIONS: dict[str, object] = {"causal": True}


     def _refuse_unexportable_options(net: torch.nn.Module) -> None:
         """GGUF describes the default decoder only: refuse a net built with an
         NNTransformerParams option no GGUF key or tensor carries, which a GGUF
         reader would silently rebuild as a different model."""
         params = getattr(net, "params", None)
         off = [
             f"{name}={getattr(params, name, default)!r}"
             for name, default in _UNEXPORTABLE_OPTIONS.items()
             if getattr(params, name, default) != default
         ]
         if off:
             raise TypeError(
                 f"GGUF export has no key or tensor for NNTransformerParams({', '.join(off)}), so a GGUF reader "
                 "would rebuild a different model. Save the model with NNModel.save_pretrained instead: it keeps "
                 "every NNTransformerParams option."
             )
     ```
   - In `map_tensors`, call `_refuse_unexportable_options(net)` as the first statement, before `_refuse_adapters(net)` (L225). `write_gguf` and `export_ollama_modelfile` reach it before any directory is created.
   - In the `map_tensors` docstring `Raises:` entry, and in the `write_gguf` docstring `Raises:` `TypeError` list (`writer.py` L172–L209), add: "or the network was built with an `NNTransformerParams` option GGUF cannot express (`causal=False`)".
   - Exception type: `TypeError`, as every other `map_tensors` refusal.

9. `src/nnx/peft/prefix.py`:
   - Above `class PrefixTuner`:
     ```python
     # NNTransformerParams attention options the prefix-injecting forward does not
     # implement, each with the one value it accepts (its default) (FEAT-168).
     _DEFAULT_ATTENTION_OPTIONS: dict[str, object] = {"causal": True}
     ```
   - In `PrefixTuner.__init__`, after the "already prefix-tuned" check (L137–L145) and before `self.model = model` (L146):
     ```python
             off = [
                 f"{name}={getattr(model.params, name)!r}"
                 for name, default in _DEFAULT_ATTENTION_OPTIONS.items()
                 if getattr(model.params, name) != default
             ]
             if off:
                 raise ValueError(
                     f"PrefixTuner: this TransformerNN was built with NNTransformerParams({', '.join(off)}), but the "
                     "prefix-injecting attention forward implements only the default attention. Use PromptTuner or "
                     "apply_lora_to for this net."
                 )
     ```
   - Add to the class docstring `Raises:` `ValueError` entry: "or if ``model`` was built with a non-default attention option (``causal=False``), which the patched forward does not implement". `PromptTuner` runs the model's own blocks, so it supports `causal=False` and needs no change.

10. Tests. Create `tests/test_transformer_options.py`. FEAT-169 to FEAT-173 append to it. Module docstring:
    ```python
    """NNTransformerParams architecture options.

    Every option is omitted from ``state()`` at its default, so a default
    TRANSFORMER config keeps the run id it had before the option existed.

    - ``causal`` (FEAT-168): False builds a bidirectional encoder.
    """
    ```
    Imports: `dataclasses`, `re`, `pytest`, `torch`, `torch.nn.functional as F`; from `nnx`: `GenerativeNNModel, NNModel, NNModelParams, NNRun, NNTrainParams, NNTransformerParams, PrefixTuner, TransformerNN`; `from nnx.lm_tasks import CausalLMTask, LMTaskError`; `Devices`, `Losses`, `Nets` from `nnx.nn.enum.*`; `from nnx.nn.net.transformer_layers import MultiHeadCausalAttention, apply_rotary`; `from nnx.nn.params.nn_checkpoint import NNCheckpoint`. Helpers: `_params(**overrides)` with the defaults of `tests/test_transformer_nn.py::_params` (L27–L40: `input_dim=32, output_dim=32, dropout_prob=0.0, vocab_size=32, n_layers=2, n_heads=4, d_model=32, ffn_mult=4, max_seq_len=16`), and `_model_params()` returning `NNModelParams(net=Nets.TRANSFORMER, device=Devices.CPU, loss=Losses.CROSS_ENTROPY)`. Tests:
    - `test_a_default_transformer_run_keeps_its_pinned_id`: `NNRun(net=_params(), model=_model_params(), train=NNTrainParams(n_epochs=1)).id == "2d3da00e676b666e759ffecc3f28693f"`. The id was computed at `747ac31`. The docstring says it was pinned before any architecture option existed. Every later option in this chain must keep it passing unchanged.
    - `test_causal_is_omitted_from_state_at_its_default_and_round_trips`: `"causal" not in _params().state()`, also with `causal=True`; `_params(causal=False).state()["causal"] is False`; `from_state(state()) ==` the object; the builder chain `.vocab(32).layers(n=2, heads=4, d_model=32).context(max_seq_len=16).causal(False).build().causal is False`.
    - `test_causal_must_be_a_bool` (parametrized `"no"`, `0`, `None`): `ValueError` matching `NNTransformerParams.causal must be a bool`.
    - `test_the_builder_causal_setter_is_last_call_wins`: `.causal(False).causal(True)` builds a params equal to `_params()` with no `causal` key in `state()`.
    - `test_a_bidirectional_net_reads_later_tokens_and_a_causal_net_does_not`: two nets from `torch.manual_seed(0)`, eval, inputs `[[1, 2, 3, 4, 5, 6]]` and the same with the last token set to 7. The first five positions' logits are equal for the causal net and not `allclose` for the bidirectional one.
    - `test_bidirectional_attention_is_unmasked_attention` (parametrized `attn_dropout` 0.0 and 0.1): an eval `MultiHeadCausalAttention(32, 4, 16, attn_dropout=..., causal=False)` equals a reference built from its own `w_qkv`, `rope`, `apply_rotary`, `F.scaled_dot_product_attention(q, k, v)` with no mask, and `w_o` (`rtol=1e-5, atol=1e-6`). Then in `train()` mode, with the same seed before each call, changing only the last input position changes the output at position 0.
    - `test_a_bidirectional_net_reloads_bidirectional(tmp_path)`: `NNCheckpoint(idp=None, model_params=..., net_params=..., net_state=...).to_file(path)`, `NNCheckpoint.from_file`, `NNModel.from_checkpoint`; the restored `net_params.causal is False` and the eval logits are equal.
    - `test_forward_with_cache_refuses_a_bidirectional_net`: `ValueError` matching `forward_with_cache needs a causal net`.
    - `test_generative_nn_model_refuses_a_bidirectional_net`: `ValueError` matching `GenerativeNNModel decodes left to right`.
    - `test_the_causal_lm_task_refuses_a_bidirectional_net`: `task.objective().check_run(model, optimizers={}, callbacks=[])` and `task.logits(model, *task.split(torch.tensor([[1, 2, 3, 4]]))[:2])` both raise `LMTaskError` matching `needs a causal net`; `check_run` accepts a causal model.
    - `_PREFIX_REFUSED_OPTIONS = [("causal", False)]` (a module-level list; later options append rows) and `test_prefix_tuner_refuses_a_non_default_attention_option(option, value)` parametrized over it: `ValueError` matching `re.escape(f"NNTransformerParams({option}={value!r})")`.
    - `test_a_pickle_written_before_the_causal_option_restores_a_causal_net`: `NNTransformerParams.__new__` + `__setstate__(params.__getstate__()[:-1])` equals `params` with `causal is True`; deleting `block.attn.__dict__["causal"]` on every block of an eval net leaves its logits unchanged.
    - In `tests/test_interop_gguf_writer.py`: `_GGUF_REFUSED_OPTIONS = [("causal", False)]` and `test_write_gguf_refuses_an_option_gguf_cannot_express(tmp_path, option, value)` parametrized over it. It builds `TransformerNN(params=dataclasses.replace(_tiny_transformer().params, **{option: value}))` and expects `pytest.raises(TypeError, match=re.escape(f"no key or tensor for NNTransformerParams({option}={value!r})"))` from `write_gguf(net, None, tmp_path / "gguf" / "model.gguf")`, then asserts `not (tmp_path / "gguf").exists()`.
    - In `tests/test_hub_mixin.py` (the module already skips without `huggingface_hub` and `safetensors`): `test_hub_round_trip_keeps_a_bidirectional_transformer(tmp_path)`. An `NNModel` over `NNTransformerParams(input_dim=64, output_dim=64, dropout_prob=0.0, vocab_size=64, n_layers=1, n_heads=2, d_model=16, max_seq_len=16, causal=False)` runs `save_pretrained` then `NNModel.from_pretrained`. The restored `net_params.causal is False` and the eval logits on `[[1, 2, 3, 4, 5]]` are equal.
    - `tests/test_builder_branching.py::_full_transformer` (L98–L119) sets every optional field: add `causal=False,` after `resid_dropout=0.2,`.

11. Docs.
    - `docs/lm.md` §1, the `nnx.NNTransformerParams` row (L21): replace `` `attn_dropout`, `resid_dropout`. Every optional field `` with `` `attn_dropout`, `resid_dropout`, `causal`. Every optional field ``.
    - `docs/lm.md` §6, after the "**KV cache**" bullet (ends L469), add:
      ```
      - **Architecture options** — `NNTransformerParams` fields that change the
        blocks. Each is left out of `state()` at its default, so a default config
        keeps its run id; `run.yaml`, NNx checkpoints and `save_pretrained` keep
        every option.
          - `causal=False` (builder: `.causal(False)`) builds a bidirectional
            encoder: every position attends to every position, as a masked
            diffusion LM's denoiser or a masked LM needs. `forward_with_cache`,
            `GenerativeNNModel`, `CausalLMTask`, `PrefixTuner` and GGUF export
            refuse it; `PromptTuner` supports it.
      ```
    - `docs/gguf.md` §3, after the sentence ending "the `TypeError` names every such key. Remove the entry from the network before exporting." (L95–L96), add:
      ```
      They also refuse a `TransformerNN` built with an `NNTransformerParams`
      option that GGUF has no key or tensor for, with a `TypeError` naming the
      option. Save such a model with `NNModel.save_pretrained` instead:

      - `causal=False` (a bidirectional net).
      ```
    - Regenerate `docs/api.md`: `uv run python -m scripts.docs.build_api_reference`. The `NNTransformerParams` signature, the new builder setter and `CausalLMObjective.check_run` appear there. No new public name is exported: `NNTransformerParams` is already in `nnx.__all__`.

12. `CHANGELOG.md`, `## [Unreleased]` → `### Added`:
    ```markdown
    - **A bidirectional `TransformerNN`.** `NNTransformerParams(causal=False)` (builder: `.causal(False)`) drops the causal mask, so every position attends to every position, the encoder a masked diffusion LM or a masked LM needs. The field is left out of `state()` at its default, so existing run ids do not change, and `run.yaml`, checkpoints and `save_pretrained` keep it. `TransformerNN.forward_with_cache`, `GenerativeNNModel`, `CausalLMTask`, `PrefixTuner` and GGUF export refuse a bidirectional net. An `NNTransformerParams` pickled before a later field existed now restores that field's default instead of failing on first use.
    ```

**Reference implementation.** `code/gen_a/05_masked_diffusion_lm.py` workaround B (`bidirectional_transformer_nn`, L180–L185) shows the effect by patching the mask to zeros process-wide. This ticket replaces that patch with a per-net field. The script's numbers (infilling 1.000 trained, 0.300 after reload) come from a 2,000-step training run, so the tests above use structural assertions instead.

**Worker setup.** Branch from `develop`. `uv sync --frozen --all-extras` installs torch and every extra the tests need.

## Acceptance criteria

- [ ] The new tests in `tests/test_transformer_options.py` pass. Each test except `test_a_default_transformer_run_keeps_its_pinned_id` fails on `develop` before the change (the pinned id test passes on both: it guards the run id). Check: `uv run pytest tests/test_transformer_options.py`
- [ ] A default `TransformerNN` config keeps its run id `2d3da00e676b666e759ffecc3f28693f`, and `causal` is absent from its `state()`. Check: `uv run pytest tests/test_transformer_options.py::test_a_default_transformer_run_keeps_its_pinned_id tests/test_transformer_options.py::test_causal_is_omitted_from_state_at_its_default_and_round_trips`
- [ ] With `causal=False`, attention is unmasked on the SDPA path and on the manual dropout path, and position 0 reads later positions. Check: `uv run pytest tests/test_transformer_options.py -k "unmasked or later_tokens"`
- [ ] A bidirectional net survives an `NNCheckpoint` file round trip and a Hub round trip. Check: `uv run pytest tests/test_transformer_options.py::test_a_bidirectional_net_reloads_bidirectional tests/test_hub_mixin.py::test_hub_round_trip_keeps_a_bidirectional_transformer`
- [ ] `forward_with_cache`, `GenerativeNNModel`, `CausalLMTask` (both `check_run` and `logits`) and `PrefixTuner` refuse `causal=False` with the messages above. Check: `uv run pytest tests/test_transformer_options.py -k refuse`
- [ ] `write_gguf` refuses `causal=False` with a `TypeError` naming the option and writes no directory. Check: `uv run pytest tests/test_interop_gguf_writer.py::test_write_gguf_refuses_an_option_gguf_cannot_express`
- [ ] A positional pickle from before the field restores `causal=True`. Check: `uv run pytest tests/test_transformer_options.py::test_a_pickle_written_before_the_causal_option_restores_a_causal_net`
- [ ] `_PARAMS_FIELDS` carries `causal`, and the every-field builder round trip includes it. Check: `uv run pytest tests/test_builder_branching.py`
- [ ] The existing transformer, generation, LM-task and PEFT suites still pass. Check: `uv run pytest tests/test_transformer_nn.py tests/test_transformer_layers.py tests/test_nn_transformer_params_builder.py tests/test_params_round_trip.py tests/test_generative_nn_model.py tests/test_causal_lm_task.py tests/test_peft_prefix.py tests/test_peft_prompt.py tests/test_legacy_net_pickles.py tests/test_interop_gguf_writer.py`
- [ ] `uv run ruff check src/ tests/ examples/ scripts/` and `uv run ruff format --check src/ tests/ examples/ scripts/` pass. Check: `uv run ruff check src/ tests/ examples/ scripts/ && uv run ruff format --check src/ tests/ examples/ scripts/`
- [ ] `uv run pyright --warnings` passes. Check: `uv run pyright --warnings`
- [ ] `docs/api.md` is regenerated and the docs build is clean. Check: `uv run python -m scripts.docs.build_docs --check`
- [ ] `CHANGELOG.md` has the `### Added` bullet above. Check: `grep -c "A bidirectional .TransformerNN." CHANGELOG.md` prints 1.

## Evidence

| Location | What it shows |
|---|---|
| [transformer_layers.py L304-L311](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/net/transformer_layers.py#L304-L311) | `MultiHeadCausalAttention.forward` always builds the causal mask. |
| [transformer_layers.py L172-L228](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/net/transformer_layers.py#L172-L228) | `multi_head_causal_attention`: SDPA path and manual dropout path; the manual path adds the mask unconditionally. |
| [transformer_layers.py L231-L260](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/net/transformer_layers.py#L231-L260) | `MultiHeadCausalAttention.__init__`: no direction argument. |
| [transformer_layers.py L320-L361](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/net/transformer_layers.py#L320-L361) | `TransformerBlock` builds the attention module. |
| [nn_transformer_params.py L11-L15](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/params/nn_transformer_params.py#L11-L15) | The omit-when-default ("broken-three-times") invariant. |
| [nn_transformer_params.py L132-L145](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/params/nn_transformer_params.py#L132-L145) | The `state()` omit block the new field joins. |
| [nn_transformer_params.py L97-L98](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/params/nn_transformer_params.py#L97-L98) | The bool check pattern (`tie_embeddings`). |
| [nn_transformer_params.py L175-L193](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/params/nn_transformer_params.py#L175-L193) | `from_state` defaults. |
| [_pickling.py L7-L38](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/params/_pickling.py#L7-L38) | `pickle_with_trailing_defaults`. |
| [nn_model_params.py L154](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/params/nn_model_params.py#L154) | Precedent: `NNModelParams` uses it. |
| [nn_run.py L937-L974](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/params/nn_run.py#L937-L974) | The run id hashes the `state()` dicts. |
| [nn_transformer_params_builder.py L37-L55](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/params/nn_transformer_params_builder.py#L37-L55) | `_PARAMS_FIELDS`. |
| [nn_transformer_params_builder.py L205-L211](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/params/nn_transformer_params_builder.py#L205-L211) | The bool setter pattern (`tied_embeddings`). |
| [transformer_nn.py L54-L67](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/net/transformer_nn.py#L54-L67) | `TransformerNN` builds the blocks from params. |
| [transformer_nn.py L103-L145](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/net/transformer_nn.py#L103-L145) | `forward_with_cache` and the start of its validation. |
| [generative_nn_model.py L47-L59](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/generative_nn_model.py#L47-L59) | `GenerativeNNModel.__init__` and its existing refusal. |
| [lm_tasks.py L84-L85](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/lm_tasks.py#L84-L85) | `LMTaskError`. |
| [lm_tasks.py L432-L449](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/lm_tasks.py#L432-L449) | `CausalLMTask.logits`, shared by the objective and the eval step. |
| [lm_tasks.py L534-L552](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/lm_tasks.py#L534-L552) | `CausalLMObjective` has no `check_run`. |
| [objectives.py L219-L225](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/objectives.py#L219-L225) | `Objective.check_run` runs before a run is reserved. |
| [tensor_name_map.py L57-L86](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/interop/gguf/tensor_name_map.py#L57-L86) | GGUF refusals raise `TypeError`. |
| [tensor_name_map.py L198-L229](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/interop/gguf/tensor_name_map.py#L198-L229) | `map_tensors` runs its refusals first. |
| [writer.py L232-L243](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/interop/gguf/writer.py#L232-L243) | `map_tensors` runs before the directory is created. |
| [prefix.py L137-L146](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/peft/prefix.py#L137-L146) | `PrefixTuner.__init__` refusals. |
| [prefix.py L364-L380](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/peft/prefix.py#L364-L380) | The patched attention always builds a causal mask. |
| [test_builder_branching.py L98-L119](https://github.com/thekaveh/NNx/blob/747ac31/tests/test_builder_branching.py#L98-L119) | `_full_transformer` sets every optional field. |
| [test_builder_branching.py L433-L456](https://github.com/thekaveh/NNx/blob/747ac31/tests/test_builder_branching.py#L433-L456) | `_PARAMS_FIELDS` must equal the dataclass init fields. |
| [test_interop_gguf_writer.py L577-L603](https://github.com/thekaveh/NNx/blob/747ac31/tests/test_interop_gguf_writer.py#L577-L603) | A refused export creates no directory. |
| [test_optimizer_factories.py L508-L515](https://github.com/thekaveh/NNx/blob/747ac31/tests/test_optimizer_factories.py#L508-L515) | Precedent for a pinned run id test. |
| [docs/lm.md L21](https://github.com/thekaveh/NNx/blob/747ac31/docs/lm.md#L21) | The `NNTransformerParams` field list. |
| [docs/gguf.md L90-L97](https://github.com/thekaveh/NNx/blob/747ac31/docs/gguf.md#L90-L97) | The GGUF refusal paragraph. |
| [gen_a/05_masked_diffusion_lm.out](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/gen_a/05_masked_diffusion_lm.out) | Patched-mask training reloads causal: infilling 1.000 → 0.300. |
| [gen_a/05_masked_diffusion_lm.py](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/gen_a/05_masked_diffusion_lm.py) | Workaround B (`bidirectional_transformer_nn`). |
| [nnx_mapping_generative_a.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_generative_a.md) | P-TFM-OPTS T1, the study's proposal. |
| #85, #525, #889, #203 | Omit-when-default origin; GGUF refusal convention; GGUF refusal docs; manual attention path. |

## Scope

**In:** `NNTransformerParams.causal`, its builder setter and validation; the unmasked attention path; refusals in `forward_with_cache`, `GenerativeNNModel`, `CausalLMTask`, `PrefixTuner` and GGUF export; `pickle_with_trailing_defaults(NNTransformerParams)`; the pinned default run id test; docs and CHANGELOG.

**Out:**
- A masked diffusion LM task and sampler (the study's T2 and T3); no ticket in this batch.
- `dpo_train_step_factory` also assumes a causal net and does not refuse a bidirectional one; not in this ticket.
- `ViTNN`, which is already bidirectional.
- Changes to the Hugging Face Llama export (FEAT-174) and the llama-architecture GGUF (FEAT-175). Both refuse `causal=False` whichever ticket lands first: `write_hf_llama` refuses every `state()` key outside its `_MAPPED_PARAMS` allow-list ("write_hf_llama cannot express causal in a Hugging Face Llama checkpoint; …"), and FEAT-175 writes through `map_tensors`, so the refusal added here covers it. FEAT-171 adds a test that pins the Hugging Face refusal.
- Further options: QK-norm (FEAT-169), gated attention (FEAT-170), GQA (FEAT-171), DyT (FEAT-172), activation checkpointing (FEAT-173).

## Dependencies

**Blocked by:** FEAT-145.
- Assumes FEAT-145 provides `multi_head_causal_attention(q, k, v, mask: Optional[torch.Tensor], dropout_p: float = 0.0, *, is_causal: bool = False)`, and that its SDPA and manual paths apply no mask when `mask is None` and `is_causal` is False.
- Assumes FEAT-145 provides, in `MultiHeadCausalAttention.forward`, one contiguous block that sets `mask` and `is_causal` from `t` and `kv_len` before the `multi_head_causal_attention` call.

**Blocks:** FEAT-169.

**Related:** #85, #525, #889, #203; FEAT-174, FEAT-175.
