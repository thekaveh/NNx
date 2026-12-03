---
id: FEAT-173
title: "[FEAT-173] Add activation checkpointing to TransformerNN blocks"
labels: ["enhancement", "area: model-integration", "area: training", "priority: P3", "roadmap: 2026-12-03"]
sources: ["PERF §3 rank 10", "LT top-10 item 7"]
depends_on: ["FEAT-172"]
related_issues: []
status: READY
---

**Category:** Model Integration · **Priority:** P3 · **Size:** S · **Evidence:** read at `747ac31` (develop); re-checked at `a237f15`; measured in the roadmap study at `5235014`

## Summary

FEAT-173: training a `TransformerNN` keeps every block's activations for the backward pass, and NNx has no switch to trade compute for that memory. This ticket adds `NNTransformerParams.activation_checkpointing: bool = False`. When it is `True`, each `TransformerBlock` runs under `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)` while it trains with autograd on, so backward recomputes the block instead of reading stored activations. The loss and every gradient stay bit-identical (dropout masks are replayed); evaluation, `no_grad` and cached decoding are unchanged. The field is left out of `state()` at its default; when `True` it is recorded, so it changes the run id, as `save_phase_checkpoints=False` does.

## Context

**What happens today.** `TransformerBlock.forward` runs both sub-layers directly (`src/nnx/nn/net/transformer_layers.py` L352–L361):

```python
    def forward(
        self,
        x: torch.Tensor,
        past_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, Optional[tuple[torch.Tensor, torch.Tensor]]]:
        attn_out, new_kv = self.attn(self.norm1(x), past_kv=past_kv, use_cache=use_cache)
        x = x + F.dropout(attn_out, p=self.resid_dropout, training=self.training)
        x = x + F.dropout(self.ffn(self.norm2(x)), p=self.resid_dropout, training=self.training)
        return x, new_kv
```

so autograd keeps the attention scores, the SwiGLU hidden state (`ffn_mult × d_model` wide) and every intermediate of every block until backward. NNx already uses `torch.utils.checkpoint` in one place, the pairwise ranking loss (`src/nnx/ranking.py` L57 and L273: `parts.append(checkpoint(_block_loss, chunk, low, use_reentrant=False))`), but not for its own networks.

**Why it matters.** The roadmap study (reports/NNx research and ecosystem roadmap.md, [permalink](https://github.com/thekaveh/NNx/blob/173f95b/reports/NNx%20research%20and%20ecosystem%20roadmap.md)) lists activation checkpointing among the features "users of other frameworks rely on that NNx lacks" and ranks it 10th among small-scale performance work. [`performance_avenues.md`](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/performance_avenues.md) finds "Activation checkpointing is used only inside `nnx.ranking` … not offered for `TransformerNN`/ViT" (L61), rates it S–M with low risk for "bigger models" (§3 table row 9, L223), and sketches the change (L299–L304). [`libraries_training_frameworks.md`](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/libraries_training_frameworks.md) lists it in top-10 item 7 (L452, L518–L525); `transformers`' `TrainingArguments` has `gradient_checkpointing` (L76).

**History.**
- FEAT-168 to FEAT-172 add the other `NNTransformerParams` options, the pinned default run id test and the builder setters this ticket follows.
- FEAT-174 adds `write_hf_llama`, whose `_MAPPED_PARAMS` allow-list refuses every `state()` key it does not list. This option changes no weight and no forward result, so this ticket adds it to that list.
- No board issue covers activation checkpointing.

**Background for the worker.**
- *Activation checkpointing* ("gradient checkpointing"): "Training Deep Nets with Sublinear Memory Cost" (Chen, Xu, Zhang, Guestrin, 2016, arXiv 1604.06174). A checkpointed segment keeps only its inputs during forward; backward runs the segment's forward again to rebuild the intermediates it needs. Memory for activations drops from all intermediates of all blocks to one block input per block (plus one block's intermediates during its backward), for about one extra forward per step.
- *`torch.utils.checkpoint.checkpoint(fn, *args, use_reentrant=False)`*: the non-reentrant implementation, available at NNx's torch floor (2.4) and the one PyTorch recommends. By default (`preserve_rng_state=True`) it saves the RNG state before the forward and restores it for the recomputation, so dropout draws the same mask twice. It handles inputs that need no gradient and outputs that are not tensors (the `None` cache entry here).
- *When it runs*: only when `self.activation_checkpointing and self.training and torch.is_grad_enabled() and not use_cache`. In `eval()`, under `torch.no_grad()` (validation, `generate`, a DPO reference model), and on the cache path nothing is recomputed, so there is nothing to checkpoint. `forward_with_cache` passes `use_cache=True`.
- *Where it sits*: in `TransformerBlock.forward`, not in the `TransformerNN.forward` loop the study sketched. `PromptTuner` runs `for block in self.model.blocks: x, _ = block(x, use_cache=False)` itself (`src/nnx/peft/prompt.py` L156–L157), and `PrefixTuner` patches only `block.attn.forward`, which the checkpointed block calls. Putting the switch in the block covers both. The original body moves unchanged into a private `_forward`.
- *Run id decision*: the field is stored in `state()` when `True`, so it changes the run id. Every `NNParams` field reaches the run only through `state()`: `NNCheckpoint`, `run.yaml`, `NNModel.save_pretrained` and resume rebuild the network from it. A field left out of `state()` would silently be `False` after any reload. NNx records other settings that do not change the math the same way: `NNTrainParams.save_phase_checkpoints` is stored when it is not `True` (`src/nnx/nn/params/nn_train_params.py` L179–L180), and `NNModelParams.precision` is stored when set (`nn_model_params.py` L121–L123). Only `NNRun`'s runtime records, `precision` and `compile` (what took effect, `src/nnx/nn/params/nn_run.py` L908–L915), stay out of the run id, and those are not `NNParams` fields. A run resumed from a checkpoint with checkpointing turned on is a new run with its own id that records its parent; the weights load unchanged (tried: stateful resume, bit-identical weights after the resumed epoch).
- *What the setting does not change*: parameter names, shapes and values; `state_dict` keys; outputs; gradients. GGUF export ignores it (it is not in `_UNEXPORTABLE_OPTIONS`), and the Hugging Face export writes the same files.
- *Class-level default*: `TransformerBlock.activation_checkpointing = False` as a class attribute keeps a block pickled whole before this ticket working; see FEAT-168.
- *Omit-when-default, pinned run id*: see FEAT-168.

**Proposal.**

1. `src/nnx/nn/params/nn_transformer_params.py`:
   - Append after `norm: Literal["rms", "dyt"] = "rms"`:
     ```python
         # Recompute each block's activations during backward instead of keeping
         # them (torch.utils.checkpoint), in training only. Same gradients, less
         # activation memory, about one more block forward per step. Omitted from
         # state() when False.
         activation_checkpointing: bool = False
     ```
   - In `__post_init__`, after the `norm` lines:
     ```python
             if not isinstance(self.activation_checkpointing, bool):
                 raise ValueError(
                     f"NNTransformerParams.activation_checkpointing must be a bool, got {self.activation_checkpointing!r}"
                 )
     ```
   - In `state()`: `if self.activation_checkpointing is not False:` / `d["activation_checkpointing"] = self.activation_checkpointing`. In `from_state`: `activation_checkpointing=state.get("activation_checkpointing", False),`.

2. `src/nnx/nn/params/nn_transformer_params_builder.py`: append `"activation_checkpointing",` to `_PARAMS_FIELDS`; add before `build()`:
   ```python
       def activation_checkpointing(self, value: bool) -> NNTransformerParamsBuilder:
           """Toggle activation checkpointing: each block recomputes its
           activations during backward instead of keeping them. Default is
           False. The fluent contract is "last call wins" —
           `.activation_checkpointing(True)` followed by
           `.activation_checkpointing(False)` leaves the dataclass at the
           default (which `state()` then omits)."""
           self._fields["activation_checkpointing"] = value
           return self
   ```

3. `src/nnx/nn/net/transformer_layers.py`:
   - After `from torch import nn` (L24): `from torch.utils.checkpoint import checkpoint`.
   - `TransformerBlock`: append to the class docstring:
     ```
         ``activation_checkpointing=True`` runs the block under
         ``torch.utils.checkpoint`` (non-reentrant) when it trains with autograd
         on and no cache: its activations are recomputed during backward instead
         of kept. Gradients are unchanged; dropout masks are replayed.
     ```
     and, directly below the docstring:
     ```python
         # Class-level default: a module pickled whole before the option existed
         # has no instance attribute and keeps every activation.
         activation_checkpointing: bool = False
     ```
   - Keyword-only argument `activation_checkpointing: bool = False` after `norm`; store `self.activation_checkpointing = activation_checkpointing` after `self.resid_dropout = resid_dropout`.
   - Replace `forward` as FEAT-165 leaves it (at `747ac31` it is L352–L361; FEAT-165 adds `attn_mask` and `position_ids` and the `padding` dict) with a dispatching `forward` and a private `_forward` that holds the old body unchanged:
     ```python
         def forward(
             self,
             x: torch.Tensor,
             past_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
             use_cache: bool = False,
             attn_mask: Optional[torch.Tensor] = None,
             position_ids: Optional[torch.Tensor] = None,
         ) -> tuple[torch.Tensor, Optional[tuple[torch.Tensor, torch.Tensor]]]:
             if self.activation_checkpointing and self.training and torch.is_grad_enabled() and not use_cache:
                 # Keep only the block input; backward reruns _forward (FEAT-173).
                 return checkpoint(self._forward, x, None, False, attn_mask, position_ids, use_reentrant=False)
             return self._forward(x, past_kv, use_cache, attn_mask, position_ids)

         def _forward(
             self,
             x: torch.Tensor,
             past_kv: Optional[tuple[torch.Tensor, torch.Tensor]],
             use_cache: bool,
             attn_mask: Optional[torch.Tensor],
             position_ids: Optional[torch.Tensor],
         ) -> tuple[torch.Tensor, Optional[tuple[torch.Tensor, torch.Tensor]]]:
             # The padding arguments reach the attention only when set, so an
             # attention whose forward predates them keeps working without them.
             padding: dict[str, torch.Tensor] = {}
             if attn_mask is not None:
                 padding["attn_mask"] = attn_mask
             if position_ids is not None:
                 padding["position_ids"] = position_ids
             attn_out, new_kv = self.attn(self.norm1(x), past_kv=past_kv, use_cache=use_cache, **padding)
             x = x + F.dropout(attn_out, p=self.resid_dropout, training=self.training)
             x = x + F.dropout(self.ffn(self.norm2(x)), p=self.resid_dropout, training=self.training)
             return x, new_kv
     ```
     The arguments go to `checkpoint` positionally: it replays them unchanged during backward. The checkpointed branch passes `None` and `False` for the cache because it runs only when `use_cache` is false.

4. `src/nnx/nn/net/transformer_nn.py`: pass `activation_checkpointing=params.activation_checkpointing,` to `TransformerBlock(...)` after `norm=params.norm,`.

5. `src/nnx/interop/hf_llama.py` (FEAT-174): add to `_MAPPED_PARAMS`, after `"resid_dropout",`:
   ```python
           # Recomputation in training only: the weights and the forward are unchanged (FEAT-173).
           "activation_checkpointing",
   ```
   GGUF needs no change: `activation_checkpointing` is not in `_UNEXPORTABLE_OPTIONS`.

6. Tests.
   - `tests/test_transformer_options.py`, under `# ---------------- activation_checkpointing (FEAT-173) ----------------`, with a module-docstring bullet ``` - ``activation_checkpointing`` (FEAT-173): recompute block activations in backward. ```
     ```python
     def test_activation_checkpointing_is_omitted_from_state_at_its_default_and_round_trips():
         assert "activation_checkpointing" not in _params().state()
         on = _params(activation_checkpointing=True)
         assert on.state()["activation_checkpointing"] is True
         assert NNTransformerParams.from_state(on.state()) == on
         run = NNRun(net=on, model=_model_params(), train=NNTrainParams(n_epochs=1))
         assert run.id != "2d3da00e676b666e759ffecc3f28693f"  # a recorded setting, like save_phase_checkpoints


     def test_activation_checkpointing_must_be_a_bool():
         with pytest.raises(ValueError, match="NNTransformerParams.activation_checkpointing must be a bool"):
             _params(activation_checkpointing="yes")


     @pytest.mark.parametrize("dropout", [0.0, 0.1])
     def test_activation_checkpointing_gives_the_same_loss_and_gradients(dropout):
         """Checkpointed blocks recompute their activations during backward, with
         the dropout masks replayed: the loss and every gradient are bit-identical."""
         results = []
         for checkpointing in (False, True):
             torch.manual_seed(0)
             params = _params(attn_dropout=dropout, resid_dropout=dropout, activation_checkpointing=checkpointing)
             net = TransformerNN(params).train()
             tokens = torch.randint(0, 32, (4, 12), generator=torch.Generator().manual_seed(1))
             torch.manual_seed(2)
             loss = F.cross_entropy(net(tokens[:, :-1]).reshape(-1, 32), tokens[:, 1:].reshape(-1))
             loss.backward()
             results.append((loss.detach(), {n: p.grad.clone() for n, p in net.named_parameters()}))
         (loss_a, grads_a), (loss_b, grads_b) = results
         assert torch.equal(loss_a, loss_b)
         assert grads_a.keys() == grads_b.keys() and all(torch.equal(grads_a[n], grads_b[n]) for n in grads_a)


     def test_activation_checkpointing_runs_only_when_training_with_autograd(monkeypatch):
         import nnx.nn.net.transformer_layers as layers

         calls = []
         real = layers.checkpoint
         monkeypatch.setattr(layers, "checkpoint", lambda *a, **k: calls.append(1) or real(*a, **k))
         net = TransformerNN(_params(activation_checkpointing=True))
         tokens = torch.tensor([[1, 2, 3, 4]])
         net.train()
         net(tokens)
         assert len(calls) == 2  # one per block
         with torch.no_grad():
             net(tokens)
         net.eval()
         net(tokens)
         net.forward_with_cache(tokens)
         assert len(calls) == 2


     def test_activation_checkpointing_keeps_fewer_tensors_for_backward():
         def saved_bytes(checkpointing: bool) -> int:
             torch.manual_seed(0)
             net = TransformerNN(_params(n_layers=4, activation_checkpointing=checkpointing)).train()
             kept: list[int] = []

             def pack(tensor: torch.Tensor) -> torch.Tensor:
                 if not isinstance(tensor, torch.nn.Parameter):
                     kept.append(tensor.numel() * tensor.element_size())
                 return tensor

             tokens = torch.randint(0, 32, (8, 16), generator=torch.Generator().manual_seed(1))
             with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
                 net(tokens).sum().backward()
             return sum(kept)

         assert saved_bytes(True) < 0.25 * saved_bytes(False)  # measured 137216 vs 1906176 bytes (0.072)
     ```
     `saved_tensors_hooks` sees every tensor autograd keeps outside a checkpointed region; inside one, the checkpoint's own hooks drop them, which is the saving.
   - `tests/test_interop_hf_llama.py`:
     ```python
     def test_write_hf_llama_exports_an_activation_checkpointed_net_unchanged(tmp_path):
         plain = _net()
         checkpointed = TransformerNN(params=dataclasses.replace(plain.params, activation_checkpointing=True))
         checkpointed.load_state_dict(plain.state_dict())
         a = write_hf_llama(plain, _tokenizer(tmp_path), tmp_path / "plain")
         b = write_hf_llama(checkpointed, _tokenizer(tmp_path), tmp_path / "checkpointed")
         for name in ("config.json", "model.safetensors"):
             assert (Path(a) / name).read_bytes() == (Path(b) / name).read_bytes()
     ```
   - `tests/test_interop_gguf_writer.py`:
     ```python
     def test_write_gguf_exports_an_activation_checkpointed_net_unchanged(tmp_path):
         plain = _tiny_transformer()
         checkpointed = TransformerNN(params=dataclasses.replace(plain.params, activation_checkpointing=True))
         checkpointed.load_state_dict(plain.state_dict())
         tokenizer = _tiny_tokenizer(tmp_path)
         a = write_gguf(plain, tokenizer, str(tmp_path / "plain.gguf"), quantization="F32")
         b = write_gguf(checkpointed, tokenizer, str(tmp_path / "checkpointed.gguf"), quantization="F32")
         assert Path(a).read_bytes() == Path(b).read_bytes()
     ```
     In `tests/test_interop_gguf_writer.py`, add `import dataclasses` and `from pathlib import Path` to the module imports (L24–L32) if they are still missing, and import `write_gguf` inside the test (`from nnx.interop.gguf import write_gguf`), as the module's other tests do (e.g. L192). Add the same two imports to `tests/test_interop_hf_llama.py` if FEAT-174's module lacks them.
   - `tests/test_builder_branching.py::_full_transformer`: add `activation_checkpointing=True,` after `norm="dyt",`.

7. Docs.
   - `docs/lm.md` §1 row: add `` `activation_checkpointing` `` after `` `norm` ``.
   - `docs/lm.md` §6 "Architecture options", new sub-bullet:
     ```
         - `activation_checkpointing=True` (builder:
           `.activation_checkpointing(True)`) recomputes each block's
           activations during backward instead of keeping them
           (`torch.utils.checkpoint`, non-reentrant), so training holds about
           one block's intermediates at a time. It costs about one extra
           forward pass per step. Loss and gradients are unchanged, dropout
           included; evaluation, `generate` and the KV cache are unaffected.
           The setting is recorded in `state()`, so it gives the run its own
           id; exports ignore it.
     ```
   - Regenerate `docs/api.md`: `uv run python -m scripts.docs.build_api_reference`.

8. `CHANGELOG.md`, `## [Unreleased]` → `### Added`:
   ```markdown
   - **Activation checkpointing for `TransformerNN`.** `NNTransformerParams(activation_checkpointing=True)` (builder: `.activation_checkpointing(True)`) runs each block under `torch.utils.checkpoint` while training, trading about one extra forward per step for activation memory. Loss and gradients are bit-identical. The field is left out of `state()` when False, so existing run ids do not change; a run that turns it on gets its own id.
   ```

**Reference implementation.** The study's sketch (`performance_avenues.md` L299–L304) wraps each block call in `TransformerNN.forward` with `checkpoint(block, x, use_reentrant=False)` when training. Step 3 puts the same call inside the block so that `PromptTuner`, which loops over the blocks itself, gets it too, and adds the `torch.is_grad_enabled()` and `use_cache` guards.

**Worker setup.** Branch from `develop`. `uv sync --frozen --all-extras` installs torch and every extra the tests need.

## Acceptance criteria

- [ ] The new `activation_checkpointing` tests pass and fail on `develop` before the change. Check: `uv run pytest tests/test_transformer_options.py -k activation_checkpointing`
- [ ] The default run id is unchanged: FEAT-168's pinned test passes unmodified, the field is absent from a default `state()`, and a run with it on gets a different id. Check: `uv run pytest tests/test_transformer_options.py::test_a_default_transformer_run_keeps_its_pinned_id tests/test_transformer_options.py::test_activation_checkpointing_is_omitted_from_state_at_its_default_and_round_trips`
- [ ] Loss and every gradient are bit-identical with and without checkpointing, with dropout 0.0 and 0.1. Check: `uv run pytest tests/test_transformer_options.py::test_activation_checkpointing_gives_the_same_loss_and_gradients`
- [ ] Checkpointing runs once per block in training and never under `no_grad`, in `eval()` or on the cache path. Check: `uv run pytest tests/test_transformer_options.py::test_activation_checkpointing_runs_only_when_training_with_autograd`
- [ ] Autograd keeps under a quarter of the bytes for backward with checkpointing on (measured 0.072 of the default for 4 blocks). Check: `uv run pytest tests/test_transformer_options.py::test_activation_checkpointing_keeps_fewer_tensors_for_backward`
- [ ] GGUF and Hugging Face exports of a checkpointed net are byte-identical to the default net's. Check: `uv run pytest tests/test_interop_gguf_writer.py::test_write_gguf_exports_an_activation_checkpointed_net_unchanged tests/test_interop_hf_llama.py::test_write_hf_llama_exports_an_activation_checkpointed_net_unchanged`
- [ ] The every-field builder round trip carries the field, and the transformer, PEFT, causal-LM and generation suites pass. Check: `uv run pytest tests/test_builder_branching.py tests/test_transformer_nn.py tests/test_transformer_layers.py tests/test_nn_transformer_params_builder.py tests/test_params_round_trip.py tests/test_peft_prefix.py tests/test_peft_prompt.py tests/test_causal_lm_task.py tests/test_generative_nn_model.py tests/test_legacy_net_pickles.py`
- [ ] `uv run ruff check src/ tests/ examples/ scripts/` and `uv run ruff format --check src/ tests/ examples/ scripts/` pass. Check: `uv run ruff check src/ tests/ examples/ scripts/ && uv run ruff format --check src/ tests/ examples/ scripts/`
- [ ] `uv run pyright --warnings` passes. Check: `uv run pyright --warnings`
- [ ] `docs/api.md` is regenerated and the docs build is clean. Check: `uv run python -m scripts.docs.build_docs --check`
- [ ] `CHANGELOG.md` has the `### Added` bullet. Check: `grep -c "Activation checkpointing for .TransformerNN." CHANGELOG.md` prints 1.

## Evidence

| Location | What it shows |
|---|---|
| [transformer_layers.py L320-L361](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/net/transformer_layers.py#L320-L361) | `TransformerBlock`: both sub-layers run directly; autograd keeps all intermediates. |
| [transformer_nn.py L90-L100](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/net/transformer_nn.py#L90-L100) | `TransformerNN.forward` calls each block with `use_cache=False`. |
| [prompt.py L150-L158](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/peft/prompt.py#L150-L158) | `PromptTuner` loops over the blocks itself. |
| [ranking.py L57](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/ranking.py#L57), [L265-L276](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/ranking.py#L265-L276) | NNx's existing non-reentrant `checkpoint` use. |
| [nn_train_params.py L179-L180](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/params/nn_train_params.py#L179-L180) | `save_phase_checkpoints` is stored when non-default. |
| [nn_model_params.py L121-L123](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/params/nn_model_params.py#L121-L123) | `precision` is stored when set. |
| [nn_run.py L908-L915](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/params/nn_run.py#L908-L915) | Runtime `precision` / `compile` records stay out of the run id; they are not params fields. |
| [performance_avenues.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/performance_avenues.md) | L61 (ranking only), L223 (row 9), L299–L304 (sketch), L349 (rank 10). |
| [libraries_training_frameworks.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/libraries_training_frameworks.md) | L452 and L518–L525 (top-10 item 7), L76 (`gradient_checkpointing` in `transformers`). |

## Scope

**In:** `NNTransformerParams.activation_checkpointing`, its builder setter and validation; the checkpointed `TransformerBlock.forward`; the FEAT-174 allow-list entry; tests, docs and CHANGELOG.

**Out:**
- Selective activation checkpointing (a policy that keeps some ops, PyTorch's SAC API) and checkpointing every k-th block. The study proposed `"none" | "full" | "selective"`; the plan keeps a bool, which a later ticket can widen.
- Activation checkpointing for `ViTNN` and the JEPA predictor.
- CPU offload of activations.
- A peak-memory benchmark on GPU; the test measures the bytes autograd keeps.

## Dependencies

**Blocked by:** FEAT-172 (the option chain, which also puts FEAT-174's exporter in place through FEAT-171).
- Assumes FEAT-174 provides the `_MAPPED_PARAMS` allow-list in `src/nnx/interop/hf_llama.py` and the `_net` and `_tokenizer` helpers in `tests/test_interop_hf_llama.py`, as its ticket gives them.
- Assumes FEAT-165 gives `TransformerBlock.forward` the signature `(x, past_kv=None, use_cache=False, attn_mask=None, position_ids=None)` and the `padding` dict body, as its ticket gives them.

**Blocks:** none.

**Related:** FEAT-174.
