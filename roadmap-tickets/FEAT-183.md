---
id: FEAT-183
title: "[FEAT-183] Add LoRA merge, unmerge and disable"
labels: ["enhancement", "area: peft", "priority: P2", "roadmap: 2026-12-03"]
sources: ["PA Q12 P-LORA-OPS L1-L2", "PA Q7", "code/post_a/07_lora_upgrades.py"]
depends_on: ["FIX-166"]
related_issues: [996, 974, 201]
status: READY
---
**Category:** PEFT · **Priority:** P2 · **Size:** M · **Evidence:** read at `747ac31` (develop); re-checked at `a237f15`; measured in the roadmap study at `5235014`

## Summary

FEAT-183: NNx's `LoRALinear` always runs two matmuls (base plus the low-rank branch) and cannot fold the adapter into the base weight, take it back out, or switch it off. This ticket adds `merge_lora(module)`, `unmerge_lora(module)` and the context manager `disable_adapters(module)`. Merging folds `scaling · B @ A` into each base weight in place. Unmerging subtracts it again. Inside `disable_adapters` every LoRA and DoRA layer returns its base layer's output.

## Context

**What happens today.** `LoRALinear.forward` (`src/nnx/peft/lora.py` L163-L168) has one path:

```python
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Base forward stays unchanged — frozen W·x + b. The LoRA path
        # adds (α/r) · B(A(dropout(x))).
        base_out = self.base(x)
        lora_out = self.lora_dropout(x) @ self.lora_A.t() @ self.lora_B.t()
        return base_out + lora_out * self.scaling
```

No function in `src/nnx/peft/` merges, unmerges or disables an adapter (the roadmap study grepped for `merge`, `disable`, `rslora` and `pissa` and found none, PA Q7).

**Why it matters.**
- **Inference cost.** A merged layer is one `nn.Linear`: no second matmul and no dropout call.
- **A reference model for free.** Preference and RL objectives need the model before fine-tuning. With adapters disabled, the policy itself is that model, so no second copy is kept. The study's LoRA-DPO run did exactly this and avoided a 100,736-byte reference copy (`07_lora_upgrades.out` L17).
- **Workarounds are wrong or slow.** Setting `scaling = 0` still computes the low-rank branch, and the study notes "Disabling by `scaling=0` still computes the low-rank branch. The proposed `disable_adapters` should skip it."
- The study measured its merge, unmerge and disable helpers on a toy transformer: `|merged - adapter|` 3.3e-06, `|unmerged - adapter|` 1.5e-06, `|disabled - base|` 1.9e-06 (`07_lora_upgrades.out` L14).

**History.**
- No board issue covers merge, unmerge or disable.
- #996 (DEC-020, open) decides whether DoRA gets save and load helpers; its recommended option keeps "a DoRA adapter persists with the full `state_dict()`". This ticket adds no DoRA persistence. `merge_lora` refuses DoRA layers (DoRA's magnitude rescales the merged weight, so a plain subtraction cannot undo it). `disable_adapters` covers DoRA, since switching a layer off needs no saved state.
- #201 (FIX-002, closed) made the adapter helpers select keys by ownership. Nothing here changes which keys are saved.
- #974 (FEAT-125, open) moves the save and load bodies into shared helpers. This ticket adds a refusal at the top of `load_lora_weights` (step 4), before the resolve call; it rebases onto #974 without conflict in meaning.
- FIX-166 (this batch) adds the `nnx_lora` settings record to `save_lora_weights` / `load_lora_weights`. This ticket lands after it and keeps its code.

**Background for the worker.**
- **LoRA** (Hu et al., 2021, arXiv 2106.09685): the layer computes `W·x + b + scaling · B(A(x))` with frozen `W`, `b` and trainable `A` `(r, in)`, `B` `(out, r)`. Because the residual is linear in `x`, `W' = W + scaling · B @ A` gives the same output with one matmul. That is the **merge**. Subtracting the same product is the **unmerge**.
- **Hugging Face PEFT** (repo `huggingface/peft`) has the same three operations: `LoraLayer.merge()` / `unmerge()` and the `PeftModel.disable_adapter()` context manager. NNx's names follow the roadmap study: `merge_lora`, `unmerge_lora`, `disable_adapters`.
- **DoRA** (Liu et al., "DoRA: Weight-Decomposed Low-Rank Adaptation", 2024, arXiv 2402.09353): `DoRALinear` (`peft/dora.py` L157) subclasses `LoRALinear` and rescales each output row of `W + scaling · B @ A` by a learned `magnitude`. A merge would have to bake the magnitude into `W`, and unmerging would then need the original row norms. This ticket does not merge DoRA.
- **Rounding.** A float32 merge and unmerge round once each; the base weight comes back to about 1e-7 relative error. For float16 / bfloat16 weights the sum is computed in float32 and stored once in the weight's dtype.
- **Tied weights.** `TransformerNN` ties `lm_head.weight` to `tok_embed.weight` (one tensor registered under two names). Rewriting it in place would change the embedding too, so `merge_lora` refuses a tied base weight and names the other registration.
- **Weights recomputed on read.** `torch.nn.utils.parametrize` (for example `orthogonal`), a prune mask (`weight_orig` plus `weight_mask`) and legacy `weight_norm` / `spectral_norm` hooks recompute `.weight` from other tensors on each forward, so writing `.weight` in place does not persist. `nnx._reparameterization.legacy_reparameterizations(module)` (L27) returns the prune-mask and legacy-norm names of a module; `parametrize.is_parametrized(module, "weight")` tells the new-style case.
- **`_save_to_state_dict` / `_load_from_state_dict`**: the per-module hooks `nn.Module.state_dict()` and `load_state_dict()` call for each submodule (present in torch since 1.0, so at the 2.4 floor). Overriding them on `LoRALinear` lets a merged layer refuse both, whatever entry point the caller used.
- **`_is_torchao_tensor(t)`** (`peft/dora.py` L63): true for a torchao quantized weight subclass. Such a weight cannot take an in-place float add.
- **Class-attribute defaults.** `merged: bool = False` declared on the class makes an instance pickled before this ticket (by `torch.save(module)`) read as unmerged and enabled.

**Proposal.**

1. In `src/nnx/peft/lora.py`, extend the imports:

   ```python
   from collections.abc import Iterator, Mapping
   from contextlib import contextmanager
   ```

   and, after `from torch import nn`:

   ```python
   from torch.nn.utils import parametrize
   ```

   and, after `from .._artifacts import atomic_torch_save`:

   ```python
   from .._reparameterization import legacy_reparameterizations
   ```

2. In `class LoRALinear`, directly before `def forward`, add the two flags and replace `forward` with:

   ```python
       # Class defaults, so a LoRALinear pickled before merge_lora existed loads unmerged and enabled.
       merged: bool = False
       disabled: bool = False

       def forward(self, x: torch.Tensor) -> torch.Tensor:
           if self.merged or self.disabled:
               # Merged: the base weight already holds (α/r)·B·A. Disabled: the base alone.
               return self.base(x)
           # Base forward stays unchanged — frozen W·x + b. The LoRA path
           # adds (α/r) · B(A(dropout(x))).
           base_out = self.base(x)
           lora_out = self.lora_dropout(x) @ self.lora_A.t() @ self.lora_B.t()
           return base_out + lora_out * self.scaling
   ```

   After `extra_repr`, add:

   ```python
       def _save_to_state_dict(self, destination, prefix, keep_vars):  # type: ignore[no-untyped-def]
           if self.merged:
               raise RuntimeError(
                   f"LoRALinear {prefix[:-1] or '<root>'} is merged into its base weight, so its state would count "
                   "the adapter twice. Call unmerge_lora(module) before state_dict()."
               )
           super()._save_to_state_dict(destination, prefix, keep_vars)

       def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):  # type: ignore[no-untyped-def]
           if self.merged:
               raise RuntimeError(
                   f"LoRALinear {prefix[:-1] or '<root>'} is merged into its base weight, so loading state into it "
                   "would count the adapter twice. Call unmerge_lora(module) before load_state_dict()."
               )
           super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
   ```

   `prefix` is the layer's dotted path plus a trailing dot (`"0."`), so `prefix[:-1]` is its path. `save_lora_weights` calls `module.state_dict()`, so it refuses a merged module through this override.

3. In `src/nnx/peft/dora.py`, make the first statement of `DoRALinear.forward` (L242):

   ```python
           if self.disabled:  # inside disable_adapters: the base layer alone
               return self.base(x)
   ```

   `DoRALinear` never sets `merged`, because `merge_lora` refuses it.

4. In `load_lora_weights`, add as the first statements of the body, before `raw = _resolve_source_to_state_dict(...)` (the line FIX-166 adds):

   ```python
       merged = [path or "<root>" for path, sub in module.named_modules() if isinstance(sub, LoRALinear) and sub.merged]
       if merged:
           raise RuntimeError(
               f"load_lora_weights: {', '.join(merged[:5])} merged into the base weight; call unmerge_lora(module) "
               "first. Nothing was loaded."
           )
   ```

   This check runs before the source is read, so the message names the cause, not the `state_dict()` call inside `_refuse_shape_mismatch`.

5. Append to `src/nnx/peft/lora.py`:

   ```python
   def _weight_rewrite_problem(base: nn.Linear) -> str | None:
       """Why rewriting ``base.weight`` in place would not act like the LoRA
       residual; ``None`` when it would. Shared by :func:`merge_lora` and
       ``apply_lora_to(init="pissa")``."""
       from .dora import _is_torchao_tensor  # dora imports lora at module level: a top-level import would cycle

       if type(base).forward is not nn.Linear.forward or "forward" in base.__dict__:
           return "the layer has its own forward, which may not read the weight linearly"
       if parametrize.is_parametrized(base, "weight"):
           return "the weight is parametrized (torch.nn.utils.parametrize) and is recomputed on every read"
       masks, norms = legacy_reparameterizations(base)
       if masks or norms:
           return "the weight is recomputed by a prune mask or a legacy weight_norm / spectral_norm hook"
       weight = base._parameters.get("weight")
       if weight is None or _is_torchao_tensor(weight) or not weight.is_floating_point():
           return "the weight is not a plain floating-point tensor (a quantized weight, say)"
       return None


   def _lora_layers(module: nn.Module) -> list[tuple[str, LoRALinear]]:
       return [(path or "<root>", sub) for path, sub in module.named_modules() if isinstance(sub, LoRALinear)]


   def _lora_delta(layer: LoRALinear) -> torch.Tensor:
       """``scaling · B @ A`` in float32 (float64 for a float64 weight), on the weight's device."""
       weight = layer.base.weight
       compute = torch.float64 if weight.dtype == torch.float64 else torch.float32
       delta = layer.lora_B.detach().to(device=weight.device, dtype=compute) @ layer.lora_A.detach().to(
           device=weight.device, dtype=compute
       )
       return delta * layer.scaling


   def _refuse_unmergeable(module: nn.Module, layers: list[tuple[str, LoRALinear]], fn_name: str) -> None:
       from .dora import DoRALinear  # dora imports lora at module level: a top-level import would cycle

       dora = [path for path, layer in layers if isinstance(layer, DoRALinear)]
       if dora:
           raise TypeError(
               f"{fn_name} cannot merge the DoRALinear layer(s) {', '.join(dora[:5])}: DoRA rescales the merged weight "
               "by its magnitude, which unmerge_lora cannot undo. Nothing was changed."
           )
       disabled = [path for path, layer in layers if layer.disabled]
       if disabled:
           raise RuntimeError(
               f"{fn_name}: {', '.join(disabled[:5])} disabled by disable_adapters; call it after the with block. "
               "Nothing was changed."
           )
       owners: dict[int, list[str]] = {}
       for path, sub in module.named_modules():
           for name, param in sub._parameters.items():
               if param is not None:
                   owners.setdefault(id(param), []).append(f"{path}.{name}" if path else name)
       for path, layer in layers:
           problem = _weight_rewrite_problem(layer.base)
           if problem is not None:
               raise ValueError(
                   f"{fn_name} cannot rewrite the base weight of {path}: {problem}. Keep this adapter unmerged. "
                   "Nothing was changed."
               )
           own = "base.weight" if path == "<root>" else f"{path}.base.weight"
           others = [name for name in owners.get(id(layer.base.weight), []) if name != own]
           if others:
               raise ValueError(
                   f"{fn_name} cannot rewrite the base weight of {path}: the tensor is also registered as "
                   f"{', '.join(others[:5])} (tied weights), which would change too. Nothing was changed."
               )


   @torch.no_grad()
   def merge_lora(module: nn.Module) -> int:
       """Add each LoRA layer's ``scaling · B @ A`` into its base weight, so the layer runs as one Linear.

       Every :class:`LoRALinear` in ``module`` that is not merged yet is
       merged; one already merged is skipped, so a second call returns 0.
       A merged layer's forward is ``base(x)`` with the summed weight: no
       second matmul and no LoRA dropout. The sum is computed in float32
       (float64 for a float64 weight) and stored in the weight's dtype, so
       a float16 / bfloat16 weight is rounded once. :func:`unmerge_lora`
       subtracts the same product; train only unmerged layers, since an
       update to ``lora_A`` / ``lora_B`` while merged makes unmerge
       subtract a different product.

       A merged layer refuses ``state_dict()`` and ``load_state_dict()``
       (the adapter would count twice), and :func:`save_lora_weights` /
       :func:`load_lora_weights` with it. Unmerge first.

       Every layer is checked before any weight changes. Raises:
           TypeError: a :class:`~nnx.peft.DoRALinear` layer is present.
           RuntimeError: a layer is inside :func:`disable_adapters`.
           ValueError: a base weight cannot be rewritten in place (its
               layer has its own forward, the weight is parametrized, under
               a prune mask or legacy norm hook, quantized, or tied to
               another parameter inside ``module``).

       Returns:
           The number of layers merged by this call.
       """
       layers = [(path, layer) for path, layer in _lora_layers(module) if not layer.merged]
       _refuse_unmergeable(module, layers, "merge_lora")
       for _, layer in layers:
           weight = layer.base.weight
           delta = _lora_delta(layer)
           weight.copy_((weight.to(delta.dtype) + delta).to(weight.dtype))
           layer.merged = True
       return len(layers)


   @torch.no_grad()
   def unmerge_lora(module: nn.Module) -> int:
       """Subtract each merged LoRA layer's ``scaling · B @ A`` from its base weight and restore the LoRA forward.

       The inverse of :func:`merge_lora`: layers that are not merged are
       skipped, so a call on an unmerged module returns 0. The base weight
       comes back up to float rounding (about 1e-7 relative for a float32
       weight; one rounding step of the weight dtype for float16 /
       bfloat16).

       Returns:
           The number of layers unmerged by this call.
       """
       layers = [layer for _, layer in _lora_layers(module) if layer.merged]
       for layer in layers:
           weight = layer.base.weight
           delta = _lora_delta(layer)
           weight.copy_((weight.to(delta.dtype) - delta).to(weight.dtype))
           layer.merged = False
       return len(layers)


   @contextmanager
   def disable_adapters(module: nn.Module) -> Iterator[int]:
       """Run every LoRA and DoRA layer in ``module`` as its base layer inside a ``with`` block.

       Inside the block each :class:`LoRALinear` (and
       :class:`~nnx.peft.DoRALinear`) returns ``base(x)``, so the output
       equals the model before the adapters were applied. On exit, normal
       or by an exception, every layer gets back the flag it had, so the
       blocks nest. No weight or ``requires_grad`` flag changes. IA3,
       prefix and prompt tuners are not affected.

       Raises:
           RuntimeError: a layer is merged (its base weight holds the
               adapter, so the base alone is not available); call
               :func:`unmerge_lora` first.

       Yields:
           The number of LoRA / DoRA layers in ``module``.
       """
       layers = _lora_layers(module)
       merged = [path for path, layer in layers if layer.merged]
       if merged:
           raise RuntimeError(
               f"disable_adapters: {', '.join(merged[:5])} merged into the base weight, so the base alone is not "
               "available; call unmerge_lora(module) first"
           )
       saved = [(layer, layer.disabled) for _, layer in layers]
       for layer, _ in saved:
           layer.disabled = True
       try:
           yield len(saved)
       finally:
           for layer, flag in saved:
               layer.disabled = flag
   ```

   Design points the code fixes, so the worker does not change them:
   - `merge_lora` and `unmerge_lora` skip layers already in the target state and return the number they changed, as `apply_lora_to` returns the number of new wraps. They do not raise on a second call.
   - Every refusal runs before the first weight is written, so a refused call changes nothing.
   - `_weight_rewrite_problem` is module-level because FEAT-184's PiSSA init reuses it.

6. Exports.
   - `src/nnx/peft/__init__.py`: replace `from .lora import LoRALinear, apply_lora_to, load_lora_weights, save_lora_weights` with

     ```python
     from .lora import (
         LoRALinear,
         apply_lora_to,
         disable_adapters,
         load_lora_weights,
         merge_lora,
         save_lora_weights,
         unmerge_lora,
     )
     ```

     and add `"merge_lora", "unmerge_lora", "disable_adapters",` to `__all__` right after `"load_lora_weights",`.
   - `src/nnx/__init__.py`: in the `from .peft import (...)` block (L226-L244) add `disable_adapters,` after `apply_lora_to,`, `merge_lora,` after `load_prompt_weights,` and `unmerge_lora,` after `save_prompt_weights,` (alphabetical, as ruff sorts it). In `__all__`, add `"merge_lora", "unmerge_lora", "disable_adapters",` right after `"load_lora_weights",` (L560).
   - Update the module docstring of `peft/lora.py`: after the `save_lora_weights` / `load_lora_weights` bullet add

     ```text
       - :func:`merge_lora(module)` / :func:`unmerge_lora(module)` — fold
         ``scaling · B @ A`` into each base weight and take it out again;
         :func:`disable_adapters(module)` — a ``with`` block in which every
         LoRA / DoRA layer runs as its base layer.
     ```

7. API catalog. In `scripts/docs/api_reference_catalog.txt` §9.1 LoRA, after `@api nnx.peft.lora.load_lora_weights` (L859), add a blank line and:

   ```text
   @api nnx.peft.lora.merge_lora

   @api nnx.peft.lora.unmerge_lora

   @api nnx.peft.lora.disable_adapters
   ```

   Then run `uv run python -m scripts.docs.build_api_reference` to regenerate `docs/api.md`.

8. Docs. In `docs/concepts.md` §11.1, insert before the paragraph that starts "After wrapping, parameter names gain a `.base.` segment" (L1773):

   ```text
   **Merge, unmerge and disable.** `merge_lora(module)` adds each LoRA layer's `scaling · B @ A` into its base weight, so the layer runs as one `Linear`; it returns the number of layers it merged and skips layers already merged. `unmerge_lora(module)` subtracts the same product. Merge for inference; train, save and load only unmerged layers. A merged layer refuses `state_dict()` and `load_state_dict()`, so `save_lora_weights`, `load_lora_weights` and checkpointing raise until you unmerge. `merge_lora` refuses, before changing anything, a `DoRALinear` (its magnitude cannot be unmerged), a layer inside `disable_adapters`, and a base weight it cannot rewrite in place: a tied weight (`TransformerNN`'s output head shares `tok_embed.weight`, so select `"blocks.*"`, not `"*"`), a parametrized or pruned weight, or a quantized one.

   `with disable_adapters(module):` runs every LoRA and DoRA layer as its base layer, so the block computes the model as it was before the adapters were applied. Use it for a reference model in preference or RL training without keeping a second copy. Blocks nest, and every layer's flag comes back on exit, also after an exception.
   ```

9. `CHANGELOG.md`, under `## [Unreleased]` → `### Added`:

   ```text
   - **`merge_lora`, `unmerge_lora` and `disable_adapters`.** `merge_lora(module)` folds each LoRA layer's `scaling · B @ A` into its base weight for a one-matmul forward, `unmerge_lora(module)` takes it out again, and `with disable_adapters(module):` runs every LoRA and DoRA layer as its base layer. A merged layer refuses `state_dict()` and `load_state_dict()` until it is unmerged; DoRA layers and tied, parametrized or quantized base weights are refused by `merge_lora`.
   ```

10. New file `tests/test_peft_lora_merge.py`:

    ```python
    """Tests for merge_lora, unmerge_lora and disable_adapters (FEAT-183)."""

    from __future__ import annotations

    import pytest
    import torch
    from torch import nn

    import nnx
    from nnx import (
        apply_dora_to,
        apply_lora_to,
        disable_adapters,
        load_lora_weights,
        merge_lora,
        save_lora_weights,
        unmerge_lora,
    )


    def _net() -> nn.Sequential:
        return nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 8), nn.ReLU(), nn.Linear(8, 3))


    def _trained_lora(seed: int = 0) -> tuple[nn.Sequential, dict[str, torch.Tensor]]:
        torch.manual_seed(seed)
        net = _net().eval()
        base = {k: v.clone() for k, v in net.state_dict().items()}
        apply_lora_to(net, "*", r=4, alpha=8.0)
        with torch.no_grad():
            for name, p in net.named_parameters():
                if name.endswith("lora_B"):
                    p.normal_(0, 0.1)
        return net, base


    def test_merge_api_is_public():
        for name in ("merge_lora", "unmerge_lora", "disable_adapters"):
            assert name in nnx.__all__ and name in nnx.peft.__all__


    def test_merge_matches_the_adapted_output_and_unmerge_restores_the_base():
        net, base = _trained_lora()
        x = torch.randn(32, 8)
        adapted = net(x)
        assert merge_lora(net) == 3
        assert all(layer.merged for layer in (net[0], net[2], net[4]))
        assert (net(x) - adapted).abs().max().item() <= 1e-6
        assert merge_lora(net) == 0  # already merged: skipped
        assert unmerge_lora(net) == 3
        assert unmerge_lora(net) == 0
        for i in (0, 2, 4):
            assert (net[i].base.weight - base[f"{i}.weight"]).abs().max().item() <= 1e-6
        assert (net(x) - adapted).abs().max().item() <= 1e-6


    def test_disable_adapters_gives_the_base_output_and_restores_flags():
        torch.manual_seed(0)
        plain = _net().eval()
        x = torch.randn(32, 8)
        expected = plain(x)
        net, _ = _trained_lora()
        net.load_state_dict(
            {**net.state_dict(), **{f"{i}.base.{k}": v for i in (0, 2, 4) for k, v in plain[i].state_dict().items()}}
        )
        adapted = net(x)
        assert not torch.equal(adapted, expected)
        with disable_adapters(net) as count:
            assert count == 3
            assert torch.equal(net(x), expected)
            with disable_adapters(net):
                assert torch.equal(net(x), expected)
            assert torch.equal(net(x), expected)  # the inner block restored "disabled", not "enabled"
        assert torch.equal(net(x), adapted)
        with pytest.raises(KeyError), disable_adapters(net):
            raise KeyError("boom")
        assert torch.equal(net(x), adapted)


    def test_disable_adapters_covers_dora():
        torch.manual_seed(0)
        net = _net().eval()
        x = torch.randn(4, 8)
        expected = net(x)
        apply_dora_to(net, "*", r=2)
        with torch.no_grad():
            net[0].lora_B.fill_(0.3)
        assert not torch.allclose(net(x), expected)
        with disable_adapters(net):
            assert torch.equal(net(x), expected)


    def test_merge_refuses_dora_before_changing_anything():
        torch.manual_seed(0)
        net = _net()
        apply_lora_to(net, "0", r=2)
        apply_dora_to(net, "2", r=2)
        before = {k: v.clone() for k, v in net.state_dict().items()}
        with pytest.raises(TypeError, match=r"merge_lora cannot merge the DoRALinear layer\(s\) 2: DoRA rescales"):
            merge_lora(net)
        assert not net[0].merged
        assert all(torch.equal(v, before[k]) for k, v in net.state_dict().items())


    def test_merge_refuses_a_tied_base_weight():
        net = _net()
        apply_lora_to(net, "0", r=2)
        holder = nn.Module()
        holder.lora = net[0]
        holder.other = nn.Linear(8, 16)
        holder.other.weight = net[0].base.weight
        with pytest.raises(
            ValueError, match=r"cannot rewrite the base weight of lora: the tensor is also registered as other\.weight"
        ):
            merge_lora(holder)
        assert not holder.lora.merged


    def test_merge_refuses_a_parametrized_or_masked_base():
        net = _net()
        apply_lora_to(net, "0", r=2)
        torch.nn.utils.prune.l1_unstructured(net[0].base, "weight", amount=0.5)
        with pytest.raises(ValueError, match="prune mask"):
            merge_lora(net)
        net = _net()
        apply_lora_to(net, "0", r=2)
        torch.nn.utils.parametrizations.orthogonal(net[0].base)
        with pytest.raises(ValueError, match="parametrized"):
            merge_lora(net)


    def test_merged_layers_refuse_state_dict_and_adapter_io(tmp_path):
        net, _ = _trained_lora()
        path = save_lora_weights(net, tmp_path / "a.pt")
        merge_lora(net)
        with pytest.raises(RuntimeError, match=r"LoRALinear 0 is merged into its base weight.*unmerge_lora"):
            net.state_dict()
        with pytest.raises(RuntimeError, match="unmerge_lora"):
            save_lora_weights(net, tmp_path / "b.pt")
        with pytest.raises(RuntimeError, match=r"load_lora_weights: 0, 2, 4 merged into the base weight"):
            load_lora_weights(net, path)
        with pytest.raises(RuntimeError, match="disable_adapters: 0, 2, 4 merged"), disable_adapters(net):
            pass
        unmerge_lora(net)
        assert load_lora_weights(net, path) == 6


    def test_merge_refuses_inside_disable_adapters():
        net, _ = _trained_lora()
        with disable_adapters(net), pytest.raises(RuntimeError, match="disabled by disable_adapters"):
            merge_lora(net)


    @pytest.mark.parametrize("dtype", [torch.float64, torch.bfloat16])
    def test_merge_keeps_the_weight_dtype(dtype):
        net, _ = _trained_lora()
        net = net.to(dtype)
        x = torch.randn(8, 8, dtype=dtype)
        adapted = net(x)
        merge_lora(net)
        assert net[0].base.weight.dtype == dtype
        tol = 1e-12 if dtype == torch.float64 else 5e-2
        assert (net(x) - adapted).abs().max().item() <= tol


    def test_merge_of_a_module_without_lora_returns_zero():
        assert merge_lora(_net()) == 0
        assert unmerge_lora(_net()) == 0
        with disable_adapters(_net()) as count:
            assert count == 0
    ```

    No existing test changes: the new branches run only when `merged` or `disabled` is set.

**Run id.** Merging and disabling act on a live module; nothing here is part of a run's identity (train params, model params, net params, salt, transforms). No `state()` change, and no run id changes.

**Torch floor (2.4).** `torch.nn.utils.parametrize.is_parametrized`, `torch.no_grad` as a decorator, `Tensor.copy_` and the `_save_to_state_dict` / `_load_from_state_dict` hooks all exist at torch 2.4.

**Worker setup.** Branch from `develop`. `uv sync --frozen --all-extras` installs torch and every extra the tests need.

## Acceptance criteria

- [ ] `tests/test_peft_lora_merge.py` is written first and fails on `develop` (`ImportError`: `merge_lora` does not exist). Check: `uv run pytest tests/test_peft_lora_merge.py`
- [ ] Merge matches the adapted output within 1e-6 and unmerge restores each base weight within 1e-6; a second merge or unmerge returns 0. Check: `uv run pytest tests/test_peft_lora_merge.py::test_merge_matches_the_adapted_output_and_unmerge_restores_the_base`
- [ ] Inside `disable_adapters` the output equals the base model exactly, for LoRA and DoRA, and the flags come back after nesting and after an exception. Check: `uv run pytest tests/test_peft_lora_merge.py -k "disable_adapters"`
- [ ] `merge_lora` refuses DoRA, a tied weight, a pruned or parametrized weight and a disabled layer, and changes nothing. Check: `uv run pytest tests/test_peft_lora_merge.py -k "refuses"`
- [ ] A merged module refuses `state_dict()`, `save_lora_weights`, `load_lora_weights` and `disable_adapters`; after `unmerge_lora` the adapter file loads 6 tensors. Check: `uv run pytest tests/test_peft_lora_merge.py::test_merged_layers_refuse_state_dict_and_adapter_io`
- [ ] Merging keeps float64 and bfloat16 weights in their dtype. Check: `uv run pytest tests/test_peft_lora_merge.py::test_merge_keeps_the_weight_dtype`
- [ ] The three names are exported from `nnx` and `nnx.peft`. Check: `uv run pytest tests/test_peft_lora_merge.py::test_merge_api_is_public`
- [ ] Every existing LoRA and DoRA test passes unedited. Check: `uv run pytest tests/test_peft_lora.py tests/test_peft_dora.py && git diff --exit-code develop -- tests/test_peft_lora.py tests/test_peft_dora.py`
- [ ] The catalog lists the three functions and `docs/api.md` is regenerated. Check: `grep -c "^@api nnx.peft.lora.\(merge_lora\|unmerge_lora\|disable_adapters\)$" scripts/docs/api_reference_catalog.txt` prints `3`
- [ ] `docs/concepts.md` §11.1 has the new paragraph. Check: `grep -c "Merge, unmerge and disable." docs/concepts.md` prints `1`
- [ ] The CHANGELOG entry exists under `### Added`. Check: `grep -c "folds each LoRA layer's" CHANGELOG.md` prints `1`
- [ ] `uv run ruff check src/ tests/ examples/ scripts/` and `uv run ruff format --check src/ tests/ examples/ scripts/` pass. Check: `uv run ruff check src/ tests/ examples/ scripts/ && uv run ruff format --check src/ tests/ examples/ scripts/`
- [ ] `uv run pyright --warnings` passes. Check: `uv run pyright --warnings`
- [ ] The docs build is clean. Check: `uv run python -m scripts.docs.build_docs --check`

## Evidence

| Location | What it shows |
|---|---|
| [lora.py L163-L168](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/peft/lora.py#L163-L168) | `LoRALinear.forward`: always base plus the low-rank branch. |
| [lora.py L170-L174](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/peft/lora.py#L170-L174) | `extra_repr`, after which the state hooks go. |
| [lora.py L322-L351](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/peft/lora.py#L322-L351) | `load_lora_weights`, which gains the merged-layer refusal. |
| [dora.py L157](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/peft/dora.py#L157) | `DoRALinear(LoRALinear)`. |
| [dora.py L239-L242](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/peft/dora.py#L239-L242) | DoRA's `magnitude` and `forward`, which gains the disabled branch. |
| [dora.py L63](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/peft/dora.py#L63) | `_is_torchao_tensor`, reused to refuse a quantized weight. |
| [_reparameterization.py L34](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/_reparameterization.py#L34) | `legacy_reparameterizations`, reused to refuse pruned and legacy-norm weights. |
| [peft/__init__.py L32-L54](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/peft/__init__.py#L32-L54) | The `nnx.peft` import and `__all__`. |
| [nnx/__init__.py L226-L244](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/__init__.py#L226-L244) | The top-level PEFT import block. |
| [nnx/__init__.py L557-L575](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/__init__.py#L557-L575) | The PEFT names in `__all__`. |
| [api_reference_catalog.txt L851-L859](https://github.com/thekaveh/NNx/blob/747ac31/scripts/docs/api_reference_catalog.txt#L851-L859) | Catalog §9.1 LoRA. |
| [concepts.md L1717-L1773](https://github.com/thekaveh/NNx/blob/747ac31/docs/concepts.md#L1717-L1773) | Concepts §11.1 LoRA. |
| [07_lora_upgrades.out L14](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/post_a/07_lora_upgrades.out#L14) | The study's merge / unmerge / disable diffs (3.3e-06, 1.5e-06, 1.9e-06). |
| [07_lora_upgrades.out L17](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/post_a/07_lora_upgrades.out#L17) | LoRA-DPO with "reference = adapters disabled" saves a 100,736-byte copy. |
| [nnx_mapping_posttraining_a.md L436-L449](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_posttraining_a.md#L436-L449) | Q7: "Disabling by `scaling=0` still computes the low-rank branch", and the proposed API. |
| [nnx_mapping_posttraining_a.md L768-L782](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_posttraining_a.md#L768-L782) | P-LORA-OPS L1-L2. |
| [07_lora_upgrades.py](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/post_a/07_lora_upgrades.py) | The study's merge / unmerge / disable helpers over `LoRALinear` fields. |
| #996, #974, #201 | See History. |

## Scope

**In:** `merge_lora`, `unmerge_lora`, `disable_adapters`; the `merged` / `disabled` flags on `LoRALinear`; the disabled branch in `DoRALinear.forward`; the merged-layer refusals in `state_dict()`, `load_state_dict()` and `load_lora_weights`; exports, catalog, concepts §11.1, CHANGELOG and tests.

**Out:**
- rsLoRA, PiSSA initialisation and `freeze_others`: FEAT-184.
- Merging DoRA layers: no ticket (needs the original row norms to unmerge).
- `merge_and_unload` (replace each merged wrapper by its plain base `Linear`, for export): no ticket.
- Merging into a quantized base with a `dequantize=` option: no ticket.
- Disabling IA3, prefix and prompt tuners: no ticket.
- Using `disable_adapters` as the reference inside `dpo_train_step_factory` or `grpo_objective`: no ticket; FEAT-186 takes a separate frozen `ref_model`.

## Dependencies

**Blocked by:** FIX-166.

**Blocks:** FEAT-184, FEAT-125 (#974) (it shares the adapter save and load bodies; it lands after this ticket).

**Related:** #996 (DEC-020), #974 (FEAT-125), #201 (FIX-002).
