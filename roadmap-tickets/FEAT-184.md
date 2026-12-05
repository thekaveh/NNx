---
id: FEAT-184
title: "[FEAT-184] Add rsLoRA scaling, PiSSA initialisation and freeze_others to apply_lora_to"
labels: ["enhancement", "area: peft", "priority: P3", "roadmap: 2026-12-03"]
sources: ["PA Q12 P-LORA-OPS L1-L3", "PA Q7", "code/post_a/07_lora_upgrades.py"]
depends_on: ["FEAT-183"]
related_issues: [996, 974]
status: READY
---
**Category:** PEFT · **Priority:** P3 · **Size:** M · **Evidence:** read at `747ac31` (develop); measured in the roadmap study at `5235014`

## Summary

FEAT-184: `apply_lora_to` has one scaling rule (`alpha / r`), one initialisation (Kaiming `A`, zero `B`), and leaves every parameter it did not wrap trainable. This ticket adds three keyword options: `use_rslora=True` (scaling `alpha / sqrt(r)`), `init="pissa"` (start the adapter on the base weight's top-`r` singular directions and keep the rest in the base), and `freeze_others=True` (train only the adapter parameters, as Hugging Face PEFT does). `save_lora_weights` refuses an adapter-only save of a PiSSA layer, whose base weight changed.

## Context

**What happens today.** The scale is fixed at construction (`src/nnx/peft/lora.py` L125-L129):

```python
        self.r = r
        self.alpha = alpha
        # `scaling = alpha / r` keeps the effective LR independent of r
        # — common LoRA convention.
        self.scaling = alpha / r
```

and `apply_lora_to` only wraps (L252-L262):

```python
    # Options first, so a call that matches nothing refuses them too.
    r = _require_lora_options(r, alpha, dropout)
    # Two-phase: the whole matched set (aliases included — FIX-014) is
    # validated before the first wrapper is built, then each slot is wrapped.
    return wrap_selected_linears(
        module,
        name_patterns,
        skip_inside=LoRALinear,
        helper="apply_lora_to",
        wrap=lambda base: LoRALinear(base, r=r, alpha=alpha, dropout=dropout),
    )
```

Wrapping freezes only each wrapped layer's base. On the study's toy transformer, "apply_lora_to alone leaves 672 non-adapter params trainable (['norm1', 'norm2', 'norm_out', 'tok_embed']: tied embedding + RMSNorm gains)" (`07_lora_upgrades.out` L6).

**Why it matters.**
- **rsLoRA** keeps the update's size stable as `r` grows. In the study's run (r=4, alpha=8, same steps) it reached p_correct 0.606 against plain LoRA's 0.533 (`07_lora_upgrades.out` L8-L9).
- **PiSSA** starts the adapter on the directions that matter most and reached 0.642, with an initial output drift of 4.3e-06 (L10).
- **`freeze_others`.** NNx's "LoRA" silently trains the norms and the embedding, so results do not compare with PEFT recipes, which train only the adapters. The study: "The trainable-norms default differs from PEFT and silently changes what 'LoRA' trains … It needs a `freeze_others` switch."
- **PiSSA and adapter files.** PiSSA moves the top singular directions out of the base weight. An adapter-only file (`lora_A` / `lora_B`) loaded onto the *original* base then gives another model: the study measured an output gap of 4.86 after such a round trip (L15). So `save_lora_weights` must refuse it.

**History.**
- No board issue covers rsLoRA, PiSSA or `freeze_others`.
- #996 (DEC-020) chose option A on 2026-12-05: DoRA adapters keep persisting through the full `state_dict()`. This ticket follows the same rule for PiSSA: the adapter-only save is refused and the message says "Save the full module state_dict()". No DoRA option is added. `freeze_others` keeps DoRA's `magnitude` trainable, since it is adapter state.
- #974 (FEAT-125, open) shares the save and load bodies across adapter families. The PiSSA refusal added at the top of `save_lora_weights` (step 6) runs before any body it moves.
- FIX-166 records `r`, `alpha` and `scaling` in the adapter file. Because `scaling` is recorded, an rsLoRA adapter loaded into a plain-LoRA layer of the same `r` and `alpha` is already refused (scaling 4.0 vs 2.0); this ticket adds a test for it. FEAT-183 adds `merge_lora` and the shared `_weight_rewrite_problem`, `_lora_layers` and `_lora_delta` helpers this ticket reuses.

**Background for the worker.**
- **LoRA** (Hu et al., 2021, arXiv 2106.09685): `y = W·x + scaling · B(A(x))`, `A` `(r, in)`, `B` `(out, r)`, `scaling = alpha / r`.
- **rsLoRA** (Kalajdzievski, "A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA", 2023, arXiv 2312.03732): with `alpha / r`, the update shrinks as `r` grows and large ranks learn slowly; `alpha / sqrt(r)` keeps it stable. Hugging Face PEFT (repo `huggingface/peft`) exposes it as `LoraConfig(use_rslora=True)`.
- **PiSSA** (Meng, Wang and Zhang, "PiSSA: Principal Singular Values and Singular Vectors Adaptation of Large Language Models", 2024, arXiv 2404.02948): take the SVD `W = U S Vᵀ`. Set the adapter to the top-`r` part, `scaling · B @ A = U_r S_r V_rᵀ`, and the base to the residual `W − U_r S_r V_rᵀ`. The output at step 0 equals the original up to rounding, and training updates the principal directions first. PEFT exposes it as `init_lora_weights="pissa"`. With `scaling` on the residual, `A = diag(sqrt(S_r / scaling)) V_rᵀ` and `B = U_r diag(sqrt(S_r / scaling))`.
- **PEFT's trainable set**: `get_peft_model` freezes every base-model parameter; only adapter parameters train. `freeze_others=True` gives that.
- **SVD cost**: `torch.linalg.svd(W, full_matrices=False)` is O(out · in · min(out, in)) per layer, done once at `apply_lora_to`. The SVD runs in float32 (float64 for a float64 weight), and the factors are stored in the weight's dtype.
- **Weights that cannot be rewritten in place**: a tied weight (one tensor registered under two names, such as `TransformerNN`'s `lm_head.weight` and `tok_embed.weight`), a parametrized or pruned weight (recomputed on each read), a quantized weight, a meta-device weight (no values). FEAT-183's `_weight_rewrite_problem(base)` names the first four cases. PiSSA refuses all of them, plus `r > min(out, in)` and a weight with NaN or infinite values.
- **Recipe op `nnx.transforms.lora(*targets, r, alpha, dropout)`** (`transforms.py` L208): a replayable transformation that `NNModel.from_checkpoint` re-applies. It records no rsLoRA or PiSSA. `_topology_problems` (L731) refuses a live LoRA layer whose configuration differs from what its recipe op records. This ticket adds `use_rslora` to that comparison, so an rsLoRA layer is never taken for the recipe's plain layer.
- `_require_lora_options(r, alpha, dropout)` (L55): the existing option check shared by `LoRALinear`, `apply_lora_to` and `apply_dora_to`. `shown(value)` (`nnx._validation`) formats a refused value for a message (`'gaussian'`, `1`).
- `select_linear_slots(module, patterns, *, skip_inside, helper)` (`peft/_targets.py` L79): returns the `(parent, attribute)` slots `apply_lora_to` would wrap, after the alias and weight-reading-parent refusals, without building anything. `wrap_selected_linears` (L178) calls it and then wraps.

**Proposal.**

1. In `src/nnx/peft/lora.py`, change the import `from ._targets import wrap_selected_linears` to `from ._targets import select_linear_slots, wrap_selected_linears`. After `_require_lora_options` (it ends at L76), add:

   ```python
   def _require_flag(value: object, field: str, owner: str) -> bool:
       if type(value) is not bool:
           raise ValueError(f"{owner}: {field} must be True or False, got {shown(value)}")
       return value


   def _lora_scaling(r: int, alpha: float, use_rslora: bool) -> float:
       """``alpha / sqrt(r)`` with rsLoRA, else ``alpha / r``."""
       return alpha / math.sqrt(r) if use_rslora else alpha / r
   ```

2. `LoRALinear.__init__` gains `use_rslora: bool = False` after `dropout`:

   ```python
       def __init__(
           self,
           base: nn.Linear,
           *,
           r: int = 8,
           alpha: float = 16.0,
           dropout: float = 0.0,
           use_rslora: bool = False,
       ):
   ```

   After `r = _require_lora_options(r, alpha, dropout)` add `_require_flag(use_rslora, "use_rslora", "LoRALinear")`. Replace the scaling lines (L127-L129) with:

   ```python
           self.use_rslora = use_rslora
           # `scaling = alpha / r` keeps the effective LR independent of r
           # — common LoRA convention. rsLoRA's alpha / sqrt(r) keeps the
           # update's scale stable as r grows (Kalajdzievski, 2023).
           self.scaling = _lora_scaling(r, alpha, use_rslora)
   ```

   Next to FEAT-183's class defaults `merged` / `disabled`, add:

   ```python
       use_rslora: bool = False
       init: str = "default"  # "pissa" once apply_lora_to(init="pissa") moved the base's top directions into A and B
   ```

   Replace `extra_repr` with:

   ```python
       def extra_repr(self) -> str:
           options = (", use_rslora=True" if self.use_rslora else "") + (
               f", init={self.init}" if self.init != "default" else ""
           )
           return (
               f"in_features={self.in_features}, out_features={self.out_features}, "
               f"r={self.r}, alpha={self.alpha}, scaling={self.scaling}{options}"
           )
   ```

   Add to the class docstring, after its first paragraph: "``use_rslora=True`` sets ``scaling = alpha / sqrt(r)`` (rsLoRA) instead of ``alpha / r``."

   `DoRALinear.__init__` is not changed: it calls `super().__init__(base, r=r, alpha=alpha, dropout=dropout)`, so DoRA keeps `use_rslora=False`.

3. Replace `apply_lora_to`'s signature and body:

   ```python
   def apply_lora_to(
       module: nn.Module,
       *name_patterns: str,
       r: int = 8,
       alpha: float = 16.0,
       dropout: float = 0.0,
       use_rslora: bool = False,
       init: str = "default",
       freeze_others: bool = False,
   ) -> int:
   ```

   ```python
       # Options first, so a call that matches nothing refuses them too.
       r = _require_lora_options(r, alpha, dropout)
       _require_flag(use_rslora, "use_rslora", "apply_lora_to")
       _require_flag(freeze_others, "freeze_others", "apply_lora_to")
       if init not in ("default", "pissa"):
           raise ValueError(f"apply_lora_to: init must be 'default' or 'pissa', got {shown(init)}")
       factors: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
       if init == "pissa":
           # Every SVD is computed, and every target checked, before the first wrapper is built.
           targets = select_linear_slots(module, name_patterns, skip_inside=LoRALinear, helper="apply_lora_to")
           owners = _parameter_owners(module)
           paths = {id(sub): path for path, sub in module.named_modules()}
           scaling = _lora_scaling(r, alpha, use_rslora)
           for parent, attr in targets:
               base = getattr(parent, attr)
               factors[id(base)] = _pissa_factors(base, paths.get(id(base), attr), owners, r, scaling)
       # Two-phase: the whole matched set (aliases included — FIX-014) is
       # validated before the first wrapper is built, then each slot is wrapped.
       count = wrap_selected_linears(
           module,
           name_patterns,
           skip_inside=LoRALinear,
           helper="apply_lora_to",
           wrap=lambda base: LoRALinear(base, r=r, alpha=alpha, dropout=dropout, use_rslora=use_rslora),
       )
       if factors:
           with torch.no_grad():
               for _, layer in _lora_layers(module):
                   if id(layer.base) in factors:
                       lora_A, lora_B = factors[id(layer.base)]
                       layer.lora_A.copy_(lora_A)
                       layer.lora_B.copy_(lora_B)
                       weight = layer.base.weight
                       delta = _lora_delta(layer)  # from the stored A and B, so the init output is the base's
                       weight.copy_((weight.to(delta.dtype) - delta).to(weight.dtype))
                       layer.init = "pissa"
       if freeze_others:
           _freeze_all_but_lora(module)
       return count
   ```

   The residual is computed from the stored (dtype-rounded) `A` and `B`, not from the SVD, so `base + scaling · B @ A` equals the original weight up to one rounding. With `init="default"` the code path and the random draws are exactly today's, so a seeded call initialises as before.

   Docstring changes in `apply_lora_to`:
   - In **Args**, after `dropout`, add:

     ```text
         use_rslora: ``True`` scales the residual by ``alpha / sqrt(r)``
             (rsLoRA) instead of ``alpha / r``. A ``bool``.
         init: ``"default"`` (Kaiming-uniform ``lora_A``, zero ``lora_B``:
             the output is unchanged at step 0) or ``"pissa"``: ``lora_A``
             and ``lora_B`` take the base weight's top-``r`` singular
             directions and the base keeps the rest, so the output is
             unchanged up to rounding. A PiSSA layer cannot be saved
             adapter-only (:func:`save_lora_weights` refuses it).
         freeze_others: ``True`` sets ``requires_grad=False`` on every
             parameter of ``module`` except each LoRA layer's ``lora_A`` /
             ``lora_B`` and each DoRA layer's ``magnitude``, whether
             wrapped by this call or earlier. A ``bool``.
     ```

   - In **Raises**, replace the `ValueError` entry's first line "if ``r``, ``alpha`` or ``dropout`` is invalid (a" with "if ``r``, ``alpha``, ``dropout``, ``use_rslora``, ``init`` or ``freeze_others`` is invalid (a", and add before "; nothing is modified.": ", if ``init="pissa"`` meets a weight it cannot rewrite (tied, parametrized, pruned, quantized, on the meta device, NaN / infinite) or one with fewer rows or columns than ``r``, or if ``freeze_others=True`` finds no LoRA layer".

4. Append to `src/nnx/peft/lora.py`:

   ```python
   def _parameter_owners(module: nn.Module) -> dict[int, list[str]]:
       """Every registration name of each parameter in ``module``, keyed by ``id``: two names on one tensor are a tie."""
       owners: dict[int, list[str]] = {}
       for path, sub in module.named_modules():
           for name, param in sub._parameters.items():
               if param is not None:
                   owners.setdefault(id(param), []).append(f"{path}.{name}" if path else name)
       return owners


   @torch.no_grad()
   def _pissa_factors(
       base: nn.Linear, path: str, owners: dict[int, list[str]], r: int, scaling: float
   ) -> tuple[torch.Tensor, torch.Tensor]:
       """PiSSA's ``(lora_A, lora_B)`` for ``base``: the top-``r`` singular
       triplets of its weight split as ``sqrt(S / scaling)`` on each side, so
       ``scaling · B @ A`` is the weight's best rank-``r`` part. Refuses
       (``ValueError``) a weight that cannot be rewritten in place."""
       weight = base._parameters.get("weight")
       problem = _weight_rewrite_problem(base)
       own = f"{path}.weight" if path else "weight"
       others = [name for name in owners.get(id(weight), []) if name != own]
       if problem is None and others:
           problem = f"the tensor is also registered as {', '.join(others[:5])} (tied weights), which would change too"
       if problem is None and weight is not None:
           if weight.is_meta:
               problem = "the weight is on the meta device and has no values"
           elif r > min(weight.shape):
               problem = f"r={r} exceeds min(out_features, in_features)={min(weight.shape)}"
           elif not bool(torch.isfinite(weight).all()):
               problem = "the weight holds NaN or infinite values"
       if problem is not None or weight is None:
           raise ValueError(f"apply_lora_to(init='pissa') cannot initialize {path}: {problem}. Nothing was modified.")
       compute = torch.float64 if weight.dtype == torch.float64 else torch.float32
       U, S, Vh = torch.linalg.svd(weight.detach().to(compute), full_matrices=False)
       root = (S[:r] / scaling).sqrt()
       lora_A = root.unsqueeze(1) * Vh[:r]  # (r, in) = diag(root) @ Vh_r
       lora_B = U[:, :r] * root.unsqueeze(0)  # (out, r) = U_r @ diag(root)
       return lora_A.to(weight.dtype), lora_B.to(weight.dtype)


   def _freeze_all_but_lora(module: nn.Module) -> None:
       """``requires_grad=False`` on every parameter of ``module`` except each
       LoRA layer's ``lora_A`` / ``lora_B`` and each DoRA layer's ``magnitude``."""
       from .dora import DoRALinear  # dora imports lora at module level: a top-level import would cycle

       layers = _lora_layers(module)
       if not layers:
           raise ValueError(
               "apply_lora_to(freeze_others=True): the module has no LoRA layer, so every parameter would be frozen. "
               "Check the name patterns. Nothing was modified."
           )
       keep = {id(layer.lora_A) for _, layer in layers} | {id(layer.lora_B) for _, layer in layers}
       keep |= {id(layer.magnitude) for _, layer in layers if isinstance(layer, DoRALinear)}
       for param in module.parameters():
           if id(param) not in keep:
               param.requires_grad_(False)
   ```

5. In FEAT-183's `_refuse_unmergeable`, replace the inline `owners` loop (the five lines from `owners: dict[int, list[str]] = {}` to the `setdefault` line) with `owners = _parameter_owners(module)`. Behaviour does not change.

6. In `save_lora_weights`, add as the first statements after the two function-local imports (before `dora_paths = …`):

   ```python
       pissa = [
           name or "<root>" for name, sub in module.named_modules() if isinstance(sub, LoRALinear) and sub.init == "pissa"
       ]
       if pissa:
           raise ValueError(
               f"save_lora_weights cannot save {', '.join(pissa[:5])} adapter-only: PiSSA moved the top singular "
               "directions out of the base weight, so lora_A / lora_B on the original base give another model. Save "
               "the full module state_dict(). Nothing was written."
           )
   ```

   Add to its docstring, after the DoRA paragraph: "A layer initialised with ``init="pissa"`` is refused (``ValueError``, nothing written): its base weight no longer holds the original values, so persist it with the full ``state_dict()``." `load_lora_weights` is unchanged: loading into a PiSSA layer is the user's call (its full `state_dict()` restores both base and adapter).

7. In `src/nnx/transforms.py` `_topology_problems`, replace L766-L770:

   ```python
                   if not isinstance(module, LoRALinear) or (module.r, module.alpha, dropout) != (
                       op.config["r"],
                       op.config["alpha"],
                       op.config["dropout"],
                   ):
   ```

   with:

   ```python
                   if not isinstance(module, LoRALinear) or (module.r, module.alpha, dropout, module.use_rslora) != (
                       op.config["r"],
                       op.config["alpha"],
                       op.config["dropout"],
                       False,
                   ):
   ```

   The recipe op records no rsLoRA, so a recipe layer is always plain LoRA.

8. Docs. In `docs/concepts.md` §11.1, insert after FEAT-183's "**Merge, unmerge and disable.**" paragraphs (so before "After wrapping, parameter names gain a `.base.` segment"):

   ```text
   **Scaling, initialisation and what trains.** `apply_lora_to(..., use_rslora=True)` scales the residual by `α/√r` (rsLoRA, Kalajdzievski 2023) instead of `α/r`, so large ranks do not learn more slowly. `init="pissa"` (Meng et al. 2024) sets `lora_A` and `lora_B` from the base weight's top-`r` singular directions and leaves the rest in the base, so the output is unchanged up to rounding and training starts on the principal subspace; it refuses tied, parametrized, pruned, quantized and meta-device weights and `r` larger than the layer. A PiSSA layer's base weight changed, so `save_lora_weights` refuses it: save the full `state_dict()`. By default only each wrapped layer's base is frozen, so norms, embeddings and unwrapped layers keep training. `freeze_others=True` freezes everything except `lora_A`, `lora_B` and DoRA's `magnitude`, as Hugging Face PEFT does.
   ```

   Also replace "`apply_lora_to(module, *patterns, r, alpha, dropout)` walks a module" (L1727) with "`apply_lora_to(module, *patterns, r, alpha, dropout, use_rslora, init, freeze_others)` walks a module".

   Regenerate `docs/api.md` (the `LoRALinear`, `apply_lora_to` and `save_lora_weights` docstrings change): `uv run python -m scripts.docs.build_api_reference`. No catalog line and no export changes: the options belong to existing public names. `tests/test_public_api_exports.py` is untouched.

9. `CHANGELOG.md`, under `## [Unreleased]` → `### Added`:

   ```text
   - **rsLoRA, PiSSA and `freeze_others` in `apply_lora_to`.** `use_rslora=True` scales the LoRA residual by `alpha / sqrt(r)`; `init="pissa"` starts each adapter on the base weight's top-`r` singular directions and keeps the rest in the base (`save_lora_weights` refuses such a layer: save the full `state_dict()`); `freeze_others=True` leaves only the adapter parameters trainable. The defaults keep today's behaviour.
   ```

10. New file `tests/test_peft_lora_init.py`:

    ```python
    """Tests for apply_lora_to's use_rslora, init='pissa' and freeze_others (FEAT-184)."""

    from __future__ import annotations

    import math

    import pytest
    import torch
    from torch import nn

    from nnx import LoRALinear, apply_dora_to, apply_lora_to, load_lora_weights, merge_lora, save_lora_weights


    class _Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(10, 8)
            self.norm = nn.LayerNorm(8)
            self.q = nn.Linear(8, 8)
            self.out = nn.Linear(8, 4)

        def forward(self, tokens):
            return self.out(torch.relu(self.q(self.norm(self.embed(tokens)))))


    def test_rslora_scales_by_the_square_root_of_r():
        net = _Block()
        apply_lora_to(net, "q", r=4, alpha=8.0, use_rslora=True)
        apply_lora_to(net, "out", r=4, alpha=8.0)
        assert net.q.scaling == 8.0 / math.sqrt(4) == 4.0
        assert net.out.scaling == 2.0
        assert net.q.use_rslora and not net.out.use_rslora
        assert "use_rslora=True" in repr(net.q) and "use_rslora" not in repr(net.out)


    def test_rslora_adapter_refuses_a_plain_lora_target(tmp_path):
        source = _Block()
        apply_lora_to(source, "q", r=4, alpha=8.0, use_rslora=True)
        path = save_lora_weights(source, tmp_path / "a.pt")
        target = _Block()
        apply_lora_to(target, "q", r=4, alpha=8.0)
        with pytest.raises(ValueError, match=r"saved r=4, alpha=8\.0, scaling=4\.0; here r=4, alpha=8\.0, scaling=2\.0"):
            load_lora_weights(target, path)


    @pytest.mark.parametrize("use_rslora", [False, True])
    def test_pissa_keeps_the_output_and_moves_the_top_directions(use_rslora):
        torch.manual_seed(0)
        net = _Block().eval()
        tokens = torch.randint(0, 10, (16, 5))
        before = net(tokens)
        weight = net.q.weight.detach().clone()
        assert apply_lora_to(net, "q", "out", r=2, alpha=4.0, use_rslora=use_rslora, init="pissa") == 2
        assert (net(tokens) - before).abs().max().item() <= 1e-5
        assert net.q.init == "pissa" and "init=pissa" in repr(net.q)
        U, S, Vh = torch.linalg.svd(weight, full_matrices=False)
        top = U[:, :2] @ torch.diag(S[:2]) @ Vh[:2]
        assert torch.allclose(net.q.scaling * net.q.lora_B @ net.q.lora_A, top, atol=1e-5)
        assert torch.allclose(net.q.base.weight, weight - top, atol=1e-5)


    def test_pissa_refuses_before_changing_anything():
        torch.manual_seed(0)
        net = _Block()
        before = {k: v.clone() for k, v in net.state_dict().items()}
        with pytest.raises(
            ValueError, match=r"init='pissa'\) cannot initialize out: r=5 exceeds min\(out_features, in_features\)=4"
        ):
            apply_lora_to(net, "q", "out", r=5, init="pissa")
        assert isinstance(net.q, nn.Linear) and isinstance(net.out, nn.Linear)
        assert all(torch.equal(v, before[k]) for k, v in net.state_dict().items())
        tied = _Block()
        tied.extra = nn.Linear(8, 4)
        tied.extra.weight = tied.out.weight
        with pytest.raises(ValueError, match=r"also registered as extra\.weight \(tied weights\)"):
            apply_lora_to(tied, "out", r=2, init="pissa")


    def test_pissa_layers_refuse_an_adapter_only_save(tmp_path):
        net = _Block()
        apply_lora_to(net, "q", r=2, init="pissa")
        with pytest.raises(ValueError, match=r"save_lora_weights cannot save q adapter-only: PiSSA moved"):
            save_lora_weights(net, tmp_path / "a.pt")
        assert not (tmp_path / "a.pt").exists()


    def test_pissa_layers_merge_back_to_the_original_weight():
        torch.manual_seed(0)
        net = _Block()
        weight = net.q.weight.detach().clone()
        apply_lora_to(net, "q", r=2, init="pissa")
        merge_lora(net)
        assert (net.q.base.weight - weight).abs().max().item() <= 1e-5


    def test_freeze_others_leaves_only_adapter_parameters_trainable():
        net = _Block()
        apply_lora_to(net, "q", r=2)
        assert {n for n, p in net.named_parameters() if p.requires_grad} == {
            "embed.weight", "norm.weight", "norm.bias", "q.lora_A", "q.lora_B", "out.weight", "out.bias",
        }
        apply_dora_to(net, "out", r=2)
        apply_lora_to(net, "q", r=2, freeze_others=True)  # matches nothing new; still freezes
        assert {n for n, p in net.named_parameters() if p.requires_grad} == {
            "q.lora_A", "q.lora_B", "out.lora_A", "out.lora_B", "out.magnitude",
        }


    def test_freeze_others_refuses_a_module_without_lora():
        net = _Block()
        with pytest.raises(ValueError, match=r"freeze_others=True\): the module has no LoRA layer"):
            apply_lora_to(net, "nothing*", freeze_others=True)
        assert all(p.requires_grad for p in net.parameters())


    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"use_rslora": 1}, "use_rslora must be True or False, got 1"),
            ({"freeze_others": "yes"}, "freeze_others must be True or False"),
            ({"init": "gaussian"}, "init must be 'default' or 'pissa', got 'gaussian'"),
        ],
    )
    def test_new_options_are_refused_before_matching(kwargs, message):
        with pytest.raises(ValueError, match=message):
            apply_lora_to(_Block(), "nothing*", **kwargs)
        with pytest.raises(ValueError, match="use_rslora must be True or False"):
            LoRALinear(nn.Linear(2, 2), use_rslora=None)


    def test_default_options_keep_the_seeded_init():
        torch.manual_seed(3)
        a = _Block()
        apply_lora_to(a, "q", r=2)
        torch.manual_seed(3)
        b = _Block()
        apply_lora_to(b, "q", r=2, use_rslora=False, init="default", freeze_others=False)
        assert all(torch.equal(v, b.state_dict()[k]) for k, v in a.state_dict().items())
    ```

    And add to `tests/test_model_recipes.py`, right after `test_a_shape_only_change_outside_the_recipe_is_refused` (it ends at L417):

    ```python
    def test_an_rslora_layer_is_not_the_recipes_lora_wrapper():
        """The recipe's lora op records no rsLoRA (FEAT-184), so a layer switched to it is unrecorded surgery."""
        lora_model = TransformRecipe([lora("layers.0", r=4, alpha=8.0)]).materialize(_model())
        layer = lora_model.net.layers[0]
        layer.use_rslora, layer.scaling = True, layer.alpha / 2.0  # alpha / sqrt(r) for r=4
        with pytest.raises(ValueError, match="is not the LoRA wrapper its recipe records"):
            lora_model._assert_reconstructible_topology()
    ```

    No existing test changes.

**Run id.** LoRA options are applied to a live net and are not part of a run's identity (train params, model params, net params, salt, transforms). The `nnx.transforms.lora` recipe op, which is part of the identity through the transforms, keeps its `{"r", "alpha", "dropout"}` config. No `state()` change, and no run id changes.

**Torch floor (2.4).** `torch.linalg.svd(..., full_matrices=False)` (since 1.8), `Tensor.is_meta`, `torch.isfinite` and `Tensor.requires_grad_` all exist at torch 2.4.

**Worker setup.** Branch from `develop` after FEAT-183 and FEAT-125 (#974) have merged. `uv sync --frozen --all-extras` installs torch and every extra the tests need.

## Acceptance criteria

- [ ] `tests/test_peft_lora_init.py` and the new recipe test are written first and fail on `develop` (`use_rslora` is an unexpected keyword; the recipe check ignores `use_rslora`). Check: `uv run pytest tests/test_peft_lora_init.py tests/test_model_recipes.py::test_an_rslora_layer_is_not_the_recipes_lora_wrapper`
- [ ] rsLoRA sets `scaling = alpha / sqrt(r)` (4.0 for r=4, alpha=8), shows in `repr`, and its adapter is refused by a plain-LoRA target. Check: `uv run pytest tests/test_peft_lora_init.py -k rslora`
- [ ] PiSSA keeps the output within 1e-5, puts the top-2 SVD part into the adapter and the rest into the base, merges back to the original weight within 1e-5, and refuses `r=5` on a 4-row weight and a tied weight before changing anything. Check: `uv run pytest tests/test_peft_lora_init.py -k pissa`
- [ ] `save_lora_weights` refuses a PiSSA layer and writes no file. Check: `uv run pytest tests/test_peft_lora_init.py::test_pissa_layers_refuse_an_adapter_only_save`
- [ ] `freeze_others=True` leaves exactly the LoRA factors and DoRA magnitude trainable, and refuses a module without LoRA. Check: `uv run pytest tests/test_peft_lora_init.py -k freeze_others`
- [ ] Bad options are refused before matching, and the defaults initialise exactly as before. Check: `uv run pytest tests/test_peft_lora_init.py -k "refused_before_matching or seeded_init"`
- [ ] An rsLoRA layer is reported against a plain recipe op. Check: `uv run pytest tests/test_model_recipes.py::test_an_rslora_layer_is_not_the_recipes_lora_wrapper`
- [ ] Every existing LoRA, DoRA, merge and recipe test passes. Check: `uv run pytest tests/test_peft_lora.py tests/test_peft_dora.py tests/test_peft_lora_merge.py tests/test_model_recipes.py`
- [ ] `docs/concepts.md` §11.1 has the new paragraph. Check: `grep -c "Scaling, initialisation and what trains." docs/concepts.md` prints `1`
- [ ] The CHANGELOG entry exists under `### Added`. Check: `grep -c "rsLoRA, PiSSA and" CHANGELOG.md` prints `1`
- [ ] `uv run ruff check src/ tests/ examples/ scripts/` and `uv run ruff format --check src/ tests/ examples/ scripts/` pass. Check: `uv run ruff check src/ tests/ examples/ scripts/ && uv run ruff format --check src/ tests/ examples/ scripts/`
- [ ] `uv run pyright --warnings` passes. Check: `uv run pyright --warnings`
- [ ] `docs/api.md` is regenerated and the docs build is clean. Check: `uv run python -m scripts.docs.build_docs --check`

## Evidence

| Location | What it shows |
|---|---|
| [lora.py L125-L129](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/peft/lora.py#L125-L129) | `LoRALinear.__init__`: `scaling = alpha / r`, the only rule. |
| [lora.py L143-L146](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/peft/lora.py#L143-L146) | The fixed Kaiming / zero initialisation. |
| [lora.py L177-L262](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/peft/lora.py#L177-L262) | `apply_lora_to`: options, docstring and the wrap-only body. |
| [lora.py L280-L319](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/peft/lora.py#L280-L319) | `save_lora_weights`, which gains the PiSSA refusal. |
| [_targets.py L79](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/peft/_targets.py#L79) | `select_linear_slots`, used to check PiSSA targets before wrapping. |
| [transforms.py L208-L212](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/transforms.py#L208-L212) | The `lora` recipe op records only `r`, `alpha`, `dropout`. |
| [transforms.py L764-L771](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/transforms.py#L764-L771) | `_topology_problems`' LoRA configuration comparison. |
| [test_model_recipes.py L407-L417](https://github.com/thekaveh/NNx/blob/747ac31/tests/test_model_recipes.py#L407-L417) | The existing recipe-mismatch test the new one follows. |
| [concepts.md L1727](https://github.com/thekaveh/NNx/blob/747ac31/docs/concepts.md#L1727) | The `apply_lora_to` signature line in §11.1. |
| [07_lora_upgrades.out L6-L10](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/post_a/07_lora_upgrades.out#L6-L10) | 672 non-adapter params trainable; rsLoRA scaling 4.00 and p_correct 0.606; PiSSA drift 4.3e-06 and 0.642. |
| [07_lora_upgrades.out L15-L16](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/post_a/07_lora_upgrades.out#L15-L16) | PiSSA adapter-only round trip gap 4.86; rsLoRA exact only when `alpha*sqrt(r)` is re-passed. |
| [nnx_mapping_posttraining_a.md L436-L449](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_posttraining_a.md#L436-L449) | Q7: the trainable-norms default "needs a `freeze_others` switch", and the proposed calls. |
| [nnx_mapping_posttraining_a.md L768-L790](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_posttraining_a.md#L768-L790) | P-LORA-OPS L1-L3. |
| [07_lora_upgrades.py](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/post_a/07_lora_upgrades.py) | The study's rsLoRA, PiSSA and freeze helpers on top of NNx. |
| #996, #974 | See History. |

## Scope

**In:** `use_rslora` on `LoRALinear` and `apply_lora_to`; `init="pissa"`; `freeze_others`; the PiSSA refusal in `save_lora_weights`; the rsLoRA term in `_topology_problems`; docstrings, concepts §11.1, CHANGELOG and tests.

**Out:**
- `init="gaussian"` and `init="zeros"` (in the study's L1 list): no ticket.
- LoRA+ (a larger learning rate for `B`, measured at 0.703 in the study): no ticket; it needs parameter-group names (FEAT-155 adds names, not LoRA+).
- `use_rslora` / `init` on `apply_dora_to` and `freeze_others` on `apply_dora_to`: no ticket. Calling `apply_lora_to(net, <pattern>, freeze_others=True)` after `apply_dora_to` freezes around DoRA layers too.
- An `include_base_residual=True` option that saves PiSSA's changed base with the adapter: no ticket (save the full `state_dict()`).
- Replayable `lora(..., use_rslora, init)` recipe ops (study L4) and NF4 bases (L5): no ticket.
- DoRA persistence helpers: #996 (DEC-020).

## Dependencies

**Blocked by:** FEAT-183 (it provides `_weight_rewrite_problem`, `_lora_layers`, `_lora_delta`, `merge_lora` and the inline owner loop step 5 replaces), FEAT-125 (#974) (it moves the end of `save_lora_weights` into a shared `_save_owned`; step 6's PiSSA refusal still goes first in `save_lora_weights`, before anything it calls).

**Blocks:** none.

**Related:** #996 (DEC-020), #974 (FEAT-125).
