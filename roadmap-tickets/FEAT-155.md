---
id: FEAT-155
title: "[FEAT-155] Pass parameter names to optimizer factories"
labels: ["enhancement", "area: training", "priority: P2", "roadmap: 2026-12-03"]
sources: ["AB §14 P-NAMED-PARAMS", "AB §7 (Muon)", "code/arch_b/14_muon.py"]
depends_on: ["FIX-162", "FEAT-146"]
related_issues: [235, 502, 1136]
status: READY
---

**Category:** Training · **Priority:** P2 · **Size:** M · **Evidence:** read at `747ac31` (develop); re-checked at `a237f15`; measured in the roadmap study at `5235014`

## Summary

FEAT-155: A registered optimizer factory receives parameter groups that hold only tensors, `lr` and `weight_decay`, so it cannot tell an embedding matrix from a hidden weight matrix. Every resolved group now also carries `param_names` (the dotted parameter names, aligned with `params`), `nnx_spec` (the `name_pattern` of the `NNParamGroupSpec` that produced the group) and the entries of a new `NNParamGroupSpec.options` mapping, so a factory can route parameters by name (for example Muon for hidden matrices, AdamW for the rest).

## Context

**What happens today.** `_resolved_groups` (`src/nnx/optimizers.py` L316–L335) builds the dicts a factory receives. Each dict has the tensors, `lr` and `weight_decay`, and nothing that names the tensors:

```python
    groups = resolve_param_groups(
        net,
        None if params.param_groups is None else list(params.param_groups),
        lr_start=params.max_lr,
        weight_decay=params.weight_decay,
        strict_param_groups=strict,
    )
    return [
        {
            **group,
            "params": list(group["params"]),
            "lr": group.get("lr", params.max_lr),
            "weight_decay": group.get("weight_decay", params.weight_decay),
        }
        for group in groups
    ]
```

`build_optimizer` then calls the factory with those groups (`src/nnx/optimizers.py` L414–L418):

```python
    # Snapshot the ownership before the call: the factory gets fresh lists
    # it may consume or mutate freely.
    expected = {id(param) for group in groups for param in group["params"]}
    result = factory(groups, params.factory.config)
    return _with_base_lr(_check_factory_result(result, expected, net, params.factory), params.max_lr)
```

`NNParamGroupSpec` has four fields and no way to pass per-group optimizer settings (`src/nnx/finetune/param_groups.py` L67–L70):

```python
    name_pattern: str
    lr: Optional[float] = None
    lr_multiplier: Optional[float] = None
    weight_decay: Optional[float] = None
```

**Why it matters.** Muon and similar hybrid optimizers update 2-D hidden weight matrices with an orthogonalised step and every other parameter (embeddings, output head, norms, biases) with AdamW. The routing is by role, and the role is in the parameter's name. The roadmap study (reports/NNx research and ecosystem roadmap.md, [report](https://github.com/thekaveh/NNx/blob/173f95b/reports/NNx%20research%20and%20ecosystem%20roadmap.md)) tried two workarounds on top of NNx in `code/arch_b/14_muon.py`. Routing by `p.ndim == 2` sends the 2-D token embedding to Muon, which the reference recipe forbids. Routing by the position of the spec buckets works only while every spec matches something, and the script's own factory had to refuse when that convention broke (`14_muon.out`: "routing convention broken: a spec matched nothing or a non-2-D param reached Muon"). Both are fragile; names are not.

**History.**
- #235 (FEAT-013) added registered optimizer factories and fixed their contract: the factory "is called exactly once per optimizer with the *resolved* parameter groups". This ticket keeps that contract and adds keys to the same groups.
- #502 (FIX-035) made a stateful resume refuse changed optimizer hyperparameters, comparing the configured `param_groups` spec states. Because `options` is part of `NNParamGroupSpec.state()`, a changed option is refused by that same check with no new code.
- #1136 (FIX-151, open) is unrelated to the files here; it is listed because this ticket's plan group shares its optional-dependency rule. Nothing in this ticket imports an optional package.

**Background for the worker.**
- *Registered optimizer factory*: a callable `factory(param_groups, config) -> torch.optim.Optimizer` registered with `nnx.register_optimizer_factory(id, version, factory)` and referenced from a run by `NNOptimFactoryParams(factory=OptimizerFactorySpec(id=..., version=..., config=...), max_lr=..., weight_decay=..., param_groups=...)`. `nnx.build_optimizer` (`src/nnx/optimizers.py` L372–L418) calls it once and checks that the returned optimizer holds exactly the resolved parameters.
- *Resolved groups*: the list of dicts `_resolved_groups` builds: the same buckets a built-in optimizer would get (`resolve_param_groups` in `src/nnx/nn/enum/optims.py` L9–L44, which calls `build_param_groups` in `src/nnx/finetune/param_groups.py` L151–L250).
- *`NNParamGroupSpec`*: one row of `param_groups`. `name_pattern` is an `fnmatch` glob over `net.named_parameters()` names; the **first** spec whose glob matches a parameter owns it; unmatched trainable parameters form a default group last (non-strict), or are dropped (strict, the Trainer). Frozen parameters are dropped.
- *Run-id invariant*: a run's id is a hash of its configuration's `state()`. A new field must be left out of `state()` when it has its default value, so existing configurations keep their ids (the "broken-three-times" rule in the module docstring of `src/nnx/nn/params/nn_transformer_params.py`).
- *`_freeze_config` / `_thaw_config`* (`src/nnx/_config.py` L49–L64, L101–L107): turn JSON-like data into an immutable copy (mappings become a read-only `_FrozenConfig`, lists become tuples) and back into plain dicts and lists. `OptimizerFactorySpec.config` already uses them.
- *torch's `param_names`*: since torch 2.6, `torch.optim.Optimizer` recognises a `"param_names"` list in a param group, keeps it in `param_groups` and `state_dict()`, and refuses one optimizer mixing groups with and without it (`ValueError: all optimizer param groups should be with/without names. cannot add param group ... to the optimizer`). Verified in the torch sources: `torch/optim/optimizer.py` at v2.4.0 and v2.5.0 has no `param_names`; v2.6.0 adds it in `add_param_group` and `load_state_dict`. On torch 2.4 and 2.5 (NNx's floor is 2.4, `pyproject.toml`) `"param_names"` is an ordinary extra key: torch keeps any extra group key in `param_groups` and in `state_dict()`, so the same dicts work on every supported version.
- *Muon* (Jordan et al., 2024, "Muon: An optimizer for hidden layers in neural networks", repository KellerJordan/Muon): momentum SGD whose update for a 2-D weight is orthogonalised by five quintic Newton–Schulz iterations (coefficients 3.4445, −4.7750, 2.0315). It is meant for hidden weight matrices only; embeddings, the output head, norms and biases use AdamW.

**Proposal.**

1. `src/nnx/finetune/param_groups.py`:
   - Replace the imports `from dataclasses import dataclass` and `from typing import Optional` with:
     ```python
     from collections.abc import Mapping
     from dataclasses import dataclass, field
     from typing import Any, Optional
     ```
     and add `from .._config import _freeze_config, _thaw_config` above the existing `from .._validation import ...` line.
   - Above `class NNParamGroupSpec`, add:
     ```python
     # Keys NNx itself sets on a factory's param group (FEAT-155), plus the
     # ``initial_lr`` an LR scheduler adds: an option may not shadow them.
     _RESERVED_OPTION_KEYS = frozenset({"params", "param_names", "nnx_spec", "lr", "weight_decay", "initial_lr"})
     ```
   - Add the field after `weight_decay`:
     ```python
         options: Optional[Mapping[str, Any]] = field(default=None, hash=False)
     ```
   - At the end of `__post_init__` (after the loop that applies `plain_real`), add:
     ```python
             if self.options is not None:
                 if not isinstance(self.options, Mapping):
                     raise TypeError(f"{owner}: options must be a mapping, got {type(self.options).__name__}")
                 reserved = sorted(_RESERVED_OPTION_KEYS.intersection(map(str, self.options)))
                 if reserved:
                     raise ValueError(
                         f"{owner}: options may not set {reserved}; NNx sets these keys on every group "
                         "(set lr / weight_decay through the spec's own fields)"
                     )
                 frozen = _freeze_config(self.options, "", owner=f"{owner} options")
                 object.__setattr__(self, "options", frozen if len(frozen) else None)
     ```
     `owner` is the local already defined in `__post_init__` (`f"NNParamGroupSpec(name_pattern={self.name_pattern!r})"`). An empty mapping becomes `None`, so it hashes like no options. A non-JSON-like value is refused by `_freeze_config` with its existing message, e.g. `TypeError: NNParamGroupSpec(name_pattern='*') options config['fn'] must be JSON-like (None, bool, int, finite float, str, list, or a str-keyed mapping); got a callable: ...`.
   - In `state()`, before `return d`, add:
     ```python
             if self.options is not None:
                 d["options"] = _thaw_config(self.options)
     ```
   - In `from_state()`, pass `options=state.get("options"),` after `weight_decay=...`.
   - Add to the class docstring, after the paragraph on `lr` / `lr_multiplier`: "``options`` (registered optimizer factories only): a JSON-like mapping whose entries are copied into each param group this spec produces, for the factory to read (for example ``{"use_muon": True}``). Its keys may not be ``params``, ``param_names``, ``nnx_spec``, ``lr``, ``weight_decay`` or ``initial_lr``."
   - `build_param_groups` is not changed: built-in optimizers never see `options` or names.

2. `src/nnx/nn/params/nn_optim_params.py`, `NNOptimParams.__post_init__`: right after the call `_validate_optim_param_groups(self)` (L222), add:
   ```python
           for i, group in enumerate(self.param_groups or ()):
               if group.options is not None:
                   raise ValueError(
                       f"NNOptimParams param_groups[{i}] (name_pattern={group.name_pattern!r}) sets options, which only "
                       "a registered optimizer factory reads (NNOptimFactoryParams); a built-in optimizer takes lr, "
                       "lr_multiplier and weight_decay"
                   )
   ```
   `NNOptimFactoryParams` (`src/nnx/optimizers.py` L261) also calls `_validate_optim_param_groups` and is not changed: it accepts options.

3. `src/nnx/optimizers.py`:
   - Add `import fnmatch` above `import json`.
   - Above `_resolved_groups`, add:
     ```python
     def _owning_spec(specs: Optional[list[NNParamGroupSpec]], param_names: list[str]) -> Optional[NNParamGroupSpec]:
         """The spec whose bucket a resolved group is: the first spec matching
         the group's first parameter name (first match wins, as in
         ``build_param_groups``); ``None`` for the default group, an empty
         group, or ``param_groups=None``."""
         if specs is None or not param_names:
             return None
         return next((spec for spec in specs if fnmatch.fnmatchcase(param_names[0], spec.name_pattern)), None)
     ```
     (`NNParamGroupSpec` is already imported under `if TYPE_CHECKING:` in this module.)
   - Replace the body and docstring of `_resolved_groups` with:
     ```python
         """The groups a built-in optimizer would receive (the shared
         :func:`~nnx.nn.enum.optims.resolve_param_groups` rule), each with an
         explicit ``lr`` / ``weight_decay``, its own ``params`` list, the
         matching ``param_names`` (dotted ``named_parameters()`` names, in
         ``params`` order), the owning spec's ``name_pattern`` under ``nnx_spec``
         (``None`` for the default group) and the owning spec's ``options`` entries."""
         specs = None if params.param_groups is None else list(params.param_groups)
         groups = resolve_param_groups(
             net,
             specs,
             lr_start=params.max_lr,
             weight_decay=params.weight_decay,
             strict_param_groups=strict,
         )
         names = {id(param): name for name, param in net.named_parameters()}
         resolved: list[dict[str, Any]] = []
         for group in groups:
             param_names = [names[id(param)] for param in group["params"]]
             spec = _owning_spec(specs, param_names)
             options = _thaw_config(spec.options) if spec is not None and spec.options is not None else {}
             resolved.append(
                 {
                     **options,
                     **group,
                     "params": list(group["params"]),
                     "param_names": param_names,
                     "nnx_spec": None if spec is None else spec.name_pattern,
                     "lr": group.get("lr", params.max_lr),
                     "weight_decay": group.get("weight_decay", params.weight_decay),
                 }
             )
         return resolved
     ```
     `net.parameters()` and `net.named_parameters()` both skip shared duplicates in the same order, so every tensor in a group has a name (also for `param_groups=None`, where the one group holds `list(net.parameters())`).
   - In `build_optimizer`, replace the line `result = factory(groups, params.factory.config)` with:
     ```python
         try:
             result = factory(groups, params.factory.config)
         except ValueError as error:
             # torch >= 2.6 keeps a group's "param_names" and refuses groups with and
             # without it in one optimizer; every resolved group carries the key.
             if "param groups should be with/without names" not in str(error):
                 raise
             raise ValueError(
                 f"optimizer factory {params.factory}: {error}. NNx passes 'param_names' on every group; keep the key "
                 "on every group you build (dict(g, ...)) or drop it from all of them"
             ) from error
     ```
   - In the module docstring's **Construction** bullet (L33–L45), replace "with the *resolved* parameter groups — each a dict with ``"params"``, ``"lr"`` and ``"weight_decay"``, holding" with "with the *resolved* parameter groups — each a dict with ``"params"``, ``"lr"``, ``"weight_decay"``, ``"param_names"`` (the dotted parameter names, aligned with ``"params"``), ``"nnx_spec"`` (the owning ``NNParamGroupSpec.name_pattern``, ``None`` for the default group) and the owning spec's ``options`` entries, holding".

4. `docs/concepts.md` §3.1, step 2 **Construct** (L248): replace "The first is the *resolved* parameter groups, each carrying explicit `params`, `lr` and `weight_decay`." with "The first is the *resolved* parameter groups, each carrying explicit `params`, `lr` and `weight_decay`, plus `param_names` (the dotted names of `params`, in order), `nnx_spec` (the `name_pattern` of the `NNParamGroupSpec` that produced the group, `None` for the default group) and the entries of that spec's `options` mapping. On torch 2.6 and later `param_names` is torch's own key: an optimizer built from these groups keeps it, and refuses a mix of groups with and without it. Keep the key on every group you build, or drop it from all of them."

   Add after the paragraph that ends "with the Trainer's strict ownership applied." (L250):

   ```markdown
   `NNParamGroupSpec(options={...})` passes per-group settings to a factory: a JSON-like mapping copied into each group the spec produces. It is part of the run id and of the resume check, and a built-in `NNOptimParams` refuses it. For example, a factory that sends hidden weight matrices to Muon and everything else to AdamW reads `group["param_names"]`; one that routes by spec reads `group.get("use_muon")` from `NNParamGroupSpec(name_pattern="blocks.*.weight", options={"use_muon": True})`.
   ```

5. Regenerate `docs/api.md` (docstrings of `NNParamGroupSpec` and the module change): `uv run python -m scripts.docs.build_api_reference`.

6. `CHANGELOG.md`, `## [Unreleased]`, `### Added` (L65), as the last bullet of that list:
   ``- **Optimizer factories receive parameter names.** Every param group a registered factory gets carries `param_names` and `nnx_spec` (the owning spec's pattern), and `NNParamGroupSpec(options={...})` adds per-group settings for the factory, so a factory can route parameters by name (Muon for hidden matrices, AdamW for the rest). Built-in optimizers refuse `options`; configurations without options keep their run ids.``

7. Tests, in `tests/test_optimizer_factories.py` (add `import inspect` and `import math` to its imports):
   - `test_factory_groups_carry_param_names_and_name_pattern`: `net = nn.Sequential(nn.Linear(3, 4), nn.Linear(4, 2))`, `net[0].bias.requires_grad_(False)`; build with `_factory_params(param_groups=[NNParamGroupSpec(name_pattern="1.*", lr=0.2)])` and with `_factory_params()`; with the `counting_sgd` fixture, assert the recorded groups give `[(["1.weight", "1.bias"], "1.*"), (["0.weight"], None)]` and `[(["0.weight", "0.bias", "1.weight", "1.bias"], None)]` for `(g["param_names"], g["nnx_spec"])`, and `len(g["param_names"]) == len(g["params"])` for every group.
   - `test_factory_groups_carry_the_owning_specs_options`: specs `[NNParamGroupSpec(name_pattern="*.bias", weight_decay=0.0, options={"kind": "adamw", "betas": [0.9, 0.95]}), NNParamGroupSpec(name_pattern="0.*", options={"kind": "muon"})]`; assert `[(g["nnx_spec"], g.get("kind"), g.get("betas")) ...] == [("*.bias", "adamw", [0.9, 0.95]), ("0.*", "muon", None), (None, None, None)]`, and that the returned SGD keeps `kind` on its `param_groups` (`["adamw", "muon", None]`).
   - `test_param_group_spec_options_are_validated_and_omitted_when_unset`: `state()` of a spec with `options={"b": 1, "a": [1, 2]}` equals `{"name_pattern": "*.weight", "options": {"a": [1, 2], "b": 1}}` and round-trips through `from_state`; `NNParamGroupSpec(name_pattern="*").state() == {"name_pattern": "*"}`; `options={}` becomes `None`; `options=[("a", 1)]` raises `TypeError` matching `options must be a mapping, got list`; `options={"lr": 0.1, "params": [], "ok": 1}` raises `ValueError` matching `options may not set \['lr', 'params'\]`; `options={"fn": print}` raises `TypeError` matching `options config\['fn'\] must be JSON-like`; `NNOptimParams(name=Optims.SGD, ..., param_groups=[NNParamGroupSpec(name_pattern="*", options={"kind": "muon"})])` raises `ValueError` matching `NNOptimParams param_groups\[0\] \(name_pattern='\*'\) sets options`.
   - `test_a_factory_routes_hidden_matrices_to_muon_by_name`: lift `newton_schulz5` and `MuonWithAuxAdamW` from the study script `code/arch_b/14_muon.py` as test helpers `_newton_schulz5` and `_MuonWithAuxAdamW` (drop its `rms_match` option; give `step` a `closure=None` parameter). Register this factory as `"tests.muon_by_name"` v1:
     ```python
     def _muon_by_name(param_groups, config):
         """Muon for 2-D weights outside the first and last layer; AdamW (no weight decay) for the rest."""
         edge = tuple(config["adamw_prefixes"])
         out = []
         for group in param_groups:
             for muon in (True, False):
                 pairs = [
                     (name, p)
                     for name, p in zip(group["param_names"], group["params"], strict=True)
                     if (p.ndim == 2 and not name.startswith(edge)) == muon
                 ]
                 if pairs:
                     out.append(
                         {
                             "params": [p for _, p in pairs],
                             "param_names": [name for name, _ in pairs],
                             "lr": group["lr"] if muon else config["adamw_lr"],
                             "weight_decay": group["weight_decay"] if muon else 0.0,
                             "use_muon": muon,
                         }
                     )
         return _MuonWithAuxAdamW(out)
     ```
     With `config={"adamw_prefixes": ["layers.0.", "layers.2."], "adamw_lr": 1e-3}` on a feed-forward net `NNParams(input_dim=4, output_dim=2, hidden_dims=[8, 8], ...)`, assert the routing `{name: g["use_muon"] for g in optimizer.param_groups for name in g["param_names"]}` is `True` only for `"layers.1.weight"`; then train 2 epochs with `NNModel.train`, assert every recorded train loss is finite, and resume 1 epoch with `resume_from_run_id` and assert `resume_status.mode == "stateful"` (the optimizer state with `param_names` and `use_muon` keys reloads under `weights_only`). Unregister the factory in a `finally`.
   - `test_resume_keeps_spec_options_and_refuses_a_changed_option`: train with `param_groups=[NNParamGroupSpec(name_pattern="*.bias", weight_decay=0.0, options={"kind": "adamw"})]`; `NNRun.load(run.id)` gives back the same options and id; resuming with `options={"kind": "lion"}` raises `ValueError` matching `resume hyperparameter mismatch`; resuming with the same options gives `resume_status.mode == "stateful"`.
   - `test_a_factory_mixing_named_and_unnamed_groups_gets_the_nnx_hint`, skipped when `"param_names" not in inspect.getsource(torch.optim.Optimizer.add_param_group)` (torch < 2.6): a factory returning `torch.optim.SGD([first] + [{"params": g["params"], "lr": g["lr"]} for g in rest])` raises `ValueError` matching `NNx passes 'param_names' on every group; keep the key`.

**Worker setup.** Branch from `develop`. `uv sync --frozen --all-extras` installs torch and every extra the tests need.

## Acceptance criteria

- [ ] Written first: the new tests fail on `develop` before the change. Check: `uv run pytest tests/test_optimizer_factories.py -k "param_names or options or muon_by_name or mixing_named"` on `develop` with only the tests added
- [ ] Every resolved group carries `param_names` aligned with `params` and `nnx_spec`. Check: `uv run pytest tests/test_optimizer_factories.py::test_factory_groups_carry_param_names_and_name_pattern`
- [ ] Spec options reach the factory's groups and are validated; built-in `NNOptimParams` refuses them. Check: `uv run pytest tests/test_optimizer_factories.py::test_factory_groups_carry_the_owning_specs_options tests/test_optimizer_factories.py::test_param_group_spec_options_are_validated_and_omitted_when_unset`
- [ ] A factory routes hidden matrices to Muon by name, trains and resumes statefully. Check: `uv run pytest tests/test_optimizer_factories.py::test_a_factory_routes_hidden_matrices_to_muon_by_name`
- [ ] A changed option is refused on resume; the same option resumes. Check: `uv run pytest tests/test_optimizer_factories.py::test_resume_keeps_spec_options_and_refuses_a_changed_option`
- [ ] Mixing named and unnamed groups on torch ≥ 2.6 names the NNx remedy. Check: `uv run pytest tests/test_optimizer_factories.py::test_a_factory_mixing_named_and_unnamed_groups_gets_the_nnx_hint`
- [ ] Existing run ids are unchanged (specs without options, built-ins and factories). Check: `uv run pytest tests/test_optimizer_factories.py::test_builtin_run_ids_are_unchanged tests/test_params_round_trip.py`
- [ ] Every existing optimizer and param-group test still passes. Check: `uv run pytest tests/test_optimizer_factories.py tests/test_finetune_param_groups.py tests/test_nn_optim_params_builder.py tests/test_optims_adamw.py`
- [ ] The floor-torch lane still passes (`param_names` is a plain group key on torch 2.4). Check: the `floor-deps (torch 2.4.1, Python 3.11)` job in `.github/workflows/ci.yml` is green on the PR.
- [ ] `docs/concepts.md` §3.1 and the `nnx.optimizers` docstring describe the new keys; `docs/api.md` is regenerated. Check: `uv run python -m scripts.docs.build_api_reference && git diff --exit-code docs/api.md && uv run python -m scripts.docs.build_docs --check`
- [ ] `uv run ruff check src/ tests/ examples/ scripts/` and `uv run ruff format --check src/ tests/ examples/ scripts/` pass. Check: `uv run ruff check src/ tests/ examples/ scripts/ && uv run ruff format --check src/ tests/ examples/ scripts/`
- [ ] `uv run pyright --warnings` passes. Check: `uv run pyright --warnings`
- [ ] The CHANGELOG `[Unreleased]` `### Added` bullet from step 6 is present. Check: `grep -c "Optimizer factories receive parameter names" CHANGELOG.md` prints `1`.

## Evidence

| Location | What it shows |
|---|---|
| [optimizers.py L28-L45](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/optimizers.py#L28-L45) | The factory contract: groups carry `params`, `lr`, `weight_decay` only |
| [optimizers.py L316-L335](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/optimizers.py#L316-L335) | `_resolved_groups`: no names, no spec |
| [optimizers.py L372-L418](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/optimizers.py#L372-L418) | `build_optimizer`: the single factory call at L417 |
| [param_groups.py L28-L148](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/finetune/param_groups.py#L28-L148) | `NNParamGroupSpec`: fields, validation, `state()` / `from_state()` |
| [param_groups.py L151-L250](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/finetune/param_groups.py#L151-L250) | `build_param_groups`: first match wins, default bucket last |
| [optims.py L9-L44](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/enum/optims.py#L9-L44) | `resolve_param_groups`: one group of `net.parameters()` when `param_groups` is None |
| [nn_optim_params.py L113-L135](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/params/nn_optim_params.py#L113-L135) | `_validate_optim_param_groups`, shared by built-in and factory params |
| [nn_optim_params.py L215-L222](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/params/nn_optim_params.py#L215-L222) | `NNOptimParams.__post_init__` end, where the options refusal goes |
| [_config.py L49-L107](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/_config.py#L49-L107) | `_freeze_config` / `_thaw_config` and their messages |
| [test_optimizer_factories.py L508-L540](https://github.com/thekaveh/NNx/blob/747ac31/tests/test_optimizer_factories.py#L508-L540) | The pinned run ids this ticket must keep |
| [concepts.md L244-L258](https://github.com/thekaveh/NNx/blob/747ac31/docs/concepts.md#L244-L258) | The documented factory lifecycle |
| [AB §14](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_architecture_b.md) | P-NAMED-PARAMS change list (names, `nnx_spec`, `options`, the mixed-names hint) |
| [14_muon.py](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/arch_b/14_muon.py) / [14_muon.out](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/arch_b/14_muon.out) | `MuonWithAuxAdamW`; routing by rank sends `tok_embed` to Muon; routing by spec order breaks when a spec matches nothing |
| torch `torch/optim/optimizer.py` at v2.4.0, v2.5.0, v2.6.0 | `param_names` first appears in v2.6.0 (`add_param_group`, `load_state_dict`) |
| #235, #502 | Factory contract; resume refuses changed `param_groups` |

## Scope

**In:** `param_names` and `nnx_spec` on every resolved factory group; `NNParamGroupSpec.options` (validated, frozen, in `state()` only when set, refused by built-ins); the torch ≥ 2.6 mixed-names hint; docs; tests.

**Out:** a Muon optimizer shipped by NNx (`torch.optim.Muon` or a lifted one) and QK-clip (the study's P-MUON); a read-only run view for factories (planned update count); passing names to built-in optimizers; refusing a glob that matches nothing (FIX-162); fused Adam/AdamW (FEAT-146).

## Dependencies

**Blocked by:** FIX-162 (refuse a glob that matches nothing; `_owning_spec` relies on the first-match rule it keeps), FEAT-146 (lands first by the plan's optimizer-factory order; this ticket does not edit `nn/enum/optims.py`).
**Blocks:** —
**Related:** #235, #502, #1136
