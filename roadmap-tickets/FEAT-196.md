---
id: FEAT-196
title: "[FEAT-196] Open the transform recipe to registered op types"
labels: ["enhancement", "area: model-transforms", "area: persistence", "priority: P3", "roadmap: 2026-12-03"]
sources: ["PB Q14 QR-2", "PB Q6", "R: Model-efficiency methods", "code/post_b/11_rotation.py"]
depends_on: ["FIX-159", "FEAT-195"]
related_issues: [238, 509, 767, 924, 940, 957]
status: READY
---

**Category:** Model transforms · **Priority:** P3 · **Size:** L · **Evidence:** read at `747ac31` (develop); re-checked at `a237f15`; measured in the roadmap study at `5235014`

## Summary

FEAT-196: add `nnx.transforms.register_transform_op(id, version, apply_fn, *, check_config=None, replace=False)`, with `unregister_transform_op(id, version)` and `registered_transform_ops()`. A registered operation is a function that replaces one `nn.Linear` target with a module of its own. Once registered, `TransformOp(id=..., targets=..., config=..., version=...)` with that id validates, materializes, records, trains, and is replayed by `NNModel.from_checkpoint`, `from_pretrained` and run bundles, exactly like the built-in `lora`, `low_rank` and `quant_linear`. A process that has not registered the operation refuses its checkpoints before loading any tensor, and the message says to call `register_transform_op`. The built-in operations keep their code and their run ids.

## Context

**What happens today.** The recipe knows a closed set of operations ([`src/nnx/transforms.py` L73-L75](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/transforms.py#L73-L75)):

```python
LORA = "lora"
LOW_RANK = "low_rank"
_VERSIONS = {LORA: (1,), LOW_RANK: (1,)}
```

Every other id is refused three times:

- building a recipe ([L237-L239](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/transforms.py#L230-L242)): `problem(f"unknown operation; this NNx replays {sorted(_VERSIONS)}")`;
- saving it to the Hub or a bundle ([L624-L641](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/transforms.py#L624-L641)): `"... is not an operation NNx can replay; only its producer can rebuild it"`;
- loading it ([`src/nnx/nn/nn_model.py` L1120-L1124](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L1098-L1124)): `"unsupported checkpoint transform ... either an operation of a newer NNx ... or a callback's own transform, which only its producer can rebuild"`.

So a module-swapping method that NNx does not ship cannot be saved and reloaded. Its only routes are a forward hook, which `save_pretrained` drops silently (FIX-160 makes that a refusal), or a module swap, which a reload rebuilds as the plain base.

**Why it matters.** The roadmap study ([report, "Model-efficiency methods"](https://github.com/thekaveh/NNx/blob/173f95b/reports/NNx%20research%20and%20ecosystem%20roadmap.md#L340-L349)) lists "Transforms that change module types or add hooks do not survive". One row reads "QuaRot online-Hadamard pre-hook | **Silently dropped; perplexity goes from 2.395 to 7.02**". The study's run ([`code/post_b/11_rotation.out` L5, L13](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/post_b/11_rotation.out#L5-L13)) shows why that method is worth keeping: the online Hadamard before `w2` cuts the input kurtosis from 45.5 to 3.8 and the per-token int4 error from 0.194 to 0.099. After saving, "live ppl 2.3953 -> reloaded ppl 7.02 (pre-hook silently dropped)". [PB Q6](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_posttraining_b.md#L348-L360) grades the method C+ today and B+ "with QR-2 `online_hadamard` op". [QR-2](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_posttraining_b.md#L886-L904) asks for an open operation registry, so methods such as the online Hadamard, BitLinear and masks can be recorded and replayed. This ticket's test registers exactly that online Hadamard and reloads it bit-exactly.

**History.**
- #238 (FEAT-016) added recipes with `lora` and `low_rank`, and kept "arbitrary callables non-portable": a bundle export names and refuses them. A registered operation is not stored as code. The artifact records only its id, version, targets and config, as for the built-ins, and a process without the registration refuses it before loading anything. So this ticket keeps #238's rule: nothing in an artifact runs code it does not name.
- #509 (FIX-042) refuses an unreplayable transform at `save_pretrained`; #767 (DEC-013) refuses it before anything is written. Both keep working through `_unportable_transform`, which now counts a registered operation as replayable.
- #940 (FEAT-091, closed) moved `_unportable_transform` into `nnx.transforms` and named the QAT transform once (`QAT_TRANSFORM`).
- #957 (FEAT-108, open) splits `_recorded_operations` into `_recorded_operations_in(transforms)`, replaces `_replay` by `_replay_on(net, transform, recorded)`, and turns `_apply_checkpoint_transform` into `_replay_checkpoint_transform(net, transform, recorded)`. #924 (FEAT-075, open) then moves that replay code, "unchanged", from `nn_model.py` into `src/nnx/transforms.py`. This ticket is written against that layout (see **Proposal**, step 1.21).
- FIX-159 (lands first) checks every module class against a fresh build plus the recipe (`_replacement_types`, `_expected_types`, `NNModel._module_type_drift`). FEAT-195 (lands first) adds the third built-in operation, `quant_linear`, and `_CONFIG_KEYS`. This ticket adds a registered-operation branch to each of those functions.
- The registration API follows `nnx.models.register_model_factory(id, version, factory, *, replace=False)` ([`src/nnx/models.py` L689-L720](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/models.py#L689-L720)) and `nnx.optimizers.register_optimizer_factory`: an id and a version, `replace=True` to override, an `unregister_…` that returns whether it removed something, and a sorted `registered_…()` listing. The plan names the first parameter `name`; it is `id` here, as in those two functions and in `TransformOp.id`.
- No open board issue covers a transform registry.

**Background for the worker.**
- *Recipe operation*: one `TransformOp(id, targets, config, version)`. `TransformRecipe.materialize(model)` validates every operation, then replaces each target (an `nn.Linear` under `model.net`) by `_build(op, linear, allocate_only=False)`, and records `op.checkpoint_transform()` (an `NNCheckpointTransform(name=id, version=version, options={"targets": [...], **config})`) on `model._topology_transforms`. Checkpoints, `save_pretrained` and bundles store that list as JSON.
- *Replay*: on reload, NNx builds a fresh base from the descriptor and calls `_build(op, linear, allocate_only=True)` for each recorded operation. That call builds the same module with placeholder values, which the saved tensors then overwrite, so the method itself (an SVD, a quantization, a random draw) is never rerun.
- *The meta device*: `torch.device("meta")` tensors have shapes and dtypes but no storage. NNx builds modules there to learn their tensor names, shapes and classes without allocating memory. So an `apply_fn` called with `allocate_only=True` must not read the target's weight values.
- *Topology checks*: `_expected_state` predicts the state-dict keys and shapes of base plus recipe; `_topology_problems` and FIX-159's `_expected_types` compare a live model with that prediction before training and saving. For a registered operation, all three build its module on the meta device and read the names, shapes and classes from it, so the operation needs no extra description.
- *QuaRot online Hadamard* (Ashkboos et al., "QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs", 2024, arXiv:2404.00456): multiply a Linear layer's input by an orthogonal Hadamard matrix `H` at run time and its weight by `H` once, so `(x H)(W H)^T = x W^T` is unchanged while outliers in `x` are spread across channels, which makes the input easier to quantize. The study's code applies it as a forward pre-hook ([`code/post_b/11_rotation.py` L109-L115 and L178-L185](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/post_b/11_rotation.py#L109-L185)). The test below registers it as a module instead, `HadamardInput(linear)`, as QR-2 describes.
- *Process-wide registry*: like the model, optimizer and metric registries, the registration lives in the Python process and is not saved. Each process that loads such a model registers the operation first (typically by importing the module that defines it).

**Proposal.** Apply after FIX-159, FEAT-195, #957 and #924 have merged. Function names locate each edit, because those four tickets move lines; the permalinks show the code at `747ac31`. Do not change the built-in operations' branches.

1. **`src/nnx/transforms.py`.**
   1. Module docstring: after the operation bullets (the last one, from FEAT-195, ends "with a scale and zero point per group of input columns."), add a blank line and this paragraph:

      ```text
      :func:`register_transform_op` adds an operation of your own: a function
      that replaces one ``nn.Linear`` target, registered under an id and a
      version, which a recipe then records and a reload replays like the
      built-in ones.
      ```

   2. Imports ([L52](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/transforms.py#L52)): `from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence`. At module top, add `from ._validation import require_count` and add `_require_id` to FEAT-139's `from .models import ModelSpec, RuntimeModule, _UnpackBatch`; `uv run ruff check --fix src/nnx/transforms.py` sorts them (neither `nnx._validation` nor `nnx.models` imports `nnx.transforms`). FEAT-139 (#988) has moved `refuse_hooked`, `refuse_parametrized` and `_global_rng_kept` to module top, so the code below uses them without a local import.
   3. `__all__`: after `"quant_linear",` add `"register_transform_op",`, `"registered_transform_ops",` and `"unregister_transform_op",`.
   4. After `_GLOB_CHARACTERS = set("*?[]")` ([L79](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/transforms.py#L78-L80)), add:

      ```python
      @dataclass(frozen=True)
      class _RegisteredOp:
          apply_fn: Callable[..., nn.Module]
          check_config: Optional[Callable[[Mapping[str, Any]], Iterable[str]]]


      # Operations registered in this process (FEAT-196), by (id, version).
      _REGISTERED: dict[tuple[str, int], _RegisteredOp] = {}


      def _versions(op_id: Any) -> tuple[int, ...]:
          """The versions of ``op_id`` this process replays: a built-in
          operation's, or the registered ones; empty for an unknown id."""
          if op_id in _VERSIONS:
              return _VERSIONS[op_id]
          return tuple(sorted(version for registered, version in _REGISTERED if registered == op_id))


      def _known_operations() -> list[str]:
          return sorted({*_VERSIONS, *(op_id for op_id, _ in _REGISTERED)})


      def _registration(op: TransformOp) -> _RegisteredOp:
          """The registration of a recorded operation that is not a built-in one."""
          registered = _REGISTERED.get((op.id, op.version))
          if registered is None:
              raise ValueError(
                  f"recipe operation {op.id}@v{op.version} is not registered in this process; register it with "
                  "nnx.transforms.register_transform_op"
              )
          return registered
      ```

   5. After `_frozen` ([L134-L139](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/transforms.py#L134-L139)), add:

      ```python
      def _python_numbers(value: Any) -> Any:
          """``value`` with every NumPy (or other non-builtin) integer as the plain
          ``int`` and every other real as the plain ``float``, in lists and
          mappings too, so a registered operation's config records as JSON."""
          if isinstance(value, Mapping):
              return {key: _python_numbers(item) for key, item in value.items()}
          if isinstance(value, (list, tuple)):
              return [_python_numbers(item) for item in value]
          if isinstance(value, numbers.Integral) and not isinstance(value, (bool, int)):
              return int(value)
          if isinstance(value, numbers.Real) and not isinstance(value, (numbers.Integral, float)):
              return float(value)
          return value
      ```

   6. `TransformOp` docstring: the last sentence (FEAT-195's "Build one with :func:`lora`, :func:`low_rank` or :func:`quant_linear`.") becomes "Build one with :func:`lora`, :func:`low_rank` or :func:`quant_linear`, or with the id and version of an operation :func:`register_transform_op` registered."
   7. `TransformOp.__post_init__`: after the loop `for key in ("r", "rank", "bits", "group_size"):` and before `if self.id == LORA:`, add:

      ```python
              if not isinstance(self.id, str) or self.id not in _VERSIONS:
                  # A registered operation's config: NumPy numbers (a grid value) as the plain int or float.
                  config = {key: _python_numbers(value) for key, value in config.items()}
      ```

      The built-in operations' configs are untouched, so their run ids do not change.
   8. After the `quant_linear` factory (FEAT-195), add the public functions and the JSON check:

      ```python
      def register_transform_op(
          id: str,
          version: int,
          apply_fn: Callable[..., nn.Module],
          *,
          check_config: Optional[Callable[[Mapping[str, Any]], Iterable[str]]] = None,
          replace: bool = False,
      ) -> None:
          """Register a recipe operation under ``(id, version)`` for this process,
          so ``TransformOp(id=id, targets=..., config=..., version=version)``
          validates, materializes, records and replays like a built-in one.

          ``apply_fn(linear, config, *, allocate_only)`` returns the module that
          replaces one ``nn.Linear`` target. With ``allocate_only=False``
          (:meth:`TransformRecipe.materialize`) it applies the operation to the
          target's current weights, without changing ``linear`` itself (a failed
          materialization puts it back). With ``allocate_only=True`` (a reload, and
          NNx's own topology checks) it builds the same submodules with the same
          tensor names and shapes, whose values the saved tensors then replace:
          it must not read the weight's values, since the target may be on the
          meta device; build new tensors on ``linear.weight.device``. ``config`` is
          the operation's read-only config: JSON-like values under string keys
          (lists arrive as tuples), ``"targets"`` excepted.
          ``check_config(config)`` returns the config's problems as messages (none
          when it is valid). A target with a hook of its own is refused, since the
          replacement would drop it. Registering an existing ``(id, version)``
          raises unless ``replace=True``; register a new version when the module
          ``apply_fn`` builds changes, so saved weights are never loaded into a
          different topology. A checkpoint or Hub artifact that records the
          operation reloads only in a process that registered it."""
          owner = "register_transform_op"
          op_id = _require_id(id, owner=owner)  # the rule model factory ids follow
          if op_id in _VERSIONS or op_id == QAT_TRANSFORM[0]:
              raise ValueError(f"{owner}: {op_id!r} is a built-in operation of nnx.transforms; register another id")
          key = (op_id, require_count(version, "version", owner=owner, minimum=1))
          if not callable(apply_fn):
              raise TypeError(f"{owner} requires a callable apply_fn, got {type(apply_fn).__name__}")
          if check_config is not None and not callable(check_config):
              raise TypeError(f"{owner} requires check_config to be callable or None, got {type(check_config).__name__}")
          if key in _REGISTERED and not replace:
              raise ValueError(
                  f"transform operation {key[0]}@v{key[1]} is already registered; pass replace=True to override it, "
                  "or register a new version"
              )
          _REGISTERED[key] = _RegisteredOp(apply_fn, check_config)


      def unregister_transform_op(id: str, version: int) -> bool:
          """Remove ``(id, version)``; returns whether it was registered. Models
          that already carry the operation keep it; only validating, materializing
          and reloading it need the registration."""
          return _REGISTERED.pop((id, version), None) is not None


      def registered_transform_ops() -> tuple[tuple[str, int], ...]:
          """Sorted ``(id, version)`` pairs registered in this process (the
          built-in ``lora``, ``low_rank`` and ``quant_linear`` are not listed)."""
          return tuple(sorted(_REGISTERED))


      def _json_problem(value: Any, where: str) -> Optional[str]:
          """Why ``value`` is not JSON-like (strings, finite numbers, booleans,
          ``None``, and lists or string-keyed mappings of them), or ``None``."""
          if value is None or isinstance(value, (str, bool)):
              return None
          if isinstance(value, numbers.Real):
              return None if _finite(value) else f"{where} is not a finite number: {value!r}"
          if isinstance(value, (list, tuple)):
              for index, item in enumerate(value):
                  problem = _json_problem(item, f"{where}[{index}]")
                  if problem is not None:
                      return problem
              return None
          if isinstance(value, Mapping):  # keys are strings: _FrozenConfig stores them so
              for key, item in value.items():
                  problem = _json_problem(item, f"{where}[{key!r}]")
                  if problem is not None:
                      return problem
              return None
          return f"{where} is a {type(value).__name__}, which a checkpoint cannot record"
      ```

   9. `_config_problems` ([L230-L242](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/transforms.py#L230-L242)): replace the two checks

      ```python
          if op.id not in _VERSIONS:
              problem(f"unknown operation; this NNx replays {sorted(_VERSIONS)}")
              return problems
          if isinstance(op.version, bool) or op.version not in _VERSIONS[op.id]:
              problem(f"unknown version {op.version!r}; this NNx replays versions {list(_VERSIONS[op.id])}")
              return problems
      ```

      with

      ```python
          if not _versions(op.id):
              problem(
                  f"unknown operation; this NNx replays {_known_operations()} (register another with "
                  "nnx.transforms.register_transform_op)"
              )
              return problems
          if isinstance(op.version, bool) or op.version not in _versions(op.id):
              problem(f"unknown version {op.version!r}; this NNx replays versions {list(_versions(op.id))}")
              return problems
      ```

      and, before FEAT-195's `expected = _CONFIG_KEYS[op.id]`, add:

      ```python
          if op.id not in _VERSIONS:  # a registered operation: the version check above found it
              registered = _registration(op)
              if "targets" in op.config:
                  problem("config must not have a 'targets' key: a checkpoint records the targets under it")
              json_problem = _json_problem(_plain(op.config), "config")
              if json_problem is not None:
                  problem(json_problem)
              elif registered.check_config is not None:
                  for reason in registered.check_config(op.config):
                      problem(str(reason))
              return problems
      ```

   10. `TransformRecipe.__post_init__`: the message `"is not a TransformOp (build one with lora/low_rank/quant_linear)"` (FEAT-195) becomes `"is not a TransformOp (build one with lora/low_rank/quant_linear, or a registered id)"`.
   11. `_recorded_operations_in` (#957; the body of `_recorded_operations` at [L407-L415](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/transforms.py#L407-L415)): `foreign = [t for t in recorded if t.name not in _VERSIONS]` becomes `foreign = [t for t in recorded if not _versions(t.name)]`.
   12. `_validate`: in FEAT-195's hook refusal, replace

      ```python
                  if op.id in (LOW_RANK, QUANT_LINEAR) and not replay:  # a LoRA wrapper calls its base: its hooks still run
                      replacement = "the materialized factors" if op.id == LOW_RANK else "the QuantizedLinear"
      ```

      with

      ```python
                  if op.id != LORA and not replay:  # a LoRA wrapper calls its base: its hooks still run
                      replacement = {LOW_RANK: "the materialized factors", QUANT_LINEAR: "the QuantizedLinear"}.get(
                          op.id, "the module the registered operation builds"
                      )
      ```

      and, after FEAT-195's `quant_linear` layout check and before `if op.id == LOW_RANK and isinstance(op.config.get("rank"), int):`, add the dry run:

      ```python
                  if op.id not in _VERSIONS and not _config_problems(index, op):
                      # A dry run on the meta device: what apply_fn refuses for this
                      # shape is reported before anything is replaced.
                      try:
                          _registered_layout(op, tuple(module.weight.shape), module.bias is not None)
                      except (TypeError, ValueError) as refused:
                          problems.append((index, op.id, path, f"{op.id}@v{op.version} refuses it: {refused}"))
      ```

   13. `_build` ([L581-L612](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/transforms.py#L581-L612)): directly after `assert isinstance(linear, nn.Linear)  # validated: only nn.Linear targets`, before FEAT-195's `if op.id == QUANT_LINEAR:`, add:

      ```python
          if op.id not in _VERSIONS:
              registered = _registration(op)
              if allocate_only:
                  # The values are overwritten by the saved ones, so a rebuild leaves the global random streams alone.
                  with _global_rng_kept():
                      built = registered.apply_fn(linear, op.config, allocate_only=True)
              else:
                  built = registered.apply_fn(linear, op.config, allocate_only=False)
              if not isinstance(built, nn.Module):
                  raise TypeError(
                      f"transform operation {op.id}@v{op.version}: apply_fn returned a {type(built).__name__}, "
                      "not an nn.Module"
                  )
              return built
      ```

   14. `_replayable` ([L615-L616](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/transforms.py#L615-L616)) becomes:

      ```python
      def _replayable(transform: NNCheckpointTransform) -> bool:
          """Whether ``transform`` is a recipe operation this process replays: a
          built-in one, or one registered with :func:`register_transform_op`."""
          return bool(_versions(transform.name))
      ```

   15. `_unportable_transform` ([L624-L641](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/transforms.py#L624-L641)): `if transform.version not in _VERSIONS[transform.name]:` becomes `if transform.version not in _versions(transform.name):`, and the last `return` becomes:

      ```python
                  return (
                      f"{where} is not an operation NNx can replay; only its producer can rebuild it (a recipe "
                      "operation of your own must be registered with nnx.transforms.register_transform_op in this process)"
                  )
      ```

   16. Before `_expected_state` ([L680](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/transforms.py#L680)), add:

      ```python
      def _registered_layout(op: TransformOp, weight: Optional[_Shape], has_bias: bool) -> Optional[nn.Module]:
          """The module a registered operation puts at an ``nn.Linear`` target of
          this weight shape, built on the meta device (no memory, no random
          draws); ``None`` when the base does not give the shape."""
          if weight is None or len(weight) != 2 or None in weight:
              return None
          out_features, in_features = weight
          assert out_features is not None and in_features is not None
          with _global_rng_kept():
              linear = nn.Linear(in_features, out_features, bias=has_bias, device="meta")
          return _build(op, linear, allocate_only=True)
      ```

   17. `_expected_state`: FEAT-195 starts the per-operation branches with `if op.id == QUANT_LINEAR:`. Put this branch first and make that line `elif op.id == QUANT_LINEAR:`:

      ```python
                  if op.id not in _VERSIONS:
                      layout = _registered_layout(op, weight, has_bias)
                      if layout is None:
                          absent.append(f"{op.id} target {path!r} has no known shape in the base")
                          continue
                      for key, shape in _state_shapes(layout.state_dict()).items():
                          state[f"{path}.{key}"] = shape
      ```

   18. `_replacement_types` (FIX-159) gains a `layout` parameter. Replace its signature and docstring with the following; the two new lines go before its first branch, `if op.id == LORA:`, and the rest of the function stays:

      ```python
      def _replacement_types(op: TransformOp, base: type, layout: Optional[nn.Module] = None) -> dict[str, type]:
          """``{sub-path: class}`` of the module a replay of ``op`` puts at one of
          its targets (``""`` is the target itself), whose base class is ``base``;
          ``layout`` is that module for a registered operation."""
          if layout is not None:
              return {path: type(module) for path, module in layout.named_modules()}
      ```

   19. `_expected_types` (FIX-159) gains the base shapes, from which it builds a registered operation's module. The whole function becomes:

      ```python
      def _expected_types(
          base: Mapping[str, type], operations: Sequence[TransformOp], shapes: Mapping[str, Optional[_Shape]]
      ) -> dict[str, type]:
          """``{registration path: class}`` of a freshly built base after the
          recorded recipe ``operations``; ``shapes`` are the base's tensor shapes,
          which a registered operation's module is built from."""
          types = dict(base)
          for op in operations:
              for path in op.targets:
                  layer = types.get(path)
                  if layer is None:
                      continue  # _topology_problems reports a target the base does not have
                  for stale in [key for key in types if key.startswith(f"{path}.")]:
                      del types[stale]
                  layout = None
                  if op.id not in _VERSIONS:
                      layout = _registered_layout(op, shapes.get(f"{path}.weight"), f"{path}.bias" in shapes)
                      if layout is None:
                          continue  # _topology_problems reports a target whose shape the base does not give
                  for sub, cls in _replacement_types(op, layer, layout).items():
                      types[f"{path}.{sub}" if sub else path] = cls
          return types
      ```

   20. `_topology_problems` ([L731-L775](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/transforms.py#L731-L775)): in the per-target loop, after the `if op.id == LORA:` branch and before FEAT-195's `elif op.id == QUANT_LINEAR:`, add:

      ```python
                  elif op.id not in _VERSIONS:
                      layout = _registered_layout(op, base_state.get(f"{path}.weight"), f"{path}.bias" in base_state)
                      if layout is not None and type(module) is not type(layout):
                          problems.append(
                              f"{path} is a {type(module).__name__}, but its registered operation {op.id}@v{op.version} "
                              f"builds a {type(layout).__name__}"
                          )
      ```

   21. The replay's final refusal: the `raise ValueError(f"unsupported checkpoint transform …")` at the end of `_replay_checkpoint_transform` (`_apply_checkpoint_transform` at [`nn_model.py` L1120-L1124](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L1098-L1124); #957 renames it, #924 moves it into this file) becomes:

      ```python
          raise ValueError(
              f"unsupported checkpoint transform {transform.name!r} version {transform.version}: an operation of a "
              "newer NNx (upgrade NNx, or load it with the producer's compatible version), a recipe operation of your own "
              "that this process has not registered (call nnx.transforms.register_transform_op first), or a callback's "
              "own transform, which only its producer can rebuild"
          )
      ```

      The prefix `unsupported checkpoint transform '<id>' version <v>` stays, so the tests that match it (`tests/test_model_recipes.py`, `tests/test_train_end_checkpoint.py`) and the words "newer NNx" and "callback's own transform" that `tests/test_hub_mixin.py::test_an_unknown_transform_names_both_causes` asserts still match.

2. **`src/nnx/nn/nn_model.py`**, in FIX-159's `NNModel._module_type_drift`: `expected = _expected_types(base_types, operations)` becomes `expected = _expected_types(base_types, operations, base_state)` (`base_state` is already a local there).

3. **Tests.**
   1. New file `tests/test_transform_registry.py`, with exactly this content (14 tests). Its `random_hadamard` is the study's function, copied unchanged:

      ```python
      """FEAT-196: recipe operations registered with nnx.transforms.register_transform_op."""

      from __future__ import annotations

      from collections.abc import Mapping
      from typing import Any

      import numpy as np
      import pytest
      import torch
      from torch import nn
      from torch.utils.data import DataLoader, TensorDataset

      from nnx import Activations, Devices, Losses, Nets, NNModel, NNModelParams, NNParams
      from nnx.nn.enum.checkpoints import Checkpoints
      from nnx.nn.enum.optims import Optims
      from nnx.nn.params.nn_checkpoint import NNCheckpoint
      from nnx.nn.params.nn_optim_params import NNOptimParams
      from nnx.nn.params.nn_train_params import NNTrainParams
      from nnx.transforms import (
          RecipeError,
          TransformOp,
          TransformRecipe,
          low_rank,
          register_transform_op,
          registered_transform_ops,
          unregister_transform_op,
      )


      @pytest.fixture(autouse=True)
      def _quiet(monkeypatch, tmp_path):
          monkeypatch.setenv("NNX_TQDM_DISABLE", "1")
          monkeypatch.chdir(tmp_path)


      def random_hadamard(n: int, seed: int = 0) -> torch.Tensor:  # the roadmap study's code/post_b/11_rotation.py
          H = torch.ones(1, 1)
          while H.shape[0] < n:
              H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
          g = torch.Generator().manual_seed(seed)
          signs = torch.randint(0, 2, (n,), generator=g).float() * 2 - 1
          return H * signs / n**0.5


      class HadamardInput(nn.Module):
          """QuaRot's online Hadamard as a module: ``linear(x @ hadamard)``, where
          the wrapped weight is ``W @ hadamard``, so the output is unchanged."""

          def __init__(self, linear: nn.Linear, hadamard: torch.Tensor) -> None:
              super().__init__()
              self.linear = linear
              self.register_buffer("hadamard", hadamard)

          def forward(self, x: torch.Tensor) -> torch.Tensor:
              return self.linear(x @ self.hadamard)


      def online_hadamard(linear: nn.Linear, config: Mapping[str, Any], *, allocate_only: bool) -> nn.Module:
          n, device = linear.in_features, linear.weight.device
          if n & (n - 1):
              raise ValueError(f"in_features {n} is not a power of two")
          inner = nn.Linear(n, linear.out_features, bias=linear.bias is not None, device=device)
          if allocate_only:  # the saved tensors replace these values
              return HadamardInput(inner, torch.empty(n, n, device=device))
          hadamard = random_hadamard(n, config["seed"]).to(device=device, dtype=linear.weight.dtype)
          with torch.no_grad():
              inner.weight.copy_(linear.weight @ hadamard)
              if linear.bias is not None:
                  inner.bias.copy_(linear.bias)
          return HadamardInput(inner, hadamard)


      def seed_problems(config: Mapping[str, Any]) -> list[str]:
          if set(config) != {"seed"} or isinstance(config["seed"], bool) or not isinstance(config["seed"], int):
              return [f"config must be {{'seed': <int>}}, got {dict(config)}"]
          return []


      @pytest.fixture
      def registered():
          register_transform_op("online_hadamard", 1, online_hadamard, check_config=seed_problems)
          yield
          unregister_transform_op("online_hadamard", 1)
          unregister_transform_op("online_hadamard", 2)


      def hadamard_op(*targets: str, seed: int = 0, version: int = 1) -> TransformOp:
          return TransformOp(id="online_hadamard", targets=targets, config={"seed": seed}, version=version)


      def _model(hidden_dims: tuple[int, ...] = (16,)) -> NNModel:
          torch.manual_seed(0)
          return NNModel(
              net_params=NNParams(
                  input_dim=32, output_dim=3, hidden_dims=list(hidden_dims), dropout_prob=0.0, activation=Activations.RELU
              ),
              params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
          )


      def _train(model: NNModel):
          generator = torch.Generator().manual_seed(0)
          data = TensorDataset(torch.randn(24, 32, generator=generator), torch.randint(0, 3, (24,), generator=generator))
          optim = NNOptimParams(name=Optims.ADAM, max_lr=1e-2, momentum=(0.9, 0.999), weight_decay=0.0)
          params = NNTrainParams(n_epochs=2, seed=0, train_loader=DataLoader(data, batch_size=8), optim=optim)
          return model.train(params)


      def test_a_registered_operation_materializes_trains_and_reloads_bit_exactly(registered, tmp_path):
          model = _model()
          x = torch.randn(5, 32)
          model.net.eval()
          before = model.net(x)
          model = TransformRecipe([hadamard_op("layers.0", seed=3)]).materialize(model)
          assert type(model.net.layers[0]) is HadamardInput
          assert torch.allclose(model.net(x), before, atol=1e-5)  # the Hadamard is orthogonal: same function
          run = _train(model)
          model.net.eval()
          expected = model.net(x)
          rebuilt = NNModel.from_checkpoint(NNCheckpoint.load(run=run.id, type=Checkpoints.LAST))
          model.save_pretrained(str(tmp_path / "hub"))
          reloaded = NNModel.from_pretrained(str(tmp_path / "hub"))
          for other in (rebuilt, reloaded):
              assert type(other.net.layers[0]) is HadamardInput
              assert other._topology_transforms == model._topology_transforms
              other.net.eval()
              assert torch.equal(other.net(x), expected)


      def test_a_run_bundle_carries_a_registered_operation(registered):
          from nnx.bundles import export_bundle, reconstruct_bundle

          model = TransformRecipe([hadamard_op("layers.0")]).materialize(_model())
          run = _train(model)
          export_bundle(run.id, "bundle")
          x = torch.randn(3, 32)
          model.net.eval()
          rebuilt = reconstruct_bundle("bundle").model
          rebuilt.net.eval()
          assert type(rebuilt.net.layers[0]) is HadamardInput and torch.equal(rebuilt.net(x), model.net(x))
          unregister_transform_op("online_hadamard", 1)
          with pytest.raises(ValueError, match="register_transform_op"):
              reconstruct_bundle("bundle")


      def test_a_replay_draws_nothing_from_the_global_random_streams(registered, tmp_path):
          _model().save_pretrained(str(tmp_path / "plain"))
          TransformRecipe([hadamard_op("layers.0")]).materialize(_model()).save_pretrained(str(tmp_path / "hadamard"))
          torch.manual_seed(7)
          NNModel.from_pretrained(str(tmp_path / "plain"))  # building the base draws; the replay must not draw more
          expected = torch.rand(4)
          torch.manual_seed(7)
          NNModel.from_pretrained(str(tmp_path / "hadamard"))
          assert torch.equal(torch.rand(4), expected)


      def test_a_process_that_has_not_registered_the_operation_refuses_it(registered, tmp_path):
          model = TransformRecipe([hadamard_op("layers.0")]).materialize(_model())
          run = _train(model)
          model.save_pretrained(str(tmp_path / "hub"))
          unregister_transform_op("online_hadamard", 1)
          with pytest.raises(RecipeError, match=r"unknown operation; .*register_transform_op"):
              TransformRecipe([hadamard_op("layers.0")])
          with pytest.raises(ValueError, match=r"unsupported checkpoint transform 'online_hadamard'.*register_transform_op"):
              NNModel.from_pretrained(str(tmp_path / "hub"))
          with pytest.raises(ValueError, match=r"unsupported checkpoint transform 'online_hadamard'.*register_transform_op"):
              NNModel.from_checkpoint(NNCheckpoint.load(run=run.id, type=Checkpoints.LAST))
          with pytest.raises(ValueError, match=r"'online_hadamard' version 1\) is not an operation NNx can replay"):
              model.save_pretrained(str(tmp_path / "again"))


      def test_a_version_this_process_has_not_registered_is_refused(registered, tmp_path):
          register_transform_op("online_hadamard", 2, online_hadamard, check_config=seed_problems)
          model = TransformRecipe([hadamard_op("layers.0", version=2)]).materialize(_model())
          model.save_pretrained(str(tmp_path / "hub"))
          unregister_transform_op("online_hadamard", 2)
          with pytest.raises(ValueError, match=r"online_hadamard@v2 is not registered in this process"):
              _train(model)
          with pytest.raises(RecipeError, match=r"unknown version 2; this NNx replays versions \[1\]"):
              TransformRecipe([hadamard_op("layers.0", version=2)])
          with pytest.raises(ValueError, match=r"'online_hadamard' version 2\) cannot be replayed: .*unknown version 2"):
              NNModel.from_pretrained(str(tmp_path / "hub"))


      def test_registration_refuses_what_it_cannot_record():
          with pytest.raises(ValueError, match="'lora' is a built-in operation"):
              register_transform_op("lora", 2, online_hadamard)
          with pytest.raises(ValueError, match="'torchao_qat' is a built-in operation"):
              register_transform_op("torchao_qat", 2, online_hadamard)
          with pytest.raises(ValueError, match="requires id to be a non-empty string"):
              register_transform_op("online hadamard", 1, online_hadamard)
          with pytest.raises(ValueError, match="version"):
              register_transform_op("online_hadamard", 0, online_hadamard)
          with pytest.raises(TypeError, match="requires a callable apply_fn, got str"):
              register_transform_op("online_hadamard", 1, "online_hadamard")  # type: ignore[arg-type]
          assert registered_transform_ops() == ()


      def test_registering_twice_needs_replace(registered):
          with pytest.raises(ValueError, match=r"online_hadamard@v1 is already registered; pass replace=True"):
              register_transform_op("online_hadamard", 1, online_hadamard)
          register_transform_op("online_hadamard", 1, online_hadamard, replace=True)
          assert registered_transform_ops() == (("online_hadamard", 1),)
          assert unregister_transform_op("online_hadamard", 1) is True
          assert unregister_transform_op("online_hadamard", 1) is False


      def test_numpy_numbers_in_a_config_record_as_plain_numbers(registered):
          op = TransformOp(
              id="online_hadamard", targets=("layers.0",), config={"seed": np.int64(3), "scale": [np.float32(0.5)]}
          )
          assert op == TransformOp(id="online_hadamard", targets=("layers.0",), config={"seed": 3, "scale": [0.5]})
          assert type(op.state()["seed"]) is int and type(op.state()["scale"][0]) is float


      @pytest.mark.parametrize(
          ("config", "message"),
          [
              ({"seed": torch.tensor(1)}, r"config\['seed'\] is a Tensor, which a checkpoint cannot record"),
              ({"seed": 1, "targets": ["layers.1"]}, "config must not have a 'targets' key"),
              ({"seed": float("nan")}, r"config\['seed'\] is not a finite number"),
              ({"seed": "one"}, r"config must be \{'seed': <int>\}"),
          ],
      )
      def test_a_config_a_checkpoint_cannot_record_is_refused(registered, config, message):
          with pytest.raises(RecipeError, match=message):
              TransformRecipe([TransformOp(id="online_hadamard", targets=("layers.0",), config=config)])


      def test_validate_reports_what_the_operation_refuses_before_anything_changes(registered):
          model = _model(hidden_dims=(15, 8))  # layers.0 32 -> 15, layers.1 15 -> 8, layers.2 8 -> 3
          layers = list(model.net.layers)
          model.net.layers[2].register_forward_pre_hook(lambda module, args: None)
          recipe = TransformRecipe([low_rank("layers.0", rank=4), hadamard_op("layers.1", "layers.2")])
          with pytest.raises(RecipeError) as refused:
              recipe.materialize(model)
          reasons = str(refused.value)
          assert "target 'layers.1': online_hadamard@v1 refuses it: in_features 15 is not a power of two" in reasons
          assert "target 'layers.2'" in reasons and "the module the registered operation builds" in reasons
          assert "layers.0" not in reasons
          assert list(model.net.layers) == layers


      def test_an_operation_that_does_not_build_a_module_is_refused(registered):
          register_transform_op("broken", 1, lambda linear, config, *, allocate_only: linear.weight)
          try:
              with pytest.raises(RecipeError, match=r"broken@v1 refuses it: .*returned a Parameter, not an nn.Module"):
                  TransformRecipe([TransformOp(id="broken", targets=("layers.0",), config={})]).validate(_model())
          finally:
              unregister_transform_op("broken", 1)
      ```

   2. `tests/test_public_api_exports.py::test_transforms_api_is_public_and_complete` ([L176-L182](https://github.com/thekaveh/NNx/blob/747ac31/tests/test_public_api_exports.py#L176-L182)): the expected set becomes

      ```python
          expected = {
              "RecipeError",
              "TransformOp",
              "TransformRecipe",
              "check_optimizer",
              "lora",
              "low_rank",
              "quant_linear",
              "register_transform_op",
              "registered_transform_ops",
              "unregister_transform_op",
          }
      ```

   3. `tests/test_hub_mixin.py::test_an_unknown_transform_names_both_causes` ([L713-L726](https://github.com/thekaveh/NNx/blob/747ac31/tests/test_hub_mixin.py#L713-L726)): after its last line, add `    assert "nnx.transforms.register_transform_op" in message  # FEAT-196: the third cause`.

4. **Docs.**
   1. `docs/surgery.md`: after the bullet that starts "- **Reconstruction.**" ([L294](https://github.com/thekaveh/NNx/blob/747ac31/docs/surgery.md#L294)), add:

      ```markdown
      - **Operations of your own.** `nnx.transforms.register_transform_op(id, version, apply_fn, *, check_config=None, replace=False)` adds a recipe operation. `apply_fn(linear, config, *, allocate_only)` returns the module that replaces one `nn.Linear` target: with `allocate_only=False` it applies the method to the target's weights, and with `allocate_only=True` (a reload) it builds the same module with any values, on `linear.weight.device`, without reading the weights. `TransformOp(id=..., targets=..., config=..., version=...)` then validates, materializes, records, trains and replays like the built-in operations, and checkpoints, `save_pretrained` and run bundles carry it.
          - The config must be JSON-like (strings, finite numbers, booleans, `None`, lists and string-keyed mappings) without a `targets` key; `check_config(config)` returns any further problems as messages.
          - `validate` builds the replacement on the meta device first, so a target `apply_fn` refuses (a `ValueError` or `TypeError`) is named before anything changes. A target with a hook of its own is refused, as for `low_rank`.
          - The artifact stores the id, version, targets and config, never code. A process that loads it must register the same id and version first; otherwise the load is refused before any tensor is read, and the message names `register_transform_op`. Register a new version whenever the module `apply_fn` builds changes.
          - `unregister_transform_op(id, version)` and `registered_transform_ops()` remove and list registrations. The registry is per process and not thread-safe, like the model and optimizer registries.
      ```

   2. `docs/hub.md` [L184-L187](https://github.com/thekaveh/NNx/blob/747ac31/docs/hub.md#L184-L187): replace the sentence that runs over L185-L187, "The error names both possible causes: an operation of a newer NNx, or a callback's own transform that only its producer can rebuild." with "The error names the three possible causes: an operation of a newer NNx, a recipe operation of your own that this process has not registered (call `nnx.transforms.register_transform_op` before `from_pretrained`), or a callback's own transform that only its producer can rebuild."
   3. `docs/concepts.md` [L470](https://github.com/thekaveh/NNx/blob/747ac31/docs/concepts.md#L470): after the sentence that ends "or SVD low-rank replacement ([Surgery §8](surgery.md#8-recorded-recipes-surgery-that-checkpoints-can-rebuild))." insert the sentence "`nnx.transforms.register_transform_op` adds operations of your own, recorded and replayed the same way in any process that registers them." At [L34](https://github.com/thekaveh/NNx/blob/747ac31/docs/concepts.md#L34), "The model, optimizer and metric registries" becomes "The model, optimizer, metric and recipe-operation registries".
   4. `scripts/docs/api_reference_catalog.txt`: after `@api nnx.transforms.check_optimizer` ([L567](https://github.com/thekaveh/NNx/blob/747ac31/scripts/docs/api_reference_catalog.txt#L557-L569)) add, each preceded by a blank line, `@api nnx.transforms.register_transform_op`, `@api nnx.transforms.unregister_transform_op` and `@api nnx.transforms.registered_transform_ops`.
   5. Regenerate `docs/api.md`: `uv run python -m scripts.docs.build_api_reference`.

5. **`CHANGELOG.md`**, under `## [Unreleased]` → `### Added` ([L65](https://github.com/thekaveh/NNx/blob/a237f15/CHANGELOG.md#L65)), add:

   ```
   - **Recipes accept operations you register.** `nnx.transforms.register_transform_op(id, version, apply_fn)` adds a recipe operation that replaces `nn.Linear` targets with a module of your own (an online Hadamard rotation, say). It validates, materializes, trains and is recorded like `lora` and `low_rank`, and `from_checkpoint`, `from_pretrained` and run bundles rebuild it bit-exactly in any process that registers the same id and version. A process that has not registered it refuses the artifact before loading any tensor and names `register_transform_op`. `unregister_transform_op` and `registered_transform_ops` manage the registry.
   ```

**Worker setup.** Branch from `develop` after FIX-159, FEAT-195, #957 (FEAT-108), #924 (FEAT-075), FEAT-097 (#946) and FEAT-139 (#988) have merged. `uv sync --frozen --all-extras` installs torch and every test dependency.

## Acceptance criteria

- [ ] Written first, `tests/test_transform_registry.py` fails to import before the change (`ImportError: cannot import name 'register_transform_op' from 'nnx.transforms'`). Check: `uv run pytest tests/test_transform_registry.py`
- [ ] All 14 tests pass after the change. Check: `uv run pytest tests/test_transform_registry.py`
- [ ] A model with a registered online Hadamard trains, and its `LAST` checkpoint, `save_pretrained` directory and run bundle reload bit-exactly (`torch.equal` on the outputs). Check: `uv run pytest tests/test_transform_registry.py -k "reloads_bit_exactly or run_bundle"` (2 passed)
- [ ] Without the registration, building the recipe, `from_pretrained`, `from_checkpoint`, `reconstruct_bundle` and `save_pretrained` are all refused with a message naming `register_transform_op` (`save_pretrained`: "is not an operation NNx can replay"). Check: `uv run pytest tests/test_transform_registry.py -k "not_registered or run_bundle"` (3 passed)
- [ ] A replay draws nothing from the global random streams beyond what building the base draws. Check: `uv run pytest tests/test_transform_registry.py -k random_streams`
- [ ] The recipe, module-type, quantization, Hub, bundle, checkpoint and export suites pass. Check: `uv run pytest tests/test_model_recipes.py tests/test_module_type_drift.py tests/test_quantize_qlinear.py tests/test_quantize_qat.py tests/test_hub_mixin.py tests/test_hub_load_preflight.py tests/test_hub_export_atomic.py tests/test_hub_manifest.py tests/test_run_bundles.py tests/test_bundle_validation.py tests/test_train_end_checkpoint.py tests/test_public_api_exports.py tests/test_peft_lora.py tests/test_surgery_low_rank.py -n auto`
- [ ] No run id changes for existing configurations (no recipe, `lora`, `low_rank`). Check: `uv run pytest tests/test_optimizer_factories.py::test_builtin_run_ids_are_unchanged tests/test_params_boundary_validation.py::test_plain_value_run_ids_are_unchanged`
- [ ] `docs/api.md` is regenerated and documents the three functions. Check: `uv run python -m scripts.docs.build_api_reference` leaves `git diff --exit-code docs/api.md` clean, and `grep -c "register_transform_op" docs/api.md` returns at least 1.
- [ ] `uv run python -m scripts.docs.build_docs --check` passes.
- [ ] `CHANGELOG.md` has the bullet under `[Unreleased]` → `### Added`. Check: `grep -c "Recipes accept operations you register" CHANGELOG.md` returns 1.
- [ ] `uv run ruff check src/ tests/ examples/ scripts/`, `uv run ruff format --check src/ tests/ examples/ scripts/` and `uv run pyright --warnings` pass.

## Evidence

| Location | What it shows |
|---|---|
| [transforms.py L73-L75](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/transforms.py#L73-L75) | The closed set `_VERSIONS` |
| [transforms.py L230-L242](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/transforms.py#L230-L242) | "unknown operation" for every other id |
| [transforms.py L581-L616](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/transforms.py#L581-L616) | `_build`'s per-operation branches and `_replayable` |
| [transforms.py L624-L641](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/transforms.py#L624-L641) | `_unportable_transform`: "only its producer can rebuild it" |
| [transforms.py L658-L668](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/transforms.py#L658-L668) | `_replay`: `_validate(..., replay=True)` then `_build(..., allocate_only=True)` |
| [transforms.py L680-L775](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/transforms.py#L680-L775) | `_expected_state` and `_topology_problems`, which predict and check each operation's tensors and module |
| [nn_model.py L1098-L1124](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L1098-L1124) | The load-time refusal "unsupported checkpoint transform" |
| [models.py L689-L720](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/models.py#L689-L720) | The registry pattern this API follows |
| [docs/hub.md L184-L187](https://github.com/thekaveh/NNx/blob/747ac31/docs/hub.md#L184-L187) | The documented causes of an unknown transform |
| [report L340-L349](https://github.com/thekaveh/NNx/blob/173f95b/reports/NNx%20research%20and%20ecosystem%20roadmap.md#L340-L349) | "Transforms that change module types or add hooks do not survive" |
| [code/post_b/11_rotation.out L5, L13](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/post_b/11_rotation.out#L5-L13) | Online Hadamard: int4 error 0.194 → 0.099; reloaded ppl 7.02 |
| [code/post_b/11_rotation.py L109-L185](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/post_b/11_rotation.py#L109-L185) | `random_hadamard` and the pre-hook version of the method |
| [PB Q14 QR-2](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_posttraining_b.md#L886-L904) | The study's registry proposal, with `HadamardInput(linear)` |
| #238, #509, #767, #940 | Recipes, the Hub and bundle refusals of unreplayable transforms, and `_unportable_transform`'s home |

## Scope

**In:** the registry functions, registered-operation branches in validation, building, replay, topology and module-type checks and portability, the clearer refusals, tests, docs, API reference and CHANGELOG entry.

**Out:**
- Re-expressing `lora`, `low_rank` and `quant_linear` as registered specs (QR-2's `OpSpec` table). They keep their branches, so their behaviour and run ids cannot change here.
- Shipping `online_hadamard`, `bitlinear` or `mask` operations. The test's online Hadamard is an example, not public API (FIX-163 adds the prune mask as a built-in).
- Targets other than `nn.Linear` (convolutions, embeddings, whole blocks), and glob targets.
- An inference-only flag that makes `train()` refuse a registered operation (QR-2's `trainable=False`).
- Storing or importing the operation's code from the artifact.

## Dependencies

**Blocked by:**
- FIX-159 (adds `_replacement_types`, `_expected_types` and `NNModel._module_type_drift`, which steps 1.18, 1.19 and 2 extend).
- FEAT-195 (adds `QUANT_LINEAR`, `_CONFIG_KEYS`, the `quant_linear` factory and the `(LOW_RANK, QUANT_LINEAR)` hook refusal that steps 1.3, 1.9 and 1.12 edit).
- #957 (FEAT-108, open) and #924 (FEAT-075, open). #957 provides `_recorded_operations_in` (holding the `foreign = [...]` line of step 1.11) and `_replay_checkpoint_transform`, and #924 moves that function, with its `unsupported checkpoint transform` raise, into `src/nnx/transforms.py` (step 1.21).
- FEAT-097 (#946) (open): turns `transforms._plain`, directly below `_frozen`, into `_plain = thaw_json`; step 1.5 still inserts `_python_numbers` directly after `_frozen`, above that line.
- FEAT-139 (#988) (open): moves `transforms.py`'s needless function-local imports to module top (`refuse_hooked`, `refuse_parametrized`, `_global_rng_kept` among them) and marks each kept one `# cycle: <module>`; steps 1.2, 1.8, 1.12, 1.13 and 1.16 follow that layout.

**Blocks:** none.

**Related:**
- FIX-160 refuses to save a net with live forward hooks, such as the study's online-Hadamard pre-hook; this ticket gives that method a recorded alternative.
- FIX-163 adds the built-in `prune_mask` operation to the same functions, including `PRUNE_MASK` in `_VERSIONS` and in the hook refusal. It lands first (it blocks FEAT-139 (#988), which blocks FEAT-195 and so this ticket). Keep `if op.id != LORA and not replay:` from step 1.12 and add `PRUNE_MASK` to the `replacement` mapping with FIX-163's wording.
- #238, #509, #767, #940 (see **History**).
