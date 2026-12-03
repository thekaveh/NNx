---
id: FEAT-185
title: "[FEAT-185] Add a frozen reference-model component saved once per run"
labels: ["enhancement", "area: training", "area: persistence", "priority: P2", "roadmap: 2026-12-03"]
sources: ["PA Q12 P-AMP-PARADIGMS A1-A2", "code/post_a/01_grpo.py", "code/post_a/01_grpo.out"]
depends_on: []
related_issues: []
status: READY
---

**Category:** Training · **Priority:** P2 · **Size:** L · **Evidence:** read at `747ac31` (develop); re-checked at `a237f15`; measured in the roadmap study at `5235014`

## Summary

FEAT-185: Preference and RL objectives (DPO, KTO, GRPO) score the policy against a frozen reference model. NNx has no public way to freeze one, and no way to checkpoint one except a hand-written component that copies the full weights into every checkpoint sidecar: 8 sidecar files in the roadmap study's 3-epoch GRPO run. This ticket adds `nnx.freeze_reference(model, *, policy=None)` and the component `nnx.FrozenModel(model, *, name="reference", save="once")`. With `save="once"` the weights are written once per run, to `runs/<run_id>/components/<name>.pt`, and each sidecar stores only their SHA-256 digest. A resume restores a changed reference from that file, and refuses one it cannot restore. Objectives register the reference they own through a new `__nnx_components__` attribute. FEAT-181, FEAT-182 and FEAT-186 build on this API.

## Context

**What happens today.**
- Freezing is private. `freeze_module` and `freeze_apart` live in `src/nnx/_step_helpers.py` (L157-L188). The DPO factory calls `freeze_apart(m.net, ref_model.net, role="DPO reference model", remedy=_REFERENCE_REMEDY)` inside its step (`src/nnx/paradigms/dpo.py` L160). `KDObjective.check_run` freezes its teacher the same way (`src/nnx/objectives.py` L393-L401).
- Nothing checkpoints a reference model. The DPO factory saves no state for it, so a resume trains against whatever reference the caller passes, with no check that it is the one the run started with.
- The roadmap study's GRPO script writes its own component to keep the reference with the run (`code/post_a/01_grpo.py` L166-L178):

  ```python
  class FrozenModelState:
      """Reference/teacher saved WITH the run: NNx checkpoints any StatefulComponent passed via components=."""
      def __init__(self, name, model):
          self.name, self.model = name, model

      def component_spec(self):
          return ComponentSpec(self.name, version=1)

      def component_state(self):
          return {"state_dict": self.model.net.state_dict()}

      def load_component_state(self, state, *, version):
          self.model.net.load_state_dict(state["state_dict"])
  ```

  `01_grpo.out` line 8 records the cost: "reference weights checkpointed as component 'grpo.reference' in 8 sidecar file(s)". A 3-epoch run at `747ac31` writes 4 checkpoints (`best`, `first`, `last`, `q3`), and each sidecar is stored under two names (`<tag>.pt.opt.<hex>.pt` and the compatibility copy `<tag>.pt.opt.pt`). Every one of the 8 files holds a full copy of weights that never change.
- `ComponentRegistry.discover` (`src/nnx/components.py` L265-L280) registers callbacks, step functions and the objective when they implement the component protocol, plus every `components=[...]` entry. An objective that is not itself a component cannot contribute one.

**Why it matters.**
- A reference model is usually the size of the policy. Keeping a copy in every sidecar multiplies the run's disk use for no information: the reference never changes.
- FEAT-181 (`dpo_objective`), FEAT-182 (`kto_objective`) and FEAT-186 (GRPO) each hold a reference. They need one public freeze with the sharing check, and a component that makes a resume use the same reference weights the run started with.

**History.**
- The roadmap study (`nnx_mapping_posttraining_a.md` Q12, P-AMP-PARADIGMS) proposes:
  - A1: "`nnx.freeze_reference(policy_net, ref_net, *, role)`, a public wrapper of `freeze_apart`";
  - A2: "`FrozenModel(name, model, *, save: Literal["once","every","never"]="once")`" in `src/nnx/components.py`; "once" writes the state to one run file on the first checkpoint, sidecars carry only a content hash, and a hash mismatch on resume is refused as `ComponentRestoreError`.
- This ticket follows the plan's signature, `freeze_reference(model)`, and adds the policy as a keyword: `freeze_reference(model, *, policy=None)`. Without `policy` there is nothing to check sharing against, so the keyword carries the A1 check.
- `FrozenModel` goes in a new module, `src/nnx/reference_models.py`, not in `components.py`: `nn_model.py` imports `components.py` (L49), and `FrozenModel` needs `NNModel`, so the notes' placement would be an import cycle.
- On a digest mismatch, this ticket restores the saved weights when the checkpoint has a copy (`"once"` through the file, `"every"` in the sidecar), as every other component's state is restored. It refuses, as `ComponentRestoreError`, only when there is no copy (`"never"`) or the copy is missing or altered.
- No board issue covers reference models or component files (searched for `FrozenModel`, `freeze_reference`, `reference model`, `components/` and `sidecar`).

**Background for the worker.**
- **Reference model.** DPO (Rafailov et al., "Direct Preference Optimization: Your Language Model is Secretly a Reward Model", 2023, arXiv 2305.18290), KTO (Ethayarajh et al., 2024, arXiv 2402.01306) and GRPO (Shao et al., "DeepSeekMath", 2024, arXiv 2402.03300) score each response by how much more likely the trained policy makes it than a frozen copy of the policy taken before training. That copy is the reference model. It must never be trained, must not share parameters with the policy, and must be the same model for the whole run, resumes included.
- **Components** (`src/nnx/components.py`). A component has `component_spec() -> ComponentSpec(name, version, required=True)`, `component_state() -> dict` and `load_component_state(state, *, version)`, plus an optional `check_component_state(state, *, version) -> list[str]`. Each epoch commit writes `registry.collect()` (every component's state) into the training-state sidecar next to the checkpoint. A stateful resume first runs every `check_component_state` and reports all problems in one `ComponentRestoreError` before anything changes. It then loads the states in order. If one load fails, `ComponentRegistry.restore` (L394-L429) loads each already-loaded component's pre-call `component_state()` snapshot back. State must load with `torch.load(weights_only=True)`: tensors, numbers, strings, booleans, `None` and containers of those.
- **Where the commit happens.** `NNModel._commit_epoch` (`src/nnx/nn/nn_model.py` L6705) saves the history, then the checkpoints with `components=registry.collect()` (L6750). `NNModel._save_final_last` (L6107) re-saves LAST after `on_train_end` (L6154). `Trainer.train` calls the same two methods (`src/nnx/trainer/trainer.py` L918, L955). Both run only on the writer rank of a distributed run (`if writes:` at nn_model.py L5991, `if not writes: return` at L6135). `ComponentRegistry.discover` is called with the callbacks, the step functions and the objective (nn_model.py L5545-L5547, trainer.py L648-L650).
- **Helpers this ticket reuses.**
  - `freeze_module(module)` (`_step_helpers.py` L157): `requires_grad=False` on every parameter, then eval mode.
  - `freeze_apart(net, frozen, *, role, remedy)` (L168): raises `ValueError` if `frozen` is `net`, lies inside it or shares a parameter with it, and only then freezes `frozen` (without changing its mode). Its first message reads "the {role} must not be part of model.net (it is model.net itself): ...".
  - `_atomic_torch_save(obj, path)` (`src/nnx/nn/params/nn_checkpoint.py` L317): `torch.save` through a temporary file, fsync and rename.
  - `_runs_root()` (`src/nnx/nn/params/nn_run.py` L63): the runs directory (`runs` under the working directory by default). `_validate_run_id(run_id)` (L184) returns the id or raises `ValueError` for one that is not a run id.
  - `_feed_digest(digest, value)` (`src/nnx/benchmarking.py` L95): feeds a tensor's dtype, shape and bytes into a `hashlib` digest.
- **`overwrite_existing=True`** removes the whole run directory before training (`NNRun.ensure_writable`, nn_run.py L1163-L1184). A `FrozenModel` reused for a second run with the same id must therefore check that its file still exists before skipping the write.
- **Torch floor** is `torch>=2.4` (`pyproject.toml` L88). `torch.load(..., weights_only=True)` exists since torch 1.13 and `Tensor.to(device, copy=True)` since 1.0, so no feature detection is needed.

**Proposal.**
1. `src/nnx/components.py`:
   1. In `__all__` (L53-L60) add `"NESTED_COMPONENTS",` after `"COMPONENT_STATE_VERSION",`.
   2. After `_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]*")` (L65) add:

      ```python
      # An object that holds components of its own (a DPO objective's frozen
      # reference) lists them in this attribute, as a tuple; the registry
      # registers them right after the object itself.
      NESTED_COMPONENTS = "__nnx_components__"
      ```
   3. In the `StatefulComponent` docstring, after the paragraph that ends `same :class:`ComponentRestoreError` as the other problems.` (L137), add a blank line and:

      ```
          A component may also define ``write_component_files(run_id, runs_root)``:
          each epoch commit calls it on the writer, before ``component_state()``,
          so a component can keep large state that never changes (a frozen
          reference model's weights) in one file under
          ``<runs_root>/<run_id>/components/`` instead of in every checkpoint.
      ```
   4. Replace the body of `ComponentRegistry.discover` (L266-L280) with the version below, and add `_register_nested` right after it:

      ```python
          @staticmethod
          def discover(*sources: Any, explicit: Iterable[Any] = ()) -> ComponentRegistry:
              """Register every source that implements :class:`StatefulComponent`
              (callbacks, step functions), in order — ``None`` and lists are
              flattened, anything else is ignored — then every ``explicit``
              component, which must implement the protocol (``TypeError``
              otherwise). An object that appears more than once (say, a callback
              also passed through ``components=[...]``) is registered once. Each
              source or explicit object's :data:`NESTED_COMPONENTS` (a tuple of
              components, such as an objective's frozen reference model) are
              registered right after it, whether or not the object is a
              component itself."""
              registry = ComponentRegistry()
              for source in sources:
                  items = source if isinstance(source, (list, tuple)) else [source]
                  for item in items:
                      if item is None:
                          continue
                      if isinstance(item, StatefulComponent):
                          registry.register(item)
                      registry._register_nested(item)
              for component in explicit:
                  registry.register(component)
                  registry._register_nested(component)
              return registry

          def _register_nested(self, owner: Any) -> None:
              """Register every component ``owner`` lists in :data:`NESTED_COMPONENTS`."""
              for nested in getattr(owner, NESTED_COMPONENTS, ()):
                  self.register(nested)
      ```

      `register` already returns early for an object it holds, so a reference listed by an objective and also passed in `components=[...]` registers once.
   5. Between `__len__` (L317-L318) and `collect` (L320) add:

      ```python
          def write_files(self, run_id: str, runs_root: str) -> None:
              """Call every component's optional ``write_component_files(run_id,
              runs_root)`` hook, in registration order. The epoch commit calls it
              on the writer rank, right before :meth:`collect`."""
              for _, component in self._components.values():
                  write = getattr(component, "write_component_files", None)
                  if callable(write):
                      write(run_id, runs_root)
      ```
2. `src/nnx/nn/nn_model.py` (`_runs_root` is already imported, L146):
   1. In `_commit_epoch`, right after `        try:` (L6735) and before `            saved = self._save_checkpoints(`, insert:

      ```python
                  # Files a component keeps beside the checkpoints (a frozen
                  # reference model's weights) exist before any sidecar names them.
                  registry.write_files(run.id, _runs_root())
      ```

      Inside the `try`, a failed write rolls the history back exactly as a failed checkpoint save does.
   2. In `_save_final_last`, right after `        if not writes:` / `            return` (L6135-L6136), insert:

      ```python
              registry.write_files(run.id, _runs_root())
      ```
3. Create `src/nnx/reference_models.py`:

   ```python
   """Frozen reference models: freeze one, and checkpoint it once per run.

   Preference and RL objectives (DPO, KTO, GRPO) score the policy against a
   **reference model**: a frozen copy of the policy taken before training.
   :func:`freeze_reference` freezes one (every parameter
   ``requires_grad=False``, eval mode) and, given the policy, first refuses a
   reference that shares parameters with it.

   :class:`FrozenModel` makes the reference part of the run's checkpointed
   state (``nnx.components``). With ``save="once"`` (the default) its weights
   are written once per run, to ``runs/<run_id>/components/<name>.pt``, and
   every checkpoint stores only their SHA-256 digest; a stateful resume
   restores them from that file when the live reference differs. With
   ``save="every"`` every checkpoint holds a full copy (the cost of passing a
   plain component today), and with ``save="never"`` only the digest is
   stored, so a resume refuses a reference whose weights differ.
   """

   from __future__ import annotations

   import os
   from collections.abc import Mapping
   from typing import Any, Literal, Optional, TypeVar, Union

   import torch

   from ._step_helpers import freeze_apart, freeze_module
   from .components import ComponentSpec
   from .nn.nn_model import NNModel
   from .nn.params.nn_checkpoint import _atomic_torch_save
   from .nn.params.nn_run import _runs_root, _validate_run_id

   __all__ = ["FrozenModel", "freeze_reference"]

   _ModelT = TypeVar("_ModelT", bound=Union[NNModel, torch.nn.Module])
   _SAVE_MODES = ("once", "every", "never")
   _FILE_FORMAT = 1
   _COMPONENTS_DIR = "components"  # under runs/<run_id>/
   _REFERENCE_REMEDY = "pass a reference kept apart from the policy (copy.deepcopy(policy) before training)"


   def _net_of(model: object, argument: str, owner: str) -> torch.nn.Module:
       """``model.net`` for an ``NNModel``, ``model`` itself for a module."""
       if isinstance(model, NNModel):
           return model.net
       if isinstance(model, torch.nn.Module):
           return model
       raise TypeError(f"{owner} needs {argument} to be an NNModel or a torch.nn.Module, got {type(model).__name__}")


   def freeze_reference(model: _ModelT, *, policy: Optional[Union[NNModel, torch.nn.Module]] = None) -> _ModelT:
       """Freeze ``model`` as a reference model and return it.

       Sets ``requires_grad=False`` on every parameter of ``model.net`` (or of
       ``model`` itself, for a ``torch.nn.Module``) and puts it in eval mode.
       With ``policy``, first refuses a reference that is the policy's net,
       is registered inside it or shares a parameter with it: freezing it
       would freeze the network being trained. Nothing is frozen when it
       raises.

       Args:
           model: the reference, an ``NNModel`` or a ``torch.nn.Module``.
           policy: the model being trained, checked against ``model`` when
               given.

       Returns:
           ``model``, now frozen.

       Raises:
           TypeError: if ``model`` or ``policy`` is not an ``NNModel`` or a
               ``torch.nn.Module``.
           ValueError: if ``model`` is, is part of, or shares a parameter
               with ``policy``'s net.
       """
       net = _net_of(model, "model", "freeze_reference")
       if policy is None:
           freeze_module(net)
           return model
       freeze_apart(_net_of(policy, "policy", "freeze_reference"), net, role="reference model", remedy=_REFERENCE_REMEDY)
       net.eval()
       return model


   def _state_digest(state_dict: Mapping[str, Any]) -> str:
       """SHA-256 of a state dict: the digest ``nnx.benchmarking`` gives a
       net's weights (every tensor by name, dtype, shape and content)."""
       import hashlib

       from .benchmarking import _feed_digest

       digest = hashlib.sha256()
       for name, value in sorted(state_dict.items()):
           digest.update(name.encode("utf-8"))
           _feed_digest(digest, value)
       return digest.hexdigest()


   class FrozenModel:
       """A frozen reference model as checkpointed component state, saved once per run.

       Pass it in ``components=[...]`` (or expose it from an objective's
       ``__nnx_components__``). The digest of the reference's weights is
       computed the first time it is needed and then cached: the reference
       must not change during the run.

       Args:
           model: the reference, an ``NNModel`` or a ``torch.nn.Module``.
               ``FrozenModel`` does not freeze it: call
               :func:`freeze_reference` (objectives do it in ``check_run``).
           name: the component name (a filename-safe slug, unique in the
               run). Default ``"reference"``.
           save: ``"once"`` (default) writes the weights to
               ``runs/<run_id>/components/<name>.pt`` once per run and stores
               only the digest in each checkpoint; ``"every"`` stores the
               weights in every checkpoint; ``"never"`` stores only the
               digest.

       Raises:
           TypeError: if ``model`` is not an ``NNModel`` or a
               ``torch.nn.Module``.
           ValueError: if ``name`` is not a filename-safe slug or ``save`` is
               not ``"once"``, ``"every"`` or ``"never"``.
       """

       def __init__(
           self,
           model: Union[NNModel, torch.nn.Module],
           *,
           name: str = "reference",
           save: Literal["once", "every", "never"] = "once",
       ) -> None:
           self._net = _net_of(model, "model", "FrozenModel")
           if save not in _SAVE_MODES:
               raise ValueError(f"FrozenModel save must be 'once', 'every' or 'never', got {save!r}")
           self.model = model
           self.save = save
           self._spec = ComponentSpec(name, version=1)
           self._digest: Optional[str] = None
           self._run_id: Optional[str] = None  # the run whose file holds the weights ("once")
           # (digest, CPU copy) of the weights the last load replaced: a rolled-back restore puts them back.
           self._replaced: Optional[tuple[str, dict[str, torch.Tensor]]] = None

       @property
       def name(self) -> str:
           return self._spec.name

       def digest(self) -> str:
           """SHA-256 hex digest of the reference's weights (cached)."""
           if self._digest is None:
               self._digest = _state_digest(self._net.state_dict())
           return self._digest

       # -- StatefulComponent ------------------------------------------------

       def component_spec(self) -> ComponentSpec:
           return self._spec

       def component_state(self) -> dict[str, Any]:
           state: dict[str, Any] = {"digest": self.digest(), "save": self.save}
           if self.save == "every":
               state["state_dict"] = self._net.state_dict()
           elif self.save == "once":
               state["run_id"] = self._run_id
           return state

       def check_component_state(self, state: Mapping[str, Any], *, version: int) -> list[str]:
           saved = state.get("digest") if isinstance(state, Mapping) else None
           if not isinstance(saved, str):
               return ["malformed saved state: it has no weights digest"]
           if saved == self.digest():
               return []
           if state.get("state_dict") is not None:
               return []
           source = state.get("run_id")
           if source is not None:
               try:
                   self._read_file(source, saved)
               except (OSError, ValueError) as exc:
                   return [f"its saved weights cannot be read back: {exc}"]
               return []
           return [
               f"the reference weights differ from the ones the checkpoint was trained with (saved digest "
               f"{saved[:12]}, live {self.digest()[:12]}) and the checkpoint holds no copy of them "
               "(save='never'): pass the same reference model, or resume with resume_mode='weights_only'"
           ]

       def load_component_state(self, state: Mapping[str, Any], *, version: int) -> None:
           saved = state["digest"]
           if saved == self.digest():
               return
           if state.get("state_dict") is not None:
               weights = state["state_dict"]
           elif self._replaced is not None and self._replaced[0] == saved:
               weights = self._replaced[1]  # a rolled-back restore: the weights the last load replaced
           else:
               weights = self._read_file(state["run_id"], saved)
           replaced = (self.digest(), {k: v.detach().to("cpu", copy=True) for k, v in self._net.state_dict().items()})
           self._net.load_state_dict(weights)
           self._replaced = replaced
           self._digest = None  # recomputed from the loaded weights on next use

       # -- the once-per-run file --------------------------------------------

       def write_component_files(self, run_id: str, runs_root: str) -> None:
           """Write the weights to ``<runs_root>/<run_id>/components/<name>.pt``
           once per run (``save="once"`` only)."""
           if self.save != "once":
               return
           directory = os.path.join(runs_root, run_id, _COMPONENTS_DIR)
           path = os.path.join(directory, f"{self.name}.pt")
           if self._run_id == run_id and os.path.isfile(path):
               return
           os.makedirs(directory, exist_ok=True)
           payload = {
               "nnx_frozen_model": _FILE_FORMAT,
               "name": self.name,
               "digest": self.digest(),
               "state_dict": self._net.state_dict(),
           }
           _atomic_torch_save(payload, path)
           self._run_id = run_id

       def _read_file(self, run_id: object, digest: str) -> dict[str, Any]:
           """The weights saved by run ``run_id``, refused unless their digest is ``digest``."""
           if not isinstance(run_id, str):
               raise ValueError(f"malformed saved state: run_id must be a run id string, got {run_id!r}")
           path = os.path.join(_runs_root(), _validate_run_id(run_id), _COMPONENTS_DIR, f"{self.name}.pt")
           payload = torch.load(path, map_location="cpu", weights_only=True)
           if not isinstance(payload, Mapping) or not isinstance(payload.get("state_dict"), Mapping):
               raise ValueError(f"{path} is not a FrozenModel weights file")
           found = _state_digest(payload["state_dict"])
           if found != digest:
               raise ValueError(f"{path} holds weights with digest {found[:12]}, not the saved {digest[:12]}")
           return dict(payload["state_dict"])
   ```

   Notes on the code:
   - `freeze_reference` without `policy` freezes the net and puts it in eval mode (`freeze_module`). With `policy`, `freeze_apart` raises before anything is frozen; `freeze_reference` then sets eval mode, which `freeze_apart` leaves alone.
   - The digest hashes the state dict, buffers included, by name, dtype, shape and bytes. It is computed on first use and cached, because hashing a large model costs a full read of its weights. `load_component_state` clears the cache.
   - `component_state()` per mode: `"once"` → `{"digest", "save", "run_id"}`; `"every"` → `{"digest", "save", "state_dict"}`; `"never"` → `{"digest", "save"}`. All are `weights_only`-safe.
   - `check_component_state` returns no problem when the digests match, or when the saved state holds a copy that can be read back with the saved digest. It returns exactly one problem otherwise. The three messages are:

     ```
     malformed saved state: it has no weights digest
     its saved weights cannot be read back: <the OSError or ValueError text>
     the reference weights differ from the ones the checkpoint was trained with (saved digest <12 hex>, live <12 hex>) and the checkpoint holds no copy of them (save='never'): pass the same reference model, or resume with resume_mode='weights_only'
     ```

     The registry prefixes each with the component name inside one `ComponentRestoreError`.
   - `load_component_state` keeps a CPU copy of the weights it replaces, with their digest. When a later component's load fails, the registry loads the pre-call snapshot back. For `"once"` and `"never"` that snapshot holds only the digest, so the copy is what restores the reference. The copy is taken only when the live weights differ from the checkpoint's, which an ordinary resume (same reference) never does.
   - `write_component_files` writes the file the first time a run commits, and again only if the file is gone (the run directory was removed by `overwrite_existing=True`).
4. `src/nnx/__init__.py`:
   1. In the `from . import (...)` module block, add `reference_models,` after `ranking,` (L57).
   2. After `from .quantize import QATLifecycleCallback, qat_train_step_factory, quantize_int8` (L248) add:

      ```python
      from .reference_models import FrozenModel, freeze_reference
      ```
   3. In `__all__`, after `"ResumeStatus",` (L343) add:

      ```python
          # Frozen reference models saved once per run (FEAT-185)
          "reference_models",
          "FrozenModel",
          "freeze_reference",
      ```

   `tests/test_public_api_exports.py` checks exports by subset, so it needs no change.
5. `scripts/docs/api_reference_catalog.txt` §2.7 (L89-L99): after `@api nnx.components.ResumeStatus` add, each entry separated by a blank line:

   ```
   @api nnx.reference_models members=

   @api nnx.reference_models.freeze_reference

   @api nnx.reference_models.FrozenModel
   ```

   `members=` with no names renders the module docstring alone. Then run `uv run python -m scripts.docs.build_api_reference` to regenerate `docs/api.md`; never edit it by hand.
6. `docs/concepts.md` §14.1 (L2089-L2126): insert the following before the paragraph that starts `Sidecars written before component state existed still load.` (L2126):

   ````
   **Frozen reference models.** Preference and RL objectives score the policy against a frozen **reference model**. `nnx.freeze_reference(model, policy=policy)` freezes one: every parameter gets `requires_grad=False` and the net goes to eval mode. With `policy=`, it first refuses a reference that is, lies inside or shares a parameter with the policy's net. `nnx.FrozenModel(model, name="reference", save="once")` makes the reference a component:

   - `save="once"` (the default) writes the weights once per run, to `runs/<run_id>/components/<name>.pt`. Each sidecar stores only their SHA-256 digest and the run id. On a stateful resume, a reference whose weights differ from the saved digest gets the saved weights back from that file. A file that is missing or holds other weights is reported before anything is restored.
   - `save="every"` stores the weights in every sidecar, as the JEPA target encoder does.
   - `save="never"` stores only the digest, so a resume refuses a reference whose weights differ.

   ```python
   import copy
   from nnx import FrozenModel, freeze_reference

   reference = freeze_reference(copy.deepcopy(policy), policy=policy)
   policy.train(params=..., components=[FrozenModel(reference)])
   ```

   An object that is not a component itself, such as an objective, lists the components it owns in a `__nnx_components__` tuple (`nnx.components.NESTED_COMPONENTS`). `train` registers them right after the object. `dpo_objective` and `kto_objective` register their reference this way.
   ````
7. `CHANGELOG.md`, `## [Unreleased]` → `### Added` (L65): add at the end of the list:

   ```
   - **Frozen reference models are checkpointed once per run.** `nnx.freeze_reference(model, *, policy=None)` freezes a reference model and, given the policy, first refuses one that shares parameters with it. `nnx.FrozenModel(model, *, name="reference", save="once")` is a component that writes the reference's weights once per run, to `runs/<run_id>/components/<name>.pt`, and stores only their SHA-256 digest in each checkpoint; a resume restores a changed reference from that file. `save="every"` keeps a copy in every checkpoint and `save="never"` keeps only the digest. An object such as an objective registers the components it owns through `__nnx_components__` (`nnx.components.NESTED_COMPONENTS`).
   ```
8. Create `tests/test_reference_models.py`:

   ```python
   """FEAT-185: frozen reference models, frozen apart from the policy and
   checkpointed once per run."""

   from __future__ import annotations

   import copy
   import glob
   import os
   import warnings
   from dataclasses import replace

   import pytest
   import torch
   from torch.utils.data import DataLoader, TensorDataset

   import nnx
   from nnx import ComponentRegistry, ComponentRestoreError, FrozenModel, NNModel, freeze_reference
   from nnx.nn.enum.activations import Activations
   from nnx.nn.enum.devices import Devices
   from nnx.nn.enum.losses import Losses
   from nnx.nn.enum.nets import Nets
   from nnx.nn.enum.optims import Optims
   from nnx.nn.params.nn_model_params import NNModelParams
   from nnx.nn.params.nn_optim_params import NNOptimParams
   from nnx.nn.params.nn_params import NNParams
   from nnx.nn.params.nn_train_params import NNTrainParams


   def _model(seed: int = 0) -> NNModel:
       torch.manual_seed(seed)
       return NNModel(
           net_params=NNParams(input_dim=4, output_dim=2, hidden_dims=[8], dropout_prob=0.0, activation=Activations.RELU),
           params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
       )


   def _params(n_epochs: int, **changes) -> NNTrainParams:
       torch.manual_seed(0)
       loader = DataLoader(TensorDataset(torch.randn(16, 4), torch.randint(0, 2, (16,))), batch_size=8)
       params = NNTrainParams(
           n_epochs=n_epochs,
           train_loader=loader,
           val_loader=None,
           optim=NNOptimParams(name=Optims.ADAM, max_lr=1e-2, momentum=(0.9, 0.999), weight_decay=0.0),
           overwrite_existing=True,
       )
       return replace(params, **changes)


   def _sidecar_components(run_id: str) -> list[dict]:
       """The component state of every training-state sidecar the run wrote."""
       found = []
       for path in glob.glob(os.path.join("runs", run_id, "**", "*.opt.*"), recursive=True):
           payload = torch.load(path, map_location="cpu", weights_only=True)
           if isinstance(payload, dict) and isinstance(payload.get("components"), dict):
               found.append(payload["components"])
       return found


   def test_freeze_reference_freezes_and_refuses_a_shared_reference():
       policy, reference = _model(), _model(1)
       assert freeze_reference(reference, policy=policy) is reference
       assert not any(p.requires_grad for p in reference.net.parameters()) and not reference.net.training
       assert all(p.requires_grad for p in policy.net.parameters())

       module = torch.nn.Linear(2, 2)
       assert freeze_reference(module) is module and not module.weight.requires_grad

       shared = _model(2)
       with pytest.raises(
           ValueError, match=r"the reference model must not be part of model\.net \(it is model\.net itself\)"
       ):
           freeze_reference(shared, policy=shared)
       assert all(p.requires_grad for p in shared.net.parameters())
       with pytest.raises(TypeError, match="freeze_reference needs model to be an NNModel or a torch.nn.Module, got str"):
           freeze_reference("ref")  # type: ignore[type-var]


   def test_frozen_model_refuses_bad_arguments():
       with pytest.raises(ValueError, match="FrozenModel save must be 'once', 'every' or 'never', got 'always'"):
           FrozenModel(_model(), save="always")  # type: ignore[arg-type]
       with pytest.raises(ValueError, match="slug"):
           FrozenModel(_model(), name="dpo reference")
       with pytest.raises(TypeError, match="FrozenModel needs model to be an NNModel or a torch.nn.Module, got NoneType"):
           FrozenModel(None)  # type: ignore[arg-type]


   def test_save_once_writes_the_weights_once_and_each_sidecar_only_their_digest(tmp_path, monkeypatch):
       monkeypatch.chdir(tmp_path)
       reference = freeze_reference(_model(1))
       frozen = FrozenModel(reference)
       run = _model().train(params=_params(3), components=[frozen])

       files = glob.glob(os.path.join("runs", run.id, "components", "*.pt"))
       assert files == [os.path.join("runs", run.id, "components", "reference.pt")]
       saved = torch.load(files[0], weights_only=True)
       assert saved["digest"] == frozen.digest()
       for key, value in reference.net.state_dict().items():
           assert torch.equal(saved["state_dict"][key], value), key
       sidecars = _sidecar_components(run.id)
       assert len(sidecars) >= 3
       for components in sidecars:
           assert components["reference"]["state"] == {"digest": frozen.digest(), "save": "once", "run_id": run.id}


   def test_save_every_keeps_the_weights_in_every_sidecar_and_never_keeps_none(tmp_path, monkeypatch):
       monkeypatch.chdir(tmp_path)
       every = _model().train(params=_params(2), components=[FrozenModel(_model(1), save="every")])
       assert all("state_dict" in c["reference"]["state"] for c in _sidecar_components(every.id))
       never = _model().train(params=_params(2), components=[FrozenModel(_model(1), save="never")])
       assert all(set(c["reference"]["state"]) == {"digest", "save"} for c in _sidecar_components(never.id))
       assert not os.path.exists(os.path.join("runs", every.id, "components"))
       assert not os.path.exists(os.path.join("runs", never.id, "components"))


   @pytest.mark.parametrize("save", ["once", "every"])
   def test_a_resume_restores_a_changed_reference_from_its_saved_copy(save, tmp_path, monkeypatch):
       monkeypatch.chdir(tmp_path)
       reference = _model(1)
       first = _model().train(params=_params(1), components=[FrozenModel(reference, save=save)])

       drifted = _model(7)  # different weights: the resume puts the saved ones back
       resumed = FrozenModel(drifted, save=save)
       _model().train(params=_params(2, resume_from_run_id=first.id), components=[resumed])
       for key, value in reference.net.state_dict().items():
           assert torch.equal(drifted.net.state_dict()[key], value), key
       assert resumed.digest() == FrozenModel(reference).digest()


   def test_a_changed_reference_with_no_saved_copy_is_refused_before_anything_is_restored(tmp_path, monkeypatch):
       monkeypatch.chdir(tmp_path)
       first = _model().train(params=_params(1), components=[FrozenModel(_model(1), save="never")])
       with pytest.raises(ComponentRestoreError, match="the reference weights differ from the ones the checkpoint"):
           _model().train(
               params=_params(2, resume_from_run_id=first.id), components=[FrozenModel(_model(7), save="never")]
           )
       # The same weights resume.
       _model().train(params=_params(2, resume_from_run_id=first.id), components=[FrozenModel(_model(1), save="never")])


   def test_a_saved_weights_file_that_is_gone_or_altered_is_reported(tmp_path, monkeypatch):
       monkeypatch.chdir(tmp_path)
       first = _model().train(params=_params(1), components=[FrozenModel(_model(1))])
       path = os.path.join("runs", first.id, "components", "reference.pt")
       payload = torch.load(path, weights_only=True)
       payload["state_dict"] = {k: v + 1 for k, v in payload["state_dict"].items()}
       torch.save(payload, path)
       with pytest.raises(
           ComponentRestoreError, match=r"its saved weights cannot be read back: .*reference\.pt holds weights"
       ):
           _model().train(params=_params(2, resume_from_run_id=first.id), components=[FrozenModel(_model(7))])
       os.remove(path)
       with pytest.raises(ComponentRestoreError, match="its saved weights cannot be read back"):
           _model().train(params=_params(2, resume_from_run_id=first.id), components=[FrozenModel(_model(7))])


   def test_an_object_registers_its_nested_components():
       class Owner:  # an objective-like object that is not a component itself
           def __init__(self, reference):
               self.reference = FrozenModel(reference, name="owner.reference")
               self.__nnx_components__ = (self.reference,)

       owner = Owner(_model(1))
       assert ComponentRegistry.discover(owner).names == ("owner.reference",)
       assert ComponentRegistry.discover(None, explicit=[owner.reference]).names == ("owner.reference",)
       assert ComponentRegistry.discover([owner, owner]).names == ("owner.reference",)
       assert nnx.components.NESTED_COMPONENTS == "__nnx_components__"


   def test_frozen_model_is_exported():
       assert nnx.FrozenModel is nnx.reference_models.FrozenModel
       assert nnx.freeze_reference is nnx.reference_models.freeze_reference
       assert {"reference_models", "FrozenModel", "freeze_reference"} <= set(nnx.__all__)
       assert copy.deepcopy(FrozenModel(_model())).name == "reference"


   def test_an_overwritten_run_gets_its_weights_file_again(tmp_path, monkeypatch):
       """overwrite_existing removes runs/<id>/; the same FrozenModel writes its file again."""
       monkeypatch.chdir(tmp_path)
       frozen = FrozenModel(_model(1))
       first = _model().train(params=_params(1), components=[frozen])
       second = _model().train(params=_params(1), components=[frozen])
       assert first.id == second.id
       assert os.path.isfile(os.path.join("runs", second.id, "components", "reference.pt"))


   def test_a_failed_restore_gives_the_reference_its_own_weights_back(tmp_path, monkeypatch):
       """A component restored after the reference fails to load: the restore
       rolls back, and the reference gets its pre-call weights back."""

       class Failing:
           def component_spec(self):
               return nnx.ComponentSpec("test.failing", version=1)

           def component_state(self):
               return {"ok": True}

           def load_component_state(self, state, *, version):
               if self.fail:
                   raise RuntimeError("load failed")

       monkeypatch.chdir(tmp_path)
       failing = Failing()
       failing.fail = False
       first = _model().train(params=_params(1), components=[FrozenModel(_model(1)), failing])

       drifted = _model(7)
       before = {k: v.clone() for k, v in drifted.net.state_dict().items()}
       failing.fail = True
       with warnings.catch_warnings():
           warnings.simplefilter("error", RuntimeWarning)
           with pytest.raises(RuntimeError, match="load failed"):
               _model().train(params=_params(2, resume_from_run_id=first.id), components=[FrozenModel(drifted), failing])
       for key, value in drifted.net.state_dict().items():
           assert torch.equal(value, before[key]), key
   ```

**Worker setup.** Branch from `develop`. `uv sync --frozen --all-extras` installs torch and the test dependencies. The new tests train a 4→8→2 feed-forward model on CPU for 1 to 3 epochs each, in pytest's `tmp_path`.

## Acceptance criteria

- [ ] `freeze_reference` freezes a reference (no parameter requires grad, eval mode), leaves the policy trainable, freezes a plain `torch.nn.Module`, and refuses a reference that is the policy's net before freezing anything. Check: `uv run pytest tests/test_reference_models.py -k test_freeze_reference_freezes_and_refuses_a_shared_reference -q`
- [ ] `FrozenModel` refuses `save="always"`, a name that is not a slug, and `None`, with the messages of the Proposal. Check: `uv run pytest tests/test_reference_models.py -k test_frozen_model_refuses_bad_arguments -q`
- [ ] With `save="once"`, a 3-epoch run writes exactly one file, `runs/<id>/components/reference.pt`, holding the reference's weights and digest, and every sidecar's component state is `{"digest", "save": "once", "run_id"}`. Check: `uv run pytest tests/test_reference_models.py -k test_save_once_writes_the_weights_once -q`
- [ ] With `save="every"` every sidecar holds the weights; with `save="never"` none does; neither writes a `components/` directory. Check: `uv run pytest tests/test_reference_models.py -k test_save_every_keeps_the_weights -q`
- [ ] A resume with a reference whose weights differ restores the saved weights, for `"once"` and for `"every"`. Check: `uv run pytest tests/test_reference_models.py -k test_a_resume_restores_a_changed_reference -q`
- [ ] With `save="never"`, a resume with different weights raises `ComponentRestoreError` naming the digests, and a resume with the same weights trains. Check: `uv run pytest tests/test_reference_models.py -k test_a_changed_reference_with_no_saved_copy -q`
- [ ] A weights file that was altered or deleted is reported as `its saved weights cannot be read back` before anything is restored. Check: `uv run pytest tests/test_reference_models.py -k test_a_saved_weights_file_that_is_gone_or_altered -q`
- [ ] An object that is not a component registers the components in its `__nnx_components__` once, also when the same component is passed explicitly or the object twice. Check: `uv run pytest tests/test_reference_models.py -k test_an_object_registers_its_nested_components -q`
- [ ] `nnx.FrozenModel`, `nnx.freeze_reference` and `nnx.reference_models` are exported, and a `FrozenModel` survives `copy.deepcopy`. Check: `uv run pytest tests/test_reference_models.py -k test_frozen_model_is_exported -q`
- [ ] A second run with `overwrite_existing=True` and the same `FrozenModel` writes its weights file again. Check: `uv run pytest tests/test_reference_models.py -k test_an_overwritten_run_gets_its_weights_file_again -q`
- [ ] When a component restored after the reference fails to load, the reference gets its pre-call weights back and no rollback warning is raised. Check: `uv run pytest tests/test_reference_models.py -k test_a_failed_restore_gives_the_reference_its_own_weights_back -q`
- [ ] The new tests fail on `develop` before the change (`ImportError: cannot import name 'FrozenModel' from 'nnx'`). Check: `uv run pytest tests/test_reference_models.py -q`
- [ ] The component, resume and trainer suites still pass. Check: `uv run pytest tests/test_component_registry.py tests/test_train_integration.py tests/test_trainer.py tests/test_run_bundles.py tests/test_public_api_exports.py -q`
- [ ] The catalog lists the module, the function and the class, and `docs/api.md` is regenerated. Check: `grep -c "@api nnx.reference_models" scripts/docs/api_reference_catalog.txt` prints `3` and `uv run python -m scripts.docs.build_api_reference --check` passes
- [ ] `docs/concepts.md` §14.1 has the paragraph. Check: `grep -c "^\*\*Frozen reference models.\*\*" docs/concepts.md` prints `1`
- [ ] The CHANGELOG has the `### Added` bullet. Check: `grep -c "Frozen reference models are checkpointed once per run" CHANGELOG.md` prints `1`
- [ ] `uv run ruff check src/ tests/ examples/ scripts/` and `uv run ruff format --check src/ tests/ examples/ scripts/` pass. Check: `uv run ruff check src/ tests/ examples/ scripts/ && uv run ruff format --check src/ tests/ examples/ scripts/`
- [ ] `uv run pyright --warnings` passes. Check: `uv run pyright --warnings`
- [ ] The docs build passes. Check: `uv run python -m scripts.docs.build_docs --check`

## Evidence

| Location | What it shows |
|---|---|
| [components.py L265-L280](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/components.py#L265-L280) | `discover` registers only sources that are components themselves. |
| [components.py L394-L429](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/components.py#L394-L429) | `restore` rolls back with each component's pre-call `component_state()` snapshot. |
| [nn_model.py L5545-L5547](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L5545-L5547) | The objective is a `discover` source. |
| [nn_model.py L6730-L6751](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L6730-L6751) | `_commit_epoch`: history, then the checkpoints with `components=registry.collect()`. |
| [nn_model.py L6132-L6154](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L6132-L6154) | `_save_final_last`: the writer-only return and the final collect. |
| [_step_helpers.py L157-L188](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/_step_helpers.py#L157-L188) | `freeze_module` and `freeze_apart`, private today. |
| [dpo.py L160](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/paradigms/dpo.py#L160) | The DPO factory freezes its reference and saves nothing for it. |
| [jepa.py L502-L538](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/paradigms/jepa.py#L502-L538) | The JEPA target encoder: a component whose full weights go into every sidecar (they change every step). |
| [nn_run.py L1163-L1184](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/params/nn_run.py#L1163-L1184) | `overwrite_existing` removes the run directory. |
| [nn_checkpoint.py L317](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/params/nn_checkpoint.py#L317) | `_atomic_torch_save`. |
| [01_grpo.py](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/post_a/01_grpo.py) | L166-L178: the hand-written `FrozenModelState`; L289: passed through `components=`. |
| [01_grpo.out](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/post_a/01_grpo.out) | Line 8: the reference in 8 sidecar files; line 9: the reference unchanged and frozen after training. |
| [nnx_mapping_posttraining_a.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_posttraining_a.md) | Q12, P-AMP-PARADIGMS A1-A2: the proposed freeze and `FrozenModel`. |
| [roadmap report](https://github.com/thekaveh/NNx/blob/173f95b/reports/NNx%20research%20and%20ecosystem%20roadmap.md) | The roadmap study: objective-form paradigms with a frozen reference saved once per run. |

## Scope

**In:** `NESTED_COMPONENTS`, nested registration and `write_files` in `components.py`; the two `write_files` calls in `nn_model.py`; `src/nnx/reference_models.py`; the exports; the catalog entries; the `docs/concepts.md` paragraph; the CHANGELOG bullet; `tests/test_reference_models.py`.

**Out:**
- Using the component in the DPO factory: `dpo_train_step_factory` stays as it is. `dpo_objective` (FEAT-181), `kto_objective` (FEAT-182) and the GRPO objective (FEAT-186) use it.
- Run bundles (`nnx.bundles`): a bundle stores the digest and the run id, not the `components/` file. Resuming a bundle with the same reference reads no file; with a different one it reports the missing file. Use `save="every"` for a run you will bundle.
- Sharing one weights file across runs, or a reference log-prob cache.
- A LoRA policy's "adapters disabled" reference (FEAT-183).

## Dependencies

**Blocked by:** none.

**Blocks:** FEAT-181, FEAT-182, FEAT-186. FEAT-186 uses `freeze_reference(ref_model, policy=model)` in its `check_run` and `FrozenModel(ref_model, name="grpo.reference")` in its `__nnx_components__`, as FEAT-181 does with `"dpo.reference"`. FEAT-187, blocked through FEAT-186, holds its teacher in `FrozenModel(teacher, name="onpolicy_distill.teacher")`.

**Related:** none on the board.
