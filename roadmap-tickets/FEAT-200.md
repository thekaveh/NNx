---
id: FEAT-200
title: "[FEAT-200] Add model merging: task arithmetic, TIES and DARE"
labels: ["enhancement", "area: model-transforms", "priority: P3", "roadmap: 2026-12-03"]
sources: ["PB Q14 P-MERGE", "PB Q10", "code/post_b/15_merge.py", "code/post_b/15_merge.out"]
depends_on: []
related_issues: [241, 227, 509, 923]
status: READY
---

**Category:** Model transforms · **Priority:** P3 · **Size:** L · **Evidence:** read at `747ac31` (develop); re-checked at `a237f15`; measured in the roadmap study at `5235014`

## Summary

FEAT-200: Add `nnx.merge.merge(base, finetuned, *, method="task_arithmetic", weights, density=1.0, seed=0)`. It merges models fine-tuned from one base by task arithmetic, magnitude trimming, TIES, DARE-linear or DARE-TIES, and returns a copy of the base holding the merged weights. It refuses fine-tunes of another class, architecture, task, state layout or tokenizer, and models that carry recorded transforms. The merged model carries a `MergeRecord` (method, arguments, and the weight digests of the base and each fine-tune) in a new `NNModel.merge_record` attribute. `ExperimentManifest.for_model` records it as `model["merge"]`, `save_pretrained` writes it to `config.json`, and `from_pretrained` restores it.

## Context

**What happens today.** NNx has no merge API. The roadmap study merged three NNx fine-tunes with raw state-dict arithmetic and loaded the result into a fresh model ([`code/post_b/15_merge.py` L180-L197](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/post_b/15_merge.py#L180-L197)), then printed what NNx recorded about the merged model ([`15_merge.out` L1-L15](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/post_b/15_merge.out#L1-L15)):

```
[reference test] TIES of 3 identical fine-tunes, density 1, w=0.333 returns the fine-tune: False
[reference test] TIES of 3 identical fine-tunes, density 1, w=1.000 returns the fine-tune: True
[base (mix, 3 epochs)        ] animals  20.280  sums  19.215  things  12.980  | mean  17.491
[expert things               ] animals  73.431  sums  94.810  things   2.285  | mean  56.842
[uniform average (soup)      ] animals  10.563  sums  11.003  things   5.293  | mean   8.953
[TIES d=0.2 w=1              ] animals   7.428  sums  13.977  things   6.022  | mean   9.142
[DARE-linear d=0.5 w=1/3     ] animals  11.063  sums  11.617  things   5.358  | mean   9.346
[NNx save_pretrained -> from_pretrained, TIES] max|state diff| 0.0e+00
[lineage NNx records] experts: NNTrainParams(parent_run_id=base) on their runs; merged model: no run, no parents, no merge recipe; Hub config.json keys ['net_params', 'params', 'tokenizer', 'transforms'], transforms []
```

(Lines 1-3, 6-7, 10-11 and 13-14 of the file; the numbers are per-domain validation perplexity.) The Hub writer records only `params`, `transforms` and `net_params` ([`nn/nn_model.py` L4924-L4930](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L4924-L4930)):

```python
        config: dict[str, Any] = {
            "params": self.params.state(),
            "transforms": [transform.state() for transform in self._topology_transforms],
        }
        if self.net_params is not None:
            # A registered ModelSpec is fully described by `params.net`.
            config["net_params"] = self.net_params.state()
```

**Why it matters.** In the study every merge beat every single expert on mean perplexity: the uniform soup reached 8.95 and TIES at density 0.2 reached 9.14, against 56.84 for the best expert. But the raw arithmetic checks nothing: a fine-tune of another architecture, label order or tokenizer merges silently into nonsense. The merged model also records nothing about where it came from, so its provenance manifest and Hub artifact are indistinguishable from an untouched base with the same params. The study also found that TIES weights are easy to misread (PB Q10): with the weights `peft` uses, `w = 1/3` on three copies of one fine-tune does **not** give that fine-tune back; `w = 1` does (lines 1-2 above).

**History.**
- #241 (FEAT-019, closed) added `ExperimentManifest`. `for_model` already folds the recorded transformation recipe into `model` ([`provenance.py` L439-L444](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/provenance.py#L439-L444)); this ticket adds the merge record the same way.
- #227 (FIX-017, closed) made `quantize_int8` return `copy.copy(model)` with only `net` replaced, so a `GenerativeNNModel` keeps its tokenizer and a subclass keeps its overrides ([`quantize/ptq.py` L98-L121](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/quantize/ptq.py#L98-L121)). `merge` builds its result the same way.
- #509 (FIX-042, closed) settled which recorded transforms `save_pretrained` can replay. `merge` refuses every model with recorded transforms, so a merged model never carries one.
- #923 (FEAT-074, open) moves the resume machinery out of `nn_model.py`. It does not touch the four places step 2 edits; it lands first, so find them by the quoted text, not the line numbers.
- FEAT-095 (#944, open, P3) and FEAT-076 (#925, open, P3) land before this ticket: FEAT-095 deletes `nn_model.py`'s `if TYPE_CHECKING:` block, and FEAT-076 moves the Hub save and load bodies into `src/nnx/nn/_hub.py`. Step 2 is written against the code they leave.
- Training runs already record lineage through `NNTrainParams.parent_run_id` ([`nn_train_params.py` L61-L82](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/params/nn_train_params.py#L61-L82)); the study's experts used it. A merge has several parents and no run, so it needs its own record.

**Background for the worker.**
- *Task vector*: a fine-tune's weights minus the base's weights, tensor by tensor. Adding a scaled task vector to the base moves it toward the fine-tune. Ilharco et al., "Editing Models with Task Arithmetic" (2023, arXiv:2212.04089). *Task arithmetic* adds the weighted sum of several task vectors.
- *Model soup*: the uniform average of fine-tunes of one base. Wortsman et al., "Model soups" (2022, arXiv:2203.05482). It is task arithmetic with every weight `1/n`.
- *Magnitude trimming*: keep each task vector's `density` fraction of largest-magnitude entries and zero the rest (`peft` calls the summed form `magnitude_prune`).
- *TIES-Merging*: Yadav et al., "TIES-Merging: Resolving Interference When Merging Models" (2023, arXiv:2306.01708). Trim each task vector as above; for each entry, elect the sign of the sum over models; average only the entries whose sign agrees with the elected one (a "disjoint mean"), so opposite updates do not cancel.
- *DARE*: Yu et al., "Language Models are Super Mario: Absorbing Abilities from Homologous Models as a Free Lunch" (2024, arXiv:2311.03099). Keep each entry with probability `density` and divide the kept ones by `density`, so the expected task vector is unchanged. `dare_linear` then sums; `dare_ties` then elects signs as TIES does.
- *Weight semantics*: this ticket follows `peft`'s `LoraModel.add_weighted_adapter` (huggingface/peft), which multiplies each task vector by its weight **before** the sign election and disjoint mean. For `ties` and `dare_ties`, weights of 1 therefore keep the fine-tunes' scale, and weights of `1/n` shrink the merge `n` times. For the summing methods, weights of `1/n` give the uniform average.
- *Weight digest*: `nnx.benchmarking._weights_digest(net)` hashes every state-dict entry's name, dtype, shape and bytes into one SHA-256 hex string ([`benchmarking.py` L95-L152](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/benchmarking.py#L95-L152)). The record names the base and each fine-tune by it, as `"sha256:<hex>"`.
- *Hub mixin injection*: `huggingface_hub`'s `from_pretrained` copies only the `config.json` keys that name a constructor parameter into the call ([`nn_model.py` L5005-L5010](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L5005-L5010) explains NNx's handling). `NNModel.__init__` takes `net_params`, `params`, `module` and `batch_adapter`, and `GenerativeNNModel.__init__` takes `tokenizer`; neither takes `**kwargs`. A new `"merge"` key is therefore never injected, and `_from_pretrained` reads it itself. `test_the_record_reaches_the_manifest_and_survives_the_hub_round_trip` covers this.
- *Reference implementation*: the study's core, "`cores/c12_merge.py` (verbatim)" ([`15_merge.py` L107-L139](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/post_b/15_merge.py#L107-L139)). Step 1's `_trim`, `_drop` and `_merged` are that core with three changes: the trim mask is built on the tensor's device, the DARE draw is made on the CPU in float32 and moved to the tensor's device (so a seed gives the same merge on every device), and the arithmetic runs in float32 and is cast back to the base's dtype. For float32 CPU tensors the result is identical bit for bit, which `test_every_method_matches_the_study_core_bit_for_bit` checks against a verbatim copy of the core.

**Proposal.**

1. **New file `src/nnx/merge.py`**, with exactly this content:

   ```python
   """Model merging: task arithmetic, TIES and DARE.

   :func:`merge` builds one model from a base model and models fine-tuned from
   it, and records how in a :class:`MergeRecord`.
   """

   from __future__ import annotations

   import math
   import numbers
   import re
   from collections.abc import Mapping, Sequence
   from copy import copy, deepcopy
   from dataclasses import dataclass
   from typing import Any, Optional, TypeVar, cast

   import torch

   from .benchmarking import _weights_digest
   from .nn.nn_model import NNModel

   __all__ = ["METHODS", "MergeRecord", "merge"]

   METHODS = ("task_arithmetic", "magnitude", "ties", "dare_linear", "dare_ties")
   _TRIMMED = frozenset({"magnitude", "ties"})
   _DROPPED = frozenset({"dare_linear", "dare_ties"})
   _ELECTED = frozenset({"ties", "dare_ties"})
   _RECORD_KEYS = frozenset({"method", "weights", "density", "seed", "base", "parents"})
   _DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
   _SHOWN = 5  # how many mismatched state entries a refusal names

   _M = TypeVar("_M", bound=NNModel)


   @dataclass(frozen=True)
   class MergeRecord:
       """How :func:`merge` built a model's weights.

       ``method``, ``weights`` and ``density`` are the call's arguments;
       ``seed`` is the call's seed for the DARE methods and ``None`` for the
       others, which draw nothing. ``base`` and ``parents`` are the SHA-256
       digests (``"sha256:<hex>"``) of the base's and each fine-tune's weights
       before the merge, in the order they were passed."""

       method: str
       weights: tuple[float, ...]
       density: float
       seed: Optional[int]
       base: str
       parents: tuple[str, ...]

       def state(self) -> dict[str, Any]:
           """The record as JSON-like data (``config.json``'s ``"merge"``)."""
           return {
               "method": self.method,
               "weights": list(self.weights),
               "density": self.density,
               "seed": self.seed,
               "base": self.base,
               "parents": list(self.parents),
           }

       @classmethod
       def from_state(cls, state: Any) -> MergeRecord:
           """The record :meth:`state` wrote. Anything else raises ``ValueError``."""
           if not isinstance(state, Mapping) or set(state) != _RECORD_KEYS:
               raise ValueError(f"a merge record is a mapping with exactly the keys {sorted(_RECORD_KEYS)}, got {state!r}")
           parents, seed = state["parents"], state["seed"]
           if not isinstance(parents, list):
               raise ValueError(f"a merge record's parents are a list of digests, got {parents!r}")
           if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
               raise ValueError(f"a merge record's seed is an int or null, got {seed!r}")
           method, weights, density = _arguments(state["method"], state["weights"], state["density"], len(parents))
           return cls(
               method=method,
               weights=weights,
               density=density,
               seed=seed,
               base=_digest_text(state["base"]),
               parents=tuple(_digest_text(parent) for parent in parents),
           )


   def _digest_text(value: Any) -> str:
       if not isinstance(value, str) or _DIGEST.fullmatch(value) is None:
           raise ValueError(f"a merge record names weights by 'sha256:' and 64 hex digits, got {value!r}")
       return value


   def _arguments(method: Any, weights: Any, density: Any, count: int) -> tuple[str, tuple[float, ...], float]:
       """``method``, ``weights`` and ``density``, checked for ``count`` fine-tunes."""
       if method not in METHODS:
           raise ValueError(f"method must be one of {METHODS}, got {method!r}")
       if isinstance(weights, (str, bytes)) or not isinstance(weights, Sequence):
           raise ValueError(f"weights must be a sequence of numbers, got {weights!r}")
       if len(weights) != count:
           raise ValueError(f"weights has {len(weights)} entries for {count} fine-tuned models; pass one per model")
       if not all(isinstance(w, numbers.Real) and not isinstance(w, bool) and math.isfinite(w) for w in weights):
           raise ValueError(f"weights must be finite numbers, got {list(weights)!r}")
       if isinstance(density, bool) or not isinstance(density, numbers.Real) or not 0.0 < float(density) <= 1.0:
           raise ValueError(f"density must be in (0, 1], got {density!r}")
       if method == "task_arithmetic" and density != 1.0:
           raise ValueError(f"task_arithmetic keeps whole task vectors, so it takes density=1.0, got {density!r}")
       return method, tuple(float(w) for w in weights), float(density)


   def _trim(delta: torch.Tensor, density: float) -> torch.Tensor:
       """``delta`` with all but its ``density`` fraction of largest-magnitude entries zeroed."""
       keep = int(density * delta.numel())
       mask = torch.zeros(delta.numel(), dtype=delta.dtype, device=delta.device)
       mask[delta.abs().reshape(-1).topk(keep).indices] = 1.0
       return delta * mask.reshape(delta.shape)


   def _drop(delta: torch.Tensor, density: float, generator: torch.Generator) -> torch.Tensor:
       """``delta`` with each entry kept with probability ``density`` and rescaled by ``1 / density``.
       The draw is made on the CPU, so a seed gives the same masks on every device."""
       keep = torch.bernoulli(torch.full(delta.shape, density, dtype=torch.float32), generator=generator)
       return delta * keep.to(delta.device) / density


   def _merged(
       base: torch.Tensor,
       finetuned: list[torch.Tensor],
       weights: tuple[float, ...],
       method: str,
       density: float,
       generator: torch.Generator,
   ) -> torch.Tensor:
       """One merged tensor, computed in float32 and returned in ``base``'s dtype."""
       origin = base.detach().float()
       deltas = [tensor.detach().to(origin.device, torch.float32) - origin for tensor in finetuned]
       if method in _TRIMMED:
           deltas = [_trim(delta, density) for delta in deltas]
       elif method in _DROPPED:
           deltas = [_drop(delta, density, generator) for delta in deltas]
       scale = torch.tensor(weights, dtype=torch.float32, device=origin.device).view(-1, *([1] * origin.dim()))
       stacked = torch.stack(deltas) * scale
       if method in _ELECTED:
           sign = torch.where(stacked.sum(0) >= 0, 1.0, -1.0)
           agree = (stacked.sign() == sign).float()
           combined = (stacked * agree).sum(0) / agree.sum(0).clamp(min=1.0)
       else:
           combined = stacked.sum(0)
       return (origin + combined).to(base.dtype)


   def _tokenizer_text(model: NNModel) -> Optional[str]:
       tokenizer = getattr(model, "tokenizer", None)
       return None if tokenizer is None else cast(Any, tokenizer).tokenizer.to_str()


   def _mismatch(base: NNModel, other: NNModel) -> Optional[str]:
       """Why ``other`` cannot be merged with ``base``, or ``None``."""
       if other.params.net != base.params.net:
           return f"is built from {other.params.net}, the base from {base.params.net}"
       ours, theirs = (None if p is None else p.state() for p in (base.net_params, other.net_params))
       if ours != theirs:
           return "has other net_params than the base"
       ours, theirs = (None if t is None else t.state() for t in (base.params.task, other.params.task))
       if ours != theirs:
           return "declares another task than the base"
       left, right = base.net.state_dict(), other.net.state_dict()
       differ = [name for name in left if name not in right or right[name].shape != left[name].shape]
       differ += [name for name in right if name not in left]
       if differ:
           return f"has {len(differ)} state entries whose name or shape the base does not share: {differ[:_SHOWN]}"
       texts = (_tokenizer_text(base), _tokenizer_text(other))
       if None not in texts and texts[0] != texts[1]:
           return "has another tokenizer than the base"
       return None


   def merge(
       base: _M,
       finetuned: Sequence[NNModel],
       *,
       method: str = "task_arithmetic",
       weights: Sequence[float],
       density: float = 1.0,
       seed: int = 0,
   ) -> _M:
       """Merge models fine-tuned from ``base`` into one model.

       A fine-tune's *task vector* is its weights minus the base's weights
       (Ilharco et al., 2023). Each task vector is multiplied by its entry of
       ``weights``, and the scaled vectors are combined:

       - ``"task_arithmetic"`` sums them;
       - ``"magnitude"`` keeps each vector's ``density`` fraction of
         largest-magnitude entries, then sums;
       - ``"ties"`` keeps the largest-magnitude entries as ``"magnitude"``
         does, elects one sign per entry and averages the entries that agree
         with it (TIES-Merging, Yadav et al., 2023);
       - ``"dare_linear"`` keeps each entry with probability ``density``,
         rescaled by ``1 / density``, then sums (DARE, Yu et al., 2024);
       - ``"dare_ties"`` drops entries as ``"dare_linear"`` does, then elects
         signs as ``"ties"`` does.

       The merged weights are the base's plus the combined vector. ``weights``
       scale the task vectors before they are combined, as ``peft``'s
       ``add_weighted_adapter`` applies them. ``"ties"`` and ``"dare_ties"``
       average the agreeing entries after that scaling, so weights of ``1``
       merge copies of one fine-tune back into that fine-tune, and weights of
       ``1/n`` shrink the result ``n`` times. The other methods sum, so
       weights of ``1/n`` give the uniform average of the fine-tunes (a model
       soup).

       ``finetuned`` holds one or more models of ``base``'s class, descriptor,
       ``net_params``, task and state names and shapes; where both carry a
       tokenizer, it must match too. ``weights`` holds one finite number per
       fine-tune. ``density`` in ``(0, 1]`` is the fraction of each task
       vector that ``"magnitude"``, ``"ties"`` and the DARE methods keep
       (``"task_arithmetic"`` takes only ``1.0``). ``seed`` seeds the DARE
       methods' draws, which are made on the CPU so a seed gives the same
       merge on every device; the other methods draw nothing.

       Returns a copy of ``base`` (same class, same ``params``, its tokenizer)
       whose net is a deep copy holding the merged weights, with
       ``merge_record`` set to a :class:`MergeRecord`.
       :meth:`nnx.provenance.ExperimentManifest.for_model` and
       ``save_pretrained`` carry the record, and ``from_pretrained`` restores
       it. Floating-point tensors are merged in float32 and stored in the
       base's dtype; other tensors keep the base's values. A tied weight is
       merged once. The inputs are never modified.

       Raises ``TypeError`` for a base or fine-tune that is not an
       :class:`~nnx.NNModel`, a ``finetuned`` that is not a sequence, or a
       fine-tune of another class, and ``ValueError`` for an empty
       ``finetuned``, a bad ``method``, ``weights``, ``density`` or ``seed``, a
       model that carries recorded transforms (``nnx.transforms`` recipes, a
       QAT conversion), or a fine-tune whose descriptor, ``net_params``, task,
       state names and shapes or tokenizer differ from the base's. Nothing is
       built before every check has passed."""
       if not isinstance(base, NNModel):
           raise TypeError(f"base must be an NNModel, got {type(base).__name__}")
       if isinstance(finetuned, (str, bytes)) or not isinstance(finetuned, Sequence):
           raise TypeError(f"finetuned must be a sequence of NNModels, got {type(finetuned).__name__}")
       if not finetuned:
           raise ValueError("finetuned is empty; pass at least one model fine-tuned from base")
       for index, model in enumerate(finetuned):
           if type(model) is not type(base):
               raise TypeError(f"finetuned[{index}] is a {type(model).__name__}, the base a {type(base).__name__}")
       method, scales, density = _arguments(method, weights, density, len(finetuned))
       if isinstance(seed, bool) or not isinstance(seed, int):
           raise ValueError(f"seed must be an int, got {seed!r}")
       for who, model in (("the base", base), *((f"finetuned[{i}]", m) for i, m in enumerate(finetuned))):
           if model._topology_transforms:
               names = [transform.name for transform in model._topology_transforms]
               raise ValueError(
                   f"{who} carries the recorded transforms {names}; merge the models before transforming them"
               )
       for index, model in enumerate(finetuned):
           problem = _mismatch(base, model)
           if problem is not None:
               raise ValueError(f"finetuned[{index}] {problem}; merge models fine-tuned from one base")

       record = MergeRecord(
           method=method,
           weights=scales,
           density=density,
           seed=seed if method in _DROPPED else None,
           base=f"sha256:{_weights_digest(base.net)}",
           parents=tuple(f"sha256:{_weights_digest(model.net)}" for model in finetuned),
       )
       # A sibling of the caller's own class, as quantize_int8 builds one:
       # copy.copy keeps the subtype, params and tokenizer; only net is new.
       # Reading params first takes a materialized lazy module's descriptor
       # afresh on the original, so both share that one (#562).
       _ = base.params
       out = copy(base)
       out.net = deepcopy(base.net)
       origin = base.net.state_dict()
       states = [model.net.state_dict() for model in finetuned]
       generator = torch.Generator().manual_seed(seed)
       seen: set[int] = set()
       with torch.no_grad():
           # keep_vars yields the copy's own tensors; a tied weight appears under
           # every name that shares it and is merged once.
           for name, tensor in out.net.state_dict(keep_vars=True).items():
               if id(tensor) in seen or not tensor.is_floating_point():
                   continue
               seen.add(id(tensor))
               tensor.copy_(_merged(origin[name], [state[name] for state in states], scales, method, density, generator))
       out.merge_record = record
       return out
   ```

   The refusals, verbatim:
   - `base must be an NNModel, got {type}` (`TypeError`);
   - `finetuned must be a sequence of NNModels, got {type}` (`TypeError`; a single model or a string is refused);
   - `finetuned is empty; pass at least one model fine-tuned from base` (`ValueError`);
   - `finetuned[{i}] is a {type}, the base a {type}` (`TypeError`; the classes must be identical);
   - `method must be one of ('task_arithmetic', 'magnitude', 'ties', 'dare_linear', 'dare_ties'), got {method!r}` (`ValueError`);
   - `weights must be a sequence of numbers, got {weights!r}`, `weights has {n} entries for {m} fine-tuned models; pass one per model` and `weights must be finite numbers, got {list!r}` (`ValueError`);
   - `density must be in (0, 1], got {density!r}` and `task_arithmetic keeps whole task vectors, so it takes density=1.0, got {density!r}` (`ValueError`);
   - `seed must be an int, got {seed!r}` (`ValueError`);
   - `{who} carries the recorded transforms {names}; merge the models before transforming them` (`ValueError`; `{who}` is `the base` or `finetuned[{i}]`);
   - `finetuned[{i}] {problem}; merge models fine-tuned from one base` (`ValueError`), where `{problem}` is one of `is built from {net}, the base from {net}`, `has other net_params than the base`, `declares another task than the base`, `has {n} state entries whose name or shape the base does not share: {first five names}`, `has another tokenizer than the base`.

   `MergeRecord.from_state` raises `ValueError` with `a merge record is a mapping with exactly the keys [...]`, `a merge record's parents are a list of digests, got ...`, `a merge record's seed is an int or null, got ...`, `a merge record names weights by 'sha256:' and 64 hex digits, got ...`, or one of the `method`, `weights` and `density` messages above.

2. **`src/nnx/nn/nn_model.py` and `src/nnx/nn/_hub.py`**, four edits, against the code FEAT-095 (#944) and FEAT-076 (#925) leave. FEAT-095 deletes `nn_model.py`'s `if TYPE_CHECKING:` block and removes `TYPE_CHECKING` from its `from typing import ...` line; FEAT-076 moves the bodies of `NNModel._save_pretrained` and `NNModel._from_pretrained` into `_hub.write_pretrained(model, save_directory)` and `_hub.from_pretrained(cls, ...)`, with `self` renamed to `model`, and leaves one-statement delegations in `nn_model.py` (its test checks that they stay one statement).
   1. In `nn_model.py`, add `TYPE_CHECKING` as the first name of the `from typing import ...` line ([L21](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L21) at `a237f15`), and directly above the comment line `# HuggingFace Hub integration — the mixin is OPTIONAL. We only import it` (where FEAT-095 deleted the old block, [L151-L154](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L151-L154) at `a237f15`) add this block, followed by two blank lines:

      ```python
      if TYPE_CHECKING:
          from ..merge import MergeRecord
      ```

      The import must stay under `TYPE_CHECKING`: `nnx.merge` imports `nnx.nn.nn_model` at module top, so a runtime import here would be circular. `nn_model.py` starts with `from __future__ import annotations`, so the annotation in edit 2 is never evaluated at runtime.

   2. In the `NNModel` class body, after `_ddp_session: Optional[Any] = None` ([L4006](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L4006) at `a237f15`), add:

      ```python
          # FEAT-200: how nnx.merge.merge built this model's weights; None for a
          # model it did not build. save_pretrained writes it to config.json.
          merge_record: Optional[MergeRecord] = None
      ```

   3. In `_hub.write_pretrained` (`src/nnx/nn/_hub.py`), right after the `config` dict literal closes (the `}` after `"transforms": [transform.state() for transform in model._topology_transforms],`; [L4927](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L4927) of `NNModel._save_pretrained` at `a237f15`), before `if model.net_params is not None:`, add:

      ```python
          if model.merge_record is not None:
              config["merge"] = model.merge_record.state()
      ```

   4. In `_hub.from_pretrained` (`src/nnx/nn/_hub.py`), after `transforms = tuple(NNCheckpointTransform.from_state(item) for item in config.get("transforms", []))` ([L5119](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L5119) of `NNModel._from_pretrained` at `a237f15`), add:

      ```python
          # FEAT-200: a merged model's record, checked before anything is built.
          merge_record = None
          if config.get("merge") is not None:
              from ..merge import MergeRecord

              merge_record = MergeRecord.from_state(config["merge"])
      ```

      and after `model._topology_transforms = _canonical_transforms(transforms)` ([L5129](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L5129) at `a237f15`) add:

      ```python
          model.merge_record = merge_record
      ```

      The import stays function-local: `nnx.merge` imports `nnx.nn.nn_model`, which imports `_hub` at module top, so a module-level import in `_hub.py` would be circular. Do not edit the `_save_pretrained` / `_from_pretrained` delegations left in `nn_model.py`.

3. **`src/nnx/provenance.py`**, `ExperimentManifest.for_model`.
   1. In the docstring, replace `recorded transformation recipe when it has one, and — when given — the training configuration` ([L425](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/provenance.py#L425)) with these two lines:

      ```
              recorded transformation recipe when it has one, the merge record of a model
              :func:`nnx.merge.merge` built (``model["merge"]``), and — when given — the training configuration
      ```

   2. After `model_state["transforms"] = [transform.state() for transform in recipe]` ([L444](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/provenance.py#L444)), add, at the indentation of the `if recipe:` line:

      ```python
              merge_record = getattr(model, "merge_record", None)
              if merge_record is not None:
                  # FEAT-200: how nnx.merge.merge built the weights is part of the model.
                  model_state["merge"] = merge_record.state()
      ```

      `getattr` keeps `for_model` working on the duck-typed models it accepts today. A model without a record gets no `"merge"` key, so every existing manifest fingerprint is unchanged.

4. **`src/nnx/__init__.py`.** Add `merge,` between `lm_tasks,` and `models,` in the `from . import (...)` block ([L46](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/__init__.py#L46)). In `__all__`, after `"prune",` ([L582](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/__init__.py#L582)), add:

   ```python
       # Model merging: task arithmetic, TIES and DARE (FEAT-200)
       "merge",
   ```

   `nnx.merge` is the module, as `nnx.prune` and `nnx.quantize` are; the function is `nnx.merge.merge`. Do not export the function at top level.

5. **Tests.**
   1. New file `tests/test_merge.py`, with exactly this content (32 test items):

      ```python
      """FEAT-200: nnx.merge.merge (task arithmetic, TIES, DARE) and its merge record."""

      from __future__ import annotations

      import json
      import math
      from typing import Optional

      import pytest
      import torch

      from nnx import (
          Activations,
          Devices,
          GenerativeNNModel,
          Losses,
          Nets,
          NNModel,
          NNModelParams,
          NNParams,
          NNTransformerParams,
          TaskSpec,
      )
      from nnx.benchmarking import _weights_digest
      from nnx.merge import METHODS, MergeRecord, merge
      from nnx.provenance import ExperimentManifest
      from nnx.transforms import TransformRecipe, lora


      # ---- the roadmap study's merge core (15_merge.py), verbatim
      def _trim_topk(t, density):
          k = int(density * t.numel())
          mask = torch.zeros(t.numel(), dtype=t.dtype)
          mask[t.abs().reshape(-1).topk(k).indices] = 1
          return t * mask.reshape(t.shape)


      def _dare(t, density, generator=None):
          keep = torch.bernoulli(torch.full_like(t, density), generator=generator)
          return t * keep / density


      def merge_tensor(base, finetuned, weights, method="ties", density=0.5, generator=None):
          taus = [ft - base for ft in finetuned]
          if method in ("ties", "magnitude"):
              taus = [_trim_topk(t, density) for t in taus]
          elif method in ("dare_linear", "dare_ties"):
              taus = [_dare(t, density, generator) for t in taus]
          T = torch.stack(taus) * torch.tensor(weights, dtype=base.dtype).view(-1, *[1] * base.dim())
          if method in ("ties", "dare_ties"):
              sign = torch.where(T.sum(0) >= 0, 1.0, -1.0)
              agree = (T.sign() == sign).to(T.dtype)
              merged = (T * agree).sum(0) / agree.sum(0).clamp(min=1.0)
          else:
              merged = T.sum(0)
          return base + merged


      # ---- end of the study core


      def _mlp(*, hidden: int = 16, task: Optional[TaskSpec] = None) -> NNModel:
          torch.manual_seed(0)
          return NNModel(
              net_params=NNParams(
                  input_dim=8, output_dim=3, hidden_dims=[hidden], dropout_prob=0.0, activation=Activations.RELU
              ),
              params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY, task=task),
          )


      def _finetune(base: NNModel, seed: int, scale: float = 0.1, **kwargs) -> NNModel:
          """A model built as ``base`` is, its weights moved from ``base``'s by seeded noise."""
          model = _mlp(**kwargs)
          generator = torch.Generator().manual_seed(seed)
          with torch.no_grad():
              for parameter, origin in zip(model.net.parameters(), base.net.parameters(), strict=True):
                  parameter.copy_(origin + torch.randn(origin.shape, generator=generator) * scale)
          return model


      def _state(model: NNModel) -> dict[str, torch.Tensor]:
          return {name: tensor.clone() for name, tensor in model.net.state_dict().items()}


      def test_ties_returns_one_fine_tune_merged_with_itself_at_weight_one_only():
          """The study's reference test: TIES over three copies of one fine-tune at
          density 1 gives that fine-tune back at w=1. At w=1/3 the agreeing
          entries are averaged after scaling, so the result is a third of the way."""
          base = _mlp()
          tuned = _finetune(base, seed=1)
          at_one = merge(base, [tuned] * 3, method="ties", weights=[1.0] * 3)
          at_third = merge(base, [tuned] * 3, method="ties", weights=[1 / 3] * 3)
          for name, origin in base.net.state_dict().items():
              target = tuned.net.state_dict()[name]
              assert torch.allclose(at_one.net.state_dict()[name], target, atol=1e-6)
              assert not torch.allclose(at_third.net.state_dict()[name], target, atol=1e-6)
              assert torch.allclose(at_third.net.state_dict()[name], origin + (target - origin) / 3, atol=1e-6)


      def test_task_arithmetic_with_weights_of_one_over_n_is_the_uniform_soup():
          base = _mlp()
          tuned = [_finetune(base, seed=s) for s in (1, 2, 3)]
          soup = merge(base, tuned, weights=[1 / 3] * 3)
          for name, tensor in soup.net.state_dict().items():
              mean = torch.stack([model.net.state_dict()[name] for model in tuned]).mean(0)
              assert torch.allclose(tensor, mean, atol=1e-6)


      @pytest.mark.parametrize("method", METHODS)
      def test_every_method_matches_the_study_core_bit_for_bit(method):
          base = _mlp()
          tuned = [_finetune(base, seed=s) for s in (1, 2, 3)]
          weights = [0.5, 0.3, 0.2]
          density = 1.0 if method == "task_arithmetic" else 0.5
          merged = merge(base, tuned, method=method, weights=weights, density=density, seed=7)
          generator = torch.Generator().manual_seed(7)
          for name, tensor in base.net.state_dict().items():
              expected = merge_tensor(tensor, [m.net.state_dict()[name] for m in tuned], weights, method, density, generator)
              assert torch.equal(merged.net.state_dict()[name], expected), name


      def test_dare_is_reproducible_from_its_seed():
          base = _mlp()
          tuned = [_finetune(base, seed=s) for s in (1, 2)]
          first = merge(base, tuned, method="dare_ties", weights=[1.0, 1.0], density=0.5, seed=3)
          again = merge(base, tuned, method="dare_ties", weights=[1.0, 1.0], density=0.5, seed=3)
          other = merge(base, tuned, method="dare_ties", weights=[1.0, 1.0], density=0.5, seed=4)
          assert all(torch.equal(a, b) for a, b in zip(_state(first).values(), _state(again).values(), strict=True))
          assert not all(torch.equal(a, b) for a, b in zip(_state(first).values(), _state(other).values(), strict=True))
          assert first.merge_record is not None and first.merge_record.seed == 3
          ties = merge(base, tuned, method="ties", weights=[1.0, 1.0], density=0.5, seed=3)
          assert ties.merge_record is not None and ties.merge_record.seed is None


      def test_the_inputs_stay_untouched_and_the_copy_keeps_class_and_params():
          base = _mlp()
          tuned = [_finetune(base, seed=s) for s in (1, 2)]
          before = [_weights_digest(model.net) for model in (base, *tuned)]
          merged = merge(base, tuned, method="ties", weights=[1.0, 1.0], density=0.5)
          assert [_weights_digest(model.net) for model in (base, *tuned)] == before
          assert type(merged) is NNModel and merged.params is base.params and merged.net is not base.net
          assert base.merge_record is None
          assert merged.merge_record == MergeRecord(
              method="ties",
              weights=(1.0, 1.0),
              density=0.5,
              seed=None,
              base=f"sha256:{before[0]}",
              parents=(f"sha256:{before[1]}", f"sha256:{before[2]}"),
          )


      def test_tensors_that_are_not_floating_point_keep_the_base_values():
          base = _mlp()
          tuned = [_finetune(base, seed=s) for s in (1, 2)]
          base.net.register_buffer("steps", torch.tensor(5))
          for count, model in zip((9, 11), tuned, strict=True):
              model.net.register_buffer("steps", torch.tensor(count))
          merged = merge(base, tuned, weights=[0.5, 0.5])
          assert int(merged.net.steps) == 5


      def test_a_tied_weight_is_merged_once_and_stays_tied():
          def lm() -> NNModel:
              torch.manual_seed(0)
              return NNModel(
                  net_params=NNTransformerParams(
                      input_dim=16,
                      output_dim=16,
                      vocab_size=16,
                      n_layers=1,
                      d_model=8,
                      n_heads=2,
                      max_seq_len=8,
                      hidden_dims=None,
                      dropout_prob=0.0,
                  ),
                  params=NNModelParams(net=Nets.TRANSFORMER, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
              )

          base, tuned = lm(), [lm(), lm()]
          for seed, model in enumerate(tuned):
              generator = torch.Generator().manual_seed(seed)
              with torch.no_grad():
                  for parameter in model.net.parameters():
                      parameter.add_(torch.randn(parameter.shape, generator=generator) * 0.1)
          merged = merge(base, tuned, weights=[0.5, 0.5])
          assert merged.net.lm_head.weight is merged.net.tok_embed.weight
          mean = (tuned[0].net.tok_embed.weight + tuned[1].net.tok_embed.weight) / 2
          assert torch.allclose(merged.net.tok_embed.weight, mean, atol=1e-6)


      def test_the_record_reaches_the_manifest_and_survives_the_hub_round_trip(tmp_path):
          pytest.importorskip("huggingface_hub")
          pytest.importorskip("safetensors")
          base = _mlp()
          merged = merge(
              base, [_finetune(base, seed=s) for s in (1, 2)], method="dare_linear", weights=[0.5, 0.5], density=0.5, seed=1
          )
          record = merged.merge_record
          assert record is not None
          manifest = ExperimentManifest.for_model(merged)
          assert manifest.state()["model"]["merge"] == record.state()
          assert "merge" not in ExperimentManifest.for_model(base).model
          assert manifest.fingerprint() != ExperimentManifest.for_model(base).fingerprint()

          merged.save_pretrained(str(tmp_path / "merged"))
          base.save_pretrained(str(tmp_path / "base"))
          assert json.loads((tmp_path / "merged" / "config.json").read_text())["merge"] == record.state()
          assert "merge" not in json.loads((tmp_path / "base" / "config.json").read_text())
          rebuilt = NNModel.from_pretrained(str(tmp_path / "merged"))
          assert rebuilt.merge_record == record
          assert NNModel.from_pretrained(str(tmp_path / "base")).merge_record is None
          for name, tensor in merged.net.state_dict().items():
              assert torch.equal(rebuilt.net.state_dict()[name], tensor)


      _RECORD = {
          "method": "ties",
          "weights": [1.0, 1.0],
          "density": 0.5,
          "seed": None,
          "base": "sha256:" + "0" * 64,
          "parents": ["sha256:" + "1" * 64, "sha256:" + "2" * 64],
      }


      @pytest.mark.parametrize(
          ("change", "message"),
          [
              ({"extra": 1}, "exactly the keys"),
              ({"weights": [1.0]}, "weights has 1 entries for 2"),
              ({"parents": "sha256:" + "1" * 64}, "parents are a list"),
              ({"base": "md5:00"}, "'sha256:' and 64 hex digits"),
              ({"seed": True}, "seed is an int or null"),
              ({"method": "slerp"}, "method must be one of"),
              ({"density": 0.0}, "density must be in"),
          ],
      )
      def test_a_malformed_record_is_refused(change, message):
          assert MergeRecord.from_state(_RECORD).state() == _RECORD
          with pytest.raises(ValueError, match=message):
              MergeRecord.from_state({**_RECORD, **change})


      class _Other(NNModel):
          pass


      @pytest.mark.parametrize(
          ("call", "error", "message"),
          [
              (lambda b, t: merge(b, [], weights=[]), ValueError, "finetuned is empty"),
              (lambda b, t: merge(b, t[0], weights=[1.0]), TypeError, "finetuned must be a sequence"),
              (lambda b, t: merge(b, t, weights=[1.0]), ValueError, "weights has 1 entries for 2"),
              (lambda b, t: merge(b, t, weights=[1.0, math.nan]), ValueError, "finite numbers"),
              (lambda b, t: merge(b, t, method="ties", weights=[1, 1], density=0.0), ValueError, "density must be in"),
              (lambda b, t: merge(b, t, method="ties", weights=[1, 1], density=1.5), ValueError, "density must be in"),
              (lambda b, t: merge(b, t, weights=[1, 1], density=0.5), ValueError, "task_arithmetic keeps whole"),
              (lambda b, t: merge(b, t, method="slerp", weights=[1, 1]), ValueError, "method must be one of"),
              (lambda b, t: merge(b, t, weights=[1, 1], seed=1.5), ValueError, "seed must be an int"),
              (
                  lambda b, t: merge(b, [*t, _mlp(hidden=32)], weights=[1] * 3),
                  ValueError,
                  r"finetuned\[2\] has other net_params",
              ),
              (
                  lambda b, t: merge(b, [*t, _mlp(task=TaskSpec.categorical(3))], weights=[1] * 3),
                  ValueError,
                  r"finetuned\[2\] declares another task",
              ),
          ],
      )
      def test_bad_arguments_and_other_architectures_are_refused(call, error, message):
          base = _mlp()
          tuned = [_finetune(base, seed=s) for s in (1, 2)]
          before = [_weights_digest(model.net) for model in (base, *tuned)]
          with pytest.raises(error, match=message):
              call(base, tuned)
          assert [_weights_digest(model.net) for model in (base, *tuned)] == before


      def test_another_class_other_state_and_recorded_transforms_are_refused():
          base = _mlp()
          tuned = _finetune(base, seed=1)
          other = _Other(net_params=base.net_params, params=base.params)
          with pytest.raises(TypeError, match=r"finetuned\[0\] is a _Other, the base a NNModel"):
              merge(base, [other], weights=[1.0])

          extra = _finetune(base, seed=2)
          extra.net.register_buffer("extra", torch.zeros(2))
          with pytest.raises(ValueError, match=r"finetuned\[1\] has 1 state entries whose name or shape .*\['extra'\]"):
              merge(base, [tuned, extra], weights=[1.0, 1.0])

          adapted = _finetune(base, seed=3)
          first = next(name for name, module in adapted.net.named_modules() if type(module) is torch.nn.Linear)
          TransformRecipe([lora(first, r=2, alpha=4.0)]).materialize(adapted)
          with pytest.raises(ValueError, match=r"finetuned\[1\] carries the recorded transforms \['lora'\]"):
              merge(base, [tuned, adapted], weights=[1.0, 1.0])
          with pytest.raises(ValueError, match=r"the base carries the recorded transforms \['lora'\]"):
              merge(adapted, [tuned], weights=[1.0])


      def test_language_models_with_other_tokenizers_are_refused(tmp_path):
          pytest.importorskip("tokenizers")
          from nnx.nn.params.nn_tokenizer_params import NNTokenizerParams, train_bpe

          def lm(text: str, name: str) -> GenerativeNNModel:
              torch.manual_seed(0)
              tokenizer = train_bpe(files=None, texts=[text], vocab_size=64, special_tokens=["<unk>", "<pad>"])
              return GenerativeNNModel(
                  net_params=NNTransformerParams(
                      input_dim=64,
                      output_dim=64,
                      vocab_size=64,
                      n_layers=1,
                      d_model=8,
                      n_heads=2,
                      max_seq_len=8,
                      dropout_prob=0.0,
                  ),
                  params=NNModelParams(net=Nets.TRANSFORMER, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
                  tokenizer=NNTokenizerParams.of(tokenizer=tokenizer, path=str(tmp_path / f"{name}.json")),
              )

          base = lm("the cat sat on the mat", "base")
          same = lm("the cat sat on the mat", "same")
          other = lm("a dog ran in the park", "other")
          merged = merge(base, [same], weights=[1.0])
          assert type(merged) is GenerativeNNModel and merged.tokenizer is base.tokenizer
          with pytest.raises(ValueError, match=r"finetuned\[1\] has another tokenizer than the base"):
              merge(base, [same, other], weights=[1.0, 1.0])
      ```

   2. `tests/test_public_api_exports.py`, `test_specialized_public_facades_are_available_from_top_level`: add `"merge",` after `"lm_tasks",` ([L74](https://github.com/thekaveh/NNx/blob/747ac31/tests/test_public_api_exports.py#L74)).

6. **Docs.**
   1. `scripts/docs/api_reference_catalog.txt`: after `@api nnx.surgery.embedding.expand_embedding` ([L919](https://github.com/thekaveh/NNx/blob/747ac31/scripts/docs/api_reference_catalog.txt#L919)), add a blank line and:

      ```markdown
      ### 11.2. Model merging (`nnx.merge`)

      Task arithmetic, TIES and DARE over models fine-tuned from one base. The merged model carries a `MergeRecord`, which `ExperimentManifest.for_model` and `save_pretrained` record.

      @api nnx.merge.merge

      @api nnx.merge.MergeRecord
      ```

      (§11.2 sits next to model surgery. The new §2 entries are FEAT-201's §2.32 and DEC-032's §2.33.)

   2. `docs/concepts.md` §16 ([L2425](https://github.com/thekaveh/NNx/blob/747ac31/docs/concepts.md#L2425)): replace `Four Tier-2 subpackages are large enough` with ``Four Tier-2 subpackages and the `nnx.merge` module are large enough``. Before the paragraph that starts ``**`nnx.embeddings`** is the one RAG-adjacent surface`` ([L2456](https://github.com/thekaveh/NNx/blob/747ac31/docs/concepts.md#L2456)), add:

      ```markdown
      **`nnx.merge`** provides `merge(base, finetuned, *, method, weights, density=1.0, seed=0)`: task arithmetic, magnitude trimming, TIES and DARE over models fine-tuned from one base. It returns a copy of the base that holds the merged weights. It refuses a fine-tune of another class, architecture, task or tokenizer, and any model that carries recorded transforms.

      - `weights` scale each task vector (fine-tune minus base) before the method combines them, as `peft`'s `add_weighted_adapter` does. `ties` and `dare_ties` average the entries that agree in sign after that scaling, so weights of `1` keep the fine-tunes' scale and weights of `1/n` shrink the merge `n` times. The other methods sum, so weights of `1/n` give the uniform average (a model soup).
      - The merged model's `merge_record` names the method, its arguments and the weight digests of the base and each fine-tune. `ExperimentManifest.for_model` records it as `model["merge"]`, and `save_pretrained` writes it to `config.json`. See [API §11.2](api.md#112-model-merging-nnxmerge).

      ```

   3. `docs/concepts.md` §4 ([L535-L536](https://github.com/thekaveh/NNx/blob/747ac31/docs/concepts.md#L535-L536)): replace

      ```markdown
      - **`ExperimentManifest.for_model(...)`** collects the model's task and labels
        (§6.3) and its model descriptor (§3.2). When given the training
      ```

      with

      ```markdown
      - **`ExperimentManifest.for_model(...)`** collects the model's task and labels
        (§6.3), its model descriptor (§3.2) and, for a model `nnx.merge.merge`
        built, its merge record (`model["merge"]`, §16). When given the training
      ```

   4. `docs/hub.md` §2.1 ([L144](https://github.com/thekaveh/NNx/blob/747ac31/docs/hub.md#L144)): replace the line ``  `params.net` is the `ModelSpec` descriptor.`` with

      ```markdown
        `params.net` is the `ModelSpec` descriptor. A model `nnx.merge.merge`
        built also writes `"merge"`, its merge record (the method, its arguments
        and the weight digests of the base and each fine-tune), and
        `from_pretrained` restores it as `merge_record`.
      ```

   5. Regenerate `docs/api.md`: `uv run python -m scripts.docs.build_api_reference`. It adds §11.2 and updates the `for_model` docstring.

7. **`CHANGELOG.md`**, under `## [Unreleased]` → `### Added`, after the last bullet ([L67](https://github.com/thekaveh/NNx/blob/a237f15/CHANGELOG.md#L67)):

   ```markdown
   - **Model merging.** `nnx.merge.merge(base, finetuned, method=..., weights=..., density=..., seed=...)` merges models fine-tuned from one base by task arithmetic, magnitude trimming, TIES, DARE-linear or DARE-TIES. It refuses fine-tunes of another architecture, task or tokenizer and models with recorded transforms. The result's `merge_record` (method, arguments, weight digests of the base and each fine-tune) is recorded by `ExperimentManifest.for_model` and written to the Hub `config.json`.
   ```

Every torch call in step 1 (`topk`, `bernoulli(generator=)`, `where` with scalar branches, `Generator.manual_seed`) exists at NNx's floor, `torch>=2.4` ([`pyproject.toml` L88](https://github.com/thekaveh/NNx/blob/747ac31/pyproject.toml#L88)). No optional dependency is involved.

**Worker setup.** Branch from `develop` after FEAT-095 (#944) and FEAT-076 (#925) have merged. `uv sync --frozen --all-extras` installs torch, `huggingface_hub`, `safetensors` and `tokenizers`, which the round-trip and tokenizer tests need.

## Acceptance criteria

- [ ] `tests/test_merge.py` exists with the content of step 5.1 (32 test items). It fails on `develop` without this change (`ModuleNotFoundError: No module named 'nnx.merge'`). Check: `uv run pytest tests/test_merge.py -q`
- [ ] `test_ties_returns_one_fine_tune_merged_with_itself_at_weight_one_only`: the study's reference test. TIES over three copies of one fine-tune at density 1 returns it at `w = 1` (atol 1e-6), and at `w = 1/3` returns the base plus a third of its task vector. Check: `uv run pytest tests/test_merge.py::test_ties_returns_one_fine_tune_merged_with_itself_at_weight_one_only -q`
- [ ] `test_task_arithmetic_with_weights_of_one_over_n_is_the_uniform_soup`: every merged tensor equals the mean of three fine-tunes (atol 1e-6). Check: `uv run pytest tests/test_merge.py::test_task_arithmetic_with_weights_of_one_over_n_is_the_uniform_soup -q`
- [ ] `test_every_method_matches_the_study_core_bit_for_bit` (5 methods): weights `[0.5, 0.3, 0.2]`, density 0.5 (1.0 for task arithmetic) and seed 7 give exactly the study core's tensors. Check: `uv run pytest tests/test_merge.py -q -k study_core`
- [ ] `test_dare_is_reproducible_from_its_seed`: the same seed gives identical weights, another seed different ones; the record keeps the seed for DARE and `None` for TIES. Check: `uv run pytest tests/test_merge.py::test_dare_is_reproducible_from_its_seed -q`
- [ ] `test_the_inputs_stay_untouched_and_the_copy_keeps_class_and_params`, `test_tensors_that_are_not_floating_point_keep_the_base_values` and `test_a_tied_weight_is_merged_once_and_stays_tied`: input digests are unchanged, the result has the base's class and `params`, its record equals the expected `MergeRecord`, an integer buffer keeps the base's value, and a `TransformerNN`'s tied `lm_head` / `tok_embed` stays one Parameter holding the merged value. Check: `uv run pytest tests/test_merge.py -q -k "untouched or floating or tied"`
- [ ] `test_the_record_reaches_the_manifest_and_survives_the_hub_round_trip`: `ExperimentManifest.for_model(merged)` has `model["merge"] == merged.merge_record.state()` and another fingerprint than the base's; the base's manifest and `config.json` have no `"merge"` key; `config.json` holds the record and `from_pretrained` restores an equal `merge_record` and identical weights. Check: `uv run pytest tests/test_merge.py::test_the_record_reaches_the_manifest_and_survives_the_hub_round_trip -q`
- [ ] `test_a_malformed_record_is_refused` (7 cases), `test_bad_arguments_and_other_architectures_are_refused` (11 cases, each leaving every input's weights unchanged), `test_another_class_other_state_and_recorded_transforms_are_refused` and `test_language_models_with_other_tokenizers_are_refused` raise the exact types and messages of step 1. Check: `uv run pytest tests/test_merge.py -q -k "refused"`
- [ ] The neighbouring suites still pass, including the facade list of step 5.2. Check: `uv run pytest tests/test_public_api_exports.py tests/test_imports.py tests/test_provenance.py tests/test_hub_mixin.py tests/test_hub_manifest.py tests/test_hub_load_preflight.py tests/test_source_hygiene.py -q`
- [ ] `uv run ruff check src/ tests/ examples/ scripts/` and `uv run ruff format --check src/ tests/ examples/ scripts/` pass. Check: `uv run ruff check src/ tests/ examples/ scripts/ && uv run ruff format --check src/ tests/ examples/ scripts/`
- [ ] `uv run pyright --warnings` passes. Check: `uv run pyright --warnings`
- [ ] `docs/api.md` is regenerated and the docs build is clean. Check: `uv run python -m scripts.docs.build_docs --check`
- [ ] `CHANGELOG.md` has the `### Added` bullet of step 7. Check: `grep -c "Model merging" CHANGELOG.md` prints `1`

## Evidence

| Location | What it shows |
|---|---|
| [nn/nn_model.py L4924-L4930](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L4924-L4930) | The Hub `config.json` writer |
| [nn/nn_model.py L5005-L5043](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L5005-L5043) | How `from_pretrained` treats the keys the mixin injects, and its refusal of unknown kwargs |
| [nn/nn_model.py L5119-L5129](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L5119-L5129) | The Hub reader: transforms read, model built, transforms replayed |
| [nn/nn_model.py L4008-L4015](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L4008-L4015) | `NNModel.__init__` takes no `**kwargs` |
| [provenance.py L411-L471](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/provenance.py#L411-L471) | `ExperimentManifest.for_model` |
| [benchmarking.py L95-L152](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/benchmarking.py#L95-L152) | `_weights_digest` |
| [quantize/ptq.py L98-L121](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/quantize/ptq.py#L98-L121) | The copy pattern `merge` follows |
| [nn/generative_nn_model.py L47-L59](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/generative_nn_model.py#L47-L59) | `GenerativeNNModel` holds its tokenizer as an attribute |
| [code/post_b/15_merge.py L107-L144](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/post_b/15_merge.py#L107-L144) | The study's merge core and reference test |
| [code/post_b/15_merge.out L1-L15](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/post_b/15_merge.out#L1-L15) | Every number quoted above |
| [nnx_mapping_posttraining_b.md L575-L631](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_posttraining_b.md#L575-L631) | PB Q10: merging on NNx, the weight-semantics finding |
| [nnx_mapping_posttraining_b.md L995-L1013](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_posttraining_b.md#L995-L1013) | PB P-MERGE: the proposed API, record and refusals |
| [roadmap report](https://github.com/thekaveh/NNx/blob/173f95b/reports/NNx%20research%20and%20ecosystem%20roadmap.md) | The roadmap study |

## Scope

**In:** `nnx.merge.merge` with five methods, `MergeRecord`, `NNModel.merge_record`, the record in `ExperimentManifest.for_model` and the Hub `config.json`; the `nnx.merge` facade; tests; docs; CHANGELOG.

**Out:**
- Run ids as inputs (PB P-MERGE accepts `str` run ids loaded with `NNCheckpoint.load`). Load each model first, for example with `NNModel.from_checkpoint`.
- A `weight_semantics="normalized"` option (PB P-MERGE). As PB defines it ("divides TIES/DARE-TIES weights by their sum"), weights of `1/3` stay `1/3` and still shrink the merge, so it would not do what PB says it is for. The `peft` semantics are documented instead.
- Merging LoRA or other adapters, and models with recorded transforms (PB Q10 Gaps). Merge the float models, then apply the recipe.
- Writing the record into `NNCheckpoint` files and run bundles. A merged model trained further records its origin in that run's provenance when the caller passes `ExperimentManifest.for_model(merged, ...)` to `train(provenance=...)`; `from_checkpoint` does not restore `merge_record`.
- Other merge methods (SLERP, DELLA, Fisher or RegMean merging).

## Dependencies

**Blocked by:** FEAT-095 (#944) (it deletes the `if TYPE_CHECKING:` block step 2.1 recreates), FEAT-076 (#925) (it moves the Hub save and load bodies steps 2.3 and 2.4 edit into `src/nnx/nn/_hub.py`).
**Blocks:** none.
**Related:** #241 (FEAT-019, provenance manifests), #227 (FIX-017, the copy pattern), #509 (FIX-042, which transforms a Hub save replays), #923 (FEAT-074, open; moves code out of `nn_model.py`, not the lines edited here).
